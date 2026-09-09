"""V2 Feature Encoder — Transformer-XL style segment-level recurrence.

Reference:
  Transformer-XL: Dai et al., ACL 2019 (arXiv:1901.02860)
  Architecture v2.0 §2.8

Extends V1 FeatureEncoder with segment-level recurrence:
  - During training: process long sequences in sliding windows,
    caching previous-segment hidden states as extended context.
  - During inference: maintain a persistent cache across calls.

Key differences from V1:
  - Adds per-layer `segment_cache` (B, segment_cache_size, L_seg, d_model)
  - Forward accepts optional `segment_ids` for segment boundary detection
  - Hidden states from previous segment are prepended to KV input
  - Gradient is NOT propagated through cached states (detach for stability)

For the small-scale prototype, we use 2 encoder layers, so the cache
is lightweight (~2× hidden states per layer).
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple, List

from .v2_config import V2Config
from .config import CTMConfig


class V2FeatureEncoder(nn.Module):
    """Transformer-XL segment-recurrent theorem encoder.

    Pipeline (segment level):
        Segment S_k:
          x_k = Embed(token_ids_k) + PositionalEncoding
          For each layer L:
            h_k^L = concat([SG(h_{k-1}^L), x_k])  # extended context
            x_k   = TransformerLayer(h_k^L)
          cache h_k^L for use in S_{k+1}

    Pipeline (standard, when segment_cache_size=0):
        Same as V1 FeatureEncoder.

    The encoder is intentionally lightweight (2 layers, d_model=128) for
    the small-scale prototype.
    """

    def __init__(self, config: CTMConfig):
        super().__init__()
        self.config = config
        self.use_segment_recurrence = getattr(config, 'use_segment_recurrence', False)
        self.segment_cache_size = getattr(config, 'segment_cache_size', 0)
        self.encoder_layers = config.encoder_layers

        self.embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_encoding = nn.Parameter(
            torch.randn(1, config.max_seq_len, config.d_model) * 0.02
        )

        # Build per-layer transformer encoder blocks (we need them individually
        # for segment cache injection)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=config.d_model,
                nhead=config.n_heads,
                dim_feedforward=config.d_model * 4,
                dropout=config.attn_dropout,
                batch_first=True,
                activation="gelu",
            )
            for _ in range(config.encoder_layers)
        ])

        # Project from d_model → d_attn for cross-attention
        self.proj = nn.Linear(config.d_model, config.d_attn)

        # Segment cache: list of (cached_hidden, cached_mask) per layer
        # Each: (B, segment_cache_size * seg_len, d_model)
        self._segment_cache: List[Tuple[torch.Tensor, torch.Tensor]] = []
        self._current_batch_size: int = 0

    def reset_cache(self) -> None:
        """Clear all segment caches (call between epochs / independent sequences)."""
        self._segment_cache.clear()
        self._current_batch_size = 0

    def forward(self,
                token_ids: torch.Tensor,
                padding_mask: Optional[torch.Tensor] = None,
                segment_ids: Optional[torch.Tensor] = None,
                ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Encode tokenised theorem statement with optional segment recurrence.

        Args:
            token_ids:    (B, L)  BPE token IDs
            padding_mask: (B, L)  True for valid (non-padding) tokens, or None
            segment_ids:  (B, L)  segment boundary markers. If None, all tokens
                          belong to one segment (standard encoding).

        Returns:
            kv_features:     (B, L, d_attn)  KV features for cross-attention bridge
            kv_padding_mask: (B, L)  True = valid tokens (pass-through)

        Raises:
            ValueError: if NaN is detected in input or output.
        """
        B, L = token_ids.shape

        if torch.isnan(token_ids.float()).any():
            raise ValueError("V2FeatureEncoder received NaN token_ids")

        # --- Embeddings ---
        x = self.embedding(token_ids)  # (B, L, d_model)
        x = x + self.pos_encoding[:, :L, :]

        # --- Source mask for each layer ---
        src_mask = None
        if padding_mask is not None:
            pm = padding_mask.bool()
            src_mask = ~pm  # True = pad

        # --- Per-layer forward with segment cache ---
        for layer_idx, layer in enumerate(self.layers):
            if self.use_segment_recurrence and self.segment_cache_size > 0:
                x = self._forward_with_cache(x, layer_idx, B, src_mask, layer)
            else:
                # Standard forward (V1 behavior)
                x = layer(x, src_key_padding_mask=src_mask)

        # --- Project to attention dimension ---
        kv_features = self.proj(x)  # (B, L, d_attn)

        if torch.isnan(kv_features).any():
            raise ValueError("V2FeatureEncoder produced NaN KV features")

        return kv_features, padding_mask

    def _forward_with_cache(self,
                            x: torch.Tensor,
                            layer_idx: int,
                            B: int,
                            src_mask: Optional[torch.Tensor],
                            layer: nn.TransformerEncoderLayer,
                            ) -> torch.Tensor:
        """Process one layer with segment cache injection.

        Strategy:
          1. If cache for this layer exists and batch size matches, prepend
             cached hidden states (detached) to the current input.
          2. Adjust source mask to accommodate extended sequence.
          3. Forward through the layer.
          4. Cache the output (detached) for the next call.

        Returns:
            (B, L, d_model)  layer output for current segment
        """
        assert self.segment_cache_size > 0

        # Ensure cache is sized correctly
        if len(self._segment_cache) <= layer_idx:
            self._segment_cache.append((torch.empty(0), torch.empty(0)))

        cached_h, cached_mask = self._segment_cache[layer_idx]

        # Use cache if available and batch size matches
        use_cache = (
            cached_h.numel() > 0
            and self._current_batch_size == B
            and cached_h.shape[0] == B
        )

        if use_cache:
            # Extended input: [cached_h | x]
            extended_x = torch.cat([cached_h.detach(), x], dim=1)  # (B, C+L, d_model)

            # Extended mask
            extended_mask = None
            if src_mask is not None:
                # cached_mask: (B, C), src_mask: (B, L)
                extended_mask = torch.cat([cached_mask, src_mask], dim=1)  # (B, C+L)
            else:
                # No masking
                pass

            # Forward with extended context
            # Note: nn.TransformerEncoderLayer is limited but works
            layer_out = layer(extended_x, src_key_padding_mask=extended_mask)

            # Extract only the current segment's output
            C_seg = cached_h.shape[1]
            x = layer_out[:, C_seg:, :]  # (B, L, d_model)
        else:
            # No valid cache — standard forward
            x = layer(x, src_key_padding_mask=src_mask)

        # --- Update cache for this layer ---
        # Cache the output (detached to prevent gradient flow across segments)
        # Limit to segment_cache_size segments
        if use_cache:
            new_cache = torch.cat([cached_h.detach(), x.detach()], dim=1)
            # Keep only the most recent segment_cache_size * L tokens
            max_cache_len = self.segment_cache_size * x.shape[1]
            if new_cache.shape[1] > max_cache_len:
                new_cache = new_cache[:, -max_cache_len:, :]

            new_cache_mask = torch.zeros(B, new_cache.shape[1], dtype=torch.bool,
                                         device=x.device)
            if extended_mask is not None:
                # The last L positions = current segment = non-padded
                new_cache_mask[:, -x.shape[1]:] = ~src_mask
        else:
            new_cache = x.detach()
            new_cache_mask = torch.zeros(B, x.shape[1], dtype=torch.bool,
                                         device=x.device)
            if src_mask is not None:
                new_cache_mask = ~src_mask

        self._segment_cache[layer_idx] = (new_cache, new_cache_mask)
        self._current_batch_size = B

        return x

    def extra_repr(self) -> str:
        return (f"d_model={self.config.d_model}, d_attn={self.config.d_attn}, "
                f"vocab={self.config.vocab_size}, encoder_layers={self.config.encoder_layers}, "
                f"segment_recurrence={self.use_segment_recurrence}, "
                f"cache_size={self.segment_cache_size}")
