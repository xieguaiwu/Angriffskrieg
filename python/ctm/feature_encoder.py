"""Feature Encoder — lightweight theorem token → KV feature extractor.

Reference: Architecture v1.0 §2.8

A small transformer encoder (default 2 layers) converts tokenised Lean 4
theorems into fixed KV (key-value) features consumed by the
CrossAttentionBridge at each CTM tick.
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple

from .config import CTMConfig


class FeatureEncoder(nn.Module):
    """Encodes theorem tokens into KV features for cross-attention.

    Pipeline:
        token IDs → Embedding + Positional → TransformerEncoder → Linear → KV features

    The encoder is intentionally lightweight (2 layers, d_model=128) for
    the small-scale prototype.
    """

    def __init__(self, config: CTMConfig):
        super().__init__()
        self.config = config

        self.embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_encoding = nn.Parameter(
            torch.randn(1, config.max_seq_len, config.d_model) * 0.02
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.n_heads,
            dim_feedforward=config.d_model * 4,
            dropout=config.attn_dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer,
                                             num_layers=config.encoder_layers)

        # Project from d_model → d_attn for cross-attention
        self.proj = nn.Linear(config.d_model, config.d_attn)

    def forward(self,
                token_ids: torch.Tensor,
                padding_mask: Optional[torch.Tensor] = None,
                ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Encode tokenised theorem statement.

        Args:
            token_ids:    (B, L)  BPE token IDs
            padding_mask: (B, L)  True for valid (non-padding) tokens, or None

        Returns:
            kv_features:     (B, L, d_attn)  KV features for cross-attention bridge
            kv_padding_mask: (B, L)  True = valid tokens (pass-through of input mask)

        Raises:
            ValueError: if NaN is detected in input or output.
        """
        B, L = token_ids.shape

        if torch.isnan(token_ids.float()).any():
            raise ValueError("FeatureEncoder received NaN token_ids")

        # Embedding + positional encoding
        x = self.embedding(token_ids)  # (B, L, d_model)
        x = x + self.pos_encoding[:, :L, :]

        # Transformer encoder
        # src_key_padding_mask: True = pad (i.e., complement of our padding_mask)
        src_mask = None
        if padding_mask is not None:
            # Convert to bool first (Dataset returns long tensor)
            pm = padding_mask.bool()
            src_mask = ~pm  # invert: True = masked token

        x = self.encoder(x, src_key_padding_mask=src_mask)  # (B, L, d_model)

        # Project to attention dimension
        kv_features = self.proj(x)  # (B, L, d_attn)

        if torch.isnan(kv_features).any():
            raise ValueError("FeatureEncoder produced NaN KV features")

        return kv_features, padding_mask

    def extra_repr(self) -> str:
        return (f"d_model={self.config.d_model}, d_attn={self.config.d_attn}, "
                f"vocab={self.config.vocab_size}, encoder_layers={self.config.encoder_layers}")
