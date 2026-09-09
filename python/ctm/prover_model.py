"""CTM Prover Model — top-level architecture for theorem proving.

Reference: Architecture v1.0 §2.9

Composition:
    Token IDs → FeatureEncoder → CrossAttentionBridge → CTMCoreLoop

The model produces per-tick tactic logits and confidence scores.
Training uses two-tick selection loss (Eq.11); inference uses argmax
decoding at the final tick.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, List, Union

from .config import CTMConfig
from .feature_encoder import FeatureEncoder
from .cross_attn import CrossAttentionBridge
from .core_loop import CTMCoreLoop


class CTMProverModel(nn.Module):
    """Top-level CTM Prover model.

    Forward pass:
        theorem tokens → per-tick tactic logits + confidence

    Loss is computed externally via ctm_prover_loss() (see loss.py).
    """

    def __init__(self, config: Union[CTMConfig, dict]):
        """Initialise the full CTM Prover model.

        Args:
            config: CTMConfig dataclass or dict of keyword arguments.
        """
        super().__init__()

        if isinstance(config, dict):
            config = CTMConfig(**config)
        self.config = config

        # Build sub-modules
        self.encoder = FeatureEncoder(config)

        # Cross-attention needs to know n_action_pairs for q_proj sizing
        # We construct it after SyncMatrix so we know the pair count,
        # but SyncMatrix is inside CTMCoreLoop.  We defer CrossAttentionBridge
        # creation to first forward() call, or compute n_action_pairs now.
        n_action_pairs = self._compute_n_action_pairs(config)
        self.cross_attn = CrossAttentionBridge(config, n_action_pairs=n_action_pairs)

        self.core = CTMCoreLoop(config)

        # Output projection: synch_out → next-token logits over vocabulary
        n_out_pairs = self._compute_n_out_pairs(config)
        self.output_projection = nn.Linear(n_out_pairs, config.vocab_size)

    @staticmethod
    def _compute_n_action_pairs(config: CTMConfig) -> int:
        """Compute n_action_pairs for the given sync_strategy."""
        if config.sync_strategy == "random_pairing":
            return config.D_action  # one-to-one pairs
        else:
            # dense upper-triangle: n*(n+1)/2
            return config.D_action * (config.D_action + 1) // 2

    @staticmethod
    def _compute_n_out_pairs(config: CTMConfig) -> int:
        """Compute n_out_pairs for the given sync_strategy."""
        if config.sync_strategy == "random_pairing":
            return config.D_out  # one-to-one pairs
        else:
            # dense upper-triangle: n*(n+1)//2
            return config.D_out * (config.D_out + 1) // 2

    def forward(self,
                token_ids: torch.Tensor,
                padding_mask: Optional[torch.Tensor] = None,
                max_ticks: Optional[int] = None,
                ) -> Dict[str, torch.Tensor]:
        """Encode theorem and run CTM core loop.

        Args:
            token_ids:    (B, L)  BPE token IDs
            padding_mask: (B, L)  True = valid token, None = all valid
            max_ticks:    optional override for T_max

        Returns:
            dict with keys:
                tactic_logits: (B, T, D_out*2)  per-tick tactic prediction logits
                confidence:    (B, T)            per-tick confidence
                tick_used:     (B,)              actual ticks before stopping
                post_acts:     (B, T, D)         per-neuron post-activations
                synch_out:     (B, T, n_out_pairs)  output synchronisation

        Raises:
            ValueError: if NaN is detected in any intermediate tensor.
        """
        if torch.isnan(token_ids.float()).any():
            raise ValueError("CTMProverModel received NaN token_ids")

        # 1. Feature encoding
        kv_features, kv_mask = self.encoder(token_ids, padding_mask)

        # 2. CTM core loop
        output = self.core(kv_features, self.cross_attn, kv_mask, max_ticks)

        # 3. Project synch_out to next-token logits over vocabulary
        #    synch_out: (B, T, n_out_pairs) → (B, T, vocab_size)
        synch_out = output["synch_out"]
        output["tactic_logits"] = self.output_projection(synch_out)

        return output

    def generate(self,
                 token_ids: torch.Tensor,
                 padding_mask: Optional[torch.Tensor] = None,
                 max_ticks: int = 64,
                 ) -> torch.Tensor:
        """Generate tactic predictions for inference.

        Returns the argmax tactic class at the final (most-confident) tick
        for simplicity, or the tick with highest confidence.

        Args:
            token_ids:    (B, L) or (L,)  theorem tokens
            padding_mask: (B, L) or None
            max_ticks:    maximum ticks

        Returns:
            (B,) tactic class predictions
        """
        # Ensure batch dimension
        single = token_ids.dim() == 1
        if single:
            token_ids = token_ids.unsqueeze(0)
            if padding_mask is not None:
                padding_mask = padding_mask.unsqueeze(0)

        output = self.forward(token_ids, padding_mask, max_ticks=max_ticks)

        # Use tick with highest confidence for prediction
        logits = output["tactic_logits"]   # (B, T, V)
        confidence = output["confidence"]   # (B, T)

        # Select best tick per sample
        best_tick = confidence.argmax(dim=1)  # (B,)
        batch_idx = torch.arange(logits.shape[0], device=logits.device)
        best_logits = logits[batch_idx, best_tick]  # (B, V)

        predictions = best_logits.argmax(dim=-1)  # (B,)

        if single:
            predictions = predictions.squeeze(0)

        return predictions

    def count_parameters(self) -> Dict[str, int]:
        """Count trainable parameters per sub-module.

        Returns:
            dict mapping sub-module name → parameter count.
        """
        counts = {}
        for name, module in self.named_children():
            counts[name] = sum(p.numel() for p in module.parameters() if p.requires_grad)
        counts["total"] = sum(counts.values())
        return counts

    def extra_repr(self) -> str:
        params = self.count_parameters()
        return (f"D={self.config.D}, D_out={self.config.D_out}, "
                f"T_max={self.config.T_max}, "
                f"params={params['total']:,}")
