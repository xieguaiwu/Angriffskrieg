"""V2 CTM Prover Model — with Transformer-XL encoder + GRU-gated core loop.

Reference: Architecture v2.0 §2.9

Composition:
    Token IDs → V2FeatureEncoder → CrossAttentionBridge → V2CTMCoreLoop

Key improvements over V1:
  - V2FeatureEncoder: Transformer-XL segment-level recurrence for
    long-theorem processing.
  - V2CTMCoreLoop: Cross-tick GRU-gated residual connections for
    stable gradient flow through deeper tick cycles.

The model produces per-tick tactic logits and confidence scores.
Training uses two-tick selection loss (same as V1, Eq.11).
"""

import torch
import torch.nn as nn
from typing import Optional, Dict, List, Union

from .config import CTMConfig
from .v2_config import V2Config
from .v2_feature_encoder import V2FeatureEncoder
from .v2_core_loop import V2CTMCoreLoop
from .cross_attn import CrossAttentionBridge


class CTMProverModelV2(nn.Module):
    """V2 CTM Prover model with improved architecture.

    Forward pass:
        theorem tokens → V2FeatureEncoder → CrossAttn → V2CTMCoreLoop → logits
    """

    def __init__(self, config: Union[CTMConfig, V2Config, dict]):
        """Initialise the V2 CTM Prover model.

        Args:
            config: CTMConfig, V2Config, or dict of keyword arguments.
                If dict, creates V2Config (with V2 defaults).
        """
        super().__init__()

        if isinstance(config, dict):
            config = V2Config(**config)
        elif not isinstance(config, V2Config):
            # Upgrade CTMConfig to V2Config with V2 defaults
            config_dict = {
                f.name: getattr(config, f.name)
                for f in config.__dataclass_fields__.values()
            }
            config = V2Config(**config_dict)
        self.config = config

        # Build sub-modules
        self.encoder = V2FeatureEncoder(config)

        n_action_pairs = self._compute_n_action_pairs(config)
        self.cross_attn = CrossAttentionBridge(config, n_action_pairs=n_action_pairs)

        self.core = V2CTMCoreLoop(config)

        # Output projection: synch_out → next-token logits over vocabulary
        n_out_pairs = self._compute_n_out_pairs(config)
        self.output_projection = nn.Linear(n_out_pairs, config.vocab_size)

    @staticmethod
    def _compute_n_action_pairs(config: CTMConfig) -> int:
        if config.sync_strategy == "random_pairing":
            return config.D_action
        else:
            return config.D_action * (config.D_action + 1) // 2

    @staticmethod
    def _compute_n_out_pairs(config: CTMConfig) -> int:
        if config.sync_strategy == "random_pairing":
            return config.D_out
        else:
            return config.D_out * (config.D_out + 1) // 2

    def forward(self,
                token_ids: torch.Tensor,
                padding_mask: Optional[torch.Tensor] = None,
                max_ticks: Optional[int] = None,
                reset_cache: bool = False,
                ) -> Dict[str, torch.Tensor]:
        """Encode theorem and run V2 CTM core loop.

        Args:
            token_ids:    (B, L)  BPE token IDs
            padding_mask: (B, L)  True = valid token, None = all valid
            max_ticks:    optional override for T_max
            reset_cache:  If True, clear the encoder's segment cache
                          (call between independent theorem batches).

        Returns:
            dict with keys:
                tactic_logits: (B, T, V)          per-tick tactic logits
                confidence:    (B, T)              per-tick confidence
                tick_used:     (B,)                actual ticks before stopping
                post_acts:     (B, T, D)           per-neuron post-activations
                synch_out:     (B, T, n_out_pairs) output synchronisation
                gate_values:   (B, T, D)           GRU gate values (V2 only)

        Raises:
            ValueError: if NaN is detected in any intermediate tensor.
        """
        if torch.isnan(token_ids.float()).any():
            raise ValueError("CTMProverModelV2 received NaN token_ids")

        # 1. Feature encoding (with optional segment cache reset)
        if reset_cache:
            self.encoder.reset_cache()
        kv_features, kv_mask = self.encoder(token_ids, padding_mask)

        # 2. V2 CTM core loop
        output = self.core(kv_features, self.cross_attn, kv_mask, max_ticks)

        # 3. Project synch_out to next-token logits over vocabulary
        synch_out = output["synch_out"]
        output["tactic_logits"] = self.output_projection(synch_out)

        return output

    def generate(self,
                 token_ids: torch.Tensor,
                 padding_mask: Optional[torch.Tensor] = None,
                 max_ticks: int = 64,
                 ) -> torch.Tensor:
        """Generate tactic predictions for inference.

        Returns the argmax tactic class at the most-confident tick.

        Args:
            token_ids:    (B, L) or (L,)  theorem tokens
            padding_mask: (B, L) or None
            max_ticks:    maximum ticks

        Returns:
            (B,) tactic class predictions
        """
        single = token_ids.dim() == 1
        if single:
            token_ids = token_ids.unsqueeze(0)
            if padding_mask is not None:
                padding_mask = padding_mask.unsqueeze(0)

        output = self.forward(token_ids, padding_mask, max_ticks=max_ticks,
                              reset_cache=True)

        logits = output["tactic_logits"]
        confidence = output["confidence"]

        best_tick = confidence.argmax(dim=1)
        batch_idx = torch.arange(logits.shape[0], device=logits.device)
        best_logits = logits[batch_idx, best_tick]

        predictions = best_logits.argmax(dim=-1)

        if single:
            predictions = predictions.squeeze(0)

        return predictions

    def count_parameters(self) -> Dict[str, int]:
        """Count trainable parameters per sub-module."""
        counts = {}
        for name, module in self.named_children():
            counts[name] = sum(p.numel() for p in module.parameters() if p.requires_grad)
        counts["total"] = sum(counts.values())
        return counts

    def extra_repr(self) -> str:
        params = self.count_parameters()
        return (f"D={self.config.D}, D_out={self.config.D_out}, "
                f"T_max={self.config.T_max}, "
                f"segment_rec={getattr(self.config, 'use_segment_recurrence', False)}, "
                f"gru_gate={getattr(self.config, 'use_gru_gate', False)}, "
                f"params={params['total']:,}")
