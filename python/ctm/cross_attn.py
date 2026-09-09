"""Cross-Attention Bridge — theorem features ↔ CTM internal state.

Reference: Sakana CTM 2025, Eq.8 (arXiv:2505.05522)

    o^t = Attention(Q = W_in · S^t_action, KV = FeatureExtractor(data))

The bridge allows the CTM to dynamically re-attend to different parts of the
theorem statement as its internal synchronisation state evolves across ticks.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from .config import CTMConfig


class CrossAttentionBridge(nn.Module):
    """Multi-head cross-attention from CTM action synch (query) to theorem KV features.

    At each tick t:
      Q = W_q · S^t_action      (CTM's "question" about the theorem, Eq.8)
      KV = fixed theorem features (from FeatureEncoder)

    Supports GBDT-style auxiliary bias injection for future integration
    of external proof signals.
    """

    def __init__(self, config: CTMConfig, n_action_pairs: Optional[int] = None):
        """Initialise cross-attention bridge.

        Args:
            config: CTM hyperparameters.
            n_action_pairs: number of action synchronisation pairs.
                If None, derived from config.sync_strategy at CTMCoreLoop init time.
        """
        super().__init__()
        self.n_heads = config.n_heads
        self.d_attn = config.d_attn

        # Number of action synch features → d_attn query
        if n_action_pairs is None:
            # Default: random_pairing → D_action pairs
            n_action_pairs = config.D_action
        self.q_proj = nn.Linear(n_action_pairs, config.d_attn)

        # Multi-head attention
        self.attn = nn.MultiheadAttention(
            embed_dim=config.d_attn,
            num_heads=config.n_heads,
            dropout=config.attn_dropout,
            batch_first=True,
        )

        # Output projection to d_input (feeds into SynapseModel)
        self.out_proj = nn.Linear(config.d_attn, config.d_input)

    def forward(self,
                kv_features: torch.Tensor,
                S_action: torch.Tensor,
                kv_padding_mask: Optional[torch.Tensor] = None,
                ) -> torch.Tensor:
        """Attend to theorem features using action synchronisation as query.

        Args:
            kv_features:     (B, L, d_attn)  theorem feature sequence
            S_action:        (B, n_action_pairs)  CTM action synchronisation (Eq.8)
            kv_padding_mask: (B, L)  True for valid (non-padding) tokens

        Returns:
            o_t: (B, d_input)  attention output for synapse model (Eq.8)

        Raises:
            ValueError: if NaN is detected in input or output.
        """
        if torch.isnan(kv_features).any() or torch.isnan(S_action).any():
            raise ValueError("CrossAttentionBridge received NaN input")

        # Project action synch → single-query token
        q = self.q_proj(S_action).unsqueeze(1)  # (B, 1, d_attn)

        # Multi-head cross-attention: Q = (B,1,d_attn), KV = (B,L,d_attn)
        # key_padding_mask: True = pad → need to invert if we use True=valid convention
        src_key_padding_mask = None
        if kv_padding_mask is not None:
            # nn.MultiheadAttention expects True=masked (padding)
            # Convert to bool first (tensor may be long/int dtype)
            pm = kv_padding_mask.bool()
            src_key_padding_mask = ~pm

        attn_out, _ = self.attn(
            query=q,
            key=kv_features,
            value=kv_features,
            key_padding_mask=src_key_padding_mask,
        )  # (B, 1, d_attn)

        o_t = self.out_proj(attn_out.squeeze(1))  # (B, d_input)

        if torch.isnan(o_t).any():
            raise ValueError("CrossAttentionBridge produced NaN output")

        return o_t

    def extra_repr(self) -> str:
        return f"n_heads={self.n_heads}, d_attn={self.d_attn}"
