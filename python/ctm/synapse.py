"""Synapse Model — pre-activation generator for CTM core loop.

Reference: Sakana CTM 2025, Eq.1 (arXiv:2505.05522)

    a^t = f_{θ_syn}(concat(z^t, o^t)) ∈ R^D

Maps the concatenation of previous post-activation z^t and cross-attention
output o^t to the pre-activation vector a^t that feeds the NLM history.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import CTMConfig


class SynapseModel(nn.Module):
    """Generates pre-activations from attention output and post-activation state.

    For synapse_depth=1:  Linear(concat_dim → D) + GELU
    For synapse_depth>1:  two-layer MLP with GELU (mini UNET-style)

    References:
        Eq.1: a^t = f_{θ_syn}(concat(z^t, o^t))
        Architecture v1.0 §2.5
    """

    def __init__(self, config: CTMConfig):
        super().__init__()
        concat_dim = config.d_input + config.D  # o^t (d_input) + z^t (D)
        self.depth = config.synapse_depth
        self.D = config.D

        if self.depth == 1:
            self.mlp = nn.Sequential(
                nn.Linear(concat_dim, config.D),
                nn.GELU(),
            )
        else:
            self.mlp = nn.Sequential(
                nn.Linear(concat_dim, config.D * 2),
                nn.GELU(),
                nn.Linear(config.D * 2, config.D),
                nn.GELU(),
            )

    def forward(self, o_t: torch.Tensor, z_t: torch.Tensor) -> torch.Tensor:
        """Generate pre-activation vector from attention output and state.

        Args:
            o_t: (B, d_input)  cross-attention output at tick t
            z_t: (B, D)        post-activations from previous tick

        Returns:
            a_t: (B, D)  pre-activations for current tick (feeds into NLM history A^t)

        Raises:
            ValueError: if NaN is detected in input or output.
        """
        if torch.isnan(o_t).any() or torch.isnan(z_t).any():
            raise ValueError("SynapseModel received NaN input")

        x = torch.cat([o_t, z_t], dim=-1)  # (B, d_input + D)
        a_t = self.mlp(x)                  # (B, D)

        if torch.isnan(a_t).any():
            raise ValueError("SynapseModel produced NaN pre-activation")

        return a_t

    def extra_repr(self) -> str:
        return f"D={self.D}, synapse_depth={self.depth}"
