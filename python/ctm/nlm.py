"""Neuron-Level Model — per-neuron private MLPs with parallel linear transforms.

Reference: Sakana CTM 2025, Eq.3 (arXiv:2505.05522)

Architecture:
  SuperLinear: D independent linear transforms via torch.einsum  (Eq.3 core op)
  NeuronLevelModel: deep or shallow private MLP per neuron
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from .config import CTMConfig


# ---------------------------------------------------------------------------
# SuperLinear  —  D parallel linear transformations in a single einsum
# ---------------------------------------------------------------------------

class SuperLinear(nn.Module):
    """Applies D independent linear transformations in parallel.

    Equivalent to D separate nn.Linear layers, one per neuron, computed
    in a single batched einsum.  This is the core building block of the
    Sakana CTM Neuron-Level Model (§3.2 of the paper).

    Shape convention (transposed from standard nn.Linear):
        weight: (in_features, out_features, D)   — stored transposed
        x:      (B, D, in_features)
        out:    (B, D, out_features)

    The forward pass computes::

        out[b,d,O] = sum_i x[b,d,i] * weight[i,O,d] + bias[O,d]

    References:
        Eq.3 in Sakana CTM: z^{t+1}_d = g_{θ_d}(A^t_d)
    """

    def __init__(self, in_features: int, out_features: int,
                 n_neurons: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.n_neurons = n_neurons

        # weight: (in_features, out_features, n_neurons)
        # Stored transposed so that einsum is natural: bdi,iOd→bdO
        self.weight = nn.Parameter(torch.empty(in_features, out_features, n_neurons))

        if bias:
            # bias: (n_neurons, out_features) — broadcasts to (B, n_neurons, out_features)
            self.bias = nn.Parameter(torch.empty(n_neurons, out_features))
        else:
            self.register_parameter("bias", None)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in = self.in_features
            bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 1.0
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Parallel D-dimensional linear transform.

        Args:
            x: (B, n_neurons, in_features)  input per neuron

        Returns:
            (B, n_neurons, out_features)  transformed per neuron

        Shape algebra (einsum):
            x:      b,d,i      for batch b, neuron d, input-dim i
            weight: i,O,d      for input-dim i, output-dim O, neuron d
            →       b,d,O      sum over i
            bias:   d,O        broadcasts to (B,d,O)
        """
        # NaN guard on input
        if torch.isnan(x).any():
            raise ValueError("SuperLinear received NaN input")

        out = torch.einsum("bdi,iOd->bdO", x, self.weight)

        if self.bias is not None:
            # bias is (n_neurons, out_features), broadcasts to (B, n_neurons, out_features)
            out = out + self.bias

        # NaN guard on output
        if torch.isnan(out).any():
            raise ValueError("SuperLinear produced NaN output")

        return out

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, out_features={self.out_features}, "
                f"n_neurons={self.n_neurons}, bias={self.bias is not None}")


# ---------------------------------------------------------------------------
# NeuronLevelModel  —  per-neuron private MLP
# ---------------------------------------------------------------------------

class NeuronLevelModel(nn.Module):
    """Per-neuron private MLP processing pre-activation history A^t_d.

    Two variants (controlled by ``config.nlm_type``):

    **Deep NLM**  (2-layer + GLU, recommended)::

        SuperLinear(M → 2·d_hidden) → GLU (→ d_hidden) →
        Dropout →
        SuperLinear(d_hidden → 2) → GLU (→ 1) → Squeeze

    **Shallow NLM**  (1-layer + GLU)::

        SuperLinear(M → 2) → GLU (→ 1) → Squeeze

    The output is a scalar post-activation z^{t+1}_d ∈ R for each neuron d.
    GLU (Gated Linear Unit) halves the channel dimension::

        glu(x_{..., 2*c}) = x_{..., :c} * σ(x_{..., c:})

    References:
        Eq.3:  z^{t+1}_d = g_{θ_d}(A^t_d),  A^t_d ∈ R^M
        Architecture v1.0 §2.3
    """

    def __init__(self, config: CTMConfig):
        super().__init__()
        self.D = config.D
        self.M = config.M
        self.d_hidden = config.d_hidden
        self.nlm_type = config.nlm_type
        self._dropout_p = config.nlm_dropout

        if self.nlm_type == "deep":
            # Layer 1: M → 2·d_hidden; GLU reduces to d_hidden
            self.lin1 = SuperLinear(self.M, 2 * self.d_hidden, self.D, bias=True)
            # Layer 2: d_hidden → 2; GLU reduces to 1 (scalar per neuron)
            self.lin2 = SuperLinear(self.d_hidden, 2, self.D, bias=True)
        else:  # shallow
            # Single layer: M → 2; GLU reduces to 1
            self.lin1 = SuperLinear(self.M, 2, self.D, bias=True)

        self.dropout = nn.Dropout(self._dropout_p) if self._dropout_p > 0 else nn.Identity()

    def forward(self, A: torch.Tensor) -> torch.Tensor:
        """Process pre-activation history for every neuron.

        Args:
            A: (B, D, M)  pre-activation history (Eq.2: A^t)

        Returns:
            (B, D)  post-activation z^{t+1}, one scalar per neuron (Eq.3)

        Raises:
            ValueError: if NaN is detected in input or output.
        """
        if torch.isnan(A).any():
            raise ValueError("NeuronLevelModel received NaN pre-activation history")

        if self.nlm_type == "deep":
            # h: (B, D, 2·d_hidden)
            h = self.lin1(A)
            # GLU halves the last dim: (B, D, d_hidden)
            h = F.glu(h, dim=-1)
            h = self.dropout(h)
            # (B, D, 2)
            h = self.lin2(h)
            # GLU halves: (B, D, 1) → squeeze to (B, D)
            z = F.glu(h, dim=-1)
        else:
            # (B, D, 2) → GLU → (B, D, 1) → squeeze
            h = self.lin1(A)
            z = F.glu(h, dim=-1)

        z = z.squeeze(-1)  # (B, D)

        if torch.isnan(z).any():
            raise ValueError("NeuronLevelModel produced NaN post-activation")

        return z

    def extra_repr(self) -> str:
        return (f"D={self.D}, M={self.M}, d_hidden={self.d_hidden}, "
                f"type={self.nlm_type}")
