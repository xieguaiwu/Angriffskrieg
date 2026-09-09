"""Synchronization Matrix — recursive EMA-decayed pairwise temporal correlation.

Reference: Sakana CTM 2025, Eq.5, Eq.9–10, Appendix H (arXiv:2505.05522)

The synchronisation matrix S^t captures pairwise temporal correlations between
neuron post-activations, using a learnable exponential decay to weight recent
activity more heavily.

Recursive EMA update (Appendix H):
    α^t_ij = r_ij · α^{t-1}_ij + (1 − r_ij) · z^t_i · z^t_j      (weighted sum)
    β^t_ij = r_ij · β^{t-1}_ij + (1 − r_ij)                        (normalisation)
    S^t_ij = α^t_ij / √β^t_ij                                       (Pearson-like)

where r_ij = exp(−softplus(log_decay_ij)) ∈ (0, 1] is learnable per neuron pair.

Neuron selection strategies reduce the full D×D matrix:
  - "random_pairing" (default): D_out / D_action one-to-one random pairs → size O(D_out)
  - "first_last": dense pairs among first D_out / last D_action neurons → O(D_out²)
  - "random": dense pairs among randomly selected neurons → O(D_out²)
"""

import math
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import CTMConfig


class SynchronizationMatrix(nn.Module):
    """Decayed pairwise temporal synchronisation between selected neurons.

    Maintains running accumulators for both output synchronisation
    and action synchronisation (used for cross-attention queries).

    The accumulators are stored as non-parameter buffers so they persist
    across forward calls within an episode but are excluded from the
    optimizer.
    """

    def __init__(self, config: CTMConfig):
        super().__init__()
        self.D = config.D
        self.D_out = config.D_out
        self.D_action = config.D_action
        self.strategy = config.sync_strategy
        self.sync_decay_init = config.sync_decay_init
        self.random_seed_out = config.random_seed_out
        self.random_seed_action = config.random_seed_action

        # --- Build neuron pair indices ---
        self.out_pairs: List[Tuple[int, int]] = []
        self.action_pairs: List[Tuple[int, int]] = []
        self._build_pairs()

        assert len(self.out_pairs) > 0, "Output pairs must not be empty"
        assert len(self.action_pairs) > 0, "Action pairs must not be empty"

        n_out_pairs = len(self.out_pairs)
        n_action_pairs = len(self.action_pairs)

        # Learnable log-decay per pair: r_ij = exp(-softplus(log_decay))
        # Initialise so that r ≈ sync_decay_init
        # r = exp(-softplus(x)), solving for x: x = log(1/target_r - 1)
        init_val = math.log(1.0 / config.sync_decay_init - 1.0)
        self.log_decay_out = nn.Parameter(
            torch.full((n_out_pairs,), init_val))
        self.log_decay_action = nn.Parameter(
            torch.full((n_action_pairs,), init_val))

        # Running accumulators (not parameters — updated in-place during forward)
        self.register_buffer("alpha_out", torch.zeros(1, n_out_pairs))
        self.register_buffer("beta_out", torch.zeros(1, n_out_pairs))
        self.register_buffer("alpha_action", torch.zeros(1, n_action_pairs))
        self.register_buffer("beta_action", torch.zeros(1, n_action_pairs))

    # ------------------------------------------------------------------
    # Pair construction
    # ------------------------------------------------------------------

    def _build_pairs(self) -> None:
        """Build neuron pair indices based on the selected strategy."""
        D = self.D

        if self.strategy == "first_last":
            # Dense upper-triangle pairs from first D_out and last D_action neurons
            out_i, out_j = torch.triu_indices(self.D_out, self.D_out, offset=0)
            self.out_pairs = [(int(i), int(j))
                              for i, j in zip(out_i.tolist(), out_j.tolist())]

            base = D - self.D_action
            act_i, act_j = torch.triu_indices(self.D_action, self.D_action, offset=0)
            self.action_pairs = [(base + int(i), base + int(j))
                                 for i, j in zip(act_i.tolist(), act_j.tolist())]

        elif self.strategy == "random":
            # Random neuron subsets, dense upper-triangle pairs
            rng_out = torch.Generator().manual_seed(self.random_seed_out)
            rng_act = torch.Generator().manual_seed(self.random_seed_action)
            out_neurons = torch.randperm(D, generator=rng_out)[:self.D_out].tolist()
            act_neurons = torch.randperm(D, generator=rng_act)[:self.D_action].tolist()

            out_i, out_j = torch.triu_indices(self.D_out, self.D_out, offset=0)
            self.out_pairs = [(int(out_neurons[i]), int(out_neurons[j]))
                              for i, j in zip(out_i.tolist(), out_j.tolist())]

            act_i, act_j = torch.triu_indices(self.D_action, self.D_action, offset=0)
            self.action_pairs = [(int(act_neurons[i]), int(act_neurons[j]))
                                 for i, j in zip(act_i.tolist(), act_j.tolist())]

        else:  # random_pairing (default) — one-to-one pairs
            rng_out = torch.Generator().manual_seed(self.random_seed_out)
            rng_act = torch.Generator().manual_seed(self.random_seed_action)

            indices = torch.randperm(D, generator=rng_out)
            out_neurons = indices[:2 * self.D_out]
            self.out_pairs = [(int(out_neurons[2 * k].item()),
                               int(out_neurons[2 * k + 1].item()))
                              for k in range(self.D_out)]

            indices = torch.randperm(D, generator=rng_act)
            act_neurons = indices[:2 * self.D_action]
            self.action_pairs = [(int(act_neurons[2 * k].item()),
                                  int(act_neurons[2 * k + 1].item()))
                                 for k in range(self.D_action)]

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, z: torch.Tensor,
                reset: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute output and action synchronisation values from post-activations.

        Recursive EMA update avoids O(t) recomputation per tick
        (see Appendix H of Sakana CTM paper).

        Args:
            z: (B, D)  post-activations at current tick (Eq.3: z^{t+1})
            reset: if True, re-initialise running accumulators for the batch size

        Returns:
            S_out:    (B, n_out_pairs)     output sync values  (used for tactic logits, Eq.6)
            S_action: (B, n_action_pairs)  action sync values  (used for attention query, Eq.8)

        Raises:
            ValueError: if NaN is detected in input or output.
        """
        if torch.isnan(z).any():
            raise ValueError("SynchronizationMatrix received NaN post-activations")

        B = z.shape[0]
        device = z.device

        # Reset accumulators if requested or batch size changed
        if reset or self.alpha_out.shape[0] != B:
            self.alpha_out = torch.zeros(B, len(self.out_pairs), device=device)
            self.beta_out = torch.zeros(B, len(self.out_pairs), device=device)
            self.alpha_action = torch.zeros(B, len(self.action_pairs), device=device)
            self.beta_action = torch.zeros(B, len(self.action_pairs), device=device)

        # --- Compute per-pair products and decay factors ---
        pairwise_out, r_out = self._compute_pairwise_synch(
            z, self.out_pairs, self.log_decay_out)      # (B, n_out_pairs), (n_out_pairs,)
        pairwise_act, r_act = self._compute_pairwise_synch(
            z, self.action_pairs, self.log_decay_action)  # (B, n_action_pairs), (n_action_pairs,)

        # --- Recursive EMA update (Appendix H, Eq.9–10) ---
        # α ← r·α + (1−r)·pairwise    (Eq.9: weighted sum)
        self.alpha_out = (r_out * self.alpha_out +
                          (1 - r_out) * pairwise_out)
        self.beta_out = (r_out * self.beta_out + (1 - r_out))  # (Eq.10: normalisation)

        self.alpha_action = (r_act * self.alpha_action +
                             (1 - r_act) * pairwise_act)
        self.beta_action = (r_act * self.beta_action + (1 - r_act))

        # --- Normalise to correlation-like values (Eq.5, Eq.10) ---
        S_out = self.alpha_out / (self.beta_out.sqrt().clamp(min=1e-8))
        S_action = self.alpha_action / (self.beta_action.sqrt().clamp(min=1e-8))

        # NaN guard on output
        if torch.isnan(S_out).any() or torch.isnan(S_action).any():
            raise ValueError("SynchronizationMatrix produced NaN synchronisation values")

        return S_out, S_action

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _compute_pairwise_synch(
            self, z: torch.Tensor,
            pairs: List[Tuple[int, int]],
            log_decay: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute zi·zj products and per-pair decay factors.

        Args:
            z:        (B, D)  post-activations
            pairs:    list of (i, j) neuron indices
            log_decay: (n_pairs,) raw log-decay parameters

        Returns:
            pairwise: (B, n_pairs)  element-wise products
            r:        (n_pairs,)    decay factors in (0, 1]
        """
        # Decay factor: r = exp(-softplus(log_decay)) ∈ (0, 1]
        r = torch.exp(-F.softplus(log_decay))  # (n_pairs,)

        # Gather neuron activations for each pair
        z_i = z[:, [p[0] for p in pairs]]  # (B, n_pairs)
        z_j = z[:, [p[1] for p in pairs]]  # (B, n_pairs)
        pairwise = z_i * z_j               # (B, n_pairs)

        return pairwise, r

    def reset_accumulators(self) -> None:
        """Manually reset running accumulators to zero."""
        device = self.alpha_out.device
        self.alpha_out.zero_()
        self.beta_out.zero_()
        self.alpha_action.zero_()
        self.beta_action.zero_()

    def extra_repr(self) -> str:
        return (f"D={self.D}, D_out={self.D_out}, D_action={self.D_action}, "
                f"n_out_pairs={len(self.out_pairs)}, "
                f"n_action_pairs={len(self.action_pairs)}, "
                f"strategy={self.strategy}")
