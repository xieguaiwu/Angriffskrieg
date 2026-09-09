"""CTM Core Loop — orchestrates synapse → NLM → synch across T internal ticks.

Reference: Sakana CTM 2025, Eq.1–10 (arXiv:2505.05522)
          Architecture v1.0 §2.7

The core loop implements the temporal dynamics that distinguish CTM from
conventional architectures:

    For t = 1 … T_max:
        o^t  = CrossAttention(q = W_in·S^t-1_action, KV = theorem features)   (Eq.8)
        a^t  = Synapse(concat(o^t, z^t))                                       (Eq.1)
        A^t  = [a^{t-M+1} | … | a^t]   (rolling history)                       (Eq.2)
        z^{t+1} = NLM(A^t)              (per-neuron dynamics)                   (Eq.3)
        S^t  = SyncMatrix(Z^t)          (temporal correlation)                  (Eq.5)
        y^t  = W_out · S^t_out          (tactic logits)                         (Eq.6)
        stop if confidence > θ_conf      (adaptive compute)

The loop maintains a sliding window of pre-activations (A^t), feeds each
neuron's private NLM, updates the synchronisation matrix via EMA recursion,
and optionally stops early when the confidence head signals convergence.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List, Dict

from .config import CTMConfig
from .nlm import NeuronLevelModel
from .sync_matrix import SynchronizationMatrix
from .synapse import SynapseModel
from .cross_attn import CrossAttentionBridge


class CTMCoreLoop(nn.Module):
    """CTM internal tick loop.

    Components:
      - synapse_model:  SynapseModel     (Eq.1)
      - nlm:            NeuronLevelModel (Eq.3)
      - sync_matrix:    SynchronizationMatrix (Eq.5, 9–10)
      - W_out:          Linear(synch_out → D_out*2)   tactic logits per tick (Eq.6)
      - W_in:           Linear(synch_action → n_action_pairs)  next-tick action query (Eq.8)
      - conf_head:      2-layer MLP → sigmoid   confidence scorer for adaptive stop

    The module owns its internal sub-modules and exposes a single
    forward-oriented ``iterate`` method that runs T_max ticks.
    """

    def __init__(self, config: CTMConfig):
        super().__init__()
        self.config = config
        self.D = config.D
        self.T_max = config.T_max
        self.M = config.M
        self.use_adaptive_stop = config.use_adaptive_stop

        # --- Sub-modules ---
        self.synapse_model = SynapseModel(config)
        self.nlm = NeuronLevelModel(config)
        self.sync_matrix = SynchronizationMatrix(config)

        # --- Synch sizes ---
        self.n_out_pairs = len(self.sync_matrix.out_pairs)
        self.n_action_pairs = len(self.sync_matrix.action_pairs)

        # --- Output projections ---
        # W_out: output synch → per-tick tactic logits (2 classes per output neuron)
        self.W_out = nn.Linear(self.n_out_pairs, config.D_out * 2)

        # W_in: action synch → next-tick action query (maintained for identity)
        self.W_in = nn.Linear(self.n_action_pairs, self.n_action_pairs)

        # --- Confidence head (adaptive stop) ---
        if config.use_adaptive_stop:
            self.conf_head = nn.Sequential(
                nn.Linear(self.n_out_pairs, config.D_out),
                nn.GELU(),
                nn.Linear(config.D_out, 1),
                nn.Sigmoid(),
            )
        else:
            self.conf_head = None

        # --- Learnable initial state ---
        # z^1 ∈ R^D (Eq.2: initial post-activation)
        self.init_z = nn.Parameter(torch.randn(config.D) * config.init_z_scale)
        # A^1 ∈ R^{D×M} (Eq.2: initial pre-activation history)
        self.init_A = nn.Parameter(
            torch.randn(config.D, config.M) * config.init_z_scale
        )

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self,
                kv_features: torch.Tensor,
                cross_attn: CrossAttentionBridge,
                kv_padding_mask: Optional[torch.Tensor] = None,
                max_ticks: Optional[int] = None,
                ) -> Dict[str, torch.Tensor]:
        """Run the CTM core loop over T internal ticks.

        Args:
            kv_features:     (B, L, d_attn)  theorem features (fixed KV)
            cross_attn:      CrossAttentionBridge instance
            kv_padding_mask: (B, L)  True = valid token, or None
            max_ticks:       override T_max (useful for inference truncation)

        Returns:
            dict with keys:
                tactic_logits: (B, T_actual, D_out*2)  per-tick tactic prediction logits
                confidence:    (B, T_actual)            per-tick confidence (0 if disabled)
                tick_used:     (B,)                     actual ticks before stopping
                post_acts:     (B, T_actual, D)         per-neuron post-activations
                synch_out:     (B, T_actual, n_out_pairs)  output synchronisation

        Raises:
            ValueError: if NaN is detected in any intermediate tensor.
        """
        T_max = max_ticks if max_ticks is not None else self.T_max
        B = kv_features.shape[0]
        device = kv_features.device

        # --- Initialise state ---
        z_t = self.init_z.unsqueeze(0).expand(B, -1).clone()   # (B, D)  z^1
        A_t = self.init_A.unsqueeze(0).expand(B, -1, -1).clone()  # (B, D, M)  A^1

        # Initial sync from init_z (t=1 state)
        self.sync_matrix.forward(z_t, reset=True)

        # --- Output accumulators ---
        y_seq: List[torch.Tensor] = []
        conf_seq: List[torch.Tensor] = []
        all_z: List[torch.Tensor] = []
        all_S_out: List[torch.Tensor] = []

        tick_used = torch.full((B,), T_max, dtype=torch.long, device=device)
        stopped = torch.zeros(B, dtype=torch.bool, device=device)

        # --- Core tick loop ---
        for t in range(T_max):
            # 1. Cross-attention: Q = W_in · S^t_action, KV = theorem features (Eq.8)
            S_action_t = self._get_action_synch()  # (B, n_action_pairs)
            # NaN guard on action synch
            if torch.isnan(S_action_t).any():
                raise ValueError(f"NaN in action synchronisation at tick {t}")

            o_t = cross_attn(kv_features, S_action_t, kv_padding_mask)  # (B, d_input)

            # 2. Synapse: concat(o^t, z^t) → a^t (Eq.1)
            a_t = self.synapse_model(o_t, z_t)  # (B, D)

            # 3. Update pre-activation history A^t: shift left, insert a_t (Eq.2)
            A_t = torch.cat([A_t[:, :, 1:], a_t.unsqueeze(-1)], dim=-1)  # (B, D, M)

            # 4. NLM: each neuron processes its history → z^{t+1} (Eq.3)
            z_t = self.nlm(A_t)  # (B, D)

            # 5. Synchronisation matrix update (Eq.5, 9–10)
            S_out, S_action_t = self.sync_matrix(z_t, reset=False)

            # 6. Output projection: y^t = W_out · S^t_out (Eq.6)
            y_t = self.W_out(S_out)  # (B, D_out*2)
            y_seq.append(y_t)
            all_z.append(z_t)
            all_S_out.append(S_out)

            # 7. Confidence (adaptive stop)
            if self.use_adaptive_stop and self.conf_head is not None:
                c_t = self.conf_head(S_out).squeeze(-1)  # (B,)
                conf_seq.append(c_t)

                newly_stopped = (c_t > self.config.conf_threshold) & ~stopped
                tick_used[newly_stopped] = t + 1
                stopped = stopped | newly_stopped

                if stopped.all():
                    break
            else:
                conf_seq.append(torch.zeros(B, device=device))

        # --- Stack accumulated sequences ---
        y_seq_tensor = torch.stack(y_seq, dim=1)     # (B, T_actual, D_out*2)
        conf_seq_tensor = torch.stack(conf_seq, dim=1)  # (B, T_actual)
        all_z_tensor = torch.stack(all_z, dim=1)        # (B, T_actual, D)
        all_S_out_tensor = torch.stack(all_S_out, dim=1)  # (B, T_actual, n_out_pairs)

        # Final NaN guard
        if torch.isnan(y_seq_tensor).any():
            raise ValueError("CTMCoreLoop produced NaN tactic logits")

        return {
            "tactic_logits": y_seq_tensor,
            "confidence": conf_seq_tensor,
            "tick_used": tick_used,
            "post_acts": all_z_tensor,
            "synch_out": all_S_out_tensor,
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _get_action_synch(self) -> torch.Tensor:
        """Retrieve and project the latest action synchronisation for cross-attention query.

        Pipeline:
            S_action_raw = α / √β                           (Eq.10: raw synch)
            q^t          = W_in · S_action_raw               (Eq.8:  synch → query)

        Returns:
            (B, n_action_pairs)  projected action synchronisation query
        """
        alpha = self.sync_matrix.alpha_action
        beta = self.sync_matrix.beta_action
        S_action_raw = alpha / (beta.sqrt().clamp(min=1e-8))  # (B, n_action_pairs)
        return self.W_in(S_action_raw)                        # (B, n_action_pairs)

    def extra_repr(self) -> str:
        return (f"D={self.D}, M={self.M}, T_max={self.T_max}, "
                f"D_out={self.config.D_out}, D_action={self.config.D_action}, "
                f"adaptive_stop={self.use_adaptive_stop}")
