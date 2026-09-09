"""V2 CTM Core Loop — with Universal Transformer residuals and GRU gating.

Reference:
  Universal Transformer: Dehghani et al., ICLR 2019 (arXiv:1807.03819)
  GRU: Cho et al., EMNLP 2014 (arXiv:1406.1078)
  Architecture v2.0 §2.7

Extends V1 CTMCoreLoop with two key innovations:

1. **Cross-tick residual connections (Universal Transformer)**
   The post-activation at tick t+1 receives a residual from tick t:
       z_raw^{t+1} = NLM(A^t)           # raw NLM output (Eq.3)
       z^{t+1}     = z^t + z_raw^{t+1}  # residual (learnable depth)

2. **GRU gating for deeper ticks**
   Instead of simple additive residual, a GRU-style gate controls
   how much of the old state to keep:
       u = σ(W_u · [z^t, z_raw^{t+1}])   # update gate (shared across D neurons)
       z^{t+1} = (1-u) * z^t + u * z_raw^{t+1}

   The gate projection W_u is implemented as a small 2-layer MLP
   that maps (2*D) → (gru_gate_dim) → (D), producing per-neuron
   update coefficients in (0, 1).

These improvements make the effective temporal depth learnable rather
than fixed at T_max ticks, and stabilize gradient flow through deeper
tick loops by allowing the network to "skip" unnecessary ticks.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List, Dict

from .v2_config import V2Config
from .config import CTMConfig
from .nlm import NeuronLevelModel
from .sync_matrix import SynchronizationMatrix
from .synapse import SynapseModel
from .cross_attn import CrossAttentionBridge


class V2CTMCoreLoop(nn.Module):
    """V2 CTM internal tick loop with residual/gated temporal skip connections.

    Components (same as V1 + V2 additions):
      - synapse_model:  SynapseModel     (Eq.1)
      - nlm:            NeuronLevelModel (Eq.3)
      - sync_matrix:    SynchronizationMatrix (Eq.5, 9-10)
      - W_out:          Linear(synch_out → D_out*2)   tactic logits per tick (Eq.6)
      - W_in:           Linear(synch_action → n_action_pairs)  next-tick query (Eq.8)
      - conf_head:      2-layer MLP → sigmoid   confidence scorer
      - gru_gate:       GRU update gate MLP (V2 only)

    The gate is a per-neuron sigmoid controlling information flow
    across ticks, enabling the model to learn which ticks to "skip."
    """

    def __init__(self, config: CTMConfig):
        super().__init__()
        self.config = config
        self.D = config.D
        self.T_max = config.T_max
        self.M = config.M
        self.use_adaptive_stop = config.use_adaptive_stop

        # V2-specific flags
        self.use_universal_residual = getattr(config, 'use_universal_residual', False)
        self.use_gru_gate = getattr(config, 'use_gru_gate', False)
        self.gru_gate_dim = getattr(config, 'gru_gate_dim', 64)

        # --- Sub-modules (same as V1) ---
        self.synapse_model = SynapseModel(config)
        self.nlm = NeuronLevelModel(config)
        self.sync_matrix = SynchronizationMatrix(config)

        # --- Synch sizes ---
        self.n_out_pairs = len(self.sync_matrix.out_pairs)
        self.n_action_pairs = len(self.sync_matrix.action_pairs)

        # --- Output projections (same as V1) ---
        self.W_out = nn.Linear(self.n_out_pairs, config.D_out * 2)
        self.W_in = nn.Linear(self.n_action_pairs, self.n_action_pairs)

        # --- Confidence head (same as V1) ---
        if config.use_adaptive_stop:
            self.conf_head = nn.Sequential(
                nn.Linear(self.n_out_pairs, config.D_out),
                nn.GELU(),
                nn.Linear(config.D_out, 1),
                nn.Sigmoid(),
            )
        else:
            self.conf_head = None

        # --- V2: GRU gate for cross-tick flow ---
        if self.use_gru_gate:
            # Gate projection: [z^t || z_raw^{t+1}] ∈ R^{2D} → u ∈ (0,1)^D
            # Small 2-layer MLP with bottleneck for efficiency
            self.gru_gate = nn.Sequential(
                nn.Linear(2 * self.D, self.gru_gate_dim),
                nn.GELU(),
                nn.Linear(self.gru_gate_dim, self.D),
                nn.Sigmoid(),
            )
        else:
            self.gru_gate = None

        # --- Learnable initial state ---
        self.init_z = nn.Parameter(torch.randn(config.D) * config.init_z_scale)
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
        """Run the V2 CTM core loop over T internal ticks.

        Args:
            kv_features:     (B, L, d_attn)  theorem features (fixed KV)
            cross_attn:      CrossAttentionBridge instance
            kv_padding_mask: (B, L)  True = valid token, or None
            max_ticks:       override T_max

        Returns:
            dict with keys:
                tactic_logits: (B, T_actual, D_out*2)  per-tick tactic prediction logits
                confidence:    (B, T_actual)            per-tick confidence
                tick_used:     (B,)                     actual ticks before stopping
                post_acts:     (B, T_actual, D)         per-neuron post-activations
                synch_out:     (B, T_actual, n_out_pairs)  output synchronisation
                gate_values:   (B, T_actual, D)         GRU gate values (0 if disabled)

        Raises:
            ValueError: if NaN is detected in any intermediate tensor.
        """
        T_max = max_ticks if max_ticks is not None else self.T_max
        B = kv_features.shape[0]
        device = kv_features.device

        # --- Initialise state ---
        z_t = self.init_z.unsqueeze(0).expand(B, -1).clone()   # (B, D)  z^1
        A_t = self.init_A.unsqueeze(0).expand(B, -1, -1).clone()  # (B, D, M)

        # Initial sync from init_z
        self.sync_matrix.forward(z_t, reset=True)

        # --- Output accumulators ---
        y_seq: List[torch.Tensor] = []
        conf_seq: List[torch.Tensor] = []
        all_z: List[torch.Tensor] = []
        all_S_out: List[torch.Tensor] = []
        all_gates: List[torch.Tensor] = []

        tick_used = torch.full((B,), T_max, dtype=torch.long, device=device)
        stopped = torch.zeros(B, dtype=torch.bool, device=device)

        # --- Core tick loop ---
        for t in range(T_max):
            # 1. Cross-attention (Eq.8)
            S_action_t = self._get_action_synch()
            if torch.isnan(S_action_t).any():
                raise ValueError(f"NaN in action synchronisation at tick {t}")

            o_t = cross_attn(kv_features, S_action_t, kv_padding_mask)  # (B, d_input)

            # 2. Synapse (Eq.1)
            a_t = self.synapse_model(o_t, z_t)  # (B, D)

            # 3. Update pre-activation history (Eq.2)
            A_t = torch.cat([A_t[:, :, 1:], a_t.unsqueeze(-1)], dim=-1)  # (B, D, M)

            # 4. NLM → raw post-activation (Eq.3)
            z_raw = self.nlm(A_t)  # (B, D)

            # 5. V2: Cross-tick residual / GRU gating
            gate_t = torch.zeros(B, self.D, device=device)
            if self.use_universal_residual:
                if self.use_gru_gate and self.gru_gate is not None:
                    # GRU-style gating
                    # u = σ(W_g · [z^t || z_raw])
                    gate_input = torch.cat([z_t, z_raw], dim=-1)  # (B, 2D)
                    u = self.gru_gate(gate_input)  # (B, D) in (0,1)
                    z_t = (1.0 - u) * z_t + u * z_raw  # (B, D)
                    gate_t = u
                else:
                    # Simple additive residual (Universal Transformer)
                    z_t = z_t + z_raw  # (B, D)
            else:
                # V1 behaviour: replace z_t
                z_t = z_raw

            # 6. Synchronisation matrix update (Eq.5, 9-10)
            S_out, S_action_t = self.sync_matrix(z_t, reset=False)

            # 7. Output projection (Eq.6)
            y_t = self.W_out(S_out)  # (B, D_out*2)
            y_seq.append(y_t)
            all_z.append(z_t)
            all_S_out.append(S_out)
            all_gates.append(gate_t)

            # 8. Confidence (adaptive stop)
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
        all_gates_tensor = torch.stack(all_gates, dim=1)  # (B, T_actual, D)

        # Final NaN guard
        if torch.isnan(y_seq_tensor).any():
            raise ValueError("V2CTMCoreLoop produced NaN tactic logits")

        return {
            "tactic_logits": y_seq_tensor,
            "confidence": conf_seq_tensor,
            "tick_used": tick_used,
            "post_acts": all_z_tensor,
            "synch_out": all_S_out_tensor,
            "gate_values": all_gates_tensor,
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _get_action_synch(self) -> torch.Tensor:
        """Retrieve and project the latest action synchronisation for cross-attention query."""
        alpha = self.sync_matrix.alpha_action
        beta = self.sync_matrix.beta_action
        S_action_raw = alpha / (beta.sqrt().clamp(min=1e-8))
        return self.W_in(S_action_raw)

    def extra_repr(self) -> str:
        return (f"D={self.D}, M={self.M}, T_max={self.T_max}, "
                f"D_out={self.config.D_out}, D_action={self.config.D_action}, "
                f"universal_residual={self.use_universal_residual}, "
                f"gru_gate={self.use_gru_gate}, "
                f"adaptive_stop={self.use_adaptive_stop}")
