# Angriffskrieg CTM Prover — Architecture Design

> Version: 1.0 (Iteration 1 Small-Scale Prototype)
> Date: 2026-07-07
> Status: Design phase, pending implementation

---

## Table of Contents

1. [CTM Prover Architecture Overview](#1-ctm-prover-architecture-overview)
2. [Class Hierarchy Design — Python (PyTorch)](#2-class-hierarchy-design--python-pytorch)
3. [Class Hierarchy Design — C++ (LibTorch)](#3-class-hierarchy-design--c-libtorch)
4. [Python ↔ C++ IPC Interface Protocol](#4-python--c-ipc-interface-protocol)
5. [Hyperparameter Defaults](#5-hyperparameter-defaults)
6. [Remote Server Deployment](#6-remote-server-deployment)

---

## 1. CTM Prover Architecture Overview

### 1.1 System Dataflow

```
┌─────────────────────────────────────────────────────────────────────────────────────┐
│                            CTM PROVER SYSTEM DATAFLOW                                │
│                                                                                     │
│  ┌──────────────┐    ┌───────────┐    ┌──────────────┐    ┌─────────────────────┐  │
│  │ Theorem Text │───▶│  BPE      │───▶│  Embedding   │───▶│  Feature Encoder    │  │
│  │ (Lean 4)     │    │ Tokenizer │    │  (d_model)   │    │  (Transformer/Causal│  │
│  │              │    │           │    │              │    │   Conv)              │  │
│  └──────────────┘    └───────────┘    └──────────────┘    └──────────┬──────────┘  │
│                                                                      │ KV features │
│  ┌───────────────────────────────────────────────────────────────────┘              │
│  │                                                                                  │
│  ▼                                                                                  │
│  ┌──────────────────────┐                                                          │
│  │  Cross-Attention     │◄──────────── q^t (action synch query for tick t)          │
│  │  Bridge              │                                                          │
│  │  Q=q^t, KV=feats     │                                                          │
│  └──────────┬───────────┘                                                          │
│             │ o^t (attention output)                                                │
│             ▼                                                                       │
│  ┌──────────────────────────────────────────────────────────────────────────────┐  │
│  │                         CTM CORE LOOP (T ticks)                               │  │
│  │                                                                              │  │
│  │  ┌──────────┐    ┌─────────────┐    ┌────────────────┐    ┌───────────────┐  │  │
│  │  │ Synapse  │───▶│ Pre-Act     │───▶│  NLMs          │───▶│ Post-Act      │  │  │
│  │  │ Model    │    │ History A^t │    │  (D neurons,   │    │ History Z^t   │  │  │
│  │  │ concat(  │    │ (D × M)     │    │   private MLP) │    │ (D × t)       │  │  │
│  │  │ o^t,z^t) │    └─────────────┘    └────────────────┘    └───────┬───────┘  │  │
│  │  └──────────┘                                                     │          │  │
│  │                                                                   ▼          │  │
│  │  ┌───────────────────────────────────────────────────────────────────────┐   │  │
│  │  │                    SYNCHRONIZATION MATRIX S^t                          │   │  │
│  │  │                                                                       │   │  │
│  │  │  S^t = Z^t · diag(R^t) · (Z^t)^⊺   (temporal-decayed correlation)     │   │  │
│  │  │                                                                       │   │  │
│  │  │  Recursive update: decay_alpha += r·(z_i⊙z_j) + (1-r)·z_i⊙z_j       │   │  │
│  │  │                    decay_beta  += 1                                    │   │  │
│  │  │                    S^t_ij = alpha / sqrt(beta)                        │   │  │
│  │  └───────────────────────────────────────────────────────────────────────┘   │  │
│  │                    │                                                         │  │
│  │          ┌─────────┴──────────┐                                              │  │
│  │          ▼                    ▼                                              │  │
│  │  ┌──────────────┐    ┌───────────────┐                                       │  │
│  │  │ W_out ·      │    │ W_in ·        │                                       │  │
│  │  │ S^t_out      │    │ S^t_action    │                                       │  │
│  │  │ → y^t        │    │ → q^{t+1}     │──────────────────► next tick         │  │
│  │  └──────┬───────┘    └───────────────┘                                       │  │
│  │         │                                                                     │  │
│  │         ▼                                                                     │  │
│  │  ┌──────────────┐    ┌───────────────┐                                       │  │
│  │  │ Confidence   │───▶│ stop if       │                                       │  │
│  │  │ Head C^t     │    │ C^t > θ       │───▶ early exit                        │  │
│  │  └──────────────┘    └───────────────┘                                       │  │
│  └──────────────────────────────────────────────────────────────────────────────┘  │
│             │ y^t (tactic logits)                                                  │
│             ▼                                                                      │
│  ┌──────────────────┐    ┌──────────────────┐    ┌──────────────────────────┐    │
│  │  Tactic          │───▶│  Tactic          │───▶│  Lean 4 Verifier         │    │
│  │  Projection      │    │  Decoder         │    │  (lean.h C FFI)          │    │
│  │  (Linear +       │    │  (argmax/beam)   │    │  → binary reward         │    │
│  │   Softmax)       │    │                  │    │    {0.0, 1.0}             │    │
│  └──────────────────┘    └──────────────────┘    └──────────────────────────┘    │
│                                                                                     │
└─────────────────────────────────────────────────────────────────────────────────────┘
```

### 1.2 Component Summary

| Component | Symbol | Role | Input → Output |
|-----------|--------|------|----------------|
| BPE Tokenizer | — | Lean 4 tokenisation | theorem text → token IDs |
| Embedding | — | Token representation | token IDs → (L, d_model) |
| Feature Encoder | — | Theorem context | (L, d_model) → KV features (L, d_attn) |
| Cross-Attention Bridge | — | Input → CTM bridge | (KV features, q^t) → o^t ∈ R^{d_attn} |
| Synapse Model | f_θ_syn | Pre-activation generator | concat(o^t, z^t) → a^t ∈ R^D |
| NLMs | g_θ_d | Per-neuron dynamics | A^t_d ∈ R^M → z^{t+1}_d ∈ R |
| Sync Matrix | S^t | State representation | Z^t (D×t) → S^t (D_out×D_out, D_action×D_action) |
| Output Heads | W_out, W_in | Tactic prediction + next query | S^t → (y^t, q^{t+1}) |
| Confidence Head | C^t | Adaptive stop | S^t → confidence ∈ [0,1] |
| Lean 4 Verifier | — | Ground-truth reward | proof code → {0.0, 1.0} |

### 1.3 Key Design Decisions

1. **Neuron Selection Strategy**: Default `random-pairing` — selects D_out random neuron pairs one-to-one, yielding synch matrix of size D_out (not D_out²). This is the most parameter-efficient strategy from the paper.

2. **Synch Matrix Recursive Update**: Exponential Moving Average (EMA) avoids O(t) recomputation per tick. Each neuron pair maintains running α (weighted sum) and β (normalization count). Decay factors r_ij are learnable per neuron pair.

3. **SuperLinear Implementation**: Uses `torch.einsum('BDM,MHD->BDH')` in Python and batched `torch::matmul` in C++. No grouped convolution (unnecessary complexity for D ≤ 1024 at prototype scale).

4. **Adaptive Stopping**: Confidence head computes 1 − normalized entropy of tactic distribution. Stop when C^t > θ_conf (default 0.9) or t ≥ T_max. The two-tick selection loss from the paper (argmin loss + argmax confidence) applies.

5. **Cross-Attention Design**: Single-head or multi-head cross-attention where Q comes from CTM's action synchronization and KV from theorem feature encoder. This allows the CTM to dynamically re-attend to different parts of the theorem statement as its internal state evolves.

---

## 2. Class Hierarchy Design — Python (PyTorch)

### 2.1 Configuration Dataclass

```python
@dataclass
class CTMConfig:
    """All hyperparameters for a CTM Prover instance."""

    # -- Architecture --
    D: int = 256                    # Latent neurons
    d_hidden: int = 64              # NLM hidden dimension
    M: int = 8                      # Pre-activation history length
    H: int = 32                     # Synchronization history (ticks)
    T_max: int = 64                 # Maximum internal ticks
    K: int = 32                     # Top-K pairs for output (legacy; superseded by D_out)
    D_out: int = 64                 # Output synch neuron count
    D_action: int = 32              # Action synch neuron count (for next-tick attention query)

    # -- NLM --
    nlm_type: str = "deep"          # "deep" (2-layer+GLU) or "shallow" (1-layer+GLU)
    nlm_dropout: float = 0.0        # Dropout inside NLMs

    # -- Synapse --
    synapse_depth: int = 1          # 1=MLP, >1=UNET (paper default: 1 for small tasks)
    d_input: int = 128              # Cross-attention output dimension (= d_attn)

    # -- Attention --
    n_heads: int = 4                # Cross-attention heads
    d_attn: int = 128               # Attention dimension
    attn_dropout: float = 0.1

    # -- Feature Encoder --
    d_model: int = 128              # Token embedding dimension
    vocab_size: int = 8192          # BPE vocabulary size
    max_seq_len: int = 1024         # Maximum theorem token length
    encoder_layers: int = 2         # Feature encoder transformer layers (lightweight)

    # -- Synch Matrix --
    sync_decay_init: float = 0.9    # Initial decay factor r_ij (before learning)
    sync_strategy: str = "random_pairing"  # "first_last" | "random" | "random_pairing"

    # -- Adaptive Stop --
    use_adaptive_stop: bool = True
    conf_threshold: float = 0.9     # Stop when confidence > threshold
    conf_temperature: float = 1.0   # Temperature for confidence entropy

    # -- Training --
    lr: float = 1e-4
    batch_size: int = 8
    weight_decay: float = 1e-5
    grad_clip: float = 1.0

    # -- Initial state --
    init_z_scale: float = 0.02      # Std for initial z^1 parameters

    def __post_init__(self):
        assert self.nlm_type in ("deep", "shallow")
        assert self.sync_strategy in ("first_last", "random", "random_pairing")
```

### 2.2 SuperLinear

Parallel D independent linear transformations — the core NLM building block.

```python
class SuperLinear(nn.Module):
    """
    Applies D independent linear transformations in parallel.
    Uses einsum for a clean single-op implementation.

    Shape: (B, D, M_in) @ (M_in, M_out, D) -> (B, D, M_out)

    Equivalent to D separate nn.Linear layers, one per neuron,
    all computed in a single batched operation.
    """
    def __init__(self, D: int, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.D = D
        self.in_features = in_features
        self.out_features = out_features
        # Weight: (in_features, out_features, D)
        self.weight = nn.Parameter(torch.empty(in_features, out_features, D))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features, D))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in = self.in_features
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, D, M_in)
        # weight: (M_in, M_out, D)
        # result: (B, D, M_out)
        out = torch.einsum('bdi,iOd->bdO', x, self.weight)
        if self.bias is not None:
            out = out + self.bias  # broadcasts (M_out, D) -> (B, D, M_out)
        return out
```

### 2.3 NeuronLevelModel

Each neuron's private MLP. Two variants: deep (2-layer + GLU) and shallow (1-layer + GLU).

```python
class NeuronLevelModel(nn.Module):
    """
    Per-neuron private MLP processing pre-activation history.

    Deep NLM (default, recommended):
      SuperLinear(M → 2·d_hidden) → GLU → SuperLinear(d_hidden → 2) → GLU → Squeeze

    Shallow NLM (faster, for small tasks):
      SuperLinear(M → 2) → GLU → Squeeze

    The output is a scalar post-activation z^{t+1}_d for each neuron.
    """
    def __init__(self, config: CTMConfig):
        super().__init__()
        self.D = config.D
        self.M = config.M
        self.d_hidden = config.d_hidden
        self.nlm_type = config.nlm_type

        if self.nlm_type == "deep":
            # Layer 1: M → 2*d_hidden, GLU halves to d_hidden
            self.lin1 = SuperLinear(self.D, self.M, 2 * self.d_hidden, bias=True)
            # Layer 2: d_hidden → 2, GLU halves to 1 (scalar)
            self.lin2 = SuperLinear(self.D, self.d_hidden, 2, bias=True)
        else:  # shallow
            self.lin1 = SuperLinear(self.D, self.M, 2, bias=True)

        self.dropout = nn.Dropout(config.nlm_dropout) if config.nlm_dropout > 0 else nn.Identity()

    def forward(self, A: torch.Tensor) -> torch.Tensor:
        """
        Args:
            A: (B, D, M) pre-activation history for all neurons
        Returns:
            z: (B, D) post-activation, one scalar per neuron
        """
        if self.nlm_type == "deep":
            h = self.lin1(A)                       # (B, D, 2*d_hidden)
            h = F.glu(h, dim=-1)                   # (B, D, d_hidden)
            h = self.dropout(h)
            h = self.lin2(h)                       # (B, D, 2)
            z = F.glu(h, dim=-1)                   # (B, D, 1) → (B, D)
        else:
            h = self.lin1(A)                       # (B, D, 2)
            z = F.glu(h, dim=-1)                   # (B, D, 1) → (B, D)
        return z.squeeze(-1)                       # (B, D)
```

### 2.4 SynchronizationMatrix

Recursive EMA-decayed pairwise temporal correlation.

```python
class SynchronizationMatrix(nn.Module):
    """
    Computes decayed pairwise synchronization between selected neurons.

    For neuron pair (i, j):
        α^t_ij = r_ij · α^{t-1}_ij + (1 - r_ij) · z^t_i · z^t_j      (weighted sum)
        β^t_ij = r_ij · β^{t-1}_ij + (1 - r_ij)                        (normalization)
        S^t_ij = α^t_ij / sqrt(β^t_ij)                                  (Pearson-like)

    r_ij = exp(-decay_ij) is learnable per neuron pair (decay_ij ≥ 0).

    Neuron selection strategies:
      - "first_last": first D_out for output, last D_action for action
      - "random": random neurons, dense pairing (D_out×(D_out+1)/2 pairs)
      - "random_pairing" (default): random one-to-one pairs, size D_out
    """
    def __init__(self, config: CTMConfig):
        super().__init__()
        self.D = config.D
        self.D_out = config.D_out
        self.D_action = config.D_action
        self.strategy = config.sync_strategy
        self.sync_decay_init = config.sync_decay_init

        # Build neuron pair indices
        self._build_pairs()

        # Learnable decay per pair (raw log-decay, exponentiated to r ∈ (0,1])
        n_out_pairs = len(self.out_pairs)
        n_action_pairs = len(self.action_pairs)
        self.log_decay_out = nn.Parameter(torch.full((n_out_pairs,), -math.log(config.sync_decay_init)))
        self.log_decay_action = nn.Parameter(torch.full((n_action_pairs,), -math.log(config.sync_decay_init)))

        # Running accumulators (not parameters, updated in-place)
        self.register_buffer("alpha_out", torch.zeros(1, n_out_pairs))
        self.register_buffer("beta_out", torch.zeros(1, n_out_pairs))
        self.register_buffer("alpha_action", torch.zeros(1, n_action_pairs))
        self.register_buffer("beta_action", torch.zeros(1, n_action_pairs))

    def _build_pairs(self):
        """Build neuron pair indices based on selection strategy."""
        if self.strategy == "first_last":
            # Output: first D_out neurons, all pairs (upper triangle)
            out_i, out_j = torch.triu_indices(self.D_out, self.D_out, offset=0)
            self.out_pairs = [(i, j) for i, j in zip(out_i.tolist(), out_j.tolist())]
            # Action: last D_action neurons, all pairs
            base = self.D - self.D_action
            act_i, act_j = torch.triu_indices(self.D_action, self.D_action, offset=0)
            self.action_pairs = [(base + i, base + j) for i, j in zip(act_i.tolist(), act_j.tolist())]

        elif self.strategy == "random":
            # Random neuron indices, dense pairing
            rng_out = torch.Generator().manual_seed(42)
            rng_act = torch.Generator().manual_seed(137)
            out_neurons = torch.randperm(self.D, generator=rng_out)[:self.D_out].tolist()
            act_neurons = torch.randperm(self.D, generator=rng_act)[:self.D_action].tolist()
            out_i, out_j = torch.triu_indices(self.D_out, self.D_out, offset=0)
            self.out_pairs = [(out_neurons[i], out_neurons[j]) for i, j in zip(out_i.tolist(), out_j.tolist())]
            act_i, act_j = torch.triu_indices(self.D_action, self.D_action, offset=0)
            self.action_pairs = [(act_neurons[i], act_neurons[j]) for i, j in zip(act_i.tolist(), act_j.tolist())]

        else:  # random_pairing (default)
            rng_out = torch.Generator().manual_seed(42)
            rng_act = torch.Generator().manual_seed(137)
            indices = torch.randperm(self.D, generator=rng_out)
            out_neurons = indices[:2 * self.D_out]
            self.out_pairs = [(out_neurons[2*k].item(), out_neurons[2*k+1].item()) for k in range(self.D_out)]

            indices = torch.randperm(self.D, generator=rng_act)
            act_neurons = indices[:2 * self.D_action]
            self.action_pairs = [(act_neurons[2*k].item(), act_neurons[2*k+1].item()) for k in range(self.D_action)]

    def _compute_synch(self, z: torch.Tensor, pairs, log_decay):
        """
        z: (B, D)
        pairs: list of (i, j) neuron index tuples
        log_decay: (n_pairs,) learnable log-decay

        Returns: S (B, n_pairs) synch values, normalized
        """
        r = torch.exp(-F.softplus(log_decay))  # (n_pairs,), in (0, 1]

        z_i = z[:, [p[0] for p in pairs]]  # (B, n_pairs)
        z_j = z[:, [p[1] for p in pairs]]  # (B, n_pairs)
        pairwise = z_i * z_j                # (B, n_pairs)

        return pairwise, r

    def forward(self, z: torch.Tensor, reset: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            z: (B, D) post-activations at current tick
            reset: if True, reset running accumulators
        Returns:
            S_out: (B, n_out_pairs) output synchronization
            S_action: (B, n_action_pairs) action synchronization
        """
        B = z.shape[0]

        if reset or self.alpha_out.shape[0] != B:
            device = z.device
            self.alpha_out = torch.zeros(B, len(self.out_pairs), device=device)
            self.beta_out = torch.zeros(B, len(self.out_pairs), device=device)
            self.alpha_action = torch.zeros(B, len(self.action_pairs), device=device)
            self.beta_action = torch.zeros(B, len(self.action_pairs), device=device)

        # Compute pairwise products and decay
        pairwise_out, r_out = self._compute_synch(z, self.out_pairs, self.log_decay_out)
        pairwise_act, r_act = self._compute_synch(z, self.action_pairs, self.log_decay_action)

        # Recursive EMA update
        self.alpha_out = r_out * self.alpha_out + (1 - r_out) * pairwise_out
        self.beta_out = r_out * self.beta_out + (1 - r_out)
        self.alpha_action = r_act * self.alpha_action + (1 - r_act) * pairwise_act
        self.beta_action = r_act * self.beta_action + (1 - r_act)

        # Normalize
        S_out = self.alpha_out / (self.beta_out.sqrt() + 1e-8)
        S_action = self.alpha_action / (self.beta_action.sqrt() + 1e-8)

        return S_out, S_action
```

### 2.5 SynapseModel

Generates pre-activations from attention output and previous post-activations.

```python
class SynapseModel(nn.Module):
    """
    Maps concat(attention_output, post_activation) → pre-activation a^t.

    For synapse_depth=1: Linear(concat_dim → D)
    For synapse_depth>1: mini UNET (residual blocks, weight-standardised convs)
    """
    def __init__(self, config: CTMConfig):
        super().__init__()
        concat_dim = config.d_input + config.D           # a^t concat size
        self.depth = config.synapse_depth

        if self.depth == 1:
            self.mlp = nn.Sequential(
                nn.Linear(concat_dim, config.D),
                nn.GELU(),
            )
        else:
            # UNET-style synapse for richer pre-activation generation
            self.mlp = nn.Sequential(
                nn.Linear(concat_dim, config.D * 2),
                nn.GELU(),
                nn.Linear(config.D * 2, config.D),
                nn.GELU(),
            )

    def forward(self, o_t: torch.Tensor, z_t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            o_t: (B, d_input) cross-attention output at tick t
            z_t: (B, D) post-activations from previous tick
        Returns:
            a_t: (B, D) pre-activations for current tick
        """
        x = torch.cat([o_t, z_t], dim=-1)  # (B, d_input + D)
        return self.mlp(x)                  # (B, D)
```

### 2.6 CrossAttentionBridge

Theorem features → CTM state bridge.

```python
class CrossAttentionBridge(nn.Module):
    """
    Multi-head cross-attention from CTM action synch (query) to theorem features (KV).

    At each tick t:
      Q = W_q · S^t_action  (CTM's "question" about the theorem)
      KV = fixed theorem features from encoder
      o^t = MultiHeadAttention(Q, K, V)

    Supports GBDT-style auxiliary bias injection for future integration
    of external proof signals.
    """
    def __init__(self, config: CTMConfig):
        super().__init__()
        self.n_heads = config.n_heads
        self.d_attn = config.d_attn
        head_dim = config.d_attn // config.n_heads

        # Query projection: synch vector → multi-head query
        n_action_pairs = config.D_action if config.sync_strategy == "random_pairing" \
                         else config.D_action * (config.D_action + 1) // 2
        self.q_proj = nn.Linear(n_action_pairs, config.d_attn)

        # Multi-head attention
        self.attn = nn.MultiheadAttention(
            embed_dim=config.d_attn,
            num_heads=config.n_heads,
            dropout=config.attn_dropout,
            batch_first=True,
        )

        # Output projection
        self.out_proj = nn.Linear(config.d_attn, config.d_input)

    def forward(self, kv_features: torch.Tensor, S_action: torch.Tensor,
                kv_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            kv_features: (B, L, d_attn) theorem feature sequence
            S_action: (B, n_action_pairs) CTM action synchronization
            kv_padding_mask: (B, L) padding mask for theorem tokens
        Returns:
            o_t: (B, d_input) attention output for synapse model
        """
        q = self.q_proj(S_action).unsqueeze(1)  # (B, 1, d_attn)

        attn_out, _ = self.attn(
            query=q,
            key=kv_features,
            value=kv_features,
            key_padding_mask=~kv_padding_mask if kv_padding_mask is not None else None,
        )  # (B, 1, d_attn)

        return self.out_proj(attn_out.squeeze(1))  # (B, d_input)
```

### 2.7 CTMCoreLoop

Orchestrates the internal tick loop. This is the heart of the architecture.

```python
class CTMCoreLoop(nn.Module):
    """
    CTM core loop: iterates T_max ticks, running synapse→NLM→sync→output at each tick.

    Internal components:
      - synapse: SynapseModel
      - nlm: NeuronLevelModel
      - sync_matrix: SynchronizationMatrix
      - W_out: Linear(synch_out_size → 2*D_out)  [project synch to output per-neuron]
      - W_in:  Linear(synch_action_size → n_action_pairs)  [project synch to next query]
      - conf_head: Linear(D_out → 1)  [confidence scorer]

    Output: per-tick tactic logits and confidence scores.
    """
    def __init__(self, config: CTMConfig):
        super().__init__()
        self.config = config
        self.D = config.D
        self.T_max = config.T_max
        self.use_adaptive_stop = config.use_adaptive_stop

        # Sub-modules
        self.synapse = SynapseModel(config)
        self.nlm = NeuronLevelModel(config)
        self.sync_matrix = SynchronizationMatrix(config)

        # Synch sizes
        n_out_pairs = len(self.sync_matrix.out_pairs)
        n_action_pairs = len(self.sync_matrix.action_pairs)

        # Output projections
        self.W_out = nn.Linear(n_out_pairs, config.D_out * 2)  # per-output-neuron logits
        self.W_in = nn.Linear(n_action_pairs, n_action_pairs)  # next-tick action synch query

        # Confidence head: entropy-based certainty
        if config.use_adaptive_stop:
            self.conf_head = nn.Sequential(
                nn.Linear(n_out_pairs, config.D_out),
                nn.GELU(),
                nn.Linear(config.D_out, 1),
                nn.Sigmoid(),
            )

        # Learnable initial state
        self.init_z = nn.Parameter(torch.randn(config.D) * config.init_z_scale)
        self.init_A = nn.Parameter(torch.randn(config.D, config.M) * config.init_z_scale)

    def forward(self, kv_features: torch.Tensor, cross_attn: CrossAttentionBridge,
                kv_padding_mask: Optional[torch.Tensor] = None) -> tuple:
        """
        Args:
            kv_features: (B, L, d_attn) theorem features
            cross_attn: CrossAttentionBridge instance
            kv_padding_mask: (B, L) padding mask
        Returns:
            y_seq: (B, T, D_out*2) tactic logits per tick (before softmax)
            conf_seq: (B, T) confidence per tick (or empty if adaptive_stop disabled)
            tick_used: (B,) actual ticks before stopping
            all_z: (B, T, D) post-activations per tick (for loss/visualization)
            all_S_out: (B, T, n_out_pairs) synch output per tick
        """
        B = kv_features.shape[0]
        device = kv_features.device

        # Expand initial state to batch
        z_t = self.init_z.unsqueeze(0).expand(B, -1)     # (B, D)
        A_t = self.init_A.unsqueeze(0).expand(B, -1, -1)  # (B, D, M)

        # Pre-allocate outputs
        y_seq = []
        conf_seq = []
        all_z = []
        all_S_out = []
        tick_used = torch.full((B,), self.T_max, dtype=torch.long, device=device)
        stopped = torch.zeros(B, dtype=torch.bool, device=device)

        self.sync_matrix.forward(z_t, reset=True)  # initial sync from init_z

        for t in range(self.T_max):
            # Get attention output for current tick
            S_action, _ = self._get_last_sync_action()
            o_t = cross_attn(kv_features, S_action, kv_padding_mask)  # (B, d_input)

            # Synapse: concat(o^t, z^t) → pre-activation a^t
            a_t = self.synapse(o_t, z_t)  # (B, D)

            # Update pre-activation history: shift left, insert a_t
            A_t = torch.cat([A_t[:, :, 1:], a_t.unsqueeze(-1)], dim=-1)  # (B, D, M)

            # NLM: each neuron processes its history
            z_t = self.nlm(A_t)  # (B, D)

            # Synchronization matrix update
            S_out, S_action = self.sync_matrix(z_t, reset=False)

            # Output projection
            y_t = self.W_out(S_out)  # (B, D_out*2) tactic logits
            y_seq.append(y_t)
            all_z.append(z_t)
            all_S_out.append(S_out)

            # Confidence (adaptive stop)
            if self.use_adaptive_stop:
                c_t = self.conf_head(S_out).squeeze(-1)  # (B,)
                conf_seq.append(c_t)
                # Mark newly stopped
                newly_stopped = (c_t > self.config.conf_threshold) & ~stopped
                tick_used[newly_stopped] = t + 1
                stopped = stopped | newly_stopped
                if stopped.all():
                    break
            else:
                conf_seq.append(torch.zeros(B, device=device))

        # Stack sequences
        y_seq = torch.stack(y_seq, dim=1)      # (B, T_actual, D_out*2)
        conf_seq = torch.stack(conf_seq, dim=1)  # (B, T_actual)
        all_z = torch.stack(all_z, dim=1)      # (B, T_actual, D)
        all_S_out = torch.stack(all_S_out, dim=1)

        return y_seq, conf_seq, tick_used, all_z, all_S_out

    def _get_last_sync_action(self) -> torch.Tensor:
        """Retrieve the latest action synchronization for cross-attention query."""
        return self.sync_matrix.alpha_action / (self.sync_matrix.beta_action.sqrt() + 1e-8)
```

### 2.8 FeatureEncoder

Lightweight theorem feature extractor.

```python
class FeatureEncoder(nn.Module):
    """
    Encodes theorem tokens into fixed KV features for cross-attention.

    Uses a small transformer encoder (2 layers default) or causal conv,
    with [CLS]-style pooling from the Sakana CTM design.
    """
    def __init__(self, config: CTMConfig):
        super().__init__()
        self.embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_encoding = nn.Parameter(torch.randn(1, config.max_seq_len, config.d_model) * 0.02)

        # Lightweight transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.n_heads,
            dim_feedforward=config.d_model * 4,
            dropout=config.attn_dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=config.encoder_layers)

        # Project to attention dimension
        self.proj = nn.Linear(config.d_model, config.d_attn)

    def forward(self, token_ids: torch.Tensor, padding_mask: Optional[torch.Tensor] = None) -> tuple:
        """
        Args:
            token_ids: (B, L) tokenized theorem
            padding_mask: (B, L) True for valid tokens
        Returns:
            kv_features: (B, L, d_attn)
            kv_padding_mask: (B, L)
        """
        x = self.embedding(token_ids) + self.pos_encoding[:, :token_ids.shape[1], :]
        x = self.encoder(x, src_key_padding_mask=~padding_mask if padding_mask is not None else None)
        kv_features = self.proj(x)
        return kv_features, padding_mask
```

### 2.9 CTMProverModel (Top-Level)

```python
class CTMProverModel(nn.Module):
    """
    Top-level CTM Prover model.

    Composition:
        Tokenizer → FeatureEncoder → CrossAttentionBridge → CTMCoreLoop

    Forward pass:
        theorem tokens → per-tick tactic logits + confidence scores

    Loss is computed externally (two-tick selection + cross-entropy on tactics).
    """
    def __init__(self, config: CTMConfig):
        super().__init__()
        self.config = config

        self.encoder = FeatureEncoder(config)
        self.cross_attn = CrossAttentionBridge(config)
        self.core = CTMCoreLoop(config)

    def forward(self, token_ids: torch.Tensor,
                padding_mask: Optional[torch.Tensor] = None) -> dict:
        """
        Args:
            token_ids: (B, L) theorem token IDs
            padding_mask: (B, L) True for valid (non-padding) tokens
        Returns:
            dict with keys:
              tactic_logits: (B, T, D_out*2) per-tick tactic prediction logits
              confidence: (B, T) per-tick confidence
              tick_used: (B,) actual ticks
              post_acts: (B, T, D) per-neuron post-activations
              synch_out: (B, T, n_out_pairs) output synchronization
        """
        kv_features, kv_mask = self.encoder(token_ids, padding_mask)

        y_seq, conf_seq, tick_used, all_z, all_S_out = self.core(
            kv_features, self.cross_attn, kv_mask
        )

        return {
            "tactic_logits": y_seq,
            "confidence": conf_seq,
            "tick_used": tick_used,
            "post_acts": all_z,
            "synch_out": all_S_out,
        }
```

### 2.10 CTMProofTokenizer

BPE tokenizer specialised for Lean 4, trained on the Mathlib corpus.

```python
class CTMProofTokenizer:
    """
    BPE tokenizer for Lean 4 theorem proving.

    Special tokens:
      <|pad|>          — padding
      <|bos|>          — beginning of sequence
      <|eos|>          — end of sequence
      <|hole|>         — proof hole / sorry placeholder
      <|begin|>/<|end|> — block delimiters

    Tactic tokens: reserved spans for common Lean 4 tactics
    to prevent BPE fragmentation of tactic names.
    """
    # Reserved tactic tokens (pre-encoded, never split by BPE)
    TACTIC_TOKENS = [
        "intro", "intros", "apply", "exact", "refine",
        "rw", "simp", "cases", "induction", "split",
        "left", "right", "constructor", "have", "calc",
        "ring", "omega", "nlinarith", "aesop", "norm_num",
    ]

    SPECIAL_TOKENS = {
        "pad_token": "<|pad|>",
        "bos_token": "<|bos|>",
        "eos_token": "<|eos|>",
        "unk_token": "<|unk|>",
        "hole_token": "<|hole|>",
    }

    def __init__(self, vocab_path: Optional[str] = None):
        self.tokenizer = None  # Will be a HuggingFace tokenizers.Tokenizer
        self.vocab_size = 0
        if vocab_path is not None:
            self.load(vocab_path)

    def train(self, corpus_path: str, vocab_size: int = 8192):
        """Train BPE from Mathlib .lean files."""
        from tokenizers import Tokenizer, models, trainers, pre_tokenizers

        self.tokenizer = Tokenizer(models.BPE())
        self.tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)

        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            special_tokens=list(self.SPECIAL_TOKENS.values()),
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        self.tokenizer.train([corpus_path], trainer)
        self.vocab_size = self.tokenizer.get_vocab_size()

    def encode(self, text: str) -> tuple[list[int], list[int]]:
        """Encode theorem text → token IDs and attention mask."""
        enc = self.tokenizer.encode(text)
        return enc.ids, enc.attention_mask

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids)

    def save(self, path: str):
        self.tokenizer.save(path)

    def load(self, path: str):
        from tokenizers import Tokenizer
        self.tokenizer = Tokenizer.from_file(path)
        self.vocab_size = self.tokenizer.get_vocab_size()
```

### 2.11 Loss Function

Two-tick selection loss per Sakana CTM paper, adapted for tactic prediction.

```python
def ctm_prover_loss(model_output: dict, tactic_targets: torch.Tensor) -> torch.Tensor:
    """
    CTM two-tick selection loss for theorem proving.

    For each sample in batch:
      1. Compute cross-entropy loss L_t for every tick t
      2. Compute confidence C_t = 1 - normalized_entropy(softmax(y_t))
      3. Select t1 = argmin(L) and t2 = argmax(C)
      4. Loss = (L_t1 + L_t2) / 2

    Args:
        model_output: dict from CTMProverModel.forward()
            - tactic_logits: (B, T, vocab_proj)
            - confidence: (B, T)
        tactic_targets: (B,) target tactic class indices
    Returns:
        scalar loss
    """
    logits = model_output["tactic_logits"]  # (B, T, V)
    B, T, V = logits.shape

    # Per-tick cross-entropy
    targets_expanded = tactic_targets.unsqueeze(1).expand(-1, T)  # (B, T)
    per_tick_loss = F.cross_entropy(
        logits.reshape(B * T, V),
        targets_expanded.reshape(B * T),
        reduction="none",
    ).reshape(B, T)

    # Per-tick confidence: 1 - normalized entropy
    probs = F.softmax(logits, dim=-1)
    entropy = -(probs * (probs + 1e-8).log()).sum(dim=-1)  # (B, T)
    max_entropy = math.log(V)
    confidence = 1.0 - entropy / max_entropy  # (B, T)

    # Select ticks
    t1 = per_tick_loss.argmin(dim=1)  # (B,)
    t2 = confidence.argmax(dim=1)     # (B,)

    loss_t1 = per_tick_loss[torch.arange(B), t1].mean()
    loss_t2 = per_tick_loss[torch.arange(B), t2].mean()

    return (loss_t1 + loss_t2) / 2
```

---

## 3. Class Hierarchy Design — C++ (LibTorch)

The C++ implementation mirrors the Python design using `torch::nn::Module`. All classes live under the `ctm` namespace.

### 3.1 CTMConfig (C++ struct)

```cpp
// File: include/ctm/config.h

namespace ctm {

struct CTMConfig {
    // Architecture
    int64_t D = 256;
    int64_t d_hidden = 64;
    int64_t M = 8;
    int64_t H = 32;
    int64_t T_max = 64;
    int64_t K = 32;
    int64_t D_out = 64;
    int64_t D_action = 32;

    // NLM
    std::string nlm_type = "deep";  // "deep" | "shallow"

    // Synapse
    int64_t synapse_depth = 1;
    int64_t d_input = 128;

    // Attention
    int64_t n_heads = 4;
    int64_t d_attn = 128;
    double attn_dropout = 0.1;

    // Feature Encoder
    int64_t d_model = 128;
    int64_t vocab_size = 8192;
    int64_t max_seq_len = 1024;
    int64_t encoder_layers = 2;

    // Synch Matrix
    double sync_decay_init = 0.9;
    std::string sync_strategy = "random_pairing";

    // Adaptive Stop
    bool use_adaptive_stop = true;
    double conf_threshold = 0.9;
    double conf_temperature = 1.0;

    // Training
    double lr = 1e-4;
    int64_t batch_size = 8;
    double weight_decay = 1e-5;
    double grad_clip = 1.0;

    // Initial state
    double init_z_scale = 0.02;
};

}  // namespace ctm
```

### 3.2 SuperLinear (C++)

```cpp
// File: include/ctm/super_linear.h

namespace ctm {

class SuperLinearImpl : public torch::nn::Module {
public:
    SuperLinearImpl(int64_t D, int64_t in_features, int64_t out_features, bool bias = true);

    torch::Tensor forward(const torch::Tensor& x);

private:
    int64_t D_, in_features_, out_features_;
    torch::Tensor weight_;  // (in_features, out_features, D)
    torch::Tensor bias_;    // (out_features, D), optional
};

TORCH_MODULE(SuperLinear);

// Implementation (src/super_linear.cpp):
SuperLinearImpl::SuperLinearImpl(int64_t D, int64_t in_features, int64_t out_features, bool bias)
    : D_(D), in_features_(in_features), out_features_(out_features) {
    weight_ = register_parameter("weight",
        torch::empty({in_features, out_features, D}));
    torch::nn::init::kaiming_uniform_(weight_, std::sqrt(5.0));

    if (bias) {
        bias_ = register_parameter("bias",
            torch::empty({out_features, D}));
        double bound = 1.0 / std::sqrt(static_cast<double>(in_features));
        torch::nn::init::uniform_(bias_, -bound, bound);
    }
}

torch::Tensor SuperLinearImpl::forward(const torch::Tensor& x) {
    // x: (B, D, M_in)
    // weight: (M_in, M_out, D)
    // → (B, D, M_out) via batched matmul
    auto B = x.size(0);
    // Reshape to (B*D, M_in) for batched bmm
    auto x_flat = x.reshape({-1, in_features_});
    // weight permuted to (D, M_in, M_out) then reshaped
    auto w_perm = weight_.permute({2, 0, 1});  // (D, M_in, M_out)
    // Use bmm: (B*D, 1, M_in) @ (B*D, M_in, M_out) → we need grouped approach
    // Simpler: use torch::einsum or reshape for grouped matmul
    auto out = torch::einsum("bdi,iOd->bdO", {x, weight_});
    if (bias_.defined()) {
        out = out + bias_;
    }
    return out;
}

}  // namespace ctm
```

### 3.3 NeuronLevelModel (C++)

```cpp
// File: include/ctm/nlm.h

namespace ctm {

class NeuronLevelModelImpl : public torch::nn::Module {
public:
    explicit NeuronLevelModelImpl(const CTMConfig& config);

    torch::Tensor forward(const torch::Tensor& A);

private:
    CTMConfig config_;
    SuperLinear lin1_{nullptr}, lin2_{nullptr};
};

TORCH_MODULE(NeuronLevelModel);

// Implementation:
NeuronLevelModelImpl::NeuronLevelModelImpl(const CTMConfig& config)
    : config_(config) {
    if (config.nlm_type == "deep") {
        lin1_ = SuperLinear(config.D, config.M, 2 * config.d_hidden, true);
        lin2_ = SuperLinear(config.D, config.d_hidden, 2, true);
        register_module("lin1", lin1_);
        register_module("lin2", lin2_);
    } else {
        lin1_ = SuperLinear(config.D, config.M, 2, true);
        register_module("lin1", lin1_);
    }
}

torch::Tensor NeuronLevelModelImpl::forward(const torch::Tensor& A) {
    if (config_.nlm_type == "deep") {
        auto h = lin1_->forward(A);                      // (B, D, 2*d_hidden)
        h = torch::nn::functional::glu(h, -1);           // (B, D, d_hidden)
        h = lin2_->forward(h);                           // (B, D, 2)
        auto z = torch::nn::functional::glu(h, -1);      // (B, D)
        return z.squeeze(-1);                            // (B, D)
    } else {
        auto h = lin1_->forward(A);                      // (B, D, 2)
        auto z = torch::nn::functional::glu(h, -1);      // (B, D)
        return z.squeeze(-1);                            // (B, D)
    }
}

}  // namespace ctm
```

### 3.4 SynchronizationMatrix (C++)

```cpp
// File: include/ctm/sync_matrix.h

namespace ctm {

class SynchronizationMatrixImpl : public torch::nn::Module {
public:
    explicit SynchronizationMatrixImpl(const CTMConfig& config);

    std::pair<torch::Tensor, torch::Tensor> forward(
        const torch::Tensor& z, bool reset = false);

    const std::vector<std::pair<int64_t, int64_t>>& out_pairs() const { return out_pairs_; }
    const std::vector<std::pair<int64_t, int64_t>>& action_pairs() const { return action_pairs_; }

private:
    void build_pairs();
    std::pair<torch::Tensor, torch::Tensor> compute_synch(
        const torch::Tensor& z, const std::vector<std::pair<int64_t, int64_t>>& pairs,
        torch::Tensor log_decay);

    CTMConfig config_;
    std::vector<std::pair<int64_t, int64_t>> out_pairs_;
    std::vector<std::pair<int64_t, int64_t>> action_pairs_;

    torch::Tensor log_decay_out_, log_decay_action_;
    torch::Tensor alpha_out_, beta_out_;
    torch::Tensor alpha_action_, beta_action_;
};

TORCH_MODULE(SynchronizationMatrix);

}  // namespace ctm
```

### 3.5 CTMCore (C++)

```cpp
// File: include/ctm/ctm_core.h

namespace ctm {

class CTMCoreImpl : public torch::nn::Module {
public:
    explicit CTMCoreImpl(const CTMConfig& config);

    // Returns tuple: (y_seq, conf_seq, tick_used, all_z, all_S_out)
    std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
    forward(const torch::Tensor& kv_features, CrossAttentionBridge& cross_attn,
            const torch::Tensor& kv_padding_mask);

private:
    CTMConfig config_;
    SynapseModel synapse_{nullptr};
    NeuronLevelModel nlm_{nullptr};
    SynchronizationMatrix sync_matrix_{nullptr};
    torch::nn::Linear W_out_{nullptr}, W_in_{nullptr};
    torch::nn::Sequential conf_head_{nullptr};

    torch::Tensor init_z_, init_A_;
};

TORCH_MODULE(CTMCore);

}  // namespace ctm
```

### 3.6 CrossAttentionBridge (C++)

```cpp
// File: include/ctm/cross_attn.h

namespace ctm {

class CrossAttentionBridgeImpl : public torch::nn::Module {
public:
    explicit CrossAttentionBridgeImpl(const CTMConfig& config);

    torch::Tensor forward(const torch::Tensor& kv_features,
                          const torch::Tensor& S_action,
                          const torch::Tensor& kv_padding_mask);

private:
    CTMConfig config_;
    torch::nn::Linear q_proj_{nullptr}, out_proj_{nullptr};
    torch::nn::MultiheadAttention attn_{nullptr};
};

TORCH_MODULE(CrossAttentionBridge);

}  // namespace ctm
```

### 3.7 CTMProverModel (C++ top-level)

```cpp
// File: include/ctm/prover_model.h

namespace ctm {

class CTMProverModelImpl : public torch::nn::Module {
public:
    explicit CTMProverModelImpl(const CTMConfig& config);

    std::unordered_map<std::string, torch::Tensor> forward(
        const torch::Tensor& token_ids,
        c10::optional<torch::Tensor> padding_mask = c10::nullopt);

private:
    CTMConfig config_;
    FeatureEncoder encoder_{nullptr};
    CrossAttentionBridge cross_attn_{nullptr};
    CTMCore core_{nullptr};
};

TORCH_MODULE(CTMProverModel);

// Convenience factory
inline CTMProverModel MakeProverModel(const CTMConfig& config = CTMConfig()) {
    return CTMProverModel(config);
}

}  // namespace ctm
```

### 3.8 Build System

```cmake
# File: CMakeLists.txt (project root)
cmake_minimum_required(VERSION 3.18)
project(angriffskrieg-ctm VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(Torch REQUIRED)
find_package(pybind11 REQUIRED)

# ---- CTM Prover Sources ----
set(CTM_SOURCES
    src/ctm/super_linear.cpp
    src/ctm/nlm.cpp
    src/ctm/sync_matrix.cpp
    src/ctm/synapse.cpp
    src/ctm/feature_encoder.cpp
    src/ctm/cross_attn.cpp
    src/ctm/ctm_core.cpp
    src/ctm/prover_model.cpp
    src/ctm/loss.cpp
    src/ctm/tokenizer.cpp
)

set(CTM_HEADERS
    include/ctm/config.h
    include/ctm/super_linear.h
    include/ctm/nlm.h
    include/ctm/sync_matrix.h
    include/ctm/synapse.h
    include/ctm/feature_encoder.h
    include/ctm/cross_attn.h
    include/ctm/ctm_core.h
    include/ctm/prover_model.h
    include/ctm/loss.h
    include/ctm/tokenizer.h
)

# Object library
add_library(ctm_objects OBJECT ${CTM_SOURCES})
target_include_directories(ctm_objects PRIVATE include)
target_link_libraries(ctm_objects PRIVATE ${TORCH_LIBRARIES})
target_compile_features(ctm_objects PUBLIC cxx_std_17)

# Shared library (C++ only)
add_library(ctm_core SHARED $<TARGET_OBJECTS:ctm_objects>)
target_include_directories(ctm_core PUBLIC include)
target_link_libraries(ctm_core PRIVATE ${TORCH_LIBRARIES})
target_compile_features(ctm_core PUBLIC cxx_std_17)

# Python bindings (pybind11)
pybind11_add_module(ctm_python src/python_bindings.cpp $<TARGET_OBJECTS:ctm_objects>)
target_include_directories(ctm_python PRIVATE include)
target_link_libraries(ctm_python PRIVATE ${TORCH_LIBRARIES})
target_compile_features(ctm_python PUBLIC cxx_std_17)

# Tests
add_executable(test_ctm_core tests/test_ctm_core.cpp $<TARGET_OBJECTS:ctm_objects>)
target_include_directories(test_ctm_core PRIVATE include)
target_link_libraries(test_ctm_core PRIVATE ${TORCH_LIBRARIES})
target_compile_features(test_ctm_core PUBLIC cxx_std_17)

# Install
install(TARGETS ctm_core ctm_python
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
)
install(FILES ${CTM_HEADERS} DESTINATION include/ctm)
```

---

## 4. Python ↔ C++ IPC Interface Protocol

The training architecture separates Python orchestration (data prep, teacher rollouts, reward scoring) from C++ training (high-throughput CTM forward/backward, Lean 4 verification). They communicate via JSON over stdin/stdout with newline-delimited messages.

### 4.1 Architecture Diagram

```
┌──────────────────────────────────────────────────────────────────────┐
│                        IPC ARCHITECTURE                              │
│                                                                      │
│  ┌─────────────────────┐         JSON/stdio         ┌──────────────┐│
│  │ Python Orchestrator  │◄═══════════════════════════►│ C++ Trainer  ││
│  │                     │                            │              ││
│  │ • HuggingFace Hub   │  Theorem Distribution ────►│ • LibTorch   ││
│  │ • Dataset Prep      │                            │   CTM Model  ││
│  │ • Teacher Rollouts  │◄──── Proof Candidates ─────│ • Forward    ││
│  │ • Reward Scoring    │                            │   Inference  ││
│  │ • Metric Logging    │  Verification Reward ────►│ • Backprop   ││
│  │ • Checkpoint Mgmt   │                            │ • Optimizer  ││
│  │                     │◄──── Training Metrics ─────│ • Checkpoint ││
│  └─────────────────────┘                            └──────────────┘│
│                                                                      │
│  ┌─────────────────────┐                                            │
│  │ Lean 4 Verifier     │  (called from either side via lean.h FFI)  │
│  │ (Shared Library)    │                                            │
│  └─────────────────────┘                                            │
└──────────────────────────────────────────────────────────────────────┘
```

### 4.2 Message Protocol

All messages are single-line JSON objects terminated by `\n`. Each message has a `type` field and an optional `id` for request-response correlation.

#### 4.2.1 Theorem Distribution (Python → C++)

Sent at the start of each batch.

```json
{
  "type": "batch_theorems",
  "batch_id": 42,
  "theorems": [
    {
      "id": "mathd_algebra_17",
      "text": "theorem mathd_algebra_17 (a : ℝ) (h₀ : real.sqrt (4 + real.sqrt (16 + 16 * a)) + real.sqrt (1 + real.sqrt (1 + a)) = 6) : a = 8 :=",
      "tokens": [12, 456, 789, 23, 1024, 56, 890, 234, 567, 1],
      "num_hypotheses": 2,
      "goal_type": "eq_real",
      "max_tactics": 32
    }
  ]
}
```

**Fields:**
- `id`: unique theorem identifier (file path or problem name)
- `text`: raw Lean 4 theorem statement
- `tokens`: BPE-tokenized IDs (pre-computed by Python for efficiency)
- `num_hypotheses`: number of hypotheses in the theorem (for context)
- `goal_type`: rough goal classification (for logging/metrics)
- `max_tactics`: maximum expected tactic count (for internal tick budget)

#### 4.2.2 Proof Candidate Submission (C++ → Python)

Sent after C++ generates candidate proofs.

```json
{
  "type": "candidates",
  "batch_id": 42,
  "iteration": 128,
  "candidates": [
    {
      "theorem_id": "mathd_algebra_17",
      "candidate_id": 0,
      "tactics": ["intro a h0", "have h1 := ...", "nlinarith"],
      "tactic_logits": [[-0.2, 1.3, 0.1], [2.1, -0.5, 0.3], [0.1, 0.2, 3.4], [-0.5, -0.1, -0.3]],
      "ticks_used": 7,
      "confidence": [0.45, 0.52, 0.68, 0.81, 0.92, 0.95, 0.97],
      "synch_entropy": 2.34,
      "nlm_diversity": 0.42
    }
  ]
}
```

**Fields:**
- `theorem_id`: matches the `id` from theorem distribution
- `candidate_id`: 0-indexed within batch (for GRPO: up to K candidates per theorem)
- `tactics`: list of predicted tactic strings
- `tactic_logits`: per-tick logits for diagnostic purposes (optional, can be omitted for bandwidth)
- `ticks_used`: actual internal ticks before stopping
- `confidence`: per-tick confidence trajectory
- `synch_entropy`: synchronization entropy (for CTM-specific monitoring)
- `nlm_diversity`: variance across NLM activations

#### 4.2.3 Verification Reward (Python → C++)

Sent after Python verifies candidates via Lean 4.

```json
{
  "type": "rewards",
  "batch_id": 42,
  "rewards": [
    {
      "theorem_id": "mathd_algebra_17",
      "candidate_id": 0,
      "reward": 1.0,
      "success": true,
      "error_msg": null,
      "proof_length": 3,
      "verification_ms": 0.8
    },
    {
      "theorem_id": "mathd_algebra_17",
      "candidate_id": 1,
      "reward": 0.0,
      "success": false,
      "error_msg": "type mismatch at tactic 'rw': expected ℝ → ℝ, got ℕ → ℕ",
      "proof_length": 2,
      "verification_ms": 0.6
    }
  ]
}
```

**Fields:**
- `reward`: 1.0 for verified proof, 0.0 otherwise (binary reward from Lean kernel)
- `success`: boolean, `true` iff Lean kernel accepts the proof
- `error_msg`: Lean error message if verification failed (for debugging)
- `proof_length`: number of tactics in the proof
- `verification_ms`: Lean verification wall-clock time in milliseconds

#### 4.2.4 Training Metrics (C++ → Python)

Sent periodically (every N steps) for logging and checkpoint decisions.

```json
{
  "type": "metrics",
  "iteration": 128,
  "loss": 1.234,
  "loss_ce": 1.18,
  "loss_sync_reg": 0.054,
  "reward_mean": 0.312,
  "reward_std": 0.463,
  "avg_ticks": 12.4,
  "early_stop_rate": 0.73,
  "synch_entropy_mean": 2.1,
  "nlm_grad_norm": 0.023,
  "lr": 9.85e-5,
  "throughput_samples_per_sec": 45.2,
  "gpu_memory_mb": 18234
}
```

#### 4.2.5 Control Messages

**Checkpoint Request (Python → C++):**
```json
{"type": "checkpoint", "path": "/path/to/checkpoint.pt"}
```

**Checkpoint Acknowledgment (C++ → Python):**
```json
{"type": "checkpoint_done", "path": "/path/to/checkpoint.pt", "iteration": 128}
```

**Shutdown (Python → C++):**
```json
{"type": "shutdown"}
```

**Heartbeat (bidirectional):**
```json
{"type": "ping"}
```
Response: `{"type": "pong"}`

### 4.3 Protocol State Machine

```
                    ┌─────────┐
                    │  IDLE   │
                    └────┬────┘
                         │ batch_theorems
                         ▼
                    ┌─────────┐
            ┌──────►│ FORWARD │
            │       └────┬────┘
            │            │ candidates
            │            ▼
            │       ┌─────────┐
            │       │VERIFYING│ (Python calls Lean 4 FFI)
            │       └────┬────┘
            │            │ rewards
            │            ▼
            │       ┌─────────┐
            │       │BACKWARD │ (C++ computes loss, backprop)
            │       └────┬────┘
            │            │
            │   ┌────────┴────────┐
            │   ▼                 ▼
            │ metrics      batch_theorems
            │   │                 │
            │   └─────────────────┘
            │
            │   checkpoint ──► CHECKPOINT ──► checkpoint_done ──► IDLE
            │   shutdown   ──► EXIT
            └───(loop back to FORWARD)
```

### 4.4 Error Handling

All messages can carry an `error` field. On protocol violation, either side sends:

```json
{"type": "error", "original_type": "candidates", "code": "MISSING_FIELD",
 "message": "Field 'tactics' is required", "batch_id": 42}
```

The receiving side should abort the current batch, discard accumulated state, and await the next `batch_theorems`.

---

## 5. Hyperparameter Defaults

### 5.1 Iteration 1 Small-Scale Prototype

These values target a model that can be trained on a single consumer GPU (24GB VRAM) and produce meaningful proof generation on a subset of MiniF2F (algebra only, ~100 problems).

```yaml
# configs/prototype_v1.yaml

# -- Model Architecture --
model:
  D: 256              # Latent neuron count
  d_hidden: 64        # NLM hidden width
  M: 8                # Pre-activation history length
  H: 32               # Synchronization history (ticks)
  T_max: 64           # Maximum internal ticks
  D_out: 64           # Output synch neurons
  D_action: 32        # Action synch neurons
  synapse_depth: 1    # MLP (not UNET)
  d_input: 128        # Cross-attention output dim

  # NLM
  nlm_type: "deep"    # 2-layer + GLU
  nlm_dropout: 0.0

  # Attention
  n_heads: 4
  d_attn: 128
  attn_dropout: 0.1

  # Feature Encoder
  d_model: 128
  vocab_size: 8192    # BPE vocabulary
  max_seq_len: 512    # Maximum theorem tokens
  encoder_layers: 2

  # Synchronization
  sync_decay_init: 0.9
  sync_strategy: "random_pairing"

  # Adaptive Stop
  use_adaptive_stop: true
  conf_threshold: 0.9
  conf_temperature: 1.0

# -- Training --
training:
  lr: 1.0e-4
  batch_size: 8
  weight_decay: 1.0e-5
  grad_clip: 1.0
  warmup_steps: 500
  total_steps: 10000
  lr_schedule: "cosine"

  # GRPO (when using RL)
  grpo_samples_per_step: 16
  grpo_kl_coeff: 0.02

  # CTM-specific loss
  two_tick_selection: true  # use two-tick loss from paper

  # Device
  device: "cuda"
  dtype: "float32"

# -- Data --
data:
  train_split: "MiniF2F/valid"  # valid = training in MiniF2F convention
  eval_split: "MiniF2F/test"
  domain_filter: "algebra"      # only algebra subset for prototype
  max_proof_length: 32          # tactics

# -- Save/Load --
checkpoint:
  save_every: 500               # steps
  keep_last: 3                  # keep last N checkpoints
```

### 5.2 Parameter Count Estimation

For the prototype configuration:

| Component | Computation | Parameters |
|-----------|-------------|------------|
| Embedding | vocab_size × d_model | 8192 × 128 = 1,048,576 |
| Feature Encoder | 2×TransformerEncoderLayer | ~131K × 2 = ~262K |
| Synapse Model | Linear(256+128→256) | 256 × 384 + 256 = 98,560 |
| NLM (deep) | 2 × SuperLinear | D × (M·2d_hidden + 2d_hidden) + D × (d_hidden·2 + 2) = 256 × (8·128 + 128) + 256 × (64·2 + 2) = 256·1152 + 256·130 = 328,192 |
| Synch Matrix | log_decay (out + action) | D_out + D_action = 96 (negligible) |
| W_out | n_pairs → D_out·2 | 64 × 128 = 8,192 |
| W_in | n_pairs → n_pairs | 64 × 64 = 4,096 |
| conf_head | n_pairs → D_out → 1 | 64·64 + 64 + 64·1 + 1 = 4,289 |
| Cross-Attention | 4 × Linear + MHA | ~4 × 128 × 128 + MHA params ≈ 100K |
| **Total** | | **~1.85M parameters** |

This is intentionally tiny — sufficient to prove architectural correctness before scaling.

### 5.3 Scaling Path

| Scale | D | d_hidden | M | H | T_max | D_out | Parameters | GPU Target |
|-------|---|----------|---|---|-------|--------|------------|------------|
| Proto | 256 | 64 | 8 | 32 | 64 | 64 | ~1.9M | Any GPU (4GB+) |
| Small | 512 | 128 | 16 | 48 | 96 | 128 | ~15M | Consumer GPU (12GB+) |
| Medium | 1024 | 256 | 24 | 64 | 128 | 256 | ~120M | Datacenter GPU (24GB+) |
| Large | 2048 | 512 | 32 | 96 | 192 | 512 | ~980M | Multi-GPU (40GB×2+) |

---

## 6. Remote Server Deployment

### 6.1 Path Conventions

All paths follow a single-root convention for portability across machines.

```bash
# Root directory (configurable via environment)
PROJECT_ROOT="${PROJECT_ROOT:-/home/xieguiawu/Desktop/ML/Angriffskrieg}"

# Subdirectories
CTM_MODEL_DIR="${PROJECT_ROOT}/models"       # Saved checkpoints
CTM_DATA_DIR="${PROJECT_ROOT}/data"          # Training data, tokenizer
CTM_CONFIG_DIR="${PROJECT_ROOT}/configs"     # YAML configs
CTM_LOG_DIR="${PROJECT_ROOT}/logs"           # Training logs
CTM_BUILD_DIR="${PROJECT_ROOT}/build"        # CMake build output

# External dependencies
LEAN_TOOLCHAIN="${HOME}/.elan/toolchains/leanprover--lean4---v4.30.0"
PYTORCH_DIR="$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')"
```

### 6.2 Environment Variables

```bash
# === Required ===
export PROJECT_ROOT=/home/xieguiawu/Desktop/ML/Angriffskrieg

# === Lean 4 ===
export LEAN_HOME="${HOME}/.elan/toolchains/leanprover--lean4---v4.30.0"
export LEAN_INCLUDE="${LEAN_HOME}/include"
export LEAN_LIB="${LEAN_HOME}/lib/lean"
export LD_LIBRARY_PATH="${LEAN_LIB}:${LD_LIBRARY_PATH}"
export LEAN_PATH="${LEAN_HOME}/lib/lean"         # for .olean files

# === PyTorch / LibTorch ===
export TORCH_PATH="$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')"
export LD_LIBRARY_PATH="${TORCH_PATH}/lib:${LD_LIBRARY_PATH}"
# Or if using system PyTorch:
# export TORCH_PATH=/usr/local/lib/python3.12/dist-packages/torch

# === CUDA (if training on GPU) ===
export CUDA_HOME=/usr/local/cuda-12.1
export PATH="${CUDA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}"

# === pybind11 ===
export pybind11_DIR="$(python -c 'import pybind11; print(pybind11.get_cmake_dir())')"

# === Python ===
export PYTHONPATH="${PROJECT_ROOT}/python:${PYTHONPATH}"

# === Optional: Mathlib precompiled .olean files ===
export MATHLIB_CACHE="${PROJECT_ROOT}/data/mathlib_cache"
```

### 6.3 Build Commands

#### 6.3.1 One-Time Setup

```bash
# Clone and navigate
cd "${PROJECT_ROOT}"

# Create directories
mkdir -p build models data configs logs data/mathlib_cache

# Install Python dependencies
pip install torch tokenizers pybind11  # HuggingFace tokenizers for BPE

# Verify Lean 4
lean --version  # Should output: Lean (version 4.30.0, ...)

# Pre-build Mathlib (for fast Lean verification)
lake new mathlib_dep
cd mathlib_dep
# Add `require mathlib from git "https://github.com/leanprover-community/mathlib4"` to lakefile.lean
lake update
lake build  # This takes ~30 min first time, caches .olean files
cd "${PROJECT_ROOT}"

# Download MiniF2F dataset
git clone https://github.com/facebookresearch/minif2f data/minif2f
```

#### 6.3.2 Build C++ CTM Core

```bash
cd "${PROJECT_ROOT}"

cmake -B build \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH="${TORCH_PATH};${pybind11_DIR}" \
    -DCMAKE_CXX_STANDARD=17

cmake --build build -j$(nproc)

# Verify build
./build/test_ctm_core  # Run unit tests
```

#### 6.3.3 Build with Lean 4 FFI (Advanced)

When integrating Lean 4 verification directly into the C++ loop:

```bash
cmake -B build \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_PREFIX_PATH="${TORCH_PATH};${pybind11_DIR}" \
    -DLEAN_INCLUDE_DIR="${LEAN_INCLUDE}" \
    -DLEAN_LIB_DIR="${LEAN_LIB}" \
    -DCMAKE_CXX_STANDARD=17

cmake --build build -j$(nproc)
```

### 6.4 Training Launch

#### 6.4.1 C++ Training Core (with Python Reward Scorer)

```bash
# Terminal 1: Start Python reward scorer
cd "${PROJECT_ROOT}"
python python/reward_scorer.py \
    --lean-home "${LEAN_HOME}" \
    --mathlib-cache "${MATHLIB_CACHE}" \
    --port-stdin  # communicates over stdin/stdout

# Terminal 2: Start C++ training
cd "${PROJECT_ROOT}"
./build/ctm_trainer \
    --config configs/prototype_v1.yaml \
    --data-root data/minif2f \
    --checkpoint-dir models \
    --log-dir logs
```

#### 6.4.2 Single-Process Python Prototype (for debugging)

```bash
cd "${PROJECT_ROOT}"
python python/train_prototype.py \
    --config configs/prototype_v1.yaml \
    --device cuda \
    --overfit-batch  # verify loss → 0 on single batch
```

### 6.5 Monitoring

```bash
# View training log
tail -f "${CTM_LOG_DIR}/train_$(date +%Y%m%d).log"

# GPU monitoring
watch -n 1 nvidia-smi

# CTM-specific metrics
python python/monitor.py --metrics-dir "${CTM_LOG_DIR}"
# Outputs: synch entropy trends, NLM diversity, tick usage distribution

# TensorBoard (if metrics are in TF format)
tensorboard --logdir "${CTM_LOG_DIR}/tb"
```

### 6.6 Quick Health Check

```bash
cd "${PROJECT_ROOT}"

# 1. Python CTM forward pass test
python -c "
from ctm_prototype import CTMProverModel, CTMConfig
import torch
cfg = CTMConfig()
model = CTMProverModel(cfg)
x = torch.randint(0, cfg.vocab_size, (2, 64))
out = model(x, padding_mask=torch.ones(2, 64, dtype=torch.bool))
print(f'Tactic logits shape: {out[\"tactic_logits\"].shape}')  # (2, T, D_out*2)
print(f'Ticks used: {out[\"tick_used\"]}')
print('CTM forward pass: OK')
"

# 2. Lean 4 verification test
python -c "
from lean_verifier import LeanVerifier
v = LeanVerifier()
ok, msg = v.verify('theorem foo : 1+1=2 := by native_dec_trivial')
print(f'Verification: {\"PASS\" if ok else \"FAIL\"} ({msg})')
"

# 3. C++ build test
[ -f build/libctm_core.so ] && echo "C++ library: OK" || echo "C++ library: NOT BUILT"
```

### 6.7 Dependency Versions

| Dependency | Version | Notes |
|-----------|---------|-------|
| Python | 3.12+ | For torch compatibility |
| PyTorch | 2.5+ | LibTorch must match Python PyTorch |
| CUDA | 12.1+ | For GPU training |
| Lean 4 | 4.30.0 | Installed via elan |
| CMake | 3.18+ | Build system |
| GCC / Clang | 11+ / 16+ | C++17 required |
| tokenizers | 0.20+ | HuggingFace, for BPE |
| pybind11 | 2.12+ | Python bindings (optional) |
| Mathlib4 | latest | Required for verification of non-trivial theorems |

---

## Appendix A: Reused Components from Glaubenskrieg

Per the [REUSE_CATALOG.md](./REUSE_CATALOG.md), the following components are directly reusable:

| Component | Source | Integration |
|-----------|--------|-------------|
| RMSNorm | `Glaubenskrieg/src/model/ctm_model.py:56-66` | Drop-in replacement for LayerNorm in FeatureEncoder |
| CausalConv1d | `Glaubenskrieg/src/model/ctm_model.py:16-44` | Lightweight alternative to transformer encoder |
| CrossAssetAttention | `Glaubenskrieg/src/model/multiasset_ctm.py:20-62` | Template for CrossAttentionBridge multi-head design |
| composite_loss | `Glaubenskrieg/src/model/losses.py:110-187` | Framework for combining multiple loss terms |
| WalkForwardTrainer skeleton | `Glaubenskrieg/src/train/trainer.py:95-175` | Training loop template (adapted from window-based to batch-based) |
| Hoffnung CMakeLists.txt | `Glaubenskrieg/Hoffnung/CMakeLists.txt` | Direct template for build system |
| YAML config structure | `Glaubenskrieg/configs/default.yaml` | Configuration hierarchy template |

---

## Appendix B: Key Differences from Sakana Reference Implementation

| Aspect | Sakana CTM | Angriffskrieg CTM Prover |
|--------|-----------|-------------------------|
| Domain | Image classification, mazes, sorting | Formal theorem proving (Lean 4) |
| Input | RGB pixels / 2D coordinates | Tokenized Lean 4 theorems |
| Output | Class label | Tactic sequence (auto-regressive) |
| Tokenizer | None (raw pixels) | BPE (Lean 4 syntax) |
| Feature Extractor | ResNet / ShallowWide | Lightweight Transformer encoder |
| Cross-Attention | Per-tick Q from action_synch | Same design, Q re-attends to theorem |
| Synapse | 1-layer MLP or UNET | 1-layer MLP (prototype) |
| Loss | Two-tick CE + certainty selection | Same (adapted for multi-class tactics) |
| Adaptive Stop | Confidence threshold on CE | Same, threshold on tactic certainty |
| Scale | D=512–2048 (paper) | D=256 (prototype) → D=2048 (scaled) |
| Training | End-to-end on task | SFT + GRPO with Lean verifier reward |
| Infrastructure | Pure Python/PyTorch | Python orchestration + C++ LibTorch core |

---

## Appendix C: Residual Risks

1. **CTM scalability to LLM size is unknown**: No CTM has been trained beyond a few million parameters. The architecture may have fundamental limitations at LLM scale that are not yet discovered.

2. **Two-tick loss may not work for sequential tactic prediction**: The paper's two-tick selection loss assumes a single classification per sample. For multi-step proof generation, each tick produces a separate tactic — the loss design may need adaptation.

3. **Synchronization matrix size**: For D=256 prototype, synch is cheap. At scale (D=2048), the full matrix is 4M entries. Neuron selection strategies must balance representational capacity against compute.

4. **Lean 4 FFI stability**: Embedding the Lean kernel as a shared library with `lean.h` is documented but sparsely tested in production ML pipelines. Memory management of Lean objects in a long-running training process requires careful attention to reference counting.

5. **GRPO with CTM**: GRPO was designed for transformer-based language models. Adapting its KL penalty and advantage estimation to CTM's temporal axis is untested.

6. **Cross-attention bridge bottleneck**: A single cross-attention operation per tick may limit the model's ability to focus on different theorem parts. The paper's maze task has spatially static inputs — theorem proving may need dynamic re-attention.

7. **Proof data format**: Lean 4's `begin...end` tactic blocks have complex nesting. Mapping proof steps to CTM ticks requires careful alignment of `{ }` scoped blocks.

8. **NL-free training**: The project's ambition to train without natural language pretraining is speculative. CTM's timing-based representation may reduce NL dependency, but the extent is unknown.

---

*End of ARCHITECTURE.md — Iteration 1 Small-Scale Prototype Design*

---

## Appendix D: Data Pipeline (Ralph Loop 1/25)

| Data Source | Samples | Purpose | Status |
|-------------|---------|---------|--------|
| Synthetic (5 templates) | 400-2000 | Prototype, CI testing | ✅ 已集成 |
| MiniF2F (HF) | 488 | Validation benchmark | ✅ loader 就绪 |
| Leandojo (HF) | 250,814 | Real mathlib4 tactic-state pairs | ✅ 已缓存, BPE tokenizer 8192 训练完成 |
| BPE Tokenizer | vocab=8192 | Trained on 50K Leandojo texts, UNK rate 0.0% | ✅ data/bpe_leandojo_8192.json |

BPE tokenizer 训练命令:
```python
from data import CTMProofTokenizer, LeandojoDataset
tokenizer = CTMProofTokenizer()
tokenizer.train_from_texts(texts, vocab_size=8192)
tokenizer.save('data/bpe_leandojo_8192.json')
```

## Appendix E: V2 Architecture Improvements (Ralph Loop 1/25)

V2 extends V1 with three architectural improvements inspired by recurrent Transformer research:

| Improvement | Source | V1 Baseline | V2 Change | Location |
|-------------|--------|-------------|-----------|----------|
| **Transformer-XL segment recurrence** | Dai et al. 2019 | FeatureEncoder: 2-layer Transformer, no segment cache | V2FeatureEncoder: per-layer segment cache for cross-segment context | `v2_feature_encoder.py` |
| **Universal Transformer residual** | Dehghani et al. 2019 | CTMCoreLoop: z_t = NLM(A_t) | V2CTMCoreLoop: z_t = z_t + NLM(A_t) | `v2_core_loop.py` |
| **GRU gated update** | Cho et al. 2014 | — | z_t = (1-u)·z_t + u·NLM(A_t) with learnable update gate u | `v2_core_loop.py` |

V2 config: `configs/v2_default.yaml`, 1.25M params (+4.1% over V1).
Training script: `scripts/train_v2.py`, 200 epochs, batch 16.
See `docs/RECURRENT_TRANSFORMER_NOTES.md` for full research survey and 6 additional proposals.
See `docs/HANDOVER.md` for current status and next steps.
