"""CTM configuration dataclass.

Defines all hyperparameters for a CTM Prover instance.
See ARCHITECTURE.md §2.1 for the full specification.
"""

from dataclasses import dataclass, field
from typing import Tuple


@dataclass
class CTMConfig:
    """All hyperparameters for a CTM Prover instance.

    Attributes:
        D: Latent neuron count.
        d_hidden: NLM hidden dimension (used in deep NLM only).
        M: Pre-activation history length (Eq.2 in paper).
        T_max: Maximum internal ticks.
        D_out: Number of output synchronisation neuron pairs (Eq.6).
        D_action: Number of action synchronisation neuron pairs (Eq.8).
        n_heads: Cross-attention heads.
        d_attn: Attention dimension (must be divisible by n_heads).
        d_model: Token embedding dimension.
        vocab_size: BPE vocabulary size.
        max_seq_len: Maximum theorem token length.
        encoder_layers: Number of transformer encoder layers.
        sync_decay_init: Initial decay factor r_ij (before learning; Eq.9).
        sync_strategy: Neuron selection strategy
            ("random_pairing" | "first_last" | "random").
        use_adaptive_stop: Whether to use confidence-based early exit.
        conf_threshold: Stop when confidence > this (0..1).
        conf_temperature: Temperature for confidence entropy.
    """

    # --- Architecture ---
    D: int = 256
    d_hidden: int = 64
    M: int = 8
    T_max: int = 64
    D_out: int = 64
    D_action: int = 32

    # --- NLM ---
    nlm_type: str = "deep"  # "deep" | "shallow"
    nlm_dropout: float = 0.0

    # --- Synapse ---
    synapse_depth: int = 1  # 1 = MLP, >1 = UNET-style
    d_input: int = 128       # cross-attention output dimension

    # --- Attention ---
    n_heads: int = 4
    d_attn: int = 128
    attn_dropout: float = 0.1

    # --- Feature Encoder ---
    d_model: int = 128
    vocab_size: int = 8192
    max_seq_len: int = 1024
    encoder_layers: int = 2

    # --- Synch Matrix ---
    sync_decay_init: float = 0.9
    sync_strategy: str = "random_pairing"  # "random_pairing" | "first_last" | "random"
    random_seed_out: int = 42
    random_seed_action: int = 137

    # --- Adaptive Stop ---
    use_adaptive_stop: bool = True
    conf_threshold: float = 0.9

    # --- Training (documentation only; runtime uses external trainer) ---
    lr: float = 1e-4
    batch_size: int = 8
    weight_decay: float = 1e-5
    grad_clip: float = 1.0

    # --- Initial state ---
    init_z_scale: float = 0.02  # Std for learnable initial z¹ (Eq.2)

    def __post_init__(self) -> None:
        """Validate configuration invariants."""
        assert self.nlm_type in ("deep", "shallow"), \
            f"nlm_type must be 'deep' or 'shallow', got '{self.nlm_type}'"
        assert self.sync_strategy in ("first_last", "random", "random_pairing"), \
            f"sync_strategy must be 'first_last', 'random', or 'random_pairing', got '{self.sync_strategy}'"
        assert self.d_attn % self.n_heads == 0, \
            f"d_attn ({self.d_attn}) must be divisible by n_heads ({self.n_heads})"
        assert 0.0 < self.sync_decay_init <= 1.0, \
            f"sync_decay_init must be in (0, 1], got {self.sync_decay_init}"
        assert 0.0 <= self.conf_threshold <= 1.0, \
            f"conf_threshold must be in [0, 1], got {self.conf_threshold}"
