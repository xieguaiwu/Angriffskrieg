"""V2 CTM configuration — extends V1 with recurrent-transformer improvements.

Adds three key architectural innovations beyond V1:

1. **Transformer-XL segment recurrence** — FeatureEncoder caches hidden states
   across theorem chunks, enabling long-range dependency modeling beyond fixed
   context windows (controlled via `use_segment_recurrence`, `segment_cache_size`).

2. **Universal Transformer cross-tick residuals** — The CTM core loop adds
   residual connections from z^t to z^{t+1} after the NLM pass, making
   temporal depth effectively learnable. Optionally gated via GRU.

3. **GRU gating for deep ticks** — Replace simple residuals with GRU-style
   update/reset gates, enabling stable gradient flow through deeper tick
   loops (controlled via `use_gru_gate`).

Reference:
  - Transformer-XL: Dai et al., ACL 2019 (arXiv:1901.02860)
  - Universal Transformer: Dehghani et al., ICLR 2019 (arXiv:1807.03819)
  - GRU: Cho et al., EMNLP 2014 (arXiv:1406.1078)
"""

from dataclasses import dataclass, field
from .config import CTMConfig


@dataclass
class V2Config(CTMConfig):
    """Extended CTM configuration with V2 architectural improvements.

    Inherits all V1 CTMConfig fields and adds V2-specific parameters.
    All V1 defaults are preserved; V2 defaults are documented separately.

    New fields (V2 only):
        use_segment_recurrence:     Enable Transformer-XL segment-level recurrence
                                    in FeatureEncoder.
        segment_cache_size:         Maximum cached hidden states per layer
                                    (default 2 segments = 3× effective context).
        use_universal_residual:     Enable cross-tick residual z→z' (Universal
                                    Transformer style).
        use_gru_gate:               Use GRU update/reset gates for residual
                                    (only active if use_universal_residual=True).
        gru_gate_dim:               Hidden dimension for GRU gate projection.
    """

    # --- V2: Transformer-XL segment recurrence ---
    use_segment_recurrence: bool = True
    segment_cache_size: int = 2  # number of cached past segments per layer

    # --- V2: Universal Transformer residual ---
    use_universal_residual: bool = True
    use_gru_gate: bool = True
    gru_gate_dim: int = 64  # hidden dim for gate projection (shared across neurons)

    def __post_init__(self) -> None:
        """Validate V2 configuration invariants and delegate to V1."""
        super().__post_init__()
        assert self.segment_cache_size >= 0, \
            f"segment_cache_size must be >= 0, got {self.segment_cache_size}"
        if self.use_gru_gate:
            assert self.use_universal_residual, \
                "GRU gating requires use_universal_residual=True"
        assert self.gru_gate_dim > 0, \
            f"gru_gate_dim must be positive, got {self.gru_gate_dim}"
