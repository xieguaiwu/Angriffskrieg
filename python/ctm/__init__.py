"""CTM Prover — Continuous Thought Machine for Lean 4 Theorem Proving.

Core components:
    CTMConfig           — hyperparameter dataclass
    SuperLinear         — D parallel linear transformations (einsum)
    NeuronLevelModel    — per-neuron private MLP (deep/shallow)
    SynchronizationMatrix — EMA-decayed pairwise temporal correlation
    SynapseModel        — pre-activation generator
    CrossAttentionBridge — theorem features ↔ CTM state attention
    FeatureEncoder      — lightweight transformer theorem encoder
    CTMCoreLoop         — T-tick core loop orchestrator
    CTMProverModel      — top-level prover model
    ctm_prover_loss     — two-tick selection loss (Eq.11)
"""

from .config import CTMConfig
from .nlm import SuperLinear, NeuronLevelModel
from .sync_matrix import SynchronizationMatrix
from .synapse import SynapseModel
from .cross_attn import CrossAttentionBridge
from .feature_encoder import FeatureEncoder
from .core_loop import CTMCoreLoop
from .prover_model import CTMProverModel
from .loss import ctm_prover_loss, ctm_prover_loss_detailed

# V2 modules
try:
    from .v2_config import V2Config
    from .v2_feature_encoder import V2FeatureEncoder
    from .v2_core_loop import V2CTMCoreLoop
    from .v2_prover_model import CTMProverModelV2
    _v2_available = True
except ImportError:
    V2Config = None  # type: ignore
    V2FeatureEncoder = None  # type: ignore
    V2CTMCoreLoop = None  # type: ignore
    CTMProverModelV2 = None  # type: ignore
    _v2_available = False

__all__ = [
    "CTMConfig",
    "SuperLinear",
    "NeuronLevelModel",
    "SynchronizationMatrix",
    "SynapseModel",
    "CrossAttentionBridge",
    "FeatureEncoder",
    "CTMCoreLoop",
    "CTMProverModel",
    "ctm_prover_loss",
    "ctm_prover_loss_detailed",
    # V2
    "V2Config",
    "V2FeatureEncoder",
    "V2CTMCoreLoop",
    "CTMProverModelV2",
]

__version__ = "0.1.0"
