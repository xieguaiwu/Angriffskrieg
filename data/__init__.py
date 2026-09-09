"""CTM Prover data processing module.

Synthetic proof generation, tokenization, MiniF2F loading, and PyTorch
Dataset/DataLoader utilities.
"""

from .synthetic_proofs import (
    generate_simple_theorems,
    theorems_to_lean_source,
    TEMPLATES,
)

from .tokenizer import CTMProofTokenizer

from .dataset import ProofDataset

from .minif2f_loader import (
    MiniF2FDataset,
    download_minif2f,
    convert_minif2f_to_jsonl,
)

from .leandojo_loader import (
    LeandojoDataset,
    PreTokenizedLeandojo,
    LEANDOJO_DATASET,
    train_leandojo_tokenizer,
)

__all__ = [
    "generate_simple_theorems",
    "theorems_to_lean_source",
    "TEMPLATES",
    "CTMProofTokenizer",
    "ProofDataset",
    "MiniF2FDataset",
    "download_minif2f",
    "convert_minif2f_to_jsonl",
    "LeandojoDataset",
    "PreTokenizedLeandojo",
    "LEANDOJO_DATASET",
    "train_leandojo_tokenizer",
]
