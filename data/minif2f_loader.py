"""MiniF2F data loader for CTM Prover.

Downloads MiniF2F (Lean 4) from HuggingFace ``cat-searcher/minif2f-lean4``,
parses theorem statements, tokenizes with ``CTMProofTokenizer``, and outputs
a PyTorch ``Dataset`` compatible with ``ProofDataset``.

Usage::

    from data import MiniF2FDataset

    ds = MiniF2FDataset(split="validation", max_length=512)
    sample = ds[0]  # {theorem_tokens, tactic_tokens, attention_mask, labels}
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import Dataset

from .tokenizer import CTMProofTokenizer


# Known HuggingFace MiniF2F Lean 4 datasets
HF_DATASETS = {
    "cat-searcher/minif2f-lean4": {
        "splits": {"validation": "validation", "test": "test"},
        "fields": {
            "id": "id",
            "formal_statement": "formal_statement",
            "header": "header",
            "informal_stmt": "informal_stmt",
            "informal_proof": "informal_proof",
        },
    },
}


class MiniF2FDataset(Dataset):
    """PyTorch Dataset loading MiniF2F Lean 4 theorem statements from HuggingFace.

    Each sample contains the tokenized theorem statement (optional header),
    a dummy tactic sequence (for interface compatibility), and labels.

    Data source
    -----------
    - HuggingFace ``cat-searcher/minif2f-lean4`` (default)
    - Local JSON/JSONL file (DeepSeek-Prover format)

    The ``validation`` split is used for training (244 theorems) and ``test``
    for evaluation (244 theorems), since MiniF2F has no official train split.

    Mode
    ----
    ``mode="theorem_only"``:
        Tokenize ``formal_statement`` only.

    ``mode="with_header"`` (default):
        Prepend ``header`` import block before ``formal_statement``,
        giving the model more context about available namespaces.

    ``mode="with_informal"``:
        Include the natural-language informal statement as a Lean comment.
    """

    MODES = ("theorem_only", "with_header", "with_informal")

    def __init__(
        self,
        source: str = "cat-searcher/minif2f-lean4",
        split: str = "validation",
        tokenizer: Optional[CTMProofTokenizer] = None,
        max_length: int = 512,
        mode: str = "with_header",
        cache_dir: Optional[str] = None,
        seed: int = 42,
    ):
        """Initialise a MiniF2F dataset.

        Args:
            source: HuggingFace dataset name or path to local JSONL file.
            split: ``"validation"`` or ``"test"``. MiniF2F has no train split;
                   ``validation`` is typically used for training.
            tokenizer: ``CTMProofTokenizer`` instance. Created automatically
                       if ``None``.
            max_length: Maximum token length for theorem and tactic tensors.
            mode: How to construct the input text:
                - ``"theorem_only"``: just the formal statement
                - ``"with_header"``: header + formal statement (default)
                - ``"with_informal"``: informal prefix + formal statement
            cache_dir: Directory to cache downloaded HF data.
            seed: Random seed for reproducibility.
        """
        assert mode in self.MODES, f"mode must be one of {self.MODES}, got {mode!r}"
        self.mode = mode
        self.max_length = max_length
        self.split = split

        # Tokenizer
        if tokenizer is None:
            self.tokenizer = CTMProofTokenizer()
        else:
            self.tokenizer = tokenizer

        # Load raw data
        self._raw = self._load(source, split, cache_dir)

        # Pre-tokenize all samples
        self._tokenized: List[Dict[str, torch.Tensor]] = [
            self._tokenize_sample(s) for s in self._raw
        ]

    # ── Public API ───────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self._tokenized)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return self._tokenized[idx]

    @property
    def vocab_size(self) -> int:
        return self.tokenizer.vocab_size

    @property
    def pad_token_id(self) -> int:
        return self.tokenizer.pad_token_id

    @property
    def num_total(self) -> int:
        """Total number of samples loaded."""
        return len(self._raw)

    def get_raw(self, idx: int) -> dict:
        """Return the raw (un-tokenized) HuggingFace record for inspection."""
        return self._raw[idx]

    def get_problem_ids(self) -> List[str]:
        """Return all problem IDs."""
        return [
            r.get("id", r.get("name", f"unknown_{i}"))
            for i, r in enumerate(self._raw)
        ]

    # ── Data loading ─────────────────────────────────────────────────────

    def _load(
        self,
        source: str,
        split: str,
        cache_dir: Optional[str],
    ) -> List[dict]:
        """Load raw MiniF2F records from HuggingFace or local JSONL."""
        if source.endswith(".jsonl") or source.endswith(".json"):
            return self._load_jsonl(source, split)
        return self._load_hf(source, split, cache_dir)

    def _load_hf(
        self,
        dataset_name: str,
        split: str,
        cache_dir: Optional[str],
    ) -> List[dict]:
        """Load from HuggingFace ``datasets`` hub.

        Returns a list of dicts with keys matching the dataset schema.
        For ``cat-searcher/minif2f-lean4``:
          - id, split, formal_statement, header, informal_stmt, informal_proof
        """
        from datasets import load_dataset

        # Map "validation"/"test" to the dataset's actual split names
        split_map = {"validation": "validation", "test": "test"}
        hf_split = split_map.get(split, split)

        try:
            ds = load_dataset(
                dataset_name,
                split=hf_split,
                cache_dir=cache_dir,
                trust_remote_code=False,
            )
        except Exception:
            # Fallback: try loading without trust_remote_code
            ds = load_dataset(dataset_name, split=hf_split, cache_dir=cache_dir)

        # Convert to list of plain dicts
        records: List[dict] = []
        for item in ds:
            records.append(dict(item))

        return records

    def _load_jsonl(self, path: str, split: str) -> List[dict]:
        """Load from DeepSeek-Prover style JSONL file.

        Expected fields per line:
          - ``name``: problem ID
          - ``split``: ``"valid"`` or ``"test"``
          - ``formal_statement``: Lean 4 theorem
          - ``header``: import block
          - ``informal_prefix``: (optional) NL comment block
          - ``goal``: (optional) current proof goal
        """
        records: List[dict] = []

        if path.endswith(".jsonl"):
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    obj_split = obj.get("split", "")
                    # "valid" maps to "validation"
                    obj_split = "validation" if obj_split == "valid" else obj_split
                    if obj_split == split:
                        records.append(obj)
        else:
            # Plain JSON list
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for obj in data:
                obj_split = obj.get("split", "")
                obj_split = "validation" if obj_split == "valid" else obj_split
                if obj_split == split:
                    records.append(obj)

        return records

    # ── Tokenization ─────────────────────────────────────────────────────

    def _build_input_text(self, sample: dict) -> str:
        """Assemble the text to tokenize based on the selected mode."""
        formal = sample.get("formal_statement", "")
        header = sample.get("header", "")

        if self.mode == "theorem_only":
            return formal

        if self.mode == "with_header":
            if header:
                return header.rstrip() + "\n\n" + formal
            return formal

        # with_informal
        informal = sample.get(
            "informal_prefix",
            sample.get("informal_stmt", ""),
        )
        parts = []
        if informal:
            parts.append(informal.rstrip())
        if header:
            parts.append(header.rstrip())
        parts.append(formal)
        return "\n".join(parts)

    def _tokenize_sample(self, sample: dict) -> Dict[str, torch.Tensor]:
        """Tokenize one MiniF2F theorem record into model-compatible tensors.

        Returns a dict with the same keys as ``ProofDataset``:
          - theorem_tokens  : (L,)  tokenized theorem statement
          - tactic_tokens   : (T,)  dummy tactic tokens (filled with <|hole|>)
          - attention_mask  : (L,)  valid theorem tokens = 1, padding = 0
          - labels          : (T,)  labels for next-tactic prediction
          - problem_id      : str   problem identifier
        """
        text = self._build_input_text(sample)

        # Tokenize theorem statement
        theorem_ids, theorem_mask = self.tokenizer.encode(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            pad_to_max=True,
        )

        # MiniF2F has no tactic sequences — use dummy tokens.
        # Fill tactic_tokens with <|hole|> (proof hole / unknown)
        # so the interface is compatible with ProofDataset.
        tactic_fill = torch.full(
            (self.max_length,),
            self.tokenizer.hole_token_id,
            dtype=torch.long,
        )

        # Labels: also <|hole|> for most positions, with an <|eos|> at position 0
        # to indicate "no prediction needed" for the dummy tactic sequence.
        labels = tactic_fill.clone()
        if labels.size(0) > 0:
            labels[0] = self.tokenizer.eos_token_id

        # problem_id for tracking
        pid = sample.get("id", sample.get("name", "unknown"))

        return {
            "theorem_tokens": theorem_ids,
            "tactic_tokens": tactic_fill,
            "attention_mask": theorem_mask,
            "labels": labels,
            "problem_id": pid,
        }

    def __repr__(self) -> str:
        return (
            f"MiniF2FDataset(source={self.split!r}, "
            f"samples={len(self)}, "
            f"mode={self.mode!r}, "
            f"max_length={self.max_length})"
        )


# ── Utility functions ─────────────────────────────────────────────────────


def download_minif2f(
    dataset_name: str = "cat-searcher/minif2f-lean4",
    cache_dir: Optional[str] = None,
) -> Tuple[List[dict], List[dict]]:
    """Download MiniF2F from HuggingFace and return (validation, test) records.

    Args:
        dataset_name: HuggingFace dataset id.
        cache_dir: Cache directory for HF datasets.

    Returns:
        ``(validation_records, test_records)`` each a list of dicts.
    """
    from datasets import load_dataset

    val = load_dataset(dataset_name, split="validation", cache_dir=cache_dir)
    test = load_dataset(dataset_name, split="test", cache_dir=cache_dir)
    return [dict(item) for item in val], [dict(item) for item in test]


def convert_minif2f_to_jsonl(
    split: str = "validation",
    output: str = "data/minif2f.jsonl",
    dataset_name: str = "cat-searcher/minif2f-lean4",
    cache_dir: Optional[str] = None,
) -> str:
    """Download and cache MiniF2F to a local JSONL file (DeepSeek-Prover format).

    Args:
        split: ``"validation"`` or ``"test"``.
        output: Output JSONL path.
        dataset_name: HuggingFace dataset id.
        cache_dir: Cache directory for HF datasets.

    Returns:
        Path to the written JSONL file.
    """
    from datasets import load_dataset

    ds = load_dataset(dataset_name, split=split, cache_dir=cache_dir)
    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w", encoding="utf-8") as f:
        for sample in ds:
            record = {
                "name": sample.get("id", "unknown"),
                "split": "valid" if split == "validation" else "test",
                "formal_statement": sample.get("formal_statement", ""),
                "header": sample.get("header", ""),
                "informal_prefix": sample.get(
                    "informal_prefix",
                    sample.get("informal_stmt", ""),
                ),
                "informal_proof": sample.get("informal_proof", ""),
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    return str(out_path.resolve())


__all__ = [
    "MiniF2FDataset",
    "download_minif2f",
    "convert_minif2f_to_jsonl",
]
