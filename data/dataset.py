"""PyTorch Dataset for CTM Prover proof data.

Wraps synthetic (and later real) Lean 4 theorem-proof pairs into
PyTorch ``Dataset`` and ``DataLoader``-compatible samples.
"""

from __future__ import annotations

import json
import os
import random
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import Dataset

from .synthetic_proofs import generate_simple_theorems
from .tokenizer import CTMProofTokenizer


class ProofDataset(Dataset):
    """PyTorch Dataset for Lean 4 proof data.

    Each sample contains the tokenized theorem statement, the tactic
    sequence, an attention mask, and labels for next-tactic prediction.

    Data source (in order of precedence)
    -------------------------------------
    1. An existing JSON/JSONL file provided via ``data_dir``.
    2. Automatically generated synthetic proofs (via ``num_synthetic``).

    The split is either loaded from ``split``-suffixed files or created
    on-the-fly using a ``train_ratio`` split.
    """

    def __init__(
        self,
        data_dir: Optional[str] = None,
        tokenizer: Optional[CTMProofTokenizer] = None,
        split: str = "train",
        max_length: int = 512,
        num_synthetic: int = 200,
        train_ratio: float = 0.8,
        seed: int = 42,
    ):
        self.max_length = max_length
        self.split = split

        # Build / load tokenizer
        if tokenizer is None:
            self.tokenizer = CTMProofTokenizer()
        else:
            self.tokenizer = tokenizer

        # Load or generate data
        if data_dir is not None and self._has_split_file(data_dir, split):
            self.samples = self._load_json(data_dir, split)
        else:
            self.samples = self._generate_synthetic(
                num_synthetic, train_ratio, split, seed
            )

        # Pre-tokenize all samples
        self._tokenized: List[Dict[str, torch.Tensor]] = [
            self._tokenize_sample(s) for s in self.samples
        ]

    # ── Public API  ────────────────────────────────────────────────────────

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

    # ── Data loading  ──────────────────────────────────────────────────────

    @staticmethod
    def _has_split_file(data_dir: str, split: str) -> bool:
        """Check if a JSON/JSONL file for the given split exists."""
        for ext in (".json", ".jsonl"):
            path = os.path.join(data_dir, f"{split}{ext}")
            if os.path.isfile(path):
                return True
        return False

    def _load_json(self, data_dir: str, split: str) -> List[Tuple[str, List[str]]]:
        """Load theorem-proof pairs from JSON (list of objects) or JSONL."""
        path = os.path.join(data_dir, f"{split}.json")
        if os.path.isfile(path):
            with open(path, "r") as f:
                raw = json.load(f)
        else:
            path = os.path.join(data_dir, f"{split}.jsonl")
            raw = []
            with open(path, "r") as f:
                for line in f:
                    raw.append(json.loads(line))

        samples: List[Tuple[str, List[str]]] = []
        for item in raw:
            if isinstance(item, dict):
                theorem = item.get("theorem", item.get("statement", ""))
                tactics = item.get("tactics", item.get("proof", []))
            else:
                theorem, tactics = item  # assume tuple
            samples.append((theorem, tactics))
        return samples

    def _generate_synthetic(
        self,
        num_synthetic: int,
        train_ratio: float,
        split: str,
        seed: int,
    ) -> List[Tuple[str, List[str]]]:
        """Generate synthetic theorem-proof pairs and split them.

        Fixed splits (for num_synthetic=100, train_ratio=0.8):
            train: 0:80  (80%)
            val:   80:90 (10%)
            test:  90:100 (10%)
        """
        # Use local RNG with seed for reproducibility
        all_pairs = generate_simple_theorems(num_synthetic, seed=seed + 1)
        rng = random.Random(seed)
        rng.shuffle(all_pairs)

        n_total = num_synthetic
        n_train = int(n_total * train_ratio)
        n_val = (n_total - n_train) // 2  # half of remaining

        if split == "train":
            return all_pairs[:n_train]
        elif split == "val":
            return all_pairs[n_train : n_train + n_val]
        else:
            return all_pairs[n_train + n_val:]

    # ── Tokenization  ──────────────────────────────────────────────────────

    def _tokenize_sample(
        self, sample: Tuple[str, List[str]]
    ) -> Dict[str, torch.Tensor]:
        """Tokenize one theorem-proof pair into model inputs.

        Returns
        -------
        dict with keys:
            theorem_tokens  : (L,)  token IDs of the theorem statement
            tactic_tokens   : (T,)  token IDs of the tactic sequence
            attention_mask  : (L,)  1 for valid theorem tokens, 0 for padding
            labels          : (T,)  next-tactic prediction labels
        """
        theorem_text, tactic_list = sample

        # ── Theorem tokens ────────────────────────────────────────────────
        theorem_ids, theorem_mask = self.tokenizer.encode(
            theorem_text,
            add_special_tokens=True,
            max_length=self.max_length,
            pad_to_max=True,
        )

        # ── Tactic tokens ─────────────────────────────────────────────────
        # Join tactics with newline (as they appear in a Lean proof block)
        tactic_text = "; ".join(tactic_list)
        tactic_ids, _ = self.tokenizer.encode(
            tactic_text,
            add_special_tokens=False,
            max_length=None,
            pad_to_max=False,
        )

        # Pad / truncate tactic tokens to max_length
        T = tactic_ids.size(0)
        if T > self.max_length:
            tactic_ids = tactic_ids[: self.max_length]
        elif T < self.max_length:
            pad_len = self.max_length - T
            tactic_ids = torch.cat(
                [tactic_ids, torch.full((pad_len,), self.pad_token_id, dtype=torch.long)]
            )

        # ── Labels (next-tactic prediction, shifted right) ────────────────
        labels = tactic_ids.clone()
        # Shift: predict next token at each position
        if labels.size(0) > 1:
            labels[:-1] = tactic_ids[1:]
        labels[-1] = self.pad_token_id  # last position has no target

        return {
            "theorem_tokens": theorem_ids,      # (L,)
            "tactic_tokens": tactic_ids,         # (T,)
            "attention_mask": theorem_mask,      # (L,)
            "labels": labels,                    # (T,)
        }

    def __repr__(self) -> str:
        return (
            f"ProofDataset(split={self.split!r}, "
            f"samples={len(self)}, "
            f"vocab_size={self.vocab_size})"
        )
