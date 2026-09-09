"""Leandojo tactic-state dataset loader for CTM Prover.

Loads the ``cat-searcher/leandojo-benchmark-4-random`` dataset from
HuggingFace, providing ~250K tactic-state pairs from mathlib4 for
next-tactic-prediction training.

Each sample contains:
    state: Lean 4 proof state before tactic (input context)
    tactic: tactic string applied at that state (prediction target)
    target_state: proof state after applying the tactic

Usage::

    from data import LeandojoDataset

    ds = LeandojoDataset(split="train", max_length=512)
    sample = ds[0]  # {theorem_tokens, tactic_tokens, attention_mask, labels}
"""

from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional

import torch
from torch.utils.data import Dataset

from .tokenizer import CTMProofTokenizer

logger = logging.getLogger(__name__)

# HuggingFace dataset identifier for the Leandojo benchmark (Lean 4, mathlib4)
LEANDOJO_DATASET = "cat-searcher/leandojo-benchmark-4-random"

# Split names as they appear in the HF dataset
# Note: Leandojo uses "validation" (not "val") as its validation split name
SPLIT_MAP = {
    "train": "train",
    "val": "validation",
    "test": "test",
}


class LeandojoDataset(Dataset):
    """PyTorch Dataset for Leandojo tactic-state pairs.

    Loads proof states and tactics from the mathlib4-based Leandojo benchmark,
    formatting them for next-tactic-prediction training with the CTM Prover.

    Data source
    -----------
    HuggingFace ``cat-searcher/leandojo-benchmark-4-random``:
        - train: 250,814 samples
        - val:    4,260 samples
        - test:   4,506 samples

    Schema per sample
    -----------------
    - ``full_name``: Lean 4 fully qualified theorem name
    - ``state``: proof state (goal context + target) before tactic
    - ``tactic``: tactic string applied to advance the proof
    - ``target_state``: proof state after tactic application
    - ``url``: source GitHub URL
    - ``commit``: git commit hash
    - ``file_path``: path within mathlib4 repository
    """

    def __init__(
        self,
        split: str = "train",
        tokenizer: Optional[CTMProofTokenizer] = None,
        max_length: int = 512,
        source: str = LEANDOJO_DATASET,
        cache_dir: Optional[str] = None,
        max_samples: Optional[int] = None,
    ):
        """Initialise a Leandojo dataset.

        Args:
            split: ``"train"`` (250K), ``"val"`` (4.3K), or ``"test"`` (4.5K).
            tokenizer: ``CTMProofTokenizer`` instance. Created if ``None``.
            max_length: Maximum token length for state and tactic tensors.
            source: HuggingFace dataset identifier or path to local JSONL.
            cache_dir: Cache directory for HF datasets.
            max_samples: Limit to first N samples (useful for debugging).
        """
        assert split in SPLIT_MAP, f"split must be one of {list(SPLIT_MAP)}, got {split!r}"
        self.split = split
        self.max_length = max_length
        self.source = source

        # Tokenizer
        if tokenizer is None:
            self.tokenizer = CTMProofTokenizer()
        else:
            self.tokenizer = tokenizer

        # Load raw data (lazy: uses HF datasets iterable, or pre-loads if JSONL)
        self._raw = self._load(source, split, cache_dir, max_samples)
        self._using_hf_ds = hasattr(self, '_hf_ds')

        if not self._using_hf_ds:
            # JSONL mode: pre-tokenize (small datasets)
            logger.info("Pre-tokenizing %d samples (split=%s)...", len(self._raw), split)
            self._tokenized: List[Dict[str, torch.Tensor]] = [
                self._tokenize_sample(s) for s in self._raw
            ]
            logger.info("Tokenization complete")
        else:
            # HF iterable mode: tokenize on-the-fly in __getitem__
            self._tokenized = None
            logger.info("Using lazy tokenization for %d samples", self._hf_len)

    # ── Public API ───────────────────────────────────────────────────────

    def __len__(self) -> int:
        if self._tokenized is not None:
            return len(self._tokenized)
        return self._hf_len

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        if self._tokenized is not None:
            return self._tokenized[idx]
        # Lazy tokenization from HF dataset
        raw = self._hf_ds[idx]
        return self._tokenize_sample(dict(raw))

    @property
    def vocab_size(self) -> int:
        return self.tokenizer.vocab_size

    @property
    def pad_token_id(self) -> int:
        return self.tokenizer.pad_token_id

    @property
    def num_total(self) -> int:
        """Total number of raw samples loaded."""
        return len(self._raw)

    def get_raw(self, idx: int) -> dict:
        """Return the raw (un-tokenized) HF record for inspection."""
        if self._using_hf_ds:
            return dict(self._hf_ds[idx])
        return self._raw[idx]

    def get_theorem_names(self) -> List[str]:
        """Return all theorem full-names in the split."""
        if self._using_hf_ds:
            return [self._hf_ds[i]["full_name"] for i in range(min(len(self), 1000))]
        return [
            r.get("full_name", f"unknown_{i}")
            for i, r in enumerate(self._raw)
        ]

    # ── Data loading ─────────────────────────────────────────────────────

    def _load(
        self,
        source: str,
        split: str,
        cache_dir: Optional[str],
        max_samples: Optional[int],
    ) -> List[dict]:
        """Load raw records from HuggingFace or local JSONL."""
        if source.endswith(".jsonl") or source.endswith(".json"):
            return self._load_jsonl(source, split, max_samples)
        return self._load_hf(source, split, cache_dir, max_samples)

    def _load_hf(
        self,
        dataset_name: str,
        split: str,
        cache_dir: Optional[str],
        max_samples: Optional[int],
    ) -> List[dict]:
        """Load from HuggingFace ``datasets`` hub."""
        from datasets import load_dataset

        hf_split = SPLIT_MAP[split]

        ds = load_dataset(
            dataset_name,
            split=hf_split,
            cache_dir=cache_dir,
        )

        # Store the dataset object directly for lazy access
        self._hf_ds = ds
        self._hf_len = len(ds)
        if max_samples is not None:
            self._hf_len = min(self._hf_len, max_samples)
        return [None] * self._hf_len  # placeholder

    def _load_jsonl(
        self,
        path: str,
        split: str,
        max_samples: Optional[int],
    ) -> List[dict]:
        """Load from a local JSONL file.

        Expected fields per line match the Leandojo schema:
          - state, tactic, target_state, full_name
        """
        import json

        records: List[dict] = []

        if path.endswith(".jsonl"):
            with open(path, "r", encoding="utf-8") as f:
                for i, line in enumerate(f):
                    if max_samples is not None and i >= max_samples:
                        break
                    line = line.strip()
                    if not line:
                        continue
                    records.append(json.loads(line))
        else:
            # Plain JSON list
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for i, obj in enumerate(data):
                if max_samples is not None and i >= max_samples:
                    break
                records.append(obj)

        return records

    # ── Tokenization ─────────────────────────────────────────────────────

    def _tokenize_sample(self, sample: dict) -> Dict[str, torch.Tensor]:
        """Tokenize one Leandojo tactic-state pair into model-compatible tensors.

        The proof state is tokenized as the input context (``theorem_tokens``),
        and the tactic is tokenized as the target sequence (``tactic_tokens``).
        Labels are set up for next-tactic prediction (shifted right).

        Returns
        -------
        dict with keys:
            theorem_tokens  : (L,)  tokenized proof state (input)
            tactic_tokens   : (T,)  tokenized tactic (target)
            attention_mask  : (L,)  1 for valid tokens, 0 for padding
            labels          : (T,)  next-tactic prediction labels (shifted)
            problem_id      : str   fully qualified theorem name
        """
        state_text = sample.get("state", "")
        tactic_text = sample.get("tactic", "")
        full_name = sample.get("full_name", "unknown")

        # ── Tokenize state (input context) ────────────────────────────────
        state_ids, state_mask = self.tokenizer.encode(
            state_text,
            add_special_tokens=True,
            max_length=self.max_length,
            pad_to_max=True,
        )

        # ── Tokenize tactic (prediction target) ───────────────────────────
        tactic_ids, _ = self.tokenizer.encode(
            tactic_text,
            add_special_tokens=True,
            max_length=None,
            pad_to_max=False,
        )

        # Pad / truncate tactic tokens to max_length
        T = tactic_ids.size(0)
        if T > self.max_length:
            tactic_ids = tactic_ids[: self.max_length]
        elif T < self.max_length:
            pad_len = self.max_length - T
            tactic_ids = torch.cat([
                tactic_ids,
                torch.full((pad_len,), self.pad_token_id, dtype=torch.long),
            ])

        # ── Labels (next-tactic prediction, shifted right) ────────────────
        labels = tactic_ids.clone()
        if labels.size(0) > 1:
            labels[:-1] = tactic_ids[1:]
        labels[-1] = self.pad_token_id  # last position has no target

        return {
            "theorem_tokens": state_ids,       # (L,)  input proof state
            "tactic_tokens": tactic_ids,        # (T,)  target tactic
            "attention_mask": state_mask,       # (L,)  valid token mask
            "labels": labels,                   # (T,)  next-tactic labels
            "problem_id": full_name,            # str   theorem identifier
        }

    def __repr__(self) -> str:
        return (
            f"LeandojoDataset(split={self.split!r}, "
            f"samples={len(self)}, "
            f"max_length={self.max_length}, "
            f"vocab_size={self.vocab_size})"
        )


# ── Pre-tokenized Leandojo dataset ──────────────────────────────────────────


class PreTokenizedLeandojo(Dataset):
    """Pre-tokenized Leandojo dataset loaded from a ``.pt`` cache file.

    Wraps a pre-computed tensor archive produced by the pre-tokenization
    script (``scripts/pre_tokenize_leandojo.py`` or equivalent) so that
    training can start instantly without re-tokenizing at every epoch.

    Cache format (saved via ``torch.save``)::

        {
            'input_ids':      LongTensor[N, L],
            'attention_mask': LongTensor[N, L],
            'labels':         LongTensor[N, L],
        }

    Usage::

        from data import PreTokenizedLeandojo

        ds = PreTokenizedLeandojo()
        loader = DataLoader(ds, batch_size=32, shuffle=True)
        batch = next(iter(loader))
        # batch['input_ids'].shape == (32, 256)
    """

    def __init__(
        self,
        path: str = "data/leandojo_10k.pt",
        max_samples: Optional[int] = None,
    ):
        """Load a pre-tokenized Leandojo cache.

        Args:
            path: Path to the ``.pt`` cache file.
            max_samples: If set, truncate to the first ``max_samples``
                records (useful for quick smoke-tests).
        """
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"PreTokenizedLeandojo cache not found at {path}. "
                f"Run scripts/pre_tokenize_leandojo.py first."
            )

        logger.info("Loading pre-tokenized Leandojo from %s...", path)
        data = torch.load(path, map_location="cpu", weights_only=True)

        self.input_ids = data["input_ids"]          # (N, L)
        self.attention_mask = data["attention_mask"]  # (N, L)
        self.labels = data["labels"]                # (N, L)

        if max_samples is not None:
            self.input_ids = self.input_ids[:max_samples]
            self.attention_mask = self.attention_mask[:max_samples]
            self.labels = self.labels[:max_samples]

        self._num_samples = self.input_ids.size(0)
        self._seq_length = self.input_ids.size(1)
        logger.info(
            "Loaded %d samples, seq_length=%d",
            self._num_samples,
            self._seq_length,
        )

    def __len__(self) -> int:
        return self._num_samples

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.labels[idx],
        }

    @property
    def seq_length(self) -> int:
        """Fixed sequence length of every sample."""
        return self._seq_length

    def __repr__(self) -> str:
        return (
            f"PreTokenizedLeandojo(samples={self._num_samples}, "
            f"seq_length={self._seq_length})"
        )


# ── Utility: train BPE tokenizer from Leandojo corpus ─────────────────────


def train_leandojo_tokenizer(
    vocab_size: int = 8192,
    split: str = "train",
    max_samples: Optional[int] = None,
    output_path: str = "data/leandojo_tokenizer.json",
    cache_dir: Optional[str] = None,
) -> CTMProofTokenizer:
    """Train a BPE tokenizer on the Leandojo proof state + tactic corpus.

    Downloads the Leandojo dataset (first time only), extracts all
    state and tactic strings, and trains a HuggingFace ``tokenizers``
    BPE model.

    Args:
        vocab_size: Desired vocabulary size (default 8192).
        split: Which Leandojo split to train on (default ``"train"``).
        max_samples: Limit corpus to first N samples.
        output_path: Where to save the trained tokenizer JSON.
        cache_dir: HF datasets cache directory.

    Returns:
        A ``CTMProofTokenizer`` with the trained BPE model loaded.
    """
    import tempfile
    import os

    from datasets import load_dataset

    logger.info("Loading Leandojo corpus for BPE training...")
    hf_split = SPLIT_MAP.get(split, split)
    ds = load_dataset(
        LEANDOJO_DATASET,
        split=hf_split,
        cache_dir=cache_dir,
    )

    # Write corpus to a temporary text file (one sample per line)
    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".txt",
        encoding="utf-8",
        delete=False,
    ) as tmp:
        count = 0
        for item in ds:
            if max_samples is not None and count >= max_samples:
                break
            state = item.get("state", "")
            tactic = item.get("tactic", "")
            # Write state and tactic as separate lines so BPE learns both
            if state:
                tmp.write(state + "\n")
            if tactic:
                tmp.write(tactic + "\n")
            count += 1
        corpus_path = tmp.name

    logger.info("Corpus written to %s (%d samples)", corpus_path, count)
    logger.info("Training BPE tokenizer (vocab_size=%d)...", vocab_size)

    tok = CTMProofTokenizer()
    tok.train(corpus_path, vocab_size=vocab_size)

    # Save trained tokenizer
    tok.save(output_path)
    logger.info("Tokenizer saved to %s (vocab_size=%d)", output_path, tok.vocab_size)

    # Cleanup temp file
    os.unlink(corpus_path)

    return tok


__all__ = [
    "LeandojoDataset",
    "PreTokenizedLeandojo",
    "LEANDOJO_DATASET",
    "train_leandojo_tokenizer",
]
