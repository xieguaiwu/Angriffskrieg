"""Lean 4 tokenizer for the CTM Prover.

Provides a BPE-based tokenizer backed by HuggingFace ``tokenizers``.
If no trained BPE model is available, falls back to a built-in vocabulary
(~530 tokens) covering Lean 4 keywords, common tactics, core identifiers,
and special tokens so that the pipeline is usable out of the box.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

import torch


# ── Built-in vocabulary  ──────────────────────────────────────────────────

# Special tokens (must be first for stable indices)
SPECIALS: List[str] = [
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|unk|>",
    "<|hole|>",
    "<|begin|>",
    "<|end|>",
]

# Lean 4 keywords  (source: Lean.Parser syntax)
KEYWORDS: List[str] = [
    "theorem",
    "lemma",
    "def",
    "example",
    "axiom",
    "opaque",
    "have",
    "show",
    "let",
    "where",
    "by",
    ":=",
    ":",
    "->",
    "→",
    "<-",
    "←",
    "forall",
    "∀",
    "exists",
    "∃",
    "/\\",
    "∧",
    "\\/",
    "∨",
    "not",
    "¬",
    "<->",
    "↔",
    "true",
    "false",
    "match",
    "with",
    "|",
    "fun",
    "=>",
    "=>",
    "in",
    "do",
    "if",
    "then",
    "else",
    "return",
    "calc",
    "sorry",
    "admit",
    "exact",
    "refine",
    "apply",
    "intro",
    "intros",
    "rename",
    "clear",
    "revert",
    "generalize",
    "subst",
    "cases",
    "induction",
    "injection",
    "contradiction",
    "exfalso",
    "constructor",
    "split",
    "left",
    "right",
    "case",
    "next",
    "simp",
    "rw",
    "rewrite",
    "simpa",
    "dsimp",
    "omega",
    "nlinarith",
    "ring",
    "field_simp",
    "positivity",
    "aesop",
    "grind",
    "norm_num",
    "dec_trivial",
    "native_dec_trivial",
    "trivial",
    "assumption",
    "rfl",
    "by_contra",
    "by_cases",
    "omega",
    "arith",
    "unfold",
    "change",
    "simps",
    "abel",
    "group",
    "noncomm_ring",
    "polyrith",
    "positivity",
    "library_search",
    "exfalso",
    "apply",
    "refine",
    "exact",
    "have",
    "let",
    "set",
    "simpa",
    "calc",
    "all_goals",
    "any_goals",
    "focus",
    "first",
    "repeat",
    "try",
    "done",
]

# Common identifiers and type names
IDENTIFIERS: List[str] = [
    "Nat",
    "ℕ",
    "Int",
    "ℤ",
    "Rat",
    "ℚ",
    "Real",
    "ℝ",
    "Complex",
    "ℂ",
    "Bool",
    "True",
    "False",
    "Eq",
    "HEq",
    "List",
    "Array",
    "Option",
    "Sum",
    "Prod",
    "Sigma",
    "Subtype",
    "Fin",
    "Set",
    "Type",
    "Prop",
    "Sort",
    "Unit",
    "Empty",
    "PEmpty",
    "a",
    "b",
    "c",
    "n",
    "m",
    "x",
    "y",
    "z",
    "h",
    "h1",
    "h2",
    "h0",
    "ih",
    "zero",
    "succ",
]

# Common operators and symbols
OPERATORS: List[str] = [
    "+",
    "-",
    "*",
    "/",
    "^",
    "=",
    "≠",
    "<",
    ">",
    "≤",
    "≥",
    "⊕",
    "⊗",
    "∘",
    "∑",
    "∏",
    "·",
    ".",
    ",",
    ";",
    "(",
    ")",
    "{",
    "}",
    "[",
    "]",
    "⟨",
    "⟩",
    "⦃",
    "⦄",
    "❴",
    "❵",
    "_",
    "?",
    "'",
    "\"",
    "@",
    "#",
    "$",
    "%",
    "&",
]

# Digits 0-9 and a few common decimal strings
DIGITS: List[str] = [str(i) for i in range(10)] + ["0", "1", "2"]

# ── Tokenizer class  ──────────────────────────────────────────────────────

class CTMProofTokenizer:
    """BPE tokenizer for Lean 4 theorem proving.

    Works in two modes:

    1. **Built-in vocabulary** (default) — a static ~530-token vocabulary
       covering Lean 4 keywords, tactics, and common identifiers.
       Sufficient for synthetic proofs out of the box.

    2. **BPE from file** — load a HuggingFace ``tokenizers`` BPE model
       trained on the mathlib4 corpus for full-dataset workloads.

    Special tokens
    --------------
    <|pad|>  — padding (index 0)
    <|bos|>  — beginning of sequence (index 1)
    <|eos|>  — end of sequence (index 2)
    <|unk|>  — unknown / out-of-vocabulary (index 3)
    <|hole|> — proof hole / ``sorry`` placeholder
    <|begin|> / <|end|> — block delimiters
    """

    def __init__(self, vocab_path: Optional[str] = None):
        self._hf_tokenizer = None
        if vocab_path is not None and os.path.exists(vocab_path):
            if self._is_bpe_format(vocab_path):
                self._load_bpe(vocab_path)
            else:
                self._load_json_vocab(vocab_path)
        else:
            self._build_builtin_vocab()

        self.pad_token_id: int = self.token_to_id["<|pad|>"]
        self.bos_token_id: int = self.token_to_id["<|bos|>"]
        self.eos_token_id: int = self.token_to_id["<|eos|>"]
        self.unk_token_id: int = self.token_to_id["<|unk|>"]
        self.hole_token_id: int = self.token_to_id["<|hole|>"]

    @staticmethod
    def _is_bpe_format(path: str) -> bool:
        """Detect whether a tokenizer JSON file is HuggingFace BPE format.

        Reads up to 64 KB to reliably detect nested ``"model"`` / ``"type"``
        keys that may appear beyond the first 1KB (e.g. after ``added_tokens``).
        """
        try:
            with open(path, "r", encoding="utf-8") as _f:
                content = _f.read(65536)  # 64 KB
            return '"type":"BPE"' in content or '"type": "BPE"' in content
        except (OSError, UnicodeDecodeError):
            return False

    # ── Vocabulary construction  ───────────────────────────────────────────

    def _build_builtin_vocab(self) -> None:
        """Build the static ~530-token vocabulary."""
        all_tokens: List[str] = []
        all_tokens.extend(SPECIALS)          # 7
        all_tokens.extend(KEYWORDS)           # ~115
        all_tokens.extend(IDENTIFIERS)        # ~50
        all_tokens.extend(OPERATORS)          # ~45
        all_tokens.extend(DIGITS)             # ~13

        # Deduplicate while preserving order
        seen: set = set()
        deduped: List[str] = []
        for t in all_tokens:
            if t not in seen:
                seen.add(t)
                deduped.append(t)
        self._tokens = deduped

        self.token_to_id: Dict[str, int] = {t: i for i, t in enumerate(self._tokens)}
        self.id_to_token: Dict[int, str] = {i: t for t, i in self.token_to_id.items()}
        self.vocab_size: int = len(self._tokens)

    def _load_bpe(self, path: str) -> None:
        """Load a HuggingFace ``tokenizers`` BPE model from a JSON file."""
        from tokenizers import Tokenizer as HFTokenizer

        self._hf_tokenizer = HFTokenizer.from_file(path)
        self.vocab_size = self._hf_tokenizer.get_vocab_size()

        # Build lookup tables
        self.token_to_id = {}
        self.id_to_token = {}
        for token, idx in self._hf_tokenizer.get_vocab().items():
            self.token_to_id[token] = idx
            self.id_to_token[idx] = token

    # ── Train BPE on a corpus  ─────────────────────────────────────────────

    def train(
        self,
        corpus_path: str,
        vocab_size: int = 8192,
        min_frequency: int = 2,
    ) -> None:
        """Train a BPE tokenizer from a corpus of ``.lean`` files or text.

        After training the internal tokenizer is replaced with the BPE model.
        Use :meth:`save` to persist the result.

        Args:
            corpus_path: Path to a text file (one sample per line, or raw text).
            vocab_size: Desired vocabulary size.
            min_frequency: Minimum token frequency for inclusion.
        """
        from tokenizers import (
            Tokenizer as HFTokenizer,
            models,
            pre_tokenizers,
            trainers,
        )

        tok = HFTokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)

        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            special_tokens=list(SPECIALS),
            min_frequency=min_frequency,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )

        tok.train([corpus_path], trainer)
        self._hf_tokenizer = tok
        self.vocab_size = tok.get_vocab_size()

        self.token_to_id = {}
        self.id_to_token = {}
        for token, idx in tok.get_vocab().items():
            self.token_to_id[token] = idx
            self.id_to_token[idx] = token

    def train_from_texts(
        self,
        texts: List[str],
        vocab_size: int = 8192,
        min_frequency: int = 2,
    ) -> None:
        """Train a BPE tokenizer from an in-memory list of text strings.

        Writes texts to a temporary file and delegates to :meth:`train`.
        Useful for training on Leandojo or other programmatic data without
        writing intermediate files.

        Args:
            texts: List of text strings to train on.
            vocab_size: Desired vocabulary size.
            min_frequency: Minimum token frequency for inclusion.
        """
        import tempfile
        import os

        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".txt",
            encoding="utf-8",
            delete=False,
        ) as tmp:
            for text in texts:
                if text:
                    tmp.write(text + "\n")
            corpus_path = tmp.name

        try:
            self.train(corpus_path, vocab_size=vocab_size, min_frequency=min_frequency)
        finally:
            os.unlink(corpus_path)

    # ── Encoding / Decoding  ───────────────────────────────────────────────

    def encode(
        self,
        text: str,
        add_special_tokens: bool = True,
        max_length: Optional[int] = None,
        pad_to_max: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode a Lean 4 source string into token IDs and attention mask.

        Args:
            text: Lean 4 source string to tokenize.
            add_special_tokens: If True, prepend ``<|bos|>`` and append
                ``<|eos|>``.
            max_length: Truncate to this many tokens.
            pad_to_max: If True *and* ``max_length`` is set, pad to
                ``max_length`` with ``<|pad|>`` tokens.

        Returns:
            ``(token_ids, attention_mask)`` where both are 1-D ``LongTensor``.
        """
        if self._hf_tokenizer is not None:
            return self._encode_bpe(text, add_special_tokens, max_length, pad_to_max)
        return self._encode_lookup(text, add_special_tokens, max_length, pad_to_max)

    def _encode_lookup(
        self,
        text: str,
        add_special_tokens: bool,
        max_length: Optional[int],
        pad_to_max: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Character/word-level encoding using the built-in vocabulary."""
        tokens: List[int] = []
        # Simple whitespace + parenthesis splitting
        # Lean source: split on whitespace and keep individual symbols
        for word in text.split():
            # Further split around parentheses, brackets, commas, colons
            _split_and_append(word, tokens, self.token_to_id, self.unk_token_id)

        ids: List[int] = []
        if add_special_tokens:
            ids.append(self.bos_token_id)
        ids.extend(tokens)
        if add_special_tokens:
            ids.append(self.eos_token_id)

        if max_length is not None and len(ids) > max_length:
            if add_special_tokens:
                # Keep bos/eos, truncate middle
                ids = [ids[0]] + ids[1:-1][: max_length - 2] + [ids[-1]]
            else:
                ids = ids[:max_length]

        mask = [1] * len(ids)

        if pad_to_max and max_length is not None:
            pad_len = max_length - len(ids)
            if pad_len > 0:
                ids.extend([self.pad_token_id] * pad_len)
                mask.extend([0] * pad_len)

        return torch.tensor(ids, dtype=torch.long), torch.tensor(mask, dtype=torch.long)

    def _encode_bpe(
        self,
        text: str,
        add_special_tokens: bool,
        max_length: Optional[int],
        pad_to_max: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode using the HuggingFace BPE tokenizer."""
        encoded = self._hf_tokenizer.encode(text)
        ids: List[int] = encoded.ids
        if add_special_tokens:
            ids = [self.bos_token_id] + ids + [self.eos_token_id]
        mask = [1] * len(ids)

        if max_length is not None and len(ids) > max_length:
            ids = ids[:max_length]
            mask = mask[:max_length]
        if pad_to_max and max_length is not None:
            pad_len = max_length - len(ids)
            if pad_len > 0:
                ids.extend([self.pad_token_id] * pad_len)
                mask.extend([0] * pad_len)

        return torch.tensor(ids, dtype=torch.long), torch.tensor(mask, dtype=torch.long)

    def decode(
        self,
        token_ids: torch.Tensor,
        skip_special_tokens: bool = True,
    ) -> str:
        """Decode a tensor of token IDs back into Lean 4 source text.

        Args:
            token_ids: 1-D ``LongTensor`` of token IDs.
            skip_special_tokens: If True, remove special tokens from output.

        Returns:
            Decoded string.
        """
        ids_list = token_ids.tolist()
        if skip_special_tokens:
            special_set = {
                self.pad_token_id,
                self.bos_token_id,
                self.eos_token_id,
                self.unk_token_id,
                self.hole_token_id,
            }
            ids_list = [i for i in ids_list if i not in special_set]

        if self._hf_tokenizer is not None:
            return self._hf_tokenizer.decode(ids_list)

        tokens = [self.id_to_token.get(i, "<|unk|>") for i in ids_list]
        return " ".join(tokens)

    def save(self, path: str) -> None:
        """Persist the tokenizer to a JSON file.

        For the built-in vocabulary this saves a JSON mapping.
        For BPE this delegates to HuggingFace ``tokenizers`` serialisation.
        """
        if self._hf_tokenizer is not None:
            self._hf_tokenizer.save(path)
        else:
            with open(path, "w") as f:
                json.dump(
                    {
                        "format": "builtin",
                        "vocab": self.token_to_id,
                        "special_tokens": SPECIALS,
                    },
                    f,
                    indent=2,
                )

    def _load_json_vocab(self, path: str) -> None:
        """Load from our built-in JSON format."""
        with open(path, "r") as f:
            data = json.load(f)
        self.token_to_id = data["vocab"]
        self.id_to_token = {int(i): t for t, i in self.token_to_id.items()}
        self.vocab_size = len(self.token_to_id)
        self._tokens = list(self.token_to_id.keys())

    def load(self, path: str) -> None:
        """Load a previously saved tokenizer (auto-detects format)."""
        if self._is_bpe_format(path):
            self._load_bpe(path)
        else:
            self._load_json_vocab(path)

    def __len__(self) -> int:
        return self.vocab_size

    def __repr__(self) -> str:
        return (
            f"CTMProofTokenizer(vocab_size={self.vocab_size}, "
            f"pad={self.pad_token_id}, bos={self.bos_token_id}, "
            f"eos={self.eos_token_id})"
        )


# ── Helper functions  ──────────────────────────────────────────────────────

def _split_and_append(
    word: str,
    out: List[int],
    vocab: Dict[str, int],
    unk_id: int,
) -> None:
    """Split a word into known substrings using a simple left-to-right match."""
    i = 0
    while i < len(word):
        # Try longest match first (max 20 chars)
        matched = False
        for end in range(min(i + 20, len(word)), i, -1):
            sub = word[i:end]
            if sub in vocab:
                out.append(vocab[sub])
                i = end
                matched = True
                break
        if not matched:
            out.append(unk_id)
            i += 1
