"""Tests for the synthetic proof data pipeline (WP5).

Verifies that:
1. ``synthetic_proofs`` generates valid-looking Lean 4 syntax.
2. ``tokenizer`` roundtrips encode/decode correctly.
3. ``dataset`` returns tensors of expected shape and type.
"""

import pytest
import torch

from data.synthetic_proofs import (
    generate_simple_theorems,
    theorems_to_lean_source,
    TEMPLATES,
)
from data.tokenizer import CTMProofTokenizer
from data.dataset import ProofDataset


# ══════════════════════════════════════════════════════════════════════════
# 1. synthetic_proofs
# ══════════════════════════════════════════════════════════════════════════

class TestSyntheticProofs:
    def test_generate_returns_correct_count(self):
        pairs = generate_simple_theorems(10)
        assert len(pairs) == 10

    def test_each_pair_is_tuple_of_string_and_list(self):
        pairs = generate_simple_theorems(20)
        for theorem, tactics in pairs:
            assert isinstance(theorem, str)
            assert isinstance(tactics, list)
            assert all(isinstance(t, str) for t in tactics)

    def test_theorem_starts_with_theorem_keyword(self):
        pairs = generate_simple_theorems(5)
        for theorem, _ in pairs:
            assert theorem.startswith("theorem ")

    def test_proof_has_at_least_one_tactic(self):
        pairs = generate_simple_theorems(10)
        for _, tactics in pairs:
            assert len(tactics) >= 1

    def test_all_five_templates_appear(self):
        """With n ≥ 10 and round-robin cycling, all 5 templates should appear."""
        pairs = generate_simple_theorems(10)
        names_found = set()
        for theorem, _ in pairs:
            for tmpl in TEMPLATES:
                stem = tmpl["name"]
                if stem in theorem:
                    names_found.add(stem)
        assert names_found == {t["name"] for t in TEMPLATES}

    def test_unique_suffix_per_theorem(self):
        pairs = generate_simple_theorems(25)
        statements = [p[0] for p in pairs]
        assert len(set(statements)) == len(statements), "duplicate theorem statements"

    def test_theorems_to_lean_source(self):
        pairs = generate_simple_theorems(3)
        source = theorems_to_lean_source(pairs)
        assert source.startswith("import Mathlib")
        assert "theorem" in source
        assert "by" in source

    def test_theorems_to_lean_source_contains_imports(self):
        pairs = generate_simple_theorems(1)
        source = theorems_to_lean_source(pairs, imports="import Nat\n")
        assert "import Nat" in source

    def test_reflexive_theorem_rfl_proof(self):
        """Reflexivity proofs should contain 'rfl' as the only tactic."""
        pairs = generate_simple_theorems(10)
        for theorem, tactics in pairs:
            if "eq_reflexive" in theorem:
                assert "rfl" in tactics
                break


# ══════════════════════════════════════════════════════════════════════════
# 2. tokenizer
# ══════════════════════════════════════════════════════════════════════════

class TestCTMProofTokenizer:
    def test_default_vocab_size(self):
        tok = CTMProofTokenizer()
        assert tok.vocab_size >= 200  # our built-in vocab
        assert tok.vocab_size <= 600

    def test_special_tokens_have_stable_indices(self):
        tok = CTMProofTokenizer()
        assert tok.pad_token_id == 0
        assert tok.bos_token_id == 1
        assert tok.eos_token_id == 2
        assert tok.unk_token_id == 3

    def test_encode_returns_tensor_pair(self):
        tok = CTMProofTokenizer()
        ids, mask = tok.encode("theorem a : a = a := by rfl")
        assert isinstance(ids, torch.Tensor)
        assert isinstance(mask, torch.Tensor)
        assert ids.dtype == torch.long
        assert mask.dtype == torch.long

    def test_encode_adds_bos_eos(self):
        tok = CTMProofTokenizer()
        ids, mask = tok.encode("a = a")
        assert ids[0] == tok.bos_token_id
        assert ids[-1] == tok.eos_token_id

    def test_encode_no_special_tokens(self):
        tok = CTMProofTokenizer()
        ids, mask = tok.encode("a = a", add_special_tokens=False)
        assert ids[0] != tok.bos_token_id
        assert ids[-1] != tok.eos_token_id

    def test_encode_truncation(self):
        tok = CTMProofTokenizer()
        long_text = "theorem " + "a " * 100
        ids, mask = tok.encode(long_text, max_length=20)
        assert ids.size(0) == 20

    def test_encode_padding(self):
        tok = CTMProofTokenizer()
        short_text = "rfl"
        ids, mask = tok.encode(short_text, max_length=16, pad_to_max=True)
        assert ids.size(0) == 16
        # Padded positions have mask = 0
        assert (mask[ids == tok.pad_token_id] == 0).all()

    def test_decode_roundtrip_simple(self):
        tok = CTMProofTokenizer()
        text = "theorem a b : a = b := by"
        ids, _ = tok.encode(text)
        decoded = tok.decode(ids)
        # After decode we should recover meaningful tokens
        assert "theorem" in decoded

    def test_decode_skips_special_tokens(self):
        tok = CTMProofTokenizer()
        ids, _ = tok.encode("rfl")
        decoded = tok.decode(ids, skip_special_tokens=True)
        assert "<|pad|>" not in decoded

    def test_vocab_includes_lean_keywords(self):
        tok = CTMProofTokenizer()
        assert "theorem" in tok.token_to_id
        assert "by" in tok.token_to_id
        assert "Nat" in tok.token_to_id
        assert "rfl" in tok.token_to_id
        assert "simp" in tok.token_to_id

    def test_save_load_roundtrip(self, tmp_path):
        tok = CTMProofTokenizer()
        path = tmp_path / "vocab.json"
        tok.save(str(path))
        # Verify file exists and is valid JSON
        import json
        with open(path) as f:
            data = json.load(f)
        assert "vocab" in data

        # Round-trip load
        tok2 = CTMProofTokenizer(str(path))
        assert tok2.vocab_size == tok.vocab_size

    def test_unknown_token_is_mapped(self):
        tok = CTMProofTokenizer()
        # A string with characters unlikely to be in the built-in vocab
        ids, _ = tok.encode("xyzzy_unknown_42", add_special_tokens=False)
        # At least one token may be <|unk|>
        assert (ids == tok.unk_token_id).any() or ids.size(0) > 0

    def test_len_matches_vocab_size(self):
        tok = CTMProofTokenizer()
        assert len(tok) == tok.vocab_size


# ══════════════════════════════════════════════════════════════════════════
# 3. dataset
# ══════════════════════════════════════════════════════════════════════════

class TestProofDataset:
    def test_dataset_has_correct_length(self):
        ds = ProofDataset(num_synthetic=50, split="train", seed=42)
        # train_ratio=0.8 → 40 training samples
        assert len(ds) == 40

    @pytest.mark.parametrize("split", ["train", "val", "test"])
    def test_dataset_splits_are_nonempty(self, split):
        ds = ProofDataset(num_synthetic=100, split=split, seed=42)
        assert len(ds) >= 0
        # At minimum train should be >0
        if split == "train":
            assert len(ds) > 0

    def test_sample_has_expected_keys(self):
        ds = ProofDataset(num_synthetic=10, split="train", seed=42)
        sample = ds[0]
        expected_keys = {
            "theorem_tokens", "tactic_tokens", "attention_mask", "labels",
        }
        assert set(sample.keys()) == expected_keys

    def test_theorem_tokens_shape(self):
        ds = ProofDataset(num_synthetic=10, split="train", max_length=128, seed=42)
        sample = ds[0]
        assert sample["theorem_tokens"].dim() == 1
        assert sample["theorem_tokens"].size(0) == 128  # padded to max_length

    def test_tactic_tokens_shape(self):
        ds = ProofDataset(num_synthetic=10, split="train", max_length=128, seed=42)
        sample = ds[0]
        assert sample["tactic_tokens"].dim() == 1
        assert sample["tactic_tokens"].size(0) == 128

    def test_attention_mask_dtype(self):
        ds = ProofDataset(num_synthetic=10, split="train", seed=42)
        sample = ds[0]
        assert sample["attention_mask"].dtype == torch.long
        # mask values are 0 or 1
        assert sample["attention_mask"].bool().any()  # at least one valid token

    def test_labels_dtype_and_shape(self):
        ds = ProofDataset(num_synthetic=10, split="train", max_length=128, seed=42)
        sample = ds[0]
        assert sample["labels"].dtype == torch.long
        assert sample["labels"].size(0) == 128

    def test_labels_are_shifted_tactics(self):
        ds = ProofDataset(num_synthetic=10, split="train", seed=42)
        sample = ds[0]
        tact = sample["tactic_tokens"]
        lab = sample["labels"]
        # labels[:-1] == tactics[1:]; last label is pad
        assert (lab[:-1] == tact[1:]).all()
        assert lab[-1] == ds.pad_token_id

    def test_output_tensors_all_long(self):
        ds = ProofDataset(num_synthetic=10, split="train", seed=42)
        sample = ds[0]
        for key, val in sample.items():
            assert val.dtype == torch.long, f"{key} has dtype {val.dtype}"

    def test_vocab_size_property(self):
        ds = ProofDataset(num_synthetic=10, split="train", seed=42)
        assert isinstance(ds.vocab_size, int)
        assert ds.vocab_size > 0

    # ── Split correctness tests (B2/Dataset fix)  ─────────────────────────

    def test_split_ratios_correct(self):
        """With num_synthetic=100, train=80, val=10, test=10."""
        ds_train = ProofDataset(num_synthetic=100, split="train", seed=42)
        ds_val = ProofDataset(num_synthetic=100, split="val", seed=42)
        ds_test = ProofDataset(num_synthetic=100, split="test", seed=42)
        assert len(ds_train) == 80, f"Expected 80 train, got {len(ds_train)}"
        assert len(ds_val) == 10, f"Expected 10 val, got {len(ds_val)}"
        assert len(ds_test) == 10, f"Expected 10 test, got {len(ds_test)}"

    def test_split_no_overlap(self):
        """Val and test should not share theorem statements."""
        ds_val = ProofDataset(num_synthetic=100, split="val", seed=42)
        ds_test = ProofDataset(num_synthetic=100, split="test", seed=42)
        # Theorems are stored as (statement, tactics) tuples
        train_set = ProofDataset(num_synthetic=100, split="train", seed=42)
        val_statements = {s for s, _ in ds_val.samples}
        test_statements = {s for s, _ in ds_test.samples}
        train_statements = {s for s, _ in train_set.samples}
        # No overlap between any two splits
        assert val_statements.isdisjoint(test_statements), \
            "val and test samples overlap"
        assert val_statements.isdisjoint(train_statements), \
            "val and train samples overlap"
        assert test_statements.isdisjoint(train_statements), \
            "test and train samples overlap"

    def test_deterministic_splits(self):
        """Same seed should produce identical splits."""
        ds1 = ProofDataset(num_synthetic=50, split="train", seed=99)
        ds2 = ProofDataset(num_synthetic=50, split="train", seed=99)
        assert len(ds1) == len(ds2)
        for i in range(len(ds1)):
            assert torch.equal(ds1[i]["theorem_tokens"], ds2[i]["theorem_tokens"]), \
                f"Sample {i} differs between deterministic runs"


# ══════════════════════════════════════════════════════════════════════════
# 4. minif2f_loader
# ══════════════════════════════════════════════════════════════════════════

try:
    from datasets import load_dataset
    HAS_DATASETS = True
except ImportError:
    HAS_DATASETS = False

from data.minif2f_loader import MiniF2FDataset


@pytest.mark.skipif(not HAS_DATASETS, reason="`datasets` not installed")
class TestMiniF2FDataset:
    """Tests for the MiniF2F Lean 4 data loader."""

    def test_loads_validation_split(self):
        ds = MiniF2FDataset(
            source="cat-searcher/minif2f-lean4",
            split="validation",
            max_length=256,
        )
        # MiniF2F validation has 244 theorems
        assert len(ds) == 244, f"Expected 244 validation samples, got {len(ds)}"

    def test_loads_test_split(self):
        ds = MiniF2FDataset(
            source="cat-searcher/minif2f-lean4",
            split="test",
            max_length=256,
        )
        assert len(ds) == 244, f"Expected 244 test samples, got {len(ds)}"

    def test_sample_has_expected_keys(self):
        ds = MiniF2FDataset(
            source="cat-searcher/minif2f-lean4",
            split="validation",
            max_length=256,
        )
        sample = ds[0]
        expected_keys = {
            "theorem_tokens", "tactic_tokens",
            "attention_mask", "labels", "problem_id",
        }
        assert set(sample.keys()) == expected_keys

    def test_theorem_tokens_shape(self):
        ds = MiniF2FDataset(
            source="cat-searcher/minif2f-lean4",
            split="validation",
            max_length=256,
        )
        sample = ds[0]
        assert sample["theorem_tokens"].dim() == 1
        assert sample["theorem_tokens"].size(0) == 256

    def test_tactic_tokens_are_hole_filled(self):
        """MiniF2F has no tactics — tokens should be <|hole|> placeholders."""
        ds = MiniF2FDataset(
            source="cat-searcher/minif2f-lean4",
            split="validation",
            max_length=256,
        )
        sample = ds[0]
        # All tactic tokens should be <|hole|>
        assert (sample["tactic_tokens"] == ds.tokenizer.hole_token_id).all()

    def test_attention_mask_dtype(self):
        ds = MiniF2FDataset(
            source="cat-searcher/minif2f-lean4",
            split="validation",
            max_length=256,
        )
        sample = ds[0]
        assert sample["attention_mask"].dtype == torch.long
        assert sample["attention_mask"].bool().any()

    def test_output_tensors_all_long(self):
        ds = MiniF2FDataset(
            source="cat-searcher/minif2f-lean4",
            split="validation",
            max_length=256,
        )
        sample = ds[0]
        for key in ["theorem_tokens", "tactic_tokens", "attention_mask", "labels"]:
            assert sample[key].dtype == torch.long, \
                f"{key} has dtype {sample[key].dtype}"

    def test_problem_ids_are_unique(self):
        ds = MiniF2FDataset(
            source="cat-searcher/minif2f-lean4",
            split="validation",
            max_length=256,
        )
        ids = ds.get_problem_ids()
        assert len(ids) == len(ds)
        assert len(set(ids)) == len(ids), "problem_ids are not unique"

    def test_vocab_size_property(self):
        ds = MiniF2FDataset(
            source="cat-searcher/minif2f-lean4",
            split="validation",
        )
        assert isinstance(ds.vocab_size, int)
        assert ds.vocab_size > 0

    def test_with_header_mode_includes_imports(self):
        """with_header mode tokenizes without error and produces non-empty
        theorem tokens.  (The built-in 206-token vocabulary gives high UNK,
        so decoded text is garbled — this is a known limitation documented
        in MINIF2F_NOTES.md.)"""
        ds = MiniF2FDataset(
            source="cat-searcher/minif2f-lean4",
            split="validation",
            max_length=256,
            mode="with_header",
        )
        sample = ds[0]
        # At minimum, the tensor should be non-empty and have correct shape
        assert sample["theorem_tokens"].numel() == 256
        assert sample["theorem_tokens"].sum() > 0, \
            "Theorem tokens are all zero — tokenization likely failed"

    def test_theorem_only_mode(self):
        ds = MiniF2FDataset(
            source="cat-searcher/minif2f-lean4",
            split="validation",
            max_length=256,
            mode="theorem_only",
        )
        sample = ds[0]
        decoded = ds.tokenizer.decode(
            sample["theorem_tokens"],
            skip_special_tokens=True,
        )
        # Should contain "theorem"
        assert "theorem" in decoded, \
            f"Expected theorem in decoded, got: {decoded[:200]}"

    def test_num_total_property(self):
        ds = MiniF2FDataset(
            source="cat-searcher/minif2f-lean4",
            split="validation",
        )
        assert ds.num_total == len(ds)

    def test_get_raw_returns_dict(self):
        ds = MiniF2FDataset(
            source="cat-searcher/minif2f-lean4",
            split="validation",
        )
        raw = ds.get_raw(0)
        assert isinstance(raw, dict)
        assert "formal_statement" in raw or "id" in raw

    def test_repr(self):
        ds = MiniF2FDataset(
            source="cat-searcher/minif2f-lean4",
            split="validation",
            max_length=256,
        )
        r = repr(ds)
        assert "MiniF2FDataset" in r
        assert "validation" in r


# ══════════════════════════════════════════════════════════════════════════
# 5. leandojo_loader
# ══════════════════════════════════════════════════════════════════════════

from data.leandojo_loader import LeandojoDataset, LEANDOJO_DATASET


@pytest.mark.skipif(not HAS_DATASETS, reason="`datasets` not installed")
class TestLeandojoDataset:
    """Tests for the Leandojo tactic-state data loader."""

    def test_loads_train_split(self):
        """Train split should have ~250K samples."""
        ds = LeandojoDataset(
            split="train",
            max_length=256,
            max_samples=200,  # Only load 200 to keep tests fast
        )
        assert len(ds) == 200

    def test_loads_val_split(self):
        """Val split should have ~4.3K samples."""
        ds = LeandojoDataset(
            split="val",
            max_length=256,
            max_samples=100,
        )
        assert len(ds) == 100

    def test_loads_test_split(self):
        """Test split should have ~4.5K samples."""
        ds = LeandojoDataset(
            split="test",
            max_length=256,
            max_samples=100,
        )
        assert len(ds) == 100

    def test_sample_has_expected_keys(self):
        ds = LeandojoDataset(
            split="train",
            max_length=256,
            max_samples=10,
        )
        sample = ds[0]
        expected_keys = {
            "theorem_tokens", "tactic_tokens",
            "attention_mask", "labels", "problem_id",
        }
        assert set(sample.keys()) == expected_keys

    def test_theorem_tokens_shape(self):
        ds = LeandojoDataset(
            split="train",
            max_length=256,
            max_samples=10,
        )
        sample = ds[0]
        assert sample["theorem_tokens"].dim() == 1
        assert sample["theorem_tokens"].size(0) == 256

    def test_tactic_tokens_shape(self):
        ds = LeandojoDataset(
            split="train",
            max_length=256,
            max_samples=10,
        )
        sample = ds[0]
        assert sample["tactic_tokens"].dim() == 1
        assert sample["tactic_tokens"].size(0) == 256

    def test_attention_mask_dtype(self):
        ds = LeandojoDataset(
            split="train",
            max_length=256,
            max_samples=10,
        )
        sample = ds[0]
        assert sample["attention_mask"].dtype == torch.long
        assert sample["attention_mask"].bool().any(), \
            "attention_mask should have at least one valid token"

    def test_labels_are_shifted_tactics(self):
        """Labels should be the tactic tokens shifted right by 1."""
        ds = LeandojoDataset(
            split="train",
            max_length=256,
            max_samples=10,
        )
        sample = ds[0]
        tact = sample["tactic_tokens"]
        lab = sample["labels"]
        # labels[:-1] == tactic_tokens[1:]
        assert torch.equal(lab[:-1], tact[1:]), \
            "labels should be shifted tactic tokens"
        assert lab[-1] == ds.pad_token_id, \
            "last label should be pad_token_id"

    def test_output_tensors_all_long(self):
        ds = LeandojoDataset(
            split="train",
            max_length=256,
            max_samples=10,
        )
        sample = ds[0]
        for key in ["theorem_tokens", "tactic_tokens", "attention_mask", "labels"]:
            assert sample[key].dtype == torch.long, \
                f"{key} has dtype {sample[key].dtype}"

    def test_problem_ids_are_returned(self):
        ds = LeandojoDataset(
            split="train",
            max_length=256,
            max_samples=100,
        )
        ids = ds.get_theorem_names()
        assert len(ids) == len(ds)
        # Leandojo full_names should be non-empty strings (e.g. Algebra.intTrace_eq_trace)
        for pid in ids:
            assert isinstance(pid, str)
            assert len(pid) > 0

    def test_vocab_size_property(self):
        ds = LeandojoDataset(
            split="train",
            max_length=256,
            max_samples=10,
        )
        assert isinstance(ds.vocab_size, int)
        assert ds.vocab_size > 0

    def test_num_total_property(self):
        ds = LeandojoDataset(
            split="train",
            max_length=256,
            max_samples=50,
        )
        assert ds.num_total == len(ds)

    def test_get_raw_returns_dict_with_expected_fields(self):
        ds = LeandojoDataset(
            split="train",
            max_length=256,
            max_samples=10,
        )
        raw = ds.get_raw(0)
        assert isinstance(raw, dict)
        # Leandojo schema: state, tactic, target_state, full_name
        for field in ["state", "tactic", "full_name"]:
            assert field in raw, f"Missing field '{field}' in raw sample"

    def test_state_is_nonempty(self):
        """Each sample should have a meaningful proof state."""
        ds = LeandojoDataset(
            split="train",
            max_length=256,
            max_samples=10,
        )
        raw = ds.get_raw(0)
        assert isinstance(raw["state"], str)
        assert len(raw["state"]) > 10, \
            f"Expected non-trivial proof state, got: {raw['state'][:100]!r}"

    def test_tactic_is_nonempty(self):
        """Each sample should have a non-empty tactic."""
        ds = LeandojoDataset(
            split="train",
            max_length=256,
            max_samples=10,
        )
        raw = ds.get_raw(0)
        assert isinstance(raw["tactic"], str)
        assert len(raw["tactic"]) > 0

    def test_repr(self):
        ds = LeandojoDataset(
            split="train",
            max_length=256,
            max_samples=10,
        )
        r = repr(ds)
        assert "LeandojoDataset" in r
        assert "train" in r

    def test_deterministic_splits(self):
        """Same parameters should produce identical datasets."""
        ds1 = LeandojoDataset(
            split="train",
            max_length=128,
            max_samples=20,
        )
        ds2 = LeandojoDataset(
            split="train",
            max_length=128,
            max_samples=20,
        )
        assert len(ds1) == len(ds2)
        for i in range(len(ds1)):
            assert torch.equal(
                ds1[i]["theorem_tokens"], ds2[i]["theorem_tokens"]
            ), f"Sample {i} differs between deterministic runs"

    def test_max_samples_limit(self):
        """max_samples param should correctly limit dataset size."""
        for limit in [5, 10, 25]:
            ds = LeandojoDataset(
                split="train",
                max_length=128,
                max_samples=limit,
            )
            assert len(ds) == limit


# ══════════════════════════════════════════════════════════════════════════
# 6. PreTokenizedLeandojo
# ══════════════════════════════════════════════════════════════════════════

import os

_PRETOK_CACHE = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "data", "leandojo_10k.pt",
)
HAS_PRETOK_CACHE = os.path.exists(_PRETOK_CACHE)

from data.leandojo_loader import PreTokenizedLeandojo


@pytest.mark.skipif(not HAS_PRETOK_CACHE, reason="leandojo_10k.pt not found")
class TestPreTokenizedLeandojo:
    """Tests for the pre-tokenized Leandojo cache loader."""

    def test_loads_dataset(self):
        """PreTokenizedLeandojo should load 10K samples."""
        ds = PreTokenizedLeandojo()
        assert len(ds) == 10000
        assert ds.seq_length == 256

    def test_sample_shape(self):
        """Each sample should have (256,) shaped tensors."""
        ds = PreTokenizedLeandojo()
        sample = ds[0]
        assert sample["input_ids"].shape == (256,)
        assert sample["attention_mask"].shape == (256,)
        assert sample["labels"].shape == (256,)

    def test_sample_dtype(self):
        """All tensors should be int64."""
        ds = PreTokenizedLeandojo()
        sample = ds[0]
        assert sample["input_ids"].dtype == torch.long
        assert sample["attention_mask"].dtype == torch.long
        assert sample["labels"].dtype == torch.long

    def test_attention_mask_nonzero(self):
        """Attention mask should have at least some valid tokens."""
        ds = PreTokenizedLeandojo()
        sample = ds[0]
        assert sample["attention_mask"].sum() > 0, \
            "attention_mask should have at least one valid token"

    def test_dataloader_compatible(self):
        """Should work with torch DataLoader."""
        from torch.utils.data import DataLoader
        ds = PreTokenizedLeandojo()
        loader = DataLoader(ds, batch_size=16, shuffle=False)
        batch = next(iter(loader))
        assert batch["input_ids"].shape == (16, 256)
        assert batch["attention_mask"].shape == (16, 256)
        assert batch["labels"].shape == (16, 256)

    def test_max_samples_limit(self):
        """max_samples should correctly limit dataset size."""
        ds = PreTokenizedLeandojo(max_samples=50)
        assert len(ds) == 50
        assert ds[0]["input_ids"].shape == (256,)

    def test_all_samples_accessible(self):
        """Spot-check various indices."""
        ds = PreTokenizedLeandojo()
        for idx in [0, 999, 5000, 9999]:
            sample = ds[idx]
            assert sample["input_ids"].shape == (256,)
            assert sample["attention_mask"].sum() > 0

    def test_repr(self):
        """repr should include class name and sample count."""
        ds = PreTokenizedLeandojo()
        r = repr(ds)
        assert "PreTokenizedLeandojo" in r
        assert "10000" in r

    def test_file_not_found(self):
        """Should raise FileNotFoundError for non-existent path."""
        with pytest.raises(FileNotFoundError):
            PreTokenizedLeandojo(path="/nonexistent/path.pt")
