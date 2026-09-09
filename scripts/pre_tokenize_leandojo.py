#!/usr/bin/env python3
"""Pre-tokenize Leandojo samples and save as a compact ``.pt`` tensor archive.

Produces ``data/leandojo_10k.pt`` with stacked tensors:
    input_ids      : LongTensor[N, MAX_LENGTH]
    attention_mask : LongTensor[N, MAX_LENGTH]
    labels         : LongTensor[N, MAX_LENGTH]

Usage::

    python scripts/pre_tokenize_leandojo.py

Options (environment variables):
    LEANDOJO_MAX_SAMPLES  — number of samples to tokenize (default: 10000)
    LEANDOJO_MAX_LENGTH   — max token length (default: 256)
    LEANDOJO_BPE_PATH     — path to BPE tokenizer JSON (default: data/bpe_leandojo_8192.json)
    LEANDOJO_OUTPUT       — output path (default: data/leandojo_10k.pt)
"""

import os
import sys
import time

# Ensure project root is on sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ---- Config from environment ----
NUM_SAMPLES = int(os.environ.get("LEANDOJO_MAX_SAMPLES", "10000"))
MAX_LENGTH = int(os.environ.get("LEANDOJO_MAX_LENGTH", "256"))
BPE_PATH = os.environ.get(
    "LEANDOJO_BPE_PATH",
    os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "bpe_leandojo_8192.json"),
)
OUTPUT_PATH = os.environ.get(
    "LEANDOJO_OUTPUT",
    os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "leandojo_10k.pt"),
)

os.environ["HF_DATASETS_OFFLINE"] = "1"

from data.tokenizer import CTMProofTokenizer
from datasets import load_dataset
import torch


def main() -> None:
    print(f"=== Pre-tokenizing Leandojo {NUM_SAMPLES} samples ===")
    print(f"  MAX_LENGTH = {MAX_LENGTH}")
    print(f"  BPE_PATH   = {BPE_PATH}")
    print(f"  OUTPUT     = {OUTPUT_PATH}")

    # ---- Load tokenizer ----
    if not os.path.exists(BPE_PATH):
        sys.exit(f"BPE tokenizer not found at {BPE_PATH}. Train it first with "
                 f"train_leandojo_tokenizer().")
    tokenizer = CTMProofTokenizer(BPE_PATH)
    print(f"  Vocab size = {tokenizer.vocab_size}")

    # ---- Load dataset ----
    print("Loading Leandojo dataset from cache...")
    ds = load_dataset("cat-searcher/leandojo-benchmark-4-random", split="train")
    total_available = len(ds)
    num = min(NUM_SAMPLES, total_available)
    print(f"  Available: {total_available}, will tokenize: {num}")

    # ---- Tokenize ----
    input_ids_list = []
    attention_mask_list = []
    labels_list = []

    print(f"Tokenizing {num} samples...")
    start = time.time()
    for i in range(num):
        item = ds[i]
        state_text = item.get("state", "")
        tactic_text = item.get("tactic", "")

        # Input: proof state
        state_ids, state_mask = tokenizer.encode(
            state_text,
            add_special_tokens=True,
            max_length=MAX_LENGTH,
            pad_to_max=True,
        )

        # Target: tactic
        tactic_ids, _ = tokenizer.encode(
            tactic_text,
            add_special_tokens=True,
            max_length=None,
            pad_to_max=False,
        )

        # Pad / truncate tactic to MAX_LENGTH
        T = tactic_ids.size(0)
        if T > MAX_LENGTH:
            tactic_ids = tactic_ids[:MAX_LENGTH]
        elif T < MAX_LENGTH:
            pad_len = MAX_LENGTH - T
            tactic_ids = torch.cat([
                tactic_ids,
                torch.full((pad_len,), tokenizer.pad_token_id, dtype=torch.long),
            ])

        # Labels: shifted right for next-tactic prediction
        labels = tactic_ids.clone()
        if labels.size(0) > 1:
            labels[:-1] = tactic_ids[1:]
        labels[-1] = tokenizer.pad_token_id

        input_ids_list.append(state_ids)
        attention_mask_list.append(state_mask)
        labels_list.append(labels)

        if (i + 1) % 1000 == 0:
            elapsed = time.time() - start
            print(f"  Tokenized {i + 1}/{num} samples ({elapsed:.1f}s)")

    elapsed = time.time() - start
    rate = num / elapsed if elapsed > 0 else float("inf")
    print(f"Tokenization complete in {elapsed:.1f}s ({rate:.1f} samples/s)")

    # ---- Stack into tensor archive ----
    input_ids = torch.stack(input_ids_list)          # (N, MAX_LENGTH)
    attention_mask = torch.stack(attention_mask_list)  # (N, MAX_LENGTH)
    labels = torch.stack(labels_list)                # (N, MAX_LENGTH)

    print(f"\nTensor shapes:")
    print(f"  input_ids:      {input_ids.shape}  ({input_ids.dtype})")
    print(f"  attention_mask: {attention_mask.shape}  ({attention_mask.dtype})")
    print(f"  labels:         {labels.shape}  ({labels.dtype})")

    data = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }

    # Ensure output directory exists
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    torch.save(data, OUTPUT_PATH)
    file_size_mb = os.path.getsize(OUTPUT_PATH) / (1024 * 1024)
    print(f"\nSaved to {OUTPUT_PATH} ({file_size_mb:.1f} MB)")

    # ---- Verify ----
    print("Verifying...")
    loaded = torch.load(OUTPUT_PATH, map_location="cpu", weights_only=True)
    if not isinstance(loaded, dict):
        sys.exit(f"ERROR: loaded data is {type(loaded)}, expected dict")
    for key in ("input_ids", "attention_mask", "labels"):
        if key not in loaded:
            sys.exit(f"ERROR: missing key '{key}' in saved data")
        if loaded[key].shape != (num, MAX_LENGTH):
            sys.exit(f"ERROR: {key} shape {loaded[key].shape}, expected ({num}, {MAX_LENGTH})")
    print(f"  Verification OK: {loaded['input_ids'].shape}, {loaded['labels'].shape}")
    print("\n=== Pre-tokenization complete ===")


if __name__ == "__main__":
    main()
