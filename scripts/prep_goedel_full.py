#!/usr/bin/env python3
"""Pre-tokenize the **full** Goedel SFT-v2 dataset (1.7M samples) into shards.

Differs from ``prep_goedel.py`` in:
    - Processes all 1.7M samples (no --max-samples default cap)
    - Saves into shards (50K samples each) instead of one monolithic .pt file
    - Saves a ``goedel_shards.json`` index file with metadata
    - **CRITICAL FIX**: labels padding uses ``-100`` (PyTorch ignore_index)
      instead of ``pad_id=0``, fixing the padding leak that caused the loss
      function to treat pad tokens as valid targets

Usage::

    # Pre-tokenize all 1.7M Goedel samples (~40-60 mins, ~10 GB output)
    python scripts/prep_goedel_full.py

    # Limit for testing
    python scripts/prep_goedel_full.py --max-samples 100000 --shard-size 25000

    # Resume from where you left off (skips existing shards)
    python scripts/prep_goedel_full.py --resume
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import List, Dict, Optional

import torch

# ── Project root ──────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

os.environ["HF_DATASETS_OFFLINE"] = "1"

from data.tokenizer import CTMProofTokenizer

# Constants
DEFAULT_SHARD_SIZE = 50000  # samples per shard
IGNORE_INDEX = -100         # PyTorch CE ignore_index for padding positions
PAD_TOKEN_ID = 0            # BPE pad token ID (used only for input_token_ids)


# ════════════════════════════════════════════════════════════════════════════
# Helpers
# ════════════════════════════════════════════════════════════════════════════

def get_last_assistant_content(messages: list) -> str:
    """Extract the content of the last assistant message.

    For 2-message samples: messages[1] is the assistant.
    For 4-message samples (error-correction rounds): messages[3] is the
    final corrected proof.
    """
    for msg in reversed(messages):
        if msg.get("role", "") == "assistant":
            content = msg.get("content", "")
            if isinstance(content, str):
                return content
    return ""


def save_shard(
    samples: List[Dict[str, torch.Tensor]],
    shard_idx: int,
    output_dir: str,
) -> str:
    """Save one shard to disk and return its path."""
    path = os.path.join(output_dir, f"goedel_shard_{shard_idx:04d}.pt")
    torch.save(samples, path)
    size_mb = os.path.getsize(path) / (1024 * 1024)
    return path, size_mb


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pre-tokenize full Goedel SFT-v2 dataset into shards",
    )
    parser.add_argument(
        "--max-samples", type=int, default=0,
        help="Max samples to tokenize (0 = all 1.7M, default: 0)",
    )
    parser.add_argument(
        "--max-length", type=int, default=256,
        help="Max token sequence length (default: 256)",
    )
    parser.add_argument(
        "--shard-size", type=int, default=DEFAULT_SHARD_SIZE,
        help=f"Samples per shard (default: {DEFAULT_SHARD_SIZE})",
    )
    parser.add_argument(
        "--tokenizer-path", type=str,
        default=str(PROJECT_ROOT / "data" / "bpe_leandojo_8192.json"),
        help="Path to BPE tokenizer JSON",
    )
    parser.add_argument(
        "--output-dir", type=str,
        default=str(PROJECT_ROOT / "data"),
        help="Directory for output shards",
    )
    parser.add_argument(
        "--index-file", type=str,
        default="goedel_shards.json",
        help="Filename for shard index (relative to --output-dir)",
    )
    parser.add_argument(
        "--dataset-dir", type=str,
        default="/root/.cache/huggingface/datasets/Goedel-LM___sft_dataset_v2/",
        help="Local HF dataset cache directory",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Skip shards that already exist on disk",
    )
    return parser.parse_args()


# ════════════════════════════════════════════════════════════════════════════
# Main
# ════════════════════════════════════════════════════════════════════════════

def main():
    args = parse_args()

    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    index_path = os.path.join(output_dir, args.index_file)

    print("=" * 60)
    print("Goedel SFT-v2 FULL Pre-tokenization")
    print("=" * 60)
    print(f"  max_samples  = {args.max_samples} (0=all ~1.7M)")
    print(f"  max_length   = {args.max_length}")
    print(f"  shard_size   = {args.shard_size}")
    print(f"  tokenizer    = {args.tokenizer_path}")
    print(f"  output_dir   = {output_dir}")
    print(f"  resume       = {args.resume}")
    print()

    # ── Load tokenizer ──────────────────────────────────────────────────
    if not os.path.exists(args.tokenizer_path):
        sys.exit(f"ERROR: BPE tokenizer not found at {args.tokenizer_path}")
    tokenizer = CTMProofTokenizer()
    tokenizer.load(args.tokenizer_path)
    print(f"  BPE vocab    = {tokenizer.vocab_size}")
    pad_id = tokenizer.pad_token_id
    print(f"  pad_token_id = {pad_id}")
    print()

    # ── Load dataset ────────────────────────────────────────────────────
    from datasets import load_dataset

    print("Loading Goedel SFT-v2 from HF cache (streaming)...")
    ds = load_dataset(args.dataset_dir, split="train", streaming=True)
    print("  Dataset loaded (streaming mode)")
    print()

    # ── Determine resume state ──────────────────────────────────────────
    if args.resume:
        existing_shards = sorted([
            f for f in os.listdir(output_dir)
            if f.startswith("goedel_shard_") and f.endswith(".pt")
        ])
        if existing_shards:
            # Extract highest shard index
            idxs = []
            for fn in existing_shards:
                try:
                    idxs.append(int(fn.replace("goedel_shard_", "").replace(".pt", "")))
                except ValueError:
                    pass
            if idxs:
                max_idx = max(idxs)
                skip_samples = (max_idx + 1) * args.shard_size
                print(f"Resume: found {len(existing_shards)} existing shards (up to idx={max_idx})")
                print(f"  Skipping first {skip_samples} samples")
                print()
            else:
                skip_samples = 0
        else:
            skip_samples = 0
    else:
        skip_samples = 0

    # ── Batch processing setup ────────────────────────────────────────
    # Use direct BPE batch encoding for 10-50x speedup vs per-sample encode
    BATCH_SIZE = 500  # samples per batch encode call
    bos_id = tokenizer.bos_token_id
    eos_id = tokenizer.eos_token_id
    
    if tokenizer._hf_tokenizer is None:
        sys.exit("ERROR: BPE tokenizer not loaded. Batch encoding requires BPE.")
    hf_tok = tokenizer._hf_tokenizer

    tokenized: List[Dict[str, torch.Tensor]] = []
    start = time.time()
    global_idx = 0
    processed = 0
    skipped_in_batch = 0  # samples skipped for resume within current batch
    shard_idx = 0
    shard_info = []
    n_2msg = 0
    n_multimsg = 0
    max_samples = args.max_samples if args.max_samples > 0 else None
    last_log = start

    # Accumulators for batch processing
    batch_user_texts: List[str] = []
    batch_asst_texts: List[str] = []

    def flush_batch() -> None:
        """Tokenize accumulated batch and add to tokenized list."""
        nonlocal processed
        if not batch_user_texts:
            return

        # Batch encode with BOS/EOS added to the token ID lists
        user_encodings = hf_tok.encode_batch(batch_user_texts)
        asst_encodings = hf_tok.encode_batch(batch_asst_texts)

        # Build tensors for each sample in batch
        for u_enc, a_enc in zip(user_encodings, asst_encodings):
            # ── Input IDs with BOS/EOS ────────────────────────────
            u_ids = [bos_id] + u_enc.ids + [eos_id]
            u_ids = u_ids[:args.max_length]
            u_mask = [1] * len(u_ids)
            if len(u_ids) < args.max_length:
                pad_len = args.max_length - len(u_ids)
                u_ids = u_ids + [pad_id] * pad_len
                u_mask = u_mask + [0] * pad_len
            input_ids = torch.tensor(u_ids, dtype=torch.long)
            attn_mask = torch.tensor(u_mask, dtype=torch.long)

            # ── Labels: BOS/EOS + shifted-right target ────────────
            a_ids = [bos_id] + a_enc.ids + [eos_id]
            labels = torch.full((args.max_length,), IGNORE_INDEX, dtype=torch.long)
            T = len(a_ids)
            if T > 1:
                copy_len = min(T - 1, args.max_length)
                labels[:copy_len] = torch.tensor(
                    a_ids[1:1 + copy_len], dtype=torch.long)

            tokenized.append({
                "theorem_tokens": input_ids,
                "attention_mask": attn_mask,
                "labels": labels,
            })
            processed += 1

    # ── Main iteration loop ───────────────────────────────────────────
    for sample in ds:
        global_idx += 1

        # Skip already-processed samples on resume
        if global_idx <= skip_samples:
            skipped_in_batch += 1
            continue

        if max_samples is not None and processed >= max_samples:
            break

        msgs = sample["messages"]
        if len(msgs) == 2:
            n_2msg += 1
        else:
            n_multimsg += 1

        # Extract texts
        user_content = msgs[0].get("content", "")
        if not isinstance(user_content, str):
            user_content = str(user_content)
        assistant_content = get_last_assistant_content(msgs)

        batch_user_texts.append(user_content)
        batch_asst_texts.append(assistant_content)

        # Flush batch when full
        if len(batch_user_texts) >= BATCH_SIZE:
            flush_batch()
            batch_user_texts.clear()
            batch_asst_texts.clear()

            # Flush shard when full
            if len(tokenized) >= args.shard_size:
                path, size_mb = save_shard(tokenized, shard_idx, output_dir)
                shard_info.append({
                    "id": shard_idx,
                    "path": os.path.basename(path),
                    "count": len(tokenized),
                    "size_mb": round(size_mb, 1),
                })
                elapsed = time.time() - start
                rate = processed / max(elapsed, 0.001)
                print(f"  Shard {shard_idx:04d}: {len(tokenized)} samples, "
                      f"{size_mb:.1f} MB — {processed} total "
                      f"({elapsed:.0f}s, {rate:.1f} samp/s)")
                tokenized = []
                shard_idx += 1

        # ── Progress log ────────────────────────────────────────────
        now = time.time()
        if (now - last_log) >= 30 and processed > 0:
            elapsed = now - start
            rate = processed / max(elapsed, 0.001)
            eta = (1700000 - processed) / rate / 60 if max_samples is None else 0
            print(f"  Progress: {processed} samples ({elapsed:.0f}s, "
                  f"{rate:.1f} samp/s)"
                  + (f" | ETA ~{eta:.0f} min" if eta > 0 else ""))
            last_log = now

    # ── Flush final batch ─────────────────────────────────────────────
    if batch_user_texts:
        flush_batch()

    # ── Flush remaining ─────────────────────────────────────────────────
    if tokenized:
        path, size_mb = save_shard(tokenized, shard_idx, output_dir)
        shard_info.append({
            "id": shard_idx,
            "path": os.path.basename(path),
            "count": len(tokenized),
            "size_mb": round(size_mb, 1),
        })
        elapsed = time.time() - start
        rate = processed / max(elapsed, 0.001)
        print(f"  Shard {shard_idx:04d}: {len(tokenized)} samples, "
              f"{size_mb:.1f} MB — {processed} total "
              f"({elapsed:.0f}s, {rate:.1f} samp/s)")

    # ── Summary ──────────────────────────────────────────────────────────
    elapsed = time.time() - start
    rate = processed / max(elapsed, 0.001)
    total_mb = sum(s["size_mb"] for s in shard_info)
    n_shards = len(shard_info)

    print()
    print("=" * 60)
    print("Pre-tokenization Complete")
    print("=" * 60)
    print(f"  Total samples:  {processed}")
    print(f"  Shards:         {n_shards} × ~{args.shard_size}")
    print(f"  Total size:     {total_mb:.1f} MB")
    print(f"  Time:           {elapsed:.0f}s ({elapsed/60:.1f} min)")
    print(f"  Rate:           {rate:.1f} samples/s")
    print(f"  2-message:      {n_2msg}")
    print(f"  multi-turn:     {n_multimsg}")

    # ── Save index ───────────────────────────────────────────────────────
    index = {
        "dataset": "Goedel-LM/sft-dataset-v2",
        "tokenizer": os.path.basename(args.tokenizer_path),
        "vocab_size": tokenizer.vocab_size,
        "max_length": args.max_length,
        "total_samples": processed,
        "shard_size": args.shard_size,
        "num_shards": n_shards,
        "pad_token_id": pad_id,
        "ignore_index": IGNORE_INDEX,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "shards": shard_info,
    }

    with open(index_path, "w") as f:
        json.dump(index, f, indent=2)
    print(f"\nIndex saved to {index_path}")

    # ── Quick verification ───────────────────────────────────────────────
    print("\nVerifying first shard...")
    first_shard_path = os.path.join(output_dir, shard_info[0]["path"])
    loaded = torch.load(first_shard_path, map_location="cpu", weights_only=False)
    if not isinstance(loaded, list):
        sys.exit(f"ERROR: loaded data is {type(loaded)}, expected list")
    if len(loaded) != shard_info[0]["count"]:
        sys.exit(f"ERROR: expected {shard_info[0]['count']} samples, got {len(loaded)}")

    s0 = loaded[0]
    for key in ("theorem_tokens", "attention_mask", "labels"):
        if key not in s0:
            sys.exit(f"ERROR: missing key '{key}' in sample 0")
        t = s0[key]
        if not isinstance(t, torch.Tensor):
            sys.exit(f"ERROR: {key} is {type(t)}, expected Tensor")
        if t.shape != (args.max_length,):
            sys.exit(f"ERROR: {key} shape {t.shape}, expected ({args.max_length},)")
        if t.dtype != torch.long:
            sys.exit(f"ERROR: {key} dtype {t.dtype}, expected torch.long")

    # Verify that labels padding is -100 (not 0)
    labels_sample = s0["labels"]
    pad_positions = (labels_sample == IGNORE_INDEX).sum().item()
    zero_positions = (labels_sample == 0).sum().item()
    print(f"  Verification OK: {len(loaded)} samples, shape={s0['theorem_tokens'].shape}")
    print(f"  Label padding check: {pad_positions} positions are IGNORE_INDEX={IGNORE_INDEX}, "
          f"{zero_positions} positions are 0 (should be few/zero)")

    if zero_positions > len(s0["labels"]) * 0.1:
        print(f"  WARNING: Many zero-tokens in labels — padding leak still possible!")
    else:
        print(f"  Padding fix verified ✓")

    print("\nAll done. Ready for training with train_goedel.py --use-shards")


if __name__ == "__main__":
    main()
