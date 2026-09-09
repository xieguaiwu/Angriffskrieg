#!/usr/bin/env python3
"""Pre-tokenize Goedel SFT-v2 proof data and save as a ``.pt`` archive.

Loads from the locally-cached HuggingFace Goedel-LM/sft-dataset-v2 dataset
(1.7M+ Lean 4 proof samples in messages format). Extracts the user prompt
(theorem statement) and the last assistant message (proof), tokenizes both
with BPE, and saves the first N samples.

Format per sample::

    {
        "theorem_tokens":  LongTensor[max_length],   # BPE token IDs of user prompt
        "attention_mask":  LongTensor[max_length],   # 1=valid token, 0=pad
        "labels":          LongTensor[max_length],   # shifted-right BPE token IDs of proof
    }

The saved ``.pt`` file is a list of such dicts, compatible with
``train_goedel.py`` and ``train_leandojo.py`` DataLoader pipelines.

Usage::

    python scripts/prep_goedel.py --max-samples 5000 --max-length 256

    # Full dataset (slow — 1.7M samples)
    python scripts/prep_goedel.py --max-samples 0 --output data/goedel_full.pt
"""

import argparse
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


# ════════════════════════════════════════════════════════════════════════════
# Main
# ════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Pre-tokenize Goedel SFT-v2 for CTM Prover training",
    )
    parser.add_argument("--max-samples", type=int, default=5000,
                        help="Number of samples to tokenize (0 = all, default: 5000)")
    parser.add_argument("--max-length", type=int, default=256,
                        help="Max token sequence length (default: 256)")
    parser.add_argument("--tokenizer-path", type=str,
                        default=str(PROJECT_ROOT / "data" / "bpe_leandojo_8192.json"))
    parser.add_argument("--output", type=str,
                        default=str(PROJECT_ROOT / "data" / "goedel_5k.pt"))
    parser.add_argument("--dataset-dir", type=str,
                        default="/root/.cache/huggingface/datasets/Goedel-LM___sft_dataset_v2/")
    args = parser.parse_args()

    print("=" * 60)
    print("Goedel SFT-v2 Pre-tokenization")
    print("=" * 60)
    print(f"  max_samples = {args.max_samples} (0=all)")
    print(f"  max_length  = {args.max_length}")
    print(f"  tokenizer   = {args.tokenizer_path}")
    print(f"  output      = {args.output}")

    # ── Load tokenizer ──────────────────────────────────────────────────
    if not os.path.exists(args.tokenizer_path):
        sys.exit(f"BPE tokenizer not found at {args.tokenizer_path}")
    tokenizer = CTMProofTokenizer()
    tokenizer.load(args.tokenizer_path)
    print(f"  BPE vocab   = {tokenizer.vocab_size}")
    pad_id = tokenizer.pad_token_id

    # ── Load dataset ────────────────────────────────────────────────────
    from datasets import load_dataset

    print("Loading Goedel SFT-v2 from HF cache (streaming)...")
    ds = load_dataset(args.dataset_dir, split="train", streaming=True)

    # ── Tokenize ────────────────────────────────────────────────────────
    tokenized: List[Dict[str, torch.Tensor]] = []
    start = time.time()
    n_2msg = 0
    n_multimsg = 0

    for i, sample in enumerate(ds):
        if args.max_samples > 0 and i >= args.max_samples:
            break

        msgs = sample["messages"]
        if len(msgs) == 2:
            n_2msg += 1
        else:
            n_multimsg += 1

        # Input: user prompt (theorem statement + instructions)
        user_content = msgs[0].get("content", "")
        if not isinstance(user_content, str):
            user_content = str(user_content)

        # Target: last assistant message (proof with explanation)
        assistant_content = get_last_assistant_content(msgs)

        # Tokenize input
        input_ids, attn_mask = tokenizer.encode(
            user_content,
            add_special_tokens=True,
            max_length=args.max_length,
            pad_to_max=True,
        )

        # Tokenize target (assistant proof)
        target_ids, _ = tokenizer.encode(
            assistant_content,
            add_special_tokens=True,
            max_length=None,
            pad_to_max=False,
        )

        # Pad/truncate target to max_length
        T = target_ids.size(0)
        if T > args.max_length:
            target_ids = target_ids[:args.max_length]
        elif T < args.max_length:
            target_ids = torch.cat([
                target_ids,
                torch.full((args.max_length - T,), pad_id, dtype=torch.long),
            ])

        # Labels: shifted right for next-token prediction
        labels = target_ids.clone()
        if labels.size(0) > 1:
            labels[:-1] = target_ids[1:]
        labels[-1] = pad_id

        tokenized.append({
            "theorem_tokens": input_ids,
            "attention_mask": attn_mask,
            "labels": labels,
        })

        if (i + 1) % 1000 == 0:
            elapsed = time.time() - start
            rate = (i + 1) / elapsed
            print(f"  Tokenized {i + 1} samples ({elapsed:.1f}s, {rate:.1f} samples/s)")

    elapsed = time.time() - start
    rate = len(tokenized) / max(elapsed, 0.001)
    print(f"\nTokenization complete: {len(tokenized)} samples in {elapsed:.1f}s "
          f"({rate:.1f} samples/s)")
    print(f"  2-message samples: {n_2msg}")
    print(f"  multi-turn samples: {n_multimsg}")

    # ── Save ────────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    torch.save(tokenized, args.output)
    file_size_mb = os.path.getsize(args.output) / (1024 * 1024)
    print(f"\nSaved to {args.output} ({file_size_mb:.1f} MB)")

    # ── Verify ──────────────────────────────────────────────────────────
    print("Verifying...")
    loaded = torch.load(args.output, map_location="cpu", weights_only=False)
    if not isinstance(loaded, list):
        sys.exit(f"ERROR: loaded data is {type(loaded)}, expected list")
    if len(loaded) != len(tokenized):
        sys.exit(f"ERROR: expected {len(tokenized)} samples, got {len(loaded)}")

    # Check first sample structure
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

    print(f"  Verification OK: {len(loaded)} samples, "
          f"shape={s0['theorem_tokens'].shape}")
    print("\n=== Pre-tokenization complete ===")


if __name__ == "__main__":
    main()
