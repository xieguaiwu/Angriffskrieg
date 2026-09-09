#!/usr/bin/env python3
"""Leandojo + BPE training script for CTM Prover.

Loads pre-tokenized data from ``data/leandojo_10k.pt`` for fast startup.
If the cache is missing, pre-tokenizes on-the-fly from the locally-cached
HuggingFace Leandojo dataset (~250K tactic-state pairs) and saves the cache.

Uses the BPE tokenizer (vocab=8192) trained on Leandojo 50K.

Usage::

    python scripts/train_leandojo.py --epochs 200 --batch-size 16

    # With custom config
    python scripts/train_leandojo.py --epochs 100 --lr 5e-5 --max-length 1024

    # Resume from checkpoint
    python scripts/train_leandojo.py --resume checkpoints/best_model_leandojo.pt

Architecture
------------
Token IDs (B×L) → FeatureEncoder → CrossAttention → CTMCoreLoop (T ticks)
  → output_projection (n_out_pairs → vocab_size) → tactic_logits (B×T×V)

Loss is two-tick selection CE + confidence BCE (Eq.11, Sakana 2025).
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

# ── Project root ──────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "python"))
sys.path.insert(0, str(PROJECT_ROOT))

from ctm import CTMConfig, CTMProverModel
from ctm.loss import ctm_prover_loss
from data import CTMProofTokenizer


# ════════════════════════════════════════════════════════════════════════════
# Logging
# ════════════════════════════════════════════════════════════════════════════

def setup_logging(log_dir: str, log_file: str = "train_leandojo_final.log") -> logging.Logger:
    """Configure file + stdout logging."""
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, log_file)

    logger = logging.getLogger("ctm_leandojo")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    fh = logging.FileHandler(log_path)
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    sh = logging.StreamHandler(sys.stdout)
    sh.setLevel(logging.INFO)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    return logger


def get_device() -> torch.device:
    """Select best available device; log GPU info."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        n_gpu = torch.cuda.device_count()
        print(f"Using CUDA — {n_gpu} GPU(s)")
        for i in range(n_gpu):
            props = torch.cuda.get_device_properties(i)
            print(f"  GPU {i}: {props.name} ({props.total_memory / 1e9:.1f} GB)")
    else:
        device = torch.device("cpu")
        print("No CUDA device, using CPU")
    return device


# ════════════════════════════════════════════════════════════════════════════
# Pre-tokenized Leandojo Dataset
# ════════════════════════════════════════════════════════════════════════════

class PreTokenizedLeandojoDataset(Dataset):
    """Loads pre-tokenized Leandojo tactic-state pairs from a ``.pt`` cache.

    Each element is a dict with ``theorem_tokens``, ``attention_mask``, and
    ``labels`` tensors of shape ``(max_length,)``.

    If the cache is missing from disk, calls :func:`pretokenize_and_save` to
    create it from the locally-cached HuggingFace Leandojo dataset.
    """

    def __init__(
        self,
        cache_path: str,
        split: str = "train",
        max_length: int = 1024,
        max_samples: Optional[int] = None,
        logger: Optional[logging.Logger] = None,
    ):
        self.cache_path = cache_path
        self.split = split
        self.max_length = max_length
        self.logger = logger or logging.getLogger(__name__)

        if not os.path.exists(cache_path):
            self.logger.warning(
                "Cache %s not found — pre-tokenizing on the fly (this may take minutes)...",
                cache_path,
            )
            pretokenize_and_save(
                cache_path=cache_path,
                split=split,
                max_length=max_length,
                max_samples=max_samples,
                logger=self.logger,
            )

        self.logger.info("Loading pre-tokenized data from %s...", cache_path)
        self._data = torch.load(cache_path, map_location="cpu", weights_only=False)
        self.logger.info("Loaded %d pre-tokenized samples", len(self._data))

    def __len__(self) -> int:
        return len(self._data)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return self._data[idx]


def pretokenize_and_save(
    cache_path: str,
    split: str = "train",
    max_length: int = 1024,
    max_samples: Optional[int] = None,
    logger: Optional[logging.Logger] = None,
) -> None:
    """Pre-tokenize Leandojo split and save to a ``.pt`` file.

    Reads from the locally-cached HuggingFace dataset (no network needed if
    ``~/.cache/huggingface/datasets/`` is populated).

    Args:
        cache_path: Output ``.pt`` path.
        split: ``"train"``, ``"val"``, or ``"test"``.
        max_length: Maximum token sequence length.
        max_samples: Limit to first N samples (optional).
        logger: Optional logger for progress output.
    """
    log = logger.info if logger else print
    log("Pre-tokenizing Leandojo split=%s, max_length=%d...", split, max_length)

    # Use the HF Leandojo dataset directly (already cached on server)
    from datasets import load_dataset

    hf_split_map = {"train": "train", "val": "validation", "test": "test"}
    hf_split = hf_split_map.get(split, split)

    log("Loading Leandojo from HuggingFace cache (split=%s)...", hf_split)
    ds = load_dataset(
        "cat-searcher/leandojo-benchmark-4-random",
        split=hf_split,
    )
    log("Dataset size: %d samples", len(ds))

    # Load BPE tokenizer
    tokenizer_path = str(PROJECT_ROOT / "data" / "bpe_leandojo_8192.json")
    tokenizer = CTMProofTokenizer()
    if os.path.exists(tokenizer_path):
        tokenizer.load(tokenizer_path)
        log("Loaded BPE tokenizer from %s (vocab=%d)", tokenizer_path, tokenizer.vocab_size)
    else:
        log("WARNING: BPE tokenizer not found at %s, using built-in (vocab=%d)",
            tokenizer_path, tokenizer.vocab_size)

    tokenized: List[Dict[str, torch.Tensor]] = []
    pad_id = tokenizer.pad_token_id
    start = time.time()

    for i, sample in enumerate(ds):
        if max_samples is not None and i >= max_samples:
            break

        state_text = sample.get("state", "")
        tactic_text = sample.get("tactic", "")

        # Tokenize state (input context)
        state_ids, state_mask = tokenizer.encode(
            state_text,
            add_special_tokens=True,
            max_length=max_length,
            pad_to_max=True,
        )

        # Tokenize tactic (target)
        tactic_ids, _ = tokenizer.encode(
            tactic_text,
            add_special_tokens=True,
            max_length=None,
            pad_to_max=False,
        )

        # Pad/truncate tactic to max_length
        T = tactic_ids.size(0)
        if T > max_length:
            tactic_ids = tactic_ids[:max_length]
        elif T < max_length:
            tactic_ids = torch.cat([
                tactic_ids,
                torch.full((max_length - T,), pad_id, dtype=torch.long),
            ])

        # Labels: shifted right for next-tactic prediction
        labels = tactic_ids.clone()
        if labels.size(0) > 1:
            labels[:-1] = tactic_ids[1:]
        labels[-1] = pad_id

        tokenized.append({
            "theorem_tokens": state_ids,
            "attention_mask": state_mask,
            "labels": labels,
        })

        if (i + 1) % 10000 == 0:
            elapsed = time.time() - start
            rate = (i + 1) / elapsed
            log("  Tokenized %d/%d samples (%.0f samples/s)...",
                i + 1, len(tokenized), rate)

    elapsed = time.time() - start
    log("Tokenization complete: %d samples in %.1fs (%.0f samples/s)",
        len(tokenized), elapsed, len(tokenized) / max(elapsed, 0.001))

    # Save cache
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    torch.save(tokenized, cache_path)
    log("Saved pre-tokenized cache to %s (%.1f MB)",
        cache_path, os.path.getsize(cache_path) / 1e6)


# ════════════════════════════════════════════════════════════════════════════
# Trainer
# ════════════════════════════════════════════════════════════════════════════

class Trainer:
    """Minimal CTM trainer for Leandojo data."""

    def __init__(
        self,
        config: CTMConfig,
        device: torch.device,
        logger: logging.Logger,
        lr: float = 1e-4,
        batch_size: int = 16,
        grad_clip: float = 1.0,
        weight_decay: float = 1e-5,
        ckpt_dir: str = "checkpoints",
        log_dir: str = "logs",
        resume: Optional[str] = None,
    ):
        self.device = device
        self.logger = logger
        self.batch_size = batch_size
        self.grad_clip = grad_clip
        self.config = config

        self.ckpt_dir = Path(ckpt_dir)
        self.log_dir = Path(log_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.log_dir / "metrics_leandojo.jsonl"

        # Model
        self.model = CTMProverModel(config).to(device)

        # Multi-GPU
        if torch.cuda.device_count() > 1:
            self.logger.info("Wrapping model with DataParallel (%d GPUs)",
                             torch.cuda.device_count())
            self.model = nn.DataParallel(self.model)

        # Optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
        )
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=200,  # overridden by n_epochs later
        )

        self.start_epoch = 0
        self.best_val_loss = float("inf")

        # Log model stats
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self.logger.info("Model: %d total params, %d trainable", total_params, trainable)
        self.logger.info(
            "Config: D=%d, vocab=%d, T_max=%d, D_out=%d",
            config.D, config.vocab_size, config.T_max, config.D_out,
        )

        if resume:
            self._load_checkpoint(resume)

    def update_scheduler_tmax(self, n_epochs: int) -> None:
        """Re-create scheduler with the correct T_max (must be called before training)."""
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=n_epochs,
        )

    # ── Training / Validation ──────────────────────────────────────────

    def train_epoch(self, loader: DataLoader, epoch: int) -> Dict[str, float]:
        """Run one training epoch."""
        self.model.train()
        total_loss = 0.0
        total_main = 0.0
        total_conf = 0.0
        n_batches = 0

        for batch_idx, batch in enumerate(loader):
            tokens = batch["theorem_tokens"].to(self.device, non_blocking=True)
            labels = batch["labels"].to(self.device, non_blocking=True)
            attn_mask = batch.get("attention_mask")
            if attn_mask is not None:
                attn_mask = attn_mask.to(self.device, non_blocking=True)

            self.optimizer.zero_grad()

            output = self.model(tokens, padding_mask=attn_mask)

            # Truncate labels to match tick count T
            T = output["tactic_logits"].shape[1]
            batch_labels = labels[:, :T] if labels.shape[1] > T else labels

            loss_dict = ctm_prover_loss(output, batch_labels)
            loss = loss_dict["loss"]
            loss.backward()

            if self.grad_clip > 0:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)

            self.optimizer.step()

            total_loss += loss.item()
            total_main += loss_dict.get("main_loss", 0.0).item()
            total_conf += loss_dict.get("conf_loss", 0.0).item()
            n_batches += 1

            if (batch_idx + 1) % 50 == 0:
                self.logger.debug(
                    "  Batch %d/%d loss=%.4f lr=%.6f",
                    batch_idx + 1, len(loader), loss.item(),
                    self.optimizer.param_groups[0]["lr"],
                )

        return {
            "loss": total_loss / max(n_batches, 1),
            "main_loss": total_main / max(n_batches, 1),
            "conf_loss": total_conf / max(n_batches, 1),
        }

    def validate(self, loader: DataLoader) -> Dict[str, float]:
        """Run validation."""
        self.model.eval()
        total_loss = 0.0
        total_main = 0.0
        total_conf = 0.0
        n_batches = 0

        with torch.no_grad():
            for batch in loader:
                tokens = batch["theorem_tokens"].to(self.device, non_blocking=True)
                labels = batch["labels"].to(self.device, non_blocking=True)
                attn_mask = batch.get("attention_mask")
                if attn_mask is not None:
                    attn_mask = attn_mask.to(self.device, non_blocking=True)

                output = self.model(tokens, padding_mask=attn_mask)
                T = output["tactic_logits"].shape[1]
                batch_labels = labels[:, :T] if labels.shape[1] > T else labels
                loss_dict = ctm_prover_loss(output, batch_labels)

                total_loss += loss_dict["loss"].item()
                total_main += loss_dict.get("main_loss", 0.0).item()
                total_conf += loss_dict.get("conf_loss", 0.0).item()
                n_batches += 1

        return {
            "loss": total_loss / max(n_batches, 1),
            "main_loss": total_main / max(n_batches, 1),
            "conf_loss": total_conf / max(n_batches, 1),
        }

    # ── Checkpointing ──────────────────────────────────────────────────

    def save_checkpoint(self, epoch: int, val_loss: float, is_best: bool) -> Path:
        """Save model checkpoint."""
        ckpt = {
            "epoch": epoch,
            "model_state_dict": self.model.module.state_dict()
                if isinstance(self.model, nn.DataParallel)
                else self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "loss": val_loss,
            "config": self.config,
        }
        path = (
            self.ckpt_dir / "best_model_leandojo.pt"
            if is_best
            else self.ckpt_dir / f"checkpoint_leandojo_epoch_{epoch:04d}.pt"
        )
        torch.save(ckpt, path)
        return path

    def _load_checkpoint(self, path: str) -> None:
        """Resume from checkpoint with optional vocab-size adaptation."""
        self.logger.info("Resuming from %s", path)
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        ckpt_state = ckpt["model_state_dict"]

        # Adapt vocab if needed
        ckpt_cfg = ckpt.get("config")
        if ckpt_cfg and hasattr(ckpt_cfg, "vocab_size") and ckpt_cfg.vocab_size != self.config.vocab_size:
            old_v = ckpt_cfg.vocab_size
            new_v = self.config.vocab_size
            self.logger.info("Adapting vocab: %d → %d", old_v, new_v)

            if "encoder.embedding.weight" in ckpt_state:
                old_emb = ckpt_state["encoder.embedding.weight"]
                d = old_emb.shape[1]
                new_emb = old_emb.new_empty(new_v, d)
                nn.init.normal_(new_emb, mean=0.0, std=0.02)
                new_emb[:min(old_v, new_v)] = old_emb[:min(old_v, new_v)]
                ckpt_state["encoder.embedding.weight"] = new_emb

            if "output_projection.weight" in ckpt_state:
                old_w = ckpt_state["output_projection.weight"]
                old_b = ckpt_state["output_projection.bias"]
                N = old_w.shape[1]
                new_w = old_w.new_empty(new_v, N)
                nn.init.kaiming_uniform_(new_w, a=5 ** 0.5)
                new_b = old_b.new_empty(new_v)
                bound = 1.0 / (N ** 0.5) if N > 0 else 1.0
                nn.init.uniform_(new_b, -bound, bound)
                copy_sz = min(old_v, new_v)
                new_w[:copy_sz] = old_w[:copy_sz]
                new_b[:copy_sz] = old_b[:copy_sz]
                ckpt_state["output_projection.weight"] = new_w
                ckpt_state["output_projection.bias"] = new_b

        model = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
        model.load_state_dict(ckpt_state, strict=False)

        self.optimizer.load_state_dict(ckpt.get("optimizer_state_dict", {}))
        if "scheduler_state_dict" in ckpt:
            self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        self.start_epoch = ckpt.get("epoch", 0) + 1
        self.best_val_loss = ckpt.get("loss", float("inf"))
        self.logger.info("Resumed at epoch %d, best_val_loss=%.4f",
                         self.start_epoch, self.best_val_loss)

    # ── Logging ────────────────────────────────────────────────────────

    def log_metrics(self, epoch: int, train_m: dict, val_m: dict) -> None:
        """Write metrics to JSONL and log summary."""
        record = {
            "epoch": epoch,
            "train_loss": round(train_m["loss"], 6),
            "train_main_loss": round(train_m["main_loss"], 6),
            "train_conf_loss": round(train_m["conf_loss"], 6),
            "val_loss": round(val_m["loss"], 6),
            "val_main_loss": round(val_m["main_loss"], 6),
            "val_conf_loss": round(val_m["conf_loss"], 6),
            "lr": round(self.optimizer.param_groups[0]["lr"], 8),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        with open(self.metrics_path, "a") as f:
            f.write(json.dumps(record) + "\n")

        self.logger.info(
            "Epoch %4d | train_loss=%.4f (ce=%.4f conf=%.4f) | "
            "val_loss=%.4f (ce=%.4f conf=%.4f) | lr=%.6f",
            epoch,
            train_m["loss"], train_m["main_loss"], train_m["conf_loss"],
            val_m["loss"], val_m["main_loss"], val_m["conf_loss"],
            self.optimizer.param_groups[0]["lr"],
        )


# ════════════════════════════════════════════════════════════════════════════
# Main
# ════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="CTM Prover — Leandojo + BPE training",
    )
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--D", type=int, default=256, help="Latent neuron count")
    parser.add_argument("--T-max", type=int, default=64, help="Max internal ticks")
    parser.add_argument("--tokenizer-path", type=str,
                        default=str(PROJECT_ROOT / "data" / "bpe_leandojo_8192.json"))
    parser.add_argument("--cache-path", type=str,
                        default=str(PROJECT_ROOT / "data" / "leandojo_10k.pt"))
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Limit to first N samples (debugging)")
    parser.add_argument("--ckpt-dir", type=str,
                        default=str(PROJECT_ROOT / "checkpoints"))
    parser.add_argument("--log-dir", type=str,
                        default=str(PROJECT_ROOT / "logs"))
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--skip-preload", action="store_true",
                        help="Skip pre-tokenized cache, load from HF directly")
    args = parser.parse_args()

    # ── Setup ──────────────────────────────────────────────────────────
    logger = setup_logging(args.log_dir)
    device = get_device()

    logger.info("=" * 60)
    logger.info("CTM Prover — Leandojo + BPE Training")
    logger.info("=" * 60)
    logger.info("Epochs=%d, Batch=%d, LR=%.1e, MaxLen=%d, Vocab=%d",
                args.epochs, args.batch_size, args.lr, args.max_length, args.vocab_size)
    logger.info("Model: D=%d, T_max=%d", args.D, args.T_max)

    # ── BPE Tokenizer ──────────────────────────────────────────────────
    tokenizer = CTMProofTokenizer()
    if os.path.exists(args.tokenizer_path):
        tokenizer.load(args.tokenizer_path)
        logger.info("Loaded BPE tokenizer: vocab=%d from %s",
                     tokenizer.vocab_size, args.tokenizer_path)
    else:
        logger.warning("BPE tokenizer %s not found — falling back to built-in (vocab=%d)",
                       args.tokenizer_path, tokenizer.vocab_size)

    # ── CTM Config ─────────────────────────────────────────────────────
    ctm_config = CTMConfig(
        D=args.D,
        T_max=args.T_max,
        vocab_size=args.vocab_size,
        max_seq_len=args.max_length,
        sync_strategy="random_pairing",
        use_adaptive_stop=True,
        conf_threshold=0.9,
    )
    logger.info("CTMConfig: D=%d, vocab=%d, T_max=%d, d_model=%d, conf_threshold=%.1f",
                ctm_config.D, ctm_config.vocab_size, ctm_config.T_max,
                ctm_config.d_model, ctm_config.conf_threshold)

    # ── Data ───────────────────────────────────────────────────────────
    logger.info("Loading training data...")
    train_ds = PreTokenizedLeandojoDataset(
        cache_path=args.cache_path,
        split="train",
        max_length=args.max_length,
        max_samples=args.max_samples,
        logger=logger,
    )

    # Validation: use a separate cache or load from HF
    val_cache = args.cache_path.replace("leandojo_10k", "leandojo_val_4k")
    val_ds = PreTokenizedLeandojoDataset(
        cache_path=val_cache,
        split="val",
        max_length=args.max_length,
        max_samples=None,
        logger=logger,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=4 if torch.cuda.is_available() else 0,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=2 if torch.cuda.is_available() else 0,
        pin_memory=torch.cuda.is_available(),
    )

    logger.info("Train: %d samples, %d batches/epoch", len(train_ds), len(train_loader))
    logger.info("Val:   %d samples, %d batches", len(val_ds), len(val_loader))

    # ── Trainer ────────────────────────────────────────────────────────
    trainer = Trainer(
        config=ctm_config,
        device=device,
        logger=logger,
        lr=args.lr,
        batch_size=args.batch_size,
        grad_clip=args.grad_clip,
        weight_decay=args.weight_decay,
        ckpt_dir=args.ckpt_dir,
        log_dir=args.log_dir,
        resume=args.resume,
    )
    trainer.update_scheduler_tmax(args.epochs)

    # ── Training Loop ──────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("Starting training — %d epochs", args.epochs)
    logger.info("=" * 60)

    start_time = time.time()

    for epoch in range(trainer.start_epoch, args.epochs):
        epoch_start = time.time()

        train_metrics = trainer.train_epoch(train_loader, epoch)
        trainer.scheduler.step()

        val_metrics = trainer.validate(val_loader)

        val_loss = val_metrics["loss"]
        is_best = val_loss < trainer.best_val_loss
        if is_best:
            trainer.best_val_loss = val_loss

        ckpt_path = trainer.save_checkpoint(epoch, val_loss, is_best)
        trainer.log_metrics(epoch, train_metrics, val_metrics)

        if is_best:
            logger.info("  → New best: %s (val_loss=%.4f)", ckpt_path, val_loss)

        epoch_time = time.time() - epoch_start
        logger.debug("  Epoch time: %.1fs", epoch_time)

    # ── Summary ────────────────────────────────────────────────────────
    total_time = time.time() - start_time
    logger.info("=" * 60)
    logger.info("Training complete — %.0fs (%.1f min)", total_time, total_time / 60)
    logger.info("Best val loss: %.4f", trainer.best_val_loss)
    logger.info("Checkpoints: %s", trainer.ckpt_dir.resolve())
    logger.info("Metrics:     %s", trainer.metrics_path.resolve())


if __name__ == "__main__":
    main()
