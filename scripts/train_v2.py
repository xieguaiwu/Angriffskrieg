#!/usr/bin/env python3
"""V2 CTM Prover training script — extended architecture with recurrent encoder.

Usage::

    # Train V2 model from scratch
    python scripts/train_v2.py --config configs/v2_default.yaml

    # Resume from checkpoint
    python scripts/train_v2.py --resume checkpoints/v2/best_model.pt

    # Run on remote server: ./scripts/train_remote.sh train-v2
"""

import argparse
import dataclasses
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import yaml

# Ensure project modules are importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "python"))
sys.path.insert(0, str(PROJECT_ROOT))

from ctm import CTMConfig
from ctm.v2_config import V2Config
from ctm.v2_prover_model import CTMProverModelV2
from ctm.loss import ctm_prover_loss, ctm_prover_loss_detailed

from data import ProofDataset, CTMProofTokenizer, LeandojoDataset


# ═══════════════════════════════════════════════════════════════════════════
# Logging
# ═══════════════════════════════════════════════════════════════════════════

def setup_logging(log_dir: str, log_file: str = "train_v2.log") -> logging.Logger:
    """Configure file + stdout logging."""
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, log_file)

    logger = logging.getLogger("ctm_train_v2")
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
    """Select best available device."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        n_gpu = torch.cuda.device_count()
        print(f"Using CUDA — {n_gpu} GPU(s) available")
        for i in range(n_gpu):
            props = torch.cuda.get_device_properties(i)
            print(f"  GPU {i}: {props.name} ({props.total_memory / 1e9:.1f} GB)")
    else:
        device = torch.device("cpu")
        print("No CUDA device found, using CPU")
    return device


# ═══════════════════════════════════════════════════════════════════════════
# V2 Trainer
# ═══════════════════════════════════════════════════════════════════════════

class V2Trainer:
    """Handles V2 model init, training loop, validation, and checkpointing."""

    def __init__(
        self,
        config: dict,
        device: torch.device,
        logger: logging.Logger,
        log_dir: str = "logs",
        ckpt_dir: str = "checkpoints/v2",
        resume: Optional[str] = None,
    ):
        self.device = device
        self.logger = logger

        # Model config — use V2Config with V2-specific fields
        valid_fields = set()
        for cls in (V2Config, CTMConfig):
            valid_fields.update(f.name for f in dataclasses.fields(cls))

        model_kwargs = {
            k: v for k, v in config.get("model", {}).items()
            if k in valid_fields
        }
        self.ctm_config = V2Config(**model_kwargs)

        # Training params
        training = config.get("training", {})
        self.learning_rate = training.get("lr", 1e-4)
        self.batch_size = training.get("batch_size", 16)
        self.n_epochs = training.get("n_epochs", 200)
        self.grad_clip = training.get("grad_clip", 1.0)
        weight_decay = training.get("weight_decay", 1e-5)

        # Paths
        paths = config.get("paths", {})
        self.ckpt_dir = Path(paths.get("checkpoint_dir", ckpt_dir))
        self.log_dir = Path(paths.get("log_dir", log_dir))
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # JSON log file
        self.metrics_path = self.log_dir / "metrics_v2.jsonl"

        # V2 Model
        self.model = CTMProverModelV2(self.ctm_config).to(device)
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=weight_decay,
        )
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=self.n_epochs,
        )

        self.start_epoch = 0
        self.best_val_loss = float("inf")

        if resume is not None:
            self._load_checkpoint(resume)

        total_params = self.model.count_parameters()["total"]
        self.logger.info(f"V2 Model: {total_params:,} parameters")
        self.logger.info(f"  Transformer-XL recurrence: {self.ctm_config.use_segment_recurrence}")
        self.logger.info(f"  Universal residual: {self.ctm_config.use_universal_residual}")
        self.logger.info(f"  GRU gating: {self.ctm_config.use_gru_gate}")
        self.logger.info(f"Device: {device}")
        self.logger.info(
            f"Batch size: {self.batch_size}, "
            f"LR: {self.learning_rate}, "
            f"Epochs: {self.n_epochs}"
        )

    # ── Training / Validation ─────────────────────────────────────────

    def train_epoch(self, loader: DataLoader, epoch: int) -> Dict[str, float]:
        """Run one training epoch."""
        self.model.train()
        total_loss = 0.0
        total_main_loss = 0.0
        total_conf_loss = 0.0
        n_batches = 0

        for batch_idx, batch in enumerate(loader):
            tokens = batch["theorem_tokens"].to(self.device)
            labels = batch["labels"].to(self.device)
            attn_mask = batch.get("attention_mask")
            if attn_mask is not None:
                attn_mask = attn_mask.to(self.device)

            self.optimizer.zero_grad()

            # V2 forward: reset segment cache each batch for clean state
            output = self.model(tokens, padding_mask=attn_mask, reset_cache=True)

            T = output["tactic_logits"].shape[1]
            batch_labels = labels[:, :T] if labels.shape[1] > T else labels

            loss_dict = ctm_prover_loss(output, batch_labels)
            loss = loss_dict["loss"]

            loss.backward()
            if self.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    max_norm=self.grad_clip,
                )
            self.optimizer.step()

            total_loss += loss.item()
            total_main_loss += loss_dict.get("main_loss", 0.0).item()
            total_conf_loss += loss_dict.get("conf_loss", 0.0).item()
            n_batches += 1

            if (batch_idx + 1) % 50 == 0:
                self.logger.debug(
                    f"  Batch {batch_idx + 1}/{len(loader)} — "
                    f"loss={loss.item():.4f}"
                )

        return {
            "loss": total_loss / max(n_batches, 1),
            "main_loss": total_main_loss / max(n_batches, 1),
            "conf_loss": total_conf_loss / max(n_batches, 1),
        }

    def validate(self, loader: DataLoader) -> Dict[str, float]:
        """Run validation pass."""
        self.model.eval()
        total_loss = 0.0
        total_main_loss = 0.0
        total_conf_loss = 0.0
        n_batches = 0

        with torch.no_grad():
            for batch in loader:
                tokens = batch["theorem_tokens"].to(self.device)
                labels = batch["labels"].to(self.device)
                attn_mask = batch.get("attention_mask")
                if attn_mask is not None:
                    attn_mask = attn_mask.to(self.device)

                # Reset cache for each validation batch
                output = self.model(tokens, padding_mask=attn_mask, reset_cache=True)

                T = output["tactic_logits"].shape[1]
                batch_labels = labels[:, :T] if labels.shape[1] > T else labels

                loss_dict = ctm_prover_loss(output, batch_labels)

                total_loss += loss_dict["loss"].item()
                total_main_loss += loss_dict.get("main_loss", 0.0).item()
                total_conf_loss += loss_dict.get("conf_loss", 0.0).item()
                n_batches += 1

        return {
            "loss": total_loss / max(n_batches, 1),
            "main_loss": total_main_loss / max(n_batches, 1),
            "conf_loss": total_conf_loss / max(n_batches, 1),
        }

    # ── Checkpointing ─────────────────────────────────────────────────

    def save_checkpoint(self, epoch: int, val_loss: float, is_best: bool) -> Path:
        """Save model checkpoint."""
        ckpt = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "loss": val_loss,
            "config": self.ctm_config,
            "model_version": "v2",
        }

        if is_best:
            path = self.ckpt_dir / "best_model.pt"
        else:
            path = self.ckpt_dir / f"checkpoint_epoch_{epoch:04d}.pt"

        torch.save(ckpt, path)
        return path

    def _load_checkpoint(self, path: str) -> None:
        """Load model state from a checkpoint file."""
        self.logger.info(f"Resuming from checkpoint: {path}")
        ckpt = torch.load(path, map_location=self.device, weights_only=False)

        # Remove batch-dependent sync matrix buffers
        for buf_key in ["core.sync_matrix.alpha_out", "core.sync_matrix.beta_out",
                        "core.sync_matrix.alpha_action", "core.sync_matrix.beta_action"]:
            ckpt.get("model_state_dict", {}).pop(buf_key, None)

        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt.get("optimizer_state_dict", {}))
        if "scheduler_state_dict" in ckpt:
            self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        self.start_epoch = ckpt.get("epoch", 0) + 1
        self.best_val_loss = ckpt.get("loss", float("inf"))
        self.logger.info(
            f"Resumed at epoch {self.start_epoch}, "
            f"best_val_loss={self.best_val_loss:.4f}"
        )

    # ── Logging ───────────────────────────────────────────────────────

    def log_metrics(self, epoch: int, train_m: dict, val_m: dict, lr: float) -> None:
        """Write metrics to JSONL log file and print summary."""
        record = {
            "epoch": epoch,
            "train_loss": round(train_m["loss"], 6),
            "train_main_loss": round(train_m["main_loss"], 6),
            "train_conf_loss": round(train_m["conf_loss"], 6),
            "val_loss": round(val_m["loss"], 6),
            "val_main_loss": round(val_m["main_loss"], 6),
            "val_conf_loss": round(val_m["conf_loss"], 6),
            "lr": round(lr, 8),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "model_version": "v2",
        }
        with open(self.metrics_path, "a") as f:
            f.write(json.dumps(record) + "\n")

        self.logger.info(
            f"Epoch {epoch:4d} — "
            f"train_loss={train_m['loss']:.4f} "
            f"(ce_main={train_m['main_loss']:.4f}, "
            f"conf_bce={train_m['conf_loss']:.4f}) | "
            f"val_loss={val_m['loss']:.4f} | "
            f"lr={lr:.6f}"
        )


# ═══════════════════════════════════════════════════════════════════════════
# Data loading
# ═══════════════════════════════════════════════════════════════════════════

def build_synthetic_loaders(
    config: dict,
    tokenizer: CTMProofTokenizer,
    logger: logging.Logger,
) -> tuple:
    """Create train/val DataLoaders from synthetic proof data."""
    training = config.get("training", {})
    batch_size = training.get("batch_size", 16)
    max_length = config.get("tokenizer", {}).get("max_seq_len", 512)
    num_synthetic = training.get("num_synthetic", 2000)

    ds_train = ProofDataset(
        num_synthetic=num_synthetic,
        max_length=max_length,
        split="train",
        tokenizer=tokenizer,
    )
    ds_val = ProofDataset(
        num_synthetic=num_synthetic,
        max_length=max_length,
        split="val",
        tokenizer=tokenizer,
    )

    logger.info(
        f"Synthetic data: train={len(ds_train)}, val={len(ds_val)}, "
        f"max_length={max_length}"
    )

    train_loader = DataLoader(
        ds_train,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        ds_val,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
    )
    return train_loader, val_loader


def build_leandojo_loaders(
    config: dict,
    tokenizer: CTMProofTokenizer,
    logger: logging.Logger,
) -> tuple:
    """Create train/val DataLoaders from Leandojo tactic-state data for V2."""
    training = config.get("training", {})
    batch_size = training.get("batch_size", 16)
    max_length = config.get("tokenizer", {}).get("max_seq_len", 512)
    leandojo_cfg = config.get("leandojo", {})
    leandojo_source = leandojo_cfg.get("source", "cat-searcher/leandojo-benchmark-4-random")
    leandojo_cache = leandojo_cfg.get("cache_dir", None)
    leandojo_max_samples = leandojo_cfg.get("max_samples", None)

    try:
        ds_train = LeandojoDataset(
            split="train",
            tokenizer=tokenizer,
            max_length=max_length,
            source=leandojo_source,
            cache_dir=leandojo_cache,
            max_samples=leandojo_max_samples,
        )
        ds_val = LeandojoDataset(
            split="val",
            tokenizer=tokenizer,
            max_length=max_length,
            source=leandojo_source,
            cache_dir=leandojo_cache,
            max_samples=(
                leandojo_max_samples // 10 if leandojo_max_samples else None
            ),
        )
    except Exception as e:
        logger.error(f"Failed to load Leandojo from HuggingFace: {e}")
        raise RuntimeError(
            f"Leandojo dataset not available. Ensure `pip install datasets pyarrow` "
            f"and network access to HuggingFace.\nError: {e}"
        ) from e

    logger.info(
        f"Leandojo data: train={len(ds_train)}, val={len(ds_val)}, "
        f"max_length={max_length}"
    )
    logger.info(f"  Source: {leandojo_source}")
    logger.info(
        f"  Theorem names (first 3 train): "
        f"{ds_train.get_theorem_names()[:3]}"
    )

    train_loader = DataLoader(
        ds_train,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=4,
        pin_memory=True,
    )
    val_loader = DataLoader(
        ds_val,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=2,
        pin_memory=True,
    )
    return train_loader, val_loader


# ═══════════════════════════════════════════════════════════════════════════
# Config helpers
# ═══════════════════════════════════════════════════════════════════════════

def load_config(config_path: str) -> dict:
    """Load YAML configuration file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def merge_cli_args(config: dict, args: argparse.Namespace) -> dict:
    """Override config values from CLI arguments."""
    if args.epochs is not None:
        config.setdefault("training", {})["n_epochs"] = args.epochs
    if args.batch_size is not None:
        config.setdefault("training", {})["batch_size"] = args.batch_size
    if args.lr is not None:
        config.setdefault("training", {})["lr"] = args.lr
    if args.max_length is not None:
        config.setdefault("tokenizer", {})["max_seq_len"] = args.max_length
    if args.data_source is not None:
        config.setdefault("training", {})["data_source"] = args.data_source
    return config


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="V2 CTM Prover Training — with Transformer-XL + GRU gating",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(PROJECT_ROOT / "configs" / "v2_default.yaml"),
        help="Path to YAML config file",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Number of training epochs (overrides config)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batch size (overrides config)",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Learning rate (overrides config)",
    )
    parser.add_argument(
        "--data",
        dest="data_source",
        type=str,
        choices=["synthetic", "leandojo"],
        default=None,
        help="Data source: synthetic (5 templates) or leandojo (250K tactic-state pairs)",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=None,
        help="Maximum token sequence length (overrides config)",
    )
    parser.add_argument(
        "--log-dir",
        type=str,
        default=str(PROJECT_ROOT / "logs"),
        help="Directory for training logs",
    )
    parser.add_argument(
        "--ckpt-dir",
        type=str,
        default=str(PROJECT_ROOT / "checkpoints" / "v2"),
        help="Directory for model checkpoints",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Resume training from checkpoint path",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Only run validation on existing checkpoint (no training)",
    )
    args = parser.parse_args()

    # Load and merge config
    config = load_config(args.config)
    config = merge_cli_args(config, args)

    data_source = config.get("training", {}).get("data_source", "synthetic")
    training = config.get("training", {})
    n_epochs = training.get("n_epochs", 200)
    batch_size = training.get("batch_size", 16)
    max_length = config.get("tokenizer", {}).get("max_seq_len", 512)

    # Setup
    logger = setup_logging(args.log_dir)
    logger.info("CTM Prover V2 Training — Starting")
    logger.info(f"Config: {args.config}")
    logger.info(f"Data source: {data_source}")
    logger.info(f"Epochs: {n_epochs}, Batch size: {batch_size}")

    device = get_device()

    # Create tokenizer (shared across datasets)
    tokenizer_path = config.get("tokenizer", {}).get("path", None)
    if tokenizer_path and os.path.exists(tokenizer_path):
        tokenizer = CTMProofTokenizer()
        tokenizer.load(tokenizer_path)
        logger.info(f"Loaded BPE tokenizer from {tokenizer_path}, vocab={tokenizer.vocab_size}")
    else:
        tokenizer = CTMProofTokenizer()
    logger.info(f"Tokenizer vocab size: {tokenizer.vocab_size}")

    data_source = config.get("training", {}).get("data_source", "synthetic")

    # Build data loaders
    if data_source == "leandojo":
        train_loader, val_loader = build_leandojo_loaders(
            config, tokenizer, logger
        )
    else:
        train_loader, val_loader = build_synthetic_loaders(
            config, tokenizer, logger
        )

    # Create V2 trainer
    trainer = V2Trainer(
        config=config,
        device=device,
        logger=logger,
        log_dir=args.log_dir,
        ckpt_dir=args.ckpt_dir,
        resume=args.resume,
    )

    # Validation-only mode
    if args.validate_only:
        logger.info("Validation-only mode")
        val_metrics = trainer.validate(val_loader)
        logger.info(
            f"Validation: loss={val_metrics['loss']:.4f}, "
            f"main_loss={val_metrics['main_loss']:.4f}, "
            f"conf_loss={val_metrics['conf_loss']:.4f}"
        )
        return

    # Training loop
    logger.info("=" * 60)
    logger.info(
        f"Training — {n_epochs} epochs, "
        f"{len(train_loader)} batches/epoch, "
        f"{len(val_loader)} val batches"
    )
    logger.info("=" * 60)

    start_time = time.time()

    for epoch in range(trainer.start_epoch, n_epochs):
        epoch_start = time.time()

        # Train
        train_metrics = trainer.train_epoch(train_loader, epoch)
        trainer.scheduler.step()

        # Validate
        val_metrics = trainer.validate(val_loader)

        # Checkpoint
        val_loss = val_metrics["loss"]
        is_best = val_loss < trainer.best_val_loss
        if is_best:
            trainer.best_val_loss = val_loss

        ckpt_path = trainer.save_checkpoint(epoch, val_loss, is_best)

        # Log
        current_lr = trainer.optimizer.param_groups[0]["lr"]
        trainer.log_metrics(epoch, train_metrics, val_metrics, current_lr)

        if is_best:
            logger.info(f"  → New best model saved: {ckpt_path}")

        epoch_time = time.time() - epoch_start
        logger.debug(f"  Epoch time: {epoch_time:.1f}s")

    # End-of-training summary
    total_time = time.time() - start_time
    logger.info("=" * 60)
    logger.info(
        f"Training complete — {total_time:.0f}s "
        f"({total_time / 60:.1f} min)"
    )
    logger.info(f"Best val loss: {trainer.best_val_loss:.4f}")
    logger.info(f"Checkpoints: {trainer.ckpt_dir.resolve()}")
    logger.info(f"Metrics log: {trainer.metrics_path.resolve()}")


if __name__ == "__main__":
    main()
