#!/usr/bin/env python3
"""CTM Prover training script — supports synthetic and MiniF2F data.

Usage::

    # Synthetic data (fast prototyping)
    python scripts/train.py --data synthetic --epochs 10 --batch-size 8

    # MiniF2F data (real Lean 4 theorems)
    python scripts/train.py --data minif2f --epochs 100 --batch-size 4

    # Resume from checkpoint
    python scripts/train.py --resume checkpoints/best_model.pt

    # Run on remote server: ./scripts/train_remote.sh train
"""

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import yaml

# Ensure project modules are importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "python"))
sys.path.insert(0, str(PROJECT_ROOT))

from ctm import CTMConfig, CTMProverModel
from ctm.loss import ctm_prover_loss, ctm_prover_loss_detailed

from data import ProofDataset, CTMProofTokenizer, MiniF2FDataset, LeandojoDataset


# ═══════════════════════════════════════════════════════════════════════════
# Logging
# ═══════════════════════════════════════════════════════════════════════════

def setup_logging(log_dir: str, log_file: str = "train.log") -> logging.Logger:
    """Configure file + stdout logging."""
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, log_file)

    logger = logging.getLogger("ctm_train")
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
# Trainer
# ═══════════════════════════════════════════════════════════════════════════

class Trainer:
    """Handles model init, training loop, validation, and checkpointing."""

    def __init__(
        self,
        config: dict,
        device: torch.device,
        logger: logging.Logger,
        log_dir: str = "logs",
        ckpt_dir: str = "checkpoints",
        resume: Optional[str] = None,
    ):
        self.device = device
        self.logger = logger

        # Model config — filter to only valid CTMConfig fields
        import dataclasses
        valid_fields = {f.name for f in dataclasses.fields(CTMConfig)}
        model_kwargs = {
            k: v for k, v in config.get("model", {}).items()
            if k in valid_fields
        }
        self.ctm_config = CTMConfig(**model_kwargs)

        # Training params
        training = config.get("training", {})
        self.learning_rate = training.get("lr", 1e-4)
        self.batch_size = training.get("batch_size", 8)
        self.n_epochs = training.get("n_epochs", 100)
        self.grad_clip = training.get("grad_clip", 1.0)
        weight_decay = training.get("weight_decay", 1e-5)

        # Paths
        paths = config.get("paths", {})
        self.ckpt_dir = Path(paths.get("checkpoint_dir", ckpt_dir))
        self.log_dir = Path(paths.get("log_dir", log_dir))
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # JSON log file (machine-readable metrics)
        self.metrics_path = self.log_dir / "metrics.jsonl"

        # Model + optimizer + scheduler
        self.model = CTMProverModel(self.ctm_config).to(device)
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

        # Resume from checkpoint if requested
        if resume is not None:
            self._load_checkpoint(resume)

        total_params = self.model.count_parameters()["total"]
        self.logger.info(f"Model: {total_params:,} parameters")
        self.logger.info(f"Device: {device}")
        self.logger.info(
            f"Batch size: {self.batch_size}, "
            f"LR: {self.learning_rate}, "
            f"Epochs: {self.n_epochs}"
        )

    # ── Training / Validation ─────────────────────────────────────────

    def train_epoch(
        self,
        loader: DataLoader,
        epoch: int,
    ) -> Dict[str, float]:
        """Run one training epoch.

        Returns:
            dict with averaged metrics: loss, main_loss, conf_loss.
        """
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

            # Forward pass
            output = self.model(tokens, padding_mask=attn_mask)

            # Truncate labels to match tick dimension (T = output ticks)
            T = output["tactic_logits"].shape[1]
            batch_labels = labels[:, :T] if labels.shape[1] > T else labels

            loss_dict = ctm_prover_loss(output, batch_labels)
            loss = loss_dict["loss"]

            # Backward pass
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

            # Log every 50 batches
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
        """Run validation pass.

        Returns:
            dict with averaged metrics.
        """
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

                output = self.model(tokens, padding_mask=attn_mask)

                # Truncate labels to match tick dimension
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
        """Save model checkpoint. Returns the file path."""
        ckpt = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "loss": val_loss,
            "config": self.ctm_config,
        }

        if is_best:
            path = self.ckpt_dir / "best_model.pt"
        else:
            path = self.ckpt_dir / f"checkpoint_epoch_{epoch:04d}.pt"

        torch.save(ckpt, path)
        return path

    def _load_checkpoint(self, path: str) -> None:
        """Load model state from a checkpoint file.

        Handles vocab size expansion: if the checkpoint has a smaller
        vocabulary than the current config, embedding and output layers
        are expanded with random initialization for new tokens.
        """
        self.logger.info(f"Resuming from checkpoint: {path}")
        ckpt = torch.load(path, map_location=self.device, weights_only=False)

        ckpt_state = ckpt["model_state_dict"]
        ckpt_config = ckpt.get("config", None)

        # Remove batch-dependent sync matrix buffers (they will be re-initialized)
        # These are running accumulators that depend on training batch size.
        for buf_key in ["core.sync_matrix.alpha_out", "core.sync_matrix.beta_out",
                        "core.sync_matrix.alpha_action", "core.sync_matrix.beta_action"]:
            ckpt_state.pop(buf_key, None)

        # Check for vocab size mismatch (expansion or reduction)
        if (ckpt_config is not None and
                hasattr(ckpt_config, 'vocab_size') and
                ckpt_config.vocab_size != self.ctm_config.vocab_size):
            old_vocab = ckpt_config.vocab_size
            new_vocab = self.ctm_config.vocab_size
            self.logger.info(f"Adapting vocab: {old_vocab} → {new_vocab}")

            # Adapt encoder embedding
            if 'encoder.embedding.weight' in ckpt_state:
                old_embed = ckpt_state['encoder.embedding.weight']
                d_model = old_embed.shape[1]
                new_embed = old_embed.new_empty(new_vocab, d_model)
                nn.init.normal_(new_embed, mean=0.0, std=0.02)
                copy_size = min(old_vocab, new_vocab)
                new_embed[:copy_size] = old_embed[:copy_size]
                ckpt_state['encoder.embedding.weight'] = new_embed

            # Adapt output projection
            if 'output_projection.weight' in ckpt_state:
                old_weight = ckpt_state['output_projection.weight']
                old_bias = ckpt_state['output_projection.bias']
                N = old_weight.shape[1]

                new_weight = old_weight.new_empty(new_vocab, N)
                nn.init.kaiming_uniform_(new_weight, a=5 ** 0.5)
                new_bias = old_bias.new_empty(new_vocab)
                bound = 1.0 / (N ** 0.5) if N > 0 else 1.0
                nn.init.uniform_(new_bias, -bound, bound)

                copy_size = min(old_vocab, new_vocab)
                new_weight[:copy_size] = old_weight[:copy_size]
                new_bias[:copy_size] = old_bias[:copy_size]
                ckpt_state['output_projection.weight'] = new_weight
                ckpt_state['output_projection.bias'] = new_bias

        self.model.load_state_dict(ckpt_state, strict=False)

        # Handle optimizer state: skip if vocab changed (Adam buffers mismatch)
        vocab_changed = (ckpt_config is not None and
                          hasattr(ckpt_config, 'vocab_size') and
                          ckpt_config.vocab_size != self.ctm_config.vocab_size)
        if not vocab_changed:
            self.optimizer.load_state_dict(ckpt.get("optimizer_state_dict", {}))
        else:
            self.logger.info(
                "Skipping optimizer state load (vocab expanded, reinitializing Adam)"
            )
            # Only load scheduler if available
            pass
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
# Data loading helpers
# ═══════════════════════════════════════════════════════════════════════════

def build_synthetic_loaders(
    config: dict,
    tokenizer: CTMProofTokenizer,
    logger: logging.Logger,
) -> tuple:
    """Create train/val DataLoaders from synthetic proof data.

    Uses the existing ``ProofDataset`` with five theorem templates.
    """
    training = config.get("training", {})
    batch_size = training.get("batch_size", 8)
    max_length = config.get("tokenizer", {}).get("max_seq_len", 512)
    num_synthetic = training.get("num_synthetic", 500)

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


def build_minif2f_loaders(
    config: dict,
    tokenizer: CTMProofTokenizer,
    logger: logging.Logger,
) -> tuple:
    """Create train/val DataLoaders from MiniF2F theorem statements.

    Uses the ``MiniF2FDataset`` to download or load cached Lean 4 theorems.
    The validation split is used for training (244 theorems) and test for
    validation (244 theorems), since MiniF2F has no official train split.
    """
    training = config.get("training", {})
    batch_size = training.get("batch_size", 8)
    max_length = config.get("tokenizer", {}).get("max_seq_len", 512)
    minif2f_source = config.get("minif2f", {}).get("source", "cat-searcher/minif2f-lean4")
    minif2f_mode = config.get("minif2f", {}).get("mode", "with_header")
    minif2f_cache = config.get("minif2f", {}).get("cache_dir", None)

    try:
        ds_train = MiniF2FDataset(
            source=minif2f_source,
            split="validation",  # 244 theorems — used as train
            tokenizer=tokenizer,
            max_length=max_length,
            mode=minif2f_mode,
            cache_dir=minif2f_cache,
        )
        ds_val = MiniF2FDataset(
            source=minif2f_source,
            split="test",  # 244 theorems — used as val
            tokenizer=tokenizer,
            max_length=max_length,
            mode=minif2f_mode,
            cache_dir=minif2f_cache,
        )
    except Exception as e:
        logger.error(f"Failed to load MiniF2F from HuggingFace: {e}")
        logger.info(
            "Falling back to local JSONL. "
            "Run `python -c \"from data import convert_minif2f_to_jsonl; "
            "convert_minif2f_to_jsonl()\"` to pre-download."
        )
        # Try local JSONL fallback
        local_path = config.get("minif2f", {}).get(
            "local_path",
            str(PROJECT_ROOT / "data" / "minif2f.jsonl"),
        )
        if os.path.exists(local_path):
            ds_train = MiniF2FDataset(
                source=local_path,
                split="validation",
                tokenizer=tokenizer,
                max_length=max_length,
                mode=minif2f_mode,
            )
            ds_val = MiniF2FDataset(
                source=local_path,
                split="test",
                tokenizer=tokenizer,
                max_length=max_length,
                mode=minif2f_mode,
            )
        else:
            raise RuntimeError(
                f"MiniF2F not available. Download it first: "
                f"pip install datasets pyarrow && "
                f"python -c \"from data import convert_minif2f_to_jsonl; "
                f"convert_minif2f_to_jsonl()\""
            ) from e

    logger.info(
        f"MiniF2F data: train={len(ds_train)}, val={len(ds_val)}, "
        f"mode={minif2f_mode}, max_length={max_length}"
    )
    logger.info(f"  Source: {minif2f_source}")
    logger.info(
        f"  Problem IDs (first 3 train): "
        f"{ds_train.get_problem_ids()[:3]}"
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
    """Create train/val DataLoaders from Leandojo tactic-state data.

    Uses the ``LeandojoDataset`` to load ~250K tactic-state pairs from
    mathlib4.  The training split (250K) is used for training, the validation
    split (4.3K) for validation, and test (4.5K) is held out.
    """
    training = config.get("training", {})
    batch_size = training.get("batch_size", 8)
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
        description="CTM Prover Training — Lean 4 theorem proving with CTM",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(PROJECT_ROOT / "configs" / "default.yaml"),
        help="Path to YAML config file",
    )
    parser.add_argument(
        "--data",
        dest="data_source",
        type=str,
        choices=["synthetic", "minif2f", "leandojo"],
        default=None,
        help="Data source: synthetic (5 templates), minif2f (Lean 4 theorems), or leandojo (250K tactic-state pairs)",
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
        default=str(PROJECT_ROOT / "checkpoints"),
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
    n_epochs = training.get("n_epochs", 100)
    batch_size = training.get("batch_size", 8)
    max_length = config.get("tokenizer", {}).get("max_seq_len", 512)

    # Setup
    logger = setup_logging(args.log_dir)
    logger.info("CTM Prover Training — Starting")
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

    # Build data loaders
    if data_source == "minif2f":
        train_loader, val_loader = build_minif2f_loaders(
            config, tokenizer, logger
        )
    elif data_source == "leandojo":
        train_loader, val_loader = build_leandojo_loaders(
            config, tokenizer, logger
        )
    else:
        train_loader, val_loader = build_synthetic_loaders(
            config, tokenizer, logger
        )

    # Create trainer
    trainer = Trainer(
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
