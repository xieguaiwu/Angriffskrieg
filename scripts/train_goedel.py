#!/usr/bin/env python3
"""Goedel SFT-v2 training script for CTM Prover — shard-aware edition.

Loads pre-tokenized Goedel data from shard files (``data/goedel_shard_*.pt``)
or a single ``.pt`` cache file. Trains the CTM Prover model to generate Lean 4
proofs conditioned on theorem statements.

Key differences from the old ``train_goedel.py``:
    - **Shard loading**: ``--use-shards`` loads from ``goedel_shards.json``
      and lazily loads shards into memory, supporting the full 1.7M dataset.
    - **Single GPU**: DataParallel is disabled. Use ``CUDA_VISIBLE_DEVICES=0``
      to isolate training to one GPU (avoids multi-process conflicts).
    - **Padding fix**: Labels now use ``ignore_index=-100`` for pad positions
      (fixed upstream in ``prep_goedel_full.py``).

Usage::

    # Full 1.7M training with shard loading
    export CUDA_VISIBLE_DEVICES=0
    python scripts/train_goedel.py --use-shards --epochs 200 --batch-size 16

    # Legacy 5K single-file training (backward compatible)
    python scripts/train_goedel.py --epochs 200 --batch-size 16

    # Resume from checkpoint
    python scripts/train_goedel.py --use-shards --resume checkpoints/best_model_goedel.pt
"""

import argparse
import json
import logging
import os
import sys
import time
from collections import OrderedDict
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

def setup_logging(log_dir: str, log_file: str = "train_goedel.log") -> logging.Logger:
    """Configure file + stdout logging."""
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, log_file)

    logger = logging.getLogger("ctm_goedel")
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
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "all")
        n_gpu = torch.cuda.device_count()
        print(f"Using CUDA — {n_gpu} GPU(s) visible "
              f"(CUDA_VISIBLE_DEVICES={visible})")
        for i in range(n_gpu):
            props = torch.cuda.get_device_properties(i)
            print(f"  GPU {i}: {props.name} ({props.total_memory / 1e9:.1f} GB)")
    else:
        device = torch.device("cpu")
        print("No CUDA device, using CPU")
    return device


# ════════════════════════════════════════════════════════════════════════════
# Pre-tokenized Goedel Dataset (single-file mode, backward compatible)
# ════════════════════════════════════════════════════════════════════════════

class PreTokenizedGoedelDataset(Dataset):
    """Loads pre-tokenized Goedel SFT-v2 samples from a single ``.pt`` cache.

    Each element is a dict with ``theorem_tokens``, ``attention_mask``, and
    ``labels`` tensors of shape ``(max_length,)``.
    """

    def __init__(
        self,
        cache_path: str,
        max_samples: Optional[int] = None,
        logger: Optional[logging.Logger] = None,
    ):
        self.logger = logger or logging.getLogger(__name__)

        if not os.path.exists(cache_path):
            raise FileNotFoundError(
                f"Pre-tokenized cache not found at {cache_path}. "
                f"Run 'python scripts/prep_goedel.py' first."
            )

        self.logger.info("Loading pre-tokenized Goedel data from %s...", cache_path)
        self._data = torch.load(cache_path, map_location="cpu", weights_only=False)

        if max_samples is not None and max_samples < len(self._data):
            self._data = self._data[:max_samples]

        self.logger.info("Loaded %d pre-tokenized samples", len(self._data))

    def __len__(self) -> int:
        return len(self._data)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return self._data[idx]


# ════════════════════════════════════════════════════════════════════════════
# Sharded Goedel Dataset (full 1.7M mode)
# ════════════════════════════════════════════════════════════════════════════

class ShardedGoedelDataset(Dataset):
    """Lazy-loading dataset that reads Goedel samples from shard files.

    Uses a small LRU-style shard cache to avoid loading all 10+ GB into RAM.
    The shard index (``goedel_shards.json``) is produced by
    ``prep_goedel_full.py``.

    Args:
        index_path: Path to ``goedel_shards.json``.
        shard_dir: Directory containing ``goedel_shard_*.pt`` files.
        max_samples: Truncate to first N samples (for debugging).
        shard_cache_size: Number of shards to keep in memory (default: 4).
            When preload_all=True, this is overridden to fit all shards.
        preload_all: If True, load all shards into memory at init time.
            Much faster training at the cost of ~11 GB RAM.
        logger: Logger instance.
    """

    def __init__(
        self,
        index_path: str,
        shard_dir: str,
        max_samples: Optional[int] = None,
        shard_cache_size: int = 4,
        preload_all: bool = True,
        logger: Optional[logging.Logger] = None,
    ):
        self.logger = logger or logging.getLogger(__name__)

        if not os.path.exists(index_path):
            raise FileNotFoundError(
                f"Shard index not found at {index_path}. "
                f"Run 'python scripts/prep_goedel_full.py' first."
            )

        with open(index_path, "r") as f:
            self._index = json.load(f)

        self.shard_dir = shard_dir
        self.ignore_index = self._index.get("ignore_index", -100)
        self.shard_cache_size = shard_cache_size
        self.preload_all = preload_all

        # Build global → (shard_id, offset) mapping and load shard metadata
        self._samples: List[Tuple[int, int]] = []  # (shard_id, offset)
        self._shard_paths: Dict[int, str] = {}
        self._shard_counts: Dict[int, int] = {}

        for shard_info in self._index["shards"]:
            sid = shard_info["id"]
            count = shard_info["count"]
            path = os.path.join(shard_dir, shard_info["path"])
            if not os.path.exists(path):
                self.logger.warning("Shard file missing: %s — skipping", path)
                continue
            self._shard_paths[sid] = path
            self._shard_counts[sid] = count
            for offset in range(count):
                self._samples.append((sid, offset))

        if max_samples is not None and max_samples < len(self._samples):
            self._samples = self._samples[:max_samples]

        # LRU shard cache: {shard_id: list_of_samples}
        self._shard_cache: OrderedDict[int, List[Dict[str, torch.Tensor]]] = (
            OrderedDict()
        )

        # Preload all shards if requested (much faster, uses ~11 GB RAM)
        if self.preload_all and len(self._shard_paths) > 0:
            self.logger.info(
                "Preloading all %d shards into memory (~%.0f MB)...",
                len(self._shard_paths),
                sum(s["size_mb"] for s in self._index["shards"]),
            )
            t0 = time.time()
            for sid in sorted(self._shard_paths.keys()):
                self._load_shard(sid)
            self.shard_cache_size = len(self._shard_paths)
            self.logger.info(
                "All %d shards preloaded in %.1fs",
                len(self._shard_paths), time.time() - t0,
            )

        self.logger.info(
            "Sharded dataset: %d samples across %d shards "
            "(cache_size=%d, ignore_index=%d)",
            len(self._samples),
            len(self._shard_paths),
            self.shard_cache_size,
            self.ignore_index,
        )

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        shard_id, offset = self._samples[idx]

        # Load shard into cache if not present
        if shard_id not in self._shard_cache:
            self._load_shard(shard_id)

        return self._shard_cache[shard_id][offset]

    def _load_shard(self, shard_id: int) -> None:
        """Load a shard into the LRU cache, evicting oldest if full."""
        # Evict if cache is full
        while len(self._shard_cache) >= self.shard_cache_size:
            self._shard_cache.popitem(last=False)  # FIFO eviction

        path = self._shard_paths[shard_id]
        self.logger.debug("Loading shard %d from %s", shard_id, path)
        data = torch.load(path, map_location="cpu", weights_only=False)
        self._shard_cache[shard_id] = data


# ════════════════════════════════════════════════════════════════════════════
# Trainer (single-GPU, no DataParallel)
# ════════════════════════════════════════════════════════════════════════════

class Trainer:
    """CTM trainer for Goedel SFT-v2 data (single GPU)."""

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
        ignore_index: int = -100,
    ):
        self.device = device
        self.logger = logger
        self.batch_size = batch_size
        self.grad_clip = grad_clip
        self.config = config
        self.ignore_index = ignore_index

        self.ckpt_dir = Path(ckpt_dir)
        self.log_dir = Path(log_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.log_dir / "metrics_goedel.jsonl"

        # Model — single GPU only (no DataParallel to avoid conflicts)
        self.model = CTMProverModel(config).to(device)

        # Optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
        )
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=200,
        )

        self.start_epoch = 0
        self.best_val_loss = float("inf")

        # Log model stats
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable = sum(p.numel() for p in self.model.parameters()
                        if p.requires_grad)
        self.logger.info("Model: %d total params, %d trainable",
                         total_params, trainable)
        self.logger.info(
            "Config: D=%d, vocab=%d, T_max=%d, D_out=%d, ignore_index=%d",
            config.D, config.vocab_size, config.T_max, config.D_out,
            self.ignore_index,
        )

        if resume:
            self._load_checkpoint(resume)

    def update_scheduler_tmax(self, n_epochs: int) -> None:
        """Re-create scheduler with the correct T_max."""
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

            loss_dict = ctm_prover_loss(
                output, batch_labels, ignore_index=self.ignore_index,
            )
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
                loss_dict = ctm_prover_loss(
                    output, batch_labels, ignore_index=self.ignore_index,
                )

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

    def save_checkpoint(self, epoch: int, val_loss: float,
                        is_best: bool) -> Path:
        """Save model checkpoint."""
        ckpt = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "loss": val_loss,
            "config": self.config,
        }
        path = (
            self.ckpt_dir / "best_model_goedel.pt"
            if is_best
            else self.ckpt_dir / f"checkpoint_goedel_epoch_{epoch:04d}.pt"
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
        if (ckpt_cfg and hasattr(ckpt_cfg, "vocab_size")
                and ckpt_cfg.vocab_size != self.config.vocab_size):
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

        self.model.load_state_dict(ckpt_state, strict=False)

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
        description="CTM Prover — Goedel SFT-v2 + BPE training (shard-aware)",
    )
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--D", type=int, default=256,
                        help="Latent neuron count")
    parser.add_argument("--T-max", type=int, default=64,
                        help="Max internal ticks")
    parser.add_argument("--tokenizer-path", type=str,
                        default=str(PROJECT_ROOT / "data"
                                     / "bpe_leandojo_8192.json"))
    parser.add_argument("--cache-path", type=str,
                        default=str(PROJECT_ROOT / "data" / "goedel_5k.pt"),
                        help="Single .pt cache (legacy mode)")
    parser.add_argument("--use-shards", action="store_true",
                        help="Load from shard files instead of single cache")
    parser.add_argument("--shard-dir", type=str,
                        default=str(PROJECT_ROOT / "data"),
                        help="Directory containing shard .pt files")
    parser.add_argument("--shard-index", type=str,
                        default="goedel_shards.json",
                        help="Shard index filename (relative to --shard-dir)")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Limit to first N samples (debugging)")
    parser.add_argument("--ckpt-dir", type=str,
                        default=str(PROJECT_ROOT / "checkpoints"))
    parser.add_argument("--log-dir", type=str,
                        default=str(PROJECT_ROOT / "logs"))
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--ignore-index", type=int, default=-100,
                        help="CE loss ignore_index (default: -100)")
    args = parser.parse_args()

    # ── Setup ──────────────────────────────────────────────────────────
    logger = setup_logging(args.log_dir)
    device = get_device()

    logger.info("=" * 60)
    logger.info("CTM Prover — Goedel SFT-v2 + BPE Training")
    logger.info("=" * 60)
    logger.info("Epochs=%d, Batch=%d, LR=%.1e, MaxLen=%d, Vocab=%d",
                args.epochs, args.batch_size, args.lr,
                args.max_length, args.vocab_size)
    logger.info("Model: D=%d, T_max=%d, use_shards=%s",
                args.D, args.T_max, args.use_shards)

    # ── BPE Tokenizer ──────────────────────────────────────────────────
    tokenizer = CTMProofTokenizer()
    if os.path.exists(args.tokenizer_path):
        tokenizer.load(args.tokenizer_path)
        logger.info("Loaded BPE tokenizer: vocab=%d from %s",
                     tokenizer.vocab_size, args.tokenizer_path)
    else:
        logger.warning(
            "BPE tokenizer %s not found — falling back to built-in (vocab=%d)",
            args.tokenizer_path, tokenizer.vocab_size,
        )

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
    logger.info(
        "CTMConfig: D=%d, vocab=%d, T_max=%d, d_model=%d, conf_threshold=%.1f",
        ctm_config.D, ctm_config.vocab_size, ctm_config.T_max,
        ctm_config.d_model, ctm_config.conf_threshold,
    )

    # ── Data ───────────────────────────────────────────────────────────
    ignore_index = args.ignore_index

    if args.use_shards:
        # ── Sharded mode (full 1.7M) ───────────────────────────────
        index_path = os.path.join(args.shard_dir, args.shard_index)
        if not os.path.exists(index_path):
            logger.error(
                "Shard index not found at %s. "
                "Run 'python scripts/prep_goedel_full.py' first.",
                index_path,
            )
            sys.exit(1)

        logger.info("Loading sharded dataset from %s", index_path)
        train_ds = ShardedGoedelDataset(
            index_path=index_path,
            shard_dir=args.shard_dir,
            max_samples=args.max_samples,
            shard_cache_size=35,  # Hold all shards after first epoch
            preload_all=False,     # Lazy loading: first epoch fills cache
            logger=logger,
        )
        # Read ignore_index from the shard index
        if train_ds.ignore_index != args.ignore_index:
            logger.info(
                "Using ignore_index=%d from shard index "
                "(overriding CLI default %d)",
                train_ds.ignore_index, args.ignore_index,
            )
            ignore_index = train_ds.ignore_index

    else:
        # ── Legacy single-file mode (backward compatible) ──────────
        if not os.path.exists(args.cache_path):
            logger.error(
                "Pre-tokenized cache not found at %s. "
                "Run 'python scripts/prep_goedel.py' first, "
                "or use --use-shards for full dataset.",
                args.cache_path,
            )
            sys.exit(1)

        logger.info("Loading single-cache dataset from %s", args.cache_path)
        train_ds = PreTokenizedGoedelDataset(
            cache_path=args.cache_path,
            max_samples=args.max_samples,
            logger=logger,
        )

    # Split: 80% train, 20% val
    n_total = len(train_ds)
    n_train = int(n_total * 0.8)
    n_val = n_total - n_train
    train_subset, val_subset = torch.utils.data.random_split(
        train_ds, [n_train, n_val],
        generator=torch.Generator().manual_seed(42),
    )

    # For sharded datasets, use fewer workers to avoid shard-cache thrashing
    n_workers = 4 if torch.cuda.is_available() else 0
    if args.use_shards:
        n_workers = 0  # Shard cache is not thread-safe; use main process
        logger.info("Shard mode: num_workers=0 (cache not fork-safe)")

    train_loader = DataLoader(
        train_subset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=n_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=min(n_workers, 2),
        pin_memory=torch.cuda.is_available(),
    )

    logger.info("Train: %d samples, %d batches/epoch",
                n_train, len(train_loader))
    logger.info("Val:   %d samples, %d batches",
                n_val, len(val_loader))

    # ── Trainer (single GPU) ───────────────────────────────────────────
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
        ignore_index=ignore_index,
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
            logger.info("  → New best: %s (val_loss=%.4f)",
                        ckpt_path, val_loss)

        epoch_time = time.time() - epoch_start
        logger.debug("  Epoch time: %.1fs", epoch_time)

    # ── Summary ────────────────────────────────────────────────────────
    total_time = time.time() - start_time
    logger.info("=" * 60)
    logger.info("Training complete — %.0fs (%.1f min)",
                total_time, total_time / 60)
    logger.info("Best val loss: %.4f", trainer.best_val_loss)
    logger.info("Checkpoints: %s", trainer.ckpt_dir.resolve())
    logger.info("Metrics:     %s", trainer.metrics_path.resolve())


if __name__ == "__main__":
    main()
