"""CTM Prover loss function — two-tick selection loss with conf_head BCE.

Reference: Sakana CTM 2025, Eq.11 (arXiv:2505.05522)

The two-tick selection loss dynamically chooses the best and most confident
ticks for each position in the batch:

    1. Compute per-tick (position) cross-entropy L_t for each tick t
    2. Compute per-tick confidence C_t = 1 − normalized_entropy(softmax(y^t))
    3. Select t1 = argmin(L)  (best prediction) and t2 = argmax(C)  (most certain)
    4. Loss = (L_{t1} + L_{t2}) / 2

Confidence head (conf_head) BCE training:
    - For each tick t, determine if the prediction is correct
      (argmax(logits[b, t]) == labels[b, t])
    - Train conf_head with BCE(conf_head[b, t], correct[b, t])
    - Added as conf_loss with lambda_conf = 1.0
"""

import math
import torch
import torch.nn.functional as F
from typing import Dict


LAMBDA_CONF = 1.0  # weight for confidence head BCE


def ctm_prover_loss(
    model_output: Dict[str, torch.Tensor],
    labels: torch.Tensor,
    ignore_index: int = -100,
    pad_token_id: int = 0,
) -> Dict[str, torch.Tensor]:
    """CTM two-tick selection loss with confidence head BCE (Eq.11).

    Args:
        model_output: dict from CTMProverModel.forward() containing:
            - tactic_logits: (B, T, V)  per-tick next-token logits over vocab
            - confidence:    (B, T)     per-tick confidence from conf_head
        labels: (B, T)  next-token target labels (same T as logits).
            Positions with ignore_index are excluded from CE and BCE.
        ignore_index: int, positions with this label value are ignored in loss.
        pad_token_id: int, positions with this label value are re-mapped to
            ignore_index to exclude padding tokens from loss (default: 0).

    Returns:
        dict with keys:
            loss:      scalar total loss = main_loss + lambda_conf * conf_loss
            main_loss: scalar two-tick selection loss
            conf_loss: scalar BCE loss on confidence head
            conf_loss_lambda: scalar lambda_conf for scaling

    Raises:
        ValueError: if tactic_logits or labels contain NaN.
    """
    logits = model_output["tactic_logits"]  # (B, T, V)
    confidence = model_output["confidence"]  # (B, T)
    B, T, V = logits.shape

    if torch.isnan(logits).any():
        raise ValueError("ctm_prover_loss received NaN logits")
    if torch.isnan(labels.float()).any():
        raise ValueError("ctm_prover_loss received NaN labels")
    if labels.shape != (B, T):
        # Auto-truncate labels to tick dimension T
        if labels.dim() == 2 and labels.size(0) == B and labels.size(1) >= T:
            labels = labels[:, :T].contiguous()
        else:
            raise ValueError(
                f"Shape mismatch: logits ({B},{T},{V}), labels {labels.shape}. "
                f"Expected (B, T) where T={T}."
            )

    # --- Map padding positions to ignore_index (B4 fix: exclude pad from loss) ---
    if pad_token_id is not None and pad_token_id != ignore_index:
        labels = labels.clone()
        labels[labels == pad_token_id] = ignore_index

    # --- Per-position cross-entropy loss (over vocabulary) ---
    per_tick_ce = F.cross_entropy(
        logits.reshape(B * T, V),
        labels.reshape(B * T),
        reduction="none",
        ignore_index=ignore_index,
    ).reshape(B, T)  # (B, T)

    # Mean over batch per tick → (T,)
    valid_mask = (labels != ignore_index).float()  # (B, T)
    valid_count = valid_mask.sum(dim=0).clamp(min=1)  # (T,)
    per_tick_loss = (per_tick_ce * valid_mask).sum(dim=0) / valid_count  # (T,)

    # --- Per-tick confidence from entropy ---
    probs = F.softmax(logits, dim=-1)  # (B, T, V)
    entropy = -(probs * (probs + 1e-8).log()).sum(dim=-1)  # (B, T)
    max_entropy = math.log(V) if V > 1 else 1.0
    entropy_confidence = 1.0 - entropy / max_entropy  # (B, T)

    # --- Mean over all ticks (replacing two-tick argmin selection) ---
    # Original two-tick selection (argmin) collapses when labels share
    # boilerplate prefixes — the model trivially minimises loss by
    # predicting only the easy prefix tokens. Mean forces learning of
    # ALL positions, making the loss meaningful.
    # See docs/REVIEW_OVERFIT.md for the full analysis.
    main_loss = per_tick_loss.mean()  # (scalar) mean CE over all T ticks

    # --- Confidence head BCE (B1) ---
    # For each (b, t): is the predicted token correct?
    pred_tokens = logits.argmax(dim=-1)  # (B, T)
    correct = (pred_tokens == labels).float()  # (B, T)
    # Mask ignored positions (they don't contribute to BCE either)
    correct = correct * valid_mask

    # BCE: conf_head should predict correctness
    valid_count_bce = valid_mask.sum().clamp(min=1)
    conf_loss = F.binary_cross_entropy(
        confidence.clamp(min=1e-7, max=1 - 1e-7),
        correct,
        reduction="none",
    )
    conf_loss = (conf_loss * valid_mask).sum() / valid_count_bce

    # --- Total loss ---
    total_loss = main_loss + LAMBDA_CONF * conf_loss

    return {
        "loss": total_loss,
        "main_loss": main_loss,
        "conf_loss": conf_loss,
        "conf_loss_lambda": torch.tensor(LAMBDA_CONF, device=logits.device),
    }


def ctm_prover_loss_detailed(
    model_output: Dict[str, torch.Tensor],
    labels: torch.Tensor,
    ignore_index: int = -100,
    pad_token_id: int = 0,
) -> Dict[str, torch.Tensor]:
    """Two-tick selection loss with detailed metrics for monitoring.

    Returns a dict with all keys from ctm_prover_loss plus:
        per_tick_loss: (T,)  mean CE loss per tick
        mean_conf:     (T,)  mean entropy confidence per tick
        t1:            scalar argmin loss tick index
        t2:            scalar argmax confidence tick index
        loss_t1:       scalar loss at t1
        loss_t2:       scalar loss at t2
    """
    logits = model_output["tactic_logits"]
    confidence = model_output["confidence"]
    B, T, V = logits.shape

    labels = labels.to(logits.device)

    if labels.shape != (B, T):
        # Auto-truncate labels to tick dimension T
        if labels.dim() == 2 and labels.size(0) == B and labels.size(1) >= T:
            labels = labels[:, :T].contiguous()
        else:
            raise ValueError(
                f"Shape mismatch: logits ({B},{T},{V}), labels {labels.shape}. "
                f"Expected (B, T) where T={T}."
            )

    # --- Map padding positions to ignore_index (B4 fix: exclude pad from loss) ---
    if pad_token_id is not None and pad_token_id != ignore_index:
        labels = labels.clone()
        labels[labels == pad_token_id] = ignore_index

    per_tick_ce = F.cross_entropy(
        logits.reshape(B * T, V),
        labels.reshape(B * T),
        reduction="none",
        ignore_index=ignore_index,
    ).reshape(B, T)

    valid_mask = (labels != ignore_index).float()
    valid_count = valid_mask.sum(dim=0).clamp(min=1)
    per_tick_loss = (per_tick_ce * valid_mask).sum(dim=0) / valid_count

    probs = F.softmax(logits, dim=-1)
    entropy = -(probs * (probs + 1e-8).log()).sum(dim=-1)
    max_entropy = math.log(V) if V > 1 else 1.0
    entropy_confidence = 1.0 - entropy / max_entropy

    mean_conf = (entropy_confidence * valid_mask).sum(dim=0) / valid_count

    # Mean over all ticks (not argmin selection, which collapses on boilerplate prefixes)
    # See docs/REVIEW_OVERFIT.md for analysis.
    main_loss = per_tick_loss.mean()
    loss_t1 = per_tick_loss[0]  # kept for backward compat
    loss_t2 = per_tick_loss[-1]

    # Confidence head BCE
    pred_tokens = logits.argmax(dim=-1)
    correct = (pred_tokens == labels).float()
    correct = correct * valid_mask
    valid_count_bce = valid_mask.sum().clamp(min=1)
    conf_loss = F.binary_cross_entropy(
        confidence.clamp(min=1e-7, max=1 - 1e-7),
        correct,
        reduction="none",
    )
    conf_loss = (conf_loss * valid_mask).sum() / valid_count_bce

    main_loss = (loss_t1 + loss_t2) / 2.0
    total_loss = main_loss + LAMBDA_CONF * conf_loss

    return {
        "loss": total_loss,
        "main_loss": main_loss,
        "conf_loss": conf_loss,
        "conf_loss_lambda": torch.tensor(LAMBDA_CONF, device=logits.device),
        "per_tick_loss": per_tick_loss,
        "mean_conf": mean_conf,
        "t1": torch.tensor(0, device=logits.device),
        "t2": torch.tensor(T-1, device=logits.device),
        "loss_t1": loss_t1,
        "loss_t2": loss_t2,
    }
