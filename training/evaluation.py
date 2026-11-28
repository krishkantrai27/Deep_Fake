"""Model evaluation logic for baseline frame-level deepfake detection.

Computes loss, probabilities, ROC curve, and comprehensive classification metrics.
"""

from __future__ import annotations

from typing import Any, Sequence
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from training.metrics import (
    calculate_auc,
    calculate_eer,
    calculate_roc_curve,
    compute_all_metrics,
)


def evaluate_baseline(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device | str = "cpu",
    criterion: nn.Module | None = None,
    compute_roc: bool = True,
) -> dict[str, Any]:
    """Evaluate deepfake model over a DataLoader and compute full metrics."""
    model.eval()
    if criterion is None:
        criterion = nn.BCEWithLogitsLoss()

    total_loss = 0.0
    total_samples = 0
    all_logits: list[float] = []
    all_probabilities: list[float] = []
    all_labels: list[int] = []
    all_manipulations: list[str] = []

    with torch.inference_mode():
        for batch in dataloader:
            images, targets, metadata = batch
            images = images.to(device)
            targets = targets.to(device)

            logits = model(images)
            if logits.dim() > 1 and logits.size(-1) == 1:
                logits = logits.squeeze(-1)
            if targets.dim() > 1 and targets.size(-1) == 1:
                targets = targets.squeeze(-1)

            loss = criterion(logits, targets)
            batch_size = images.size(0)
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

            probs = torch.sigmoid(logits)

            all_logits.extend(logits.detach().cpu().flatten().tolist())
            all_probabilities.extend(probs.detach().cpu().flatten().tolist())
            all_labels.extend([int(round(float(t))) for t in targets.detach().cpu().flatten().tolist()])

            if isinstance(metadata, dict) and "manipulation" in metadata:
                manips = metadata["manipulation"]
                if isinstance(manips, (list, tuple)):
                    all_manipulations.extend(manips)
                else:
                    all_manipulations.append(str(manips))
            else:
                all_manipulations.extend(["unknown"] * batch_size)

    avg_loss = total_loss / max(total_samples, 1)

    metrics = compute_all_metrics(
        probabilities=all_probabilities,
        labels=all_labels,
        manipulations=all_manipulations,
    )
    metrics["loss"] = round(avg_loss, 4)

    fpr_list: list[float] = []
    tpr_list: list[float] = []
    thresholds_list: list[float] = []

    has_both_classes = any(y == 0 for y in all_labels) and any(y == 1 for y in all_labels)
    if compute_roc and has_both_classes:
        fpr_list, tpr_list, thresholds_list = calculate_roc_curve(all_probabilities, all_labels)

    return {
        "metrics": metrics,
        "loss": avg_loss,
        "logits": all_logits,
        "probabilities": all_probabilities,
        "labels": all_labels,
        "manipulations": all_manipulations,
        "fpr_list": fpr_list,
        "tpr_list": tpr_list,
        "thresholds_list": thresholds_list,
    }


__all__ = [
    "evaluate_baseline",
]
