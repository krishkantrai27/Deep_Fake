"""Loss functions for deepfake classification.

Implements class-weighted BCEWithLogitsLoss to handle class imbalances.
"""

from __future__ import annotations

from typing import Sequence
import torch
import torch.nn as nn


def compute_pos_weight(labels: Sequence[int | float]) -> float:
    """Compute pos_weight = neg_count / max(pos_count, 1) for binary cross-entropy."""
    pos_count = sum(1 for label in labels if int(round(float(label))) == 1)
    neg_count = len(labels) - pos_count
    if pos_count == 0 or neg_count == 0:
        return 1.0
    return float(neg_count) / float(pos_count)


def get_weighted_bce_loss(
    pos_weight: float | torch.Tensor | None = None,
    device: torch.device | str = "cpu",
) -> nn.BCEWithLogitsLoss:
    """Create a BCEWithLogitsLoss instance with optional positive-class weighting."""
    if pos_weight is None:
        return nn.BCEWithLogitsLoss()
    if isinstance(pos_weight, (int, float)):
        weight_tensor = torch.tensor([float(pos_weight)], dtype=torch.float32, device=device)
    else:
        weight_tensor = pos_weight.to(device=device, dtype=torch.float32)
    return nn.BCEWithLogitsLoss(pos_weight=weight_tensor)


class WeightedBCEWithLogitsLoss(nn.Module):
    """Convenience module wrapping weighted BCEWithLogitsLoss."""

    def __init__(
        self,
        pos_weight: float | torch.Tensor | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.criterion = get_weighted_bce_loss(pos_weight=pos_weight, device=device)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if logits.dim() > 1 and logits.size(-1) == 1:
            logits = logits.squeeze(-1)
        if targets.dim() > 1 and targets.size(-1) == 1:
            targets = targets.squeeze(-1)
        return self.criterion(logits, targets.to(dtype=logits.dtype))


__all__ = [
    "WeightedBCEWithLogitsLoss",
    "compute_pos_weight",
    "get_weighted_bce_loss",
]
