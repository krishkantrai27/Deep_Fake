"""ResNet-50 frame-level RGB spatial baseline model."""

from __future__ import annotations

import torch
import torch.nn as nn
import torchvision.models as tv_models


class ResNet50SpatialCNN(nn.Module):
    """Frame-level RGB binary classifier based on torchvision ResNet-50."""

    def __init__(self, pretrained: bool = False, dropout: float = 0.4) -> None:
        super().__init__()
        weights = tv_models.ResNet50_Weights.DEFAULT if pretrained else None
        backbone = tv_models.resnet50(weights=weights)
        in_features = backbone.fc.in_features
        backbone.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 1),
        )
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.backbone(x)
        if logits.dim() > 1 and logits.size(-1) == 1:
            logits = logits.squeeze(-1)
        return logits


def create_resnet50_model(pretrained: bool = False, dropout: float = 0.4) -> ResNet50SpatialCNN:
    """Create a ResNet-50 frame-level RGB classifier returning raw logits."""
    return ResNet50SpatialCNN(pretrained=pretrained, dropout=dropout)


__all__ = ["ResNet50SpatialCNN", "create_resnet50_model"]
