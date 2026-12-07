"""VGG-16 frame-level RGB spatial baseline model."""

from __future__ import annotations

import torch
import torch.nn as nn
import torchvision.models as tv_models


class VGG16SpatialCNN(nn.Module):
    """Frame-level RGB binary classifier based on torchvision VGG-16."""

    def __init__(self, pretrained: bool = False, dropout: float = 0.4) -> None:
        super().__init__()
        weights = tv_models.VGG16_Weights.DEFAULT if pretrained else None
        backbone = tv_models.vgg16(weights=weights)
        in_features = backbone.classifier[-1].in_features
        backbone.classifier[2] = nn.Dropout(p=dropout)
        backbone.classifier[5] = nn.Dropout(p=dropout)
        backbone.classifier[-1] = nn.Linear(in_features, 1)
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.backbone(x)
        if logits.dim() > 1 and logits.size(-1) == 1:
            logits = logits.squeeze(-1)
        return logits


def create_vgg16_model(pretrained: bool = False, dropout: float = 0.4) -> VGG16SpatialCNN:
    """Create a VGG-16 frame-level RGB classifier returning raw logits."""
    return VGG16SpatialCNN(pretrained=pretrained, dropout=dropout)


__all__ = ["VGG16SpatialCNN", "create_vgg16_model"]
