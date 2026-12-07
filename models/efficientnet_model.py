"""EfficientNet-B4 4-channel RGB+FFT frame-level spatial-frequency model."""

from __future__ import annotations

import torch
import torch.nn as nn
import torchvision.models as tv_models

from models.conv_utils import widen_conv_to_4channels


class EfficientNetB4FFTSpatialCNN(nn.Module):
    """Frame-level 4-channel RGB+FFT binary classifier based on torchvision EfficientNet-B4."""

    def __init__(self, pretrained: bool = False, dropout: float = 0.4) -> None:
        super().__init__()
        weights = tv_models.EfficientNet_B4_Weights.DEFAULT if pretrained else None
        backbone = tv_models.efficientnet_b4(weights=weights)
        backbone.features[0][0] = widen_conv_to_4channels(backbone.features[0][0])
        in_features = backbone.classifier[-1].in_features
        backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 1),
        )
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.backbone(x)
        if logits.dim() > 1 and logits.size(-1) == 1:
            logits = logits.squeeze(-1)
        return logits


def create_efficientnet_b4_fft_model(
    pretrained: bool = False,
    dropout: float = 0.4,
) -> EfficientNetB4FFTSpatialCNN:
    """Create an EfficientNet-B4 4-channel RGB+FFT classifier returning raw logits."""
    return EfficientNetB4FFTSpatialCNN(pretrained=pretrained, dropout=dropout)


__all__ = ["EfficientNetB4FFTSpatialCNN", "create_efficientnet_b4_fft_model"]
