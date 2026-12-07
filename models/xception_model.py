"""Xception baseline model architecture and factory for deepfake spatial detection.

Implements baseline frame-level RGB spatial CNN using timm's legacy_xception backbone,
returning single-class binary logits.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

import torch
import torch.nn as nn

from app.services.xception_detector import (
    ARCHITECTURE,
    IMAGE_SIZE,
    LABEL_MAPPING,
    NORMALIZATION_MEAN,
    NORMALIZATION_STD,
    XceptionModelError,
    validate_checkpoint_contract,
)
from models.conv_utils import widen_conv_to_4channels


def create_model(pretrained: bool = False, num_classes: int = 1) -> nn.Module:
    """Create the baseline Xception frame-level RGB model returning raw logits."""
    try:
        timm = import_module("timm")
    except ImportError as error:
        raise XceptionModelError(
            "Xception dependencies are unavailable; install requirements-ml.txt."
        ) from error
    return timm.create_model("legacy_xception", pretrained=pretrained, num_classes=num_classes)


class BaselineSpatialCNN(nn.Module):
    """Wrapper around legacy_xception ensuring consistent logits output."""

    def __init__(self, pretrained: bool = False) -> None:
        super().__init__()
        self.backbone = create_model(pretrained=pretrained, num_classes=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.backbone(x)
        if logits.dim() > 1 and logits.size(-1) == 1:
            logits = logits.squeeze(-1)
        return logits


def create_baseline_model(pretrained: bool = False) -> BaselineSpatialCNN:
    """Convenience factory returning BaselineSpatialCNN instance."""
    return BaselineSpatialCNN(pretrained=pretrained)


def create_4channel_model(pretrained: bool = False, num_classes: int = 1) -> nn.Module:
    """Build a 4-channel Xception model for RGB + FFT frequency fusion."""
    model = create_model(pretrained=pretrained, num_classes=num_classes)
    model.conv1 = widen_conv_to_4channels(model.conv1)
    return model


class FourChannelSpatialCNN(nn.Module):
    """Wrapper around 4-channel legacy_xception returning binary logits."""

    def __init__(self, pretrained: bool = False) -> None:
        super().__init__()
        self.backbone = create_4channel_model(pretrained=pretrained, num_classes=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.backbone(x)
        if logits.dim() > 1 and logits.size(-1) == 1:
            logits = logits.squeeze(-1)
        return logits


def create_fft_fusion_model(pretrained: bool = False) -> FourChannelSpatialCNN:
    """Convenience factory returning FourChannelSpatialCNN instance."""
    return FourChannelSpatialCNN(pretrained=pretrained)


__all__ = [
    "ARCHITECTURE",
    "BaselineSpatialCNN",
    "FourChannelSpatialCNN",
    "IMAGE_SIZE",
    "LABEL_MAPPING",
    "NORMALIZATION_MEAN",
    "NORMALIZATION_STD",
    "XceptionModelError",
    "create_4channel_model",
    "create_baseline_model",
    "create_fft_fusion_model",
    "create_model",
    "validate_checkpoint_contract",
]
