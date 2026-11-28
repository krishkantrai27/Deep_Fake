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
    """Build a 4-channel Xception model for RGB + FFT frequency fusion.

    Copies pretrained conv1 weights to RGB (channels 0:3) and sets the
    4th channel weight to the mean of the RGB weights.
    """
    model = create_model(pretrained=pretrained, num_classes=num_classes)
    old_conv1 = model.conv1

    new_conv1 = nn.Conv2d(
        in_channels=4,
        out_channels=old_conv1.out_channels,
        kernel_size=old_conv1.kernel_size,
        stride=old_conv1.stride,
        padding=old_conv1.padding,
        dilation=old_conv1.dilation,
        groups=old_conv1.groups,
        bias=old_conv1.bias is not None,
    )

    with torch.no_grad():
        rgb_weights = old_conv1.weight.clone()
        mean_weights = rgb_weights.mean(dim=1, keepdim=True)
        new_conv1.weight[:, :3, :, :] = rgb_weights
        new_conv1.weight[:, 3:4, :, :] = mean_weights
        if old_conv1.bias is not None and new_conv1.bias is not None:
            new_conv1.bias.copy_(old_conv1.bias)

    model.conv1 = new_conv1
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
