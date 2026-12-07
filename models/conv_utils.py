"""Shared convolutional adaptation utilities for 4-channel RGB+FFT models."""

from __future__ import annotations

import torch
import torch.nn as nn


def widen_conv_to_4channels(old_conv: nn.Conv2d) -> nn.Conv2d:
    """Expand a 3-channel Conv2d layer to 4 channels, initializing channel 3 as the RGB mean."""
    new_conv = nn.Conv2d(
        in_channels=4,
        out_channels=old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        dilation=old_conv.dilation,
        groups=old_conv.groups,
        bias=old_conv.bias is not None,
    )
    with torch.no_grad():
        rgb_weights = old_conv.weight.clone()
        mean_weights = rgb_weights.mean(dim=1, keepdim=True)
        new_conv.weight[:, :3, :, :] = rgb_weights
        new_conv.weight[:, 3:4, :, :] = mean_weights
        if old_conv.bias is not None and new_conv.bias is not None:
            new_conv.bias.copy_(old_conv.bias)
    return new_conv
