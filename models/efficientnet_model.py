"""EfficientNet-B0 and EfficientNet-B4 4-channel RGB+FFT spatial-frequency models."""

from __future__ import annotations

import torch
import torch.nn as nn
import torchvision.models as tv_models

from models.conv_utils import widen_conv_to_4channels

DEFAULT_B4_MIN_VRAM_GB = 20.0


class _BaseEfficientNetFFTSpatialCNN(nn.Module):
    """Frame-level 4-channel RGB+FFT binary classifier parameterized by EfficientNet variant."""

    def __init__(
        self,
        variant: str = "b4",
        *,
        pretrained: bool = False,
        dropout: float = 0.4,
    ) -> None:
        super().__init__()
        if variant == "b0":
            weights = tv_models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            backbone = tv_models.efficientnet_b0(weights=weights)
        elif variant == "b4":
            weights = tv_models.EfficientNet_B4_Weights.DEFAULT if pretrained else None
            backbone = tv_models.efficientnet_b4(weights=weights)
        else:
            raise ValueError(f"Unsupported EfficientNet variant {variant!r}; expected 'b0' or 'b4'.")

        backbone.features[0][0] = widen_conv_to_4channels(backbone.features[0][0])
        in_features = backbone.classifier[-1].in_features
        backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 1),
        )
        self.variant = variant
        self.backbone = backbone

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.backbone(x)
        if logits.dim() > 1 and logits.size(-1) == 1:
            logits = logits.squeeze(-1)
        return logits


class EfficientNetB0FFTSpatialCNN(_BaseEfficientNetFFTSpatialCNN):
    """Lightweight 4-channel RGB+FFT classifier based on torchvision EfficientNet-B0."""

    def __init__(self, pretrained: bool = False, dropout: float = 0.3) -> None:
        super().__init__(variant="b0", pretrained=pretrained, dropout=dropout)


class EfficientNetB4FFTSpatialCNN(_BaseEfficientNetFFTSpatialCNN):
    """Frame-level 4-channel RGB+FFT classifier based on torchvision EfficientNet-B4."""

    def __init__(self, pretrained: bool = False, dropout: float = 0.4) -> None:
        super().__init__(variant="b4", pretrained=pretrained, dropout=dropout)


def create_efficientnet_b0_fft_model(
    pretrained: bool = False,
    dropout: float = 0.3,
) -> EfficientNetB0FFTSpatialCNN:
    """Create an EfficientNet-B0 4-channel RGB+FFT classifier returning raw logits."""
    return EfficientNetB0FFTSpatialCNN(pretrained=pretrained, dropout=dropout)


def create_efficientnet_b4_fft_model(
    pretrained: bool = False,
    dropout: float = 0.4,
) -> EfficientNetB4FFTSpatialCNN:
    """Create an EfficientNet-B4 4-channel RGB+FFT classifier returning raw logits."""
    return EfficientNetB4FFTSpatialCNN(pretrained=pretrained, dropout=dropout)


def select_efficientnet_fft_model(
    device: str | torch.device = "cuda",
    *,
    vram_gb: float | None = None,
    b4_min_vram_gb: float = DEFAULT_B4_MIN_VRAM_GB,
) -> str:
    """Pick EfficientNet-B4+FFT on high-VRAM GPUs or EfficientNet-B0+FFT on T4/CPU budgets."""
    resolved_vram = vram_gb
    if resolved_vram is None:
        dev = torch.device(device) if isinstance(device, str) else device
        if dev.type == "cuda" and torch.cuda.is_available():
            idx = dev.index if dev.index is not None else 0
            props = torch.cuda.get_device_properties(idx)
            resolved_vram = float(props.total_memory) / float(1024 ** 3)
        else:
            resolved_vram = 0.0
    return "efficientnet_b4_fft" if float(resolved_vram) >= float(b4_min_vram_gb) else "efficientnet_b0_fft"


__all__ = [
    "DEFAULT_B4_MIN_VRAM_GB",
    "EfficientNetB0FFTSpatialCNN",
    "EfficientNetB4FFTSpatialCNN",
    "create_efficientnet_b0_fft_model",
    "create_efficientnet_b4_fft_model",
    "select_efficientnet_fft_model",
]
