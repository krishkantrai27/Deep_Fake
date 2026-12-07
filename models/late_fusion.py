"""Late-fusion Xception model with separate 2D-FFT spectral branch."""

from __future__ import annotations

import torch
import torch.nn as nn

from models.xception_model import create_model


class SpectralBranchCNN(nn.Module):
    """Compact convolutional branch encoding 1-channel 2D-FFT high-pass maps."""

    def __init__(self, embed_dim: int = 256) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, embed_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.embed_dim = embed_dim

    def forward(self, spectral: torch.Tensor) -> torch.Tensor:
        return self.encoder(spectral).flatten(start_dim=1)


class LateFusionSpatialCNN(nn.Module):
    """Late-fusion detector pairing 3-channel Xception RGB features with a separate FFT branch."""

    def __init__(
        self,
        pretrained: bool = False,
        spectral_dim: int = 256,
        dropout: float = 0.4,
    ) -> None:
        super().__init__()
        rgb_backbone = create_model(pretrained=pretrained, num_classes=1)
        if hasattr(rgb_backbone, "fc"):
            rgb_backbone.fc = nn.Identity()
        elif hasattr(rgb_backbone, "head"):
            rgb_backbone.head = nn.Identity()
        self.rgb_backbone = rgb_backbone
        self.spectral_branch = SpectralBranchCNN(embed_dim=spectral_dim)
        self.dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(2048 + spectral_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rgb = x[:, :3, :, :]
        spectral = x[:, 3:4, :, :]
        rgb_feats = self.rgb_backbone(rgb)
        if rgb_feats.dim() == 4:
            rgb_feats = rgb_feats.flatten(start_dim=1)
        spec_feats = self.spectral_branch(spectral)
        fused = torch.cat([rgb_feats, spec_feats], dim=1)
        logits = self.classifier(self.dropout(fused))
        return logits.squeeze(-1) if logits.dim() > 1 and logits.size(-1) == 1 else logits


def create_late_fusion_model(
    pretrained: bool = False,
    spectral_dim: int = 256,
    dropout: float = 0.4,
) -> LateFusionSpatialCNN:
    """Create a late-fusion Xception + separate spectral branch binary classifier."""
    return LateFusionSpatialCNN(
        pretrained=pretrained,
        spectral_dim=spectral_dim,
        dropout=dropout,
    )


__all__ = ["LateFusionSpatialCNN", "SpectralBranchCNN", "create_late_fusion_model"]
