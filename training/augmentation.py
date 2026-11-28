"""Image augmentation pipeline for deepfake spatial CNN training.

Includes horizontal flip, Gaussian blur, random JPEG compression (QF 60-95),
and brightness/contrast adjustments per Phase 4 requirements.
"""

from __future__ import annotations

import io
import random
from typing import Any

from PIL import Image
import torch
import torchvision.transforms as transforms

from app.services.xception_detector import (
    IMAGE_SIZE,
    NORMALIZATION_MEAN,
    NORMALIZATION_STD,
)


class RandomJpegCompression:
    """Simulate lossy JPEG compression artifacts."""

    def __init__(self, quality_min: int = 60, quality_max: int = 95, p: float = 0.5) -> None:
        self.quality_min = quality_min
        self.quality_max = quality_max
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        quality = random.randint(self.quality_min, self.quality_max)
        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        with Image.open(buffer) as compressed:
            return compressed.convert("RGB")


def get_train_transforms(image_size: int = IMAGE_SIZE) -> Any:
    """Build training transform pipeline: flip, blur, JPEG (60-95), brightness/contrast."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.RandomApply(
            [transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))],
            p=0.3,
        ),
        RandomJpegCompression(quality_min=60, quality_max=95, p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=NORMALIZATION_MEAN, std=NORMALIZATION_STD),
    ])


def get_val_transforms(image_size: int = IMAGE_SIZE) -> Any:
    """Build evaluation transform pipeline: resize, ToTensor, normalization."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=NORMALIZATION_MEAN, std=NORMALIZATION_STD),
    ])


__all__ = [
    "RandomJpegCompression",
    "get_train_transforms",
    "get_val_transforms",
]
