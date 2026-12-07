"""Image augmentation pipeline for deepfake spatial and temporal training."""

from __future__ import annotations

import io
import random
from typing import Any

from PIL import Image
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


def get_train_pil_transforms(image_size: int = IMAGE_SIZE) -> Any:
    """Build PIL-stage training augmentations applied prior to FFT extraction and tensor normalization."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.RandomApply(
            [transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0))],
            p=0.3,
        ),
        RandomJpegCompression(quality_min=60, quality_max=95, p=0.5),
    ])


def get_val_pil_transforms(image_size: int = IMAGE_SIZE) -> Any:
    """Build deterministic PIL-stage resize transform."""
    return transforms.Resize((image_size, image_size))


def get_tensor_transforms() -> Any:
    """Convert PIL image to ImageNet-normalized tensor."""
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=NORMALIZATION_MEAN, std=NORMALIZATION_STD),
    ])


def get_train_transforms(image_size: int = IMAGE_SIZE) -> Any:
    """Build training transform pipeline: flip, blur, JPEG (60-95), brightness/contrast."""
    return transforms.Compose([
        get_train_pil_transforms(image_size=image_size),
        get_tensor_transforms(),
    ])


def get_val_transforms(image_size: int = IMAGE_SIZE) -> Any:
    """Build evaluation transform pipeline: resize, ToTensor, normalization."""
    return transforms.Compose([
        get_val_pil_transforms(image_size=image_size),
        get_tensor_transforms(),
    ])


__all__ = [
    "RandomJpegCompression",
    "get_pil_transforms",
    "get_tensor_transforms",
    "get_train_pil_transforms",
    "get_train_transforms",
    "get_val_pil_transforms",
    "get_val_transforms",
]


def get_pil_transforms(training: bool, image_size: int = IMAGE_SIZE) -> Any:
    """Return PIL-stage transform for training or evaluation."""
    if training:
        return get_train_pil_transforms(image_size=image_size)
    return get_val_pil_transforms(image_size=image_size)
