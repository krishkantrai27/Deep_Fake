"""Inference package exporting model loader and prediction interfaces."""

from inference.model_loader import (
    XCEPTION_CHECKPOINT,
    get_xception_detector,
    load_sidecar,
    get_active_checkpoint_path,
    load_trained_detector,
)
from inference.image_inference import predict_image

__all__ = [
    "XCEPTION_CHECKPOINT",
    "get_xception_detector",
    "load_sidecar",
    "get_active_checkpoint_path",
    "load_trained_detector",
    "predict_image",
]
