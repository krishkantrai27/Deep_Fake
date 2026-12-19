"""Model registry namespace for DeepTrace spatial, temporal, and ablation architectures."""

from dataclasses import dataclass
from typing import Callable

import torch.nn as nn

from models.efficientnet_model import (
    EfficientNetB0FFTSpatialCNN,
    EfficientNetB4FFTSpatialCNN,
    create_efficientnet_b0_fft_model,
    create_efficientnet_b4_fft_model,
    select_efficientnet_fft_model,
)
from models.hybrid import (
    BILSTM_HIDDEN,
    BILSTM_LAYERS,
    DROPOUT_RATE,
    HybridModel,
    IN_CHANNELS,
    T_CPU,
    T_GPU,
    TemporalAttentionPool,
    create_hybrid_mean_pool_model,
    create_hybrid_model,
    create_hybrid_no_bilstm_model,
    default_sequence_length,
)
from models.late_fusion import (
    LateFusionSpatialCNN,
    SpectralBranchCNN,
    create_late_fusion_model,
)
from models.resnet_model import ResNet50SpatialCNN, create_resnet50_model
from models.vgg_model import VGG16SpatialCNN, create_vgg16_model
from models.xception_model import (
    ARCHITECTURE,
    BaselineSpatialCNN,
    FourChannelSpatialCNN,
    IMAGE_SIZE,
    LABEL_MAPPING,
    NORMALIZATION_MEAN,
    NORMALIZATION_STD,
    create_4channel_model,
    create_baseline_model,
    create_fft_fusion_model,
    create_model,
    validate_checkpoint_contract,
)


@dataclass(frozen=True)
class ModelSpec:
    """Specification describing input modality and factory for a detector model."""

    name: str
    input_channels: int
    is_temporal: bool
    factory: Callable[..., nn.Module]


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "vgg16": ModelSpec("vgg16", 3, False, create_vgg16_model),
    "resnet50": ModelSpec("resnet50", 3, False, create_resnet50_model),
    "xception": ModelSpec("xception", 3, False, create_baseline_model),
    "xception_fft": ModelSpec("xception_fft", 4, False, create_fft_fusion_model),
    "efficientnet_b4_fft": ModelSpec(
        "efficientnet_b4_fft", 4, False, create_efficientnet_b4_fft_model
    ),
    "hybrid": ModelSpec("hybrid", 4, True, create_hybrid_model),
}

ABLATION_MODEL_REGISTRY: dict[str, ModelSpec] = {
    "xception_late_fusion": ModelSpec(
        "xception_late_fusion", 4, False, create_late_fusion_model
    ),
    "hybrid_no_bilstm": ModelSpec(
        "hybrid_no_bilstm", 4, True, create_hybrid_no_bilstm_model
    ),
    "hybrid_mean_pool": ModelSpec(
        "hybrid_mean_pool", 4, True, create_hybrid_mean_pool_model
    ),
}

VARIANT_MODEL_REGISTRY: dict[str, ModelSpec] = {
    "efficientnet_b0_fft": ModelSpec(
        "efficientnet_b0_fft", 4, False, create_efficientnet_b0_fft_model
    ),
}


def get_model_spec(model_name: str) -> ModelSpec:
    """Return ModelSpec from baseline, ablation, or variant registries."""
    if model_name in MODEL_REGISTRY:
        return MODEL_REGISTRY[model_name]
    if model_name in ABLATION_MODEL_REGISTRY:
        return ABLATION_MODEL_REGISTRY[model_name]
    if model_name in VARIANT_MODEL_REGISTRY:
        return VARIANT_MODEL_REGISTRY[model_name]
    available = sorted({*MODEL_REGISTRY, *ABLATION_MODEL_REGISTRY, *VARIANT_MODEL_REGISTRY})
    raise ValueError(f"Unknown model {model_name!r}; expected one of {available}")


def create_detector_model(model_name: str, *, pretrained: bool = False) -> nn.Module:
    """Instantiate a registered baseline, hybrid, or ablation detector model."""
    return get_model_spec(model_name).factory(pretrained=pretrained)


__all__ = [
    "ABLATION_MODEL_REGISTRY",
    "ARCHITECTURE",
    "BILSTM_HIDDEN",
    "BILSTM_LAYERS",
    "BaselineSpatialCNN",
    "DROPOUT_RATE",
    "EfficientNetB0FFTSpatialCNN",
    "EfficientNetB4FFTSpatialCNN",
    "FourChannelSpatialCNN",
    "HybridModel",
    "IMAGE_SIZE",
    "IN_CHANNELS",
    "LABEL_MAPPING",
    "LateFusionSpatialCNN",
    "MODEL_REGISTRY",
    "ModelSpec",
    "NORMALIZATION_MEAN",
    "NORMALIZATION_STD",
    "ResNet50SpatialCNN",
    "SpectralBranchCNN",
    "T_CPU",
    "T_GPU",
    "TemporalAttentionPool",
    "VARIANT_MODEL_REGISTRY",
    "VGG16SpatialCNN",
    "create_4channel_model",
    "create_baseline_model",
    "create_detector_model",
    "create_efficientnet_b0_fft_model",
    "create_efficientnet_b4_fft_model",
    "create_fft_fusion_model",
    "create_hybrid_mean_pool_model",
    "create_hybrid_model",
    "create_hybrid_no_bilstm_model",
    "create_late_fusion_model",
    "create_model",
    "create_resnet50_model",
    "create_vgg16_model",
    "default_sequence_length",
    "get_model_spec",
    "select_efficientnet_fft_model",
    "validate_checkpoint_contract",
]
