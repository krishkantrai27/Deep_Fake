"""Model registry namespace for DeepTrace spatial and temporal architectures."""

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
from models.hybrid import (
    HybridModel,
    TemporalAttentionPool,
    T_CPU,
    T_GPU,
    BILSTM_HIDDEN,
    BILSTM_LAYERS,
    DROPOUT_RATE,
    IN_CHANNELS,
    create_hybrid_model,
    default_sequence_length,
)

__all__ = [
    "ARCHITECTURE",
    "BaselineSpatialCNN",
    "FourChannelSpatialCNN",
    "IMAGE_SIZE",
    "LABEL_MAPPING",
    "NORMALIZATION_MEAN",
    "NORMALIZATION_STD",
    "create_4channel_model",
    "create_baseline_model",
    "create_fft_fusion_model",
    "create_model",
    "validate_checkpoint_contract",
    # Phase 6
    "HybridModel",
    "TemporalAttentionPool",
    "T_CPU",
    "T_GPU",
    "BILSTM_HIDDEN",
    "BILSTM_LAYERS",
    "DROPOUT_RATE",
    "IN_CHANNELS",
    "create_hybrid_model",
    "default_sequence_length",
]
