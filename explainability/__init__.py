"""Explainability and model interpretation package for DeepTrace AI."""

from explainability.attention_maps import (
    extract_temporal_attention,
    rank_temporal_frames,
    render_attention_bar_chart,
)
from explainability.gradcam import (
    GradCAM,
    GradCAMPlusPlus,
    GradCAMResult,
    TemporalGradCAM,
    TopFrameInfo,
    find_last_conv_layer,
)
from explainability.heatmap_generator import (
    apply_colormap_on_image,
    bilinear_upsample_heatmap,
    create_composite_visualization,
    encode_image_to_base64,
    heatmap_to_jet_image,
    normalize_heatmap,
)

__all__ = [
    "GradCAM",
    "GradCAMPlusPlus",
    "TemporalGradCAM",
    "GradCAMResult",
    "TopFrameInfo",
    "find_last_conv_layer",
    "normalize_heatmap",
    "bilinear_upsample_heatmap",
    "heatmap_to_jet_image",
    "apply_colormap_on_image",
    "encode_image_to_base64",
    "create_composite_visualization",
    "extract_temporal_attention",
    "rank_temporal_frames",
    "render_attention_bar_chart",
]
