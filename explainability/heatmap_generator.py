"""Heatmap generation, bilinear upsampling, Jet overlay, and visualization utilities."""

from __future__ import annotations

import base64
from io import BytesIO
from typing import Optional, Union

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


def normalize_heatmap(
    heatmap: Union[torch.Tensor, np.ndarray],
    eps: float = 1e-12,
) -> np.ndarray:
    """Min-max normalize a heatmap array or tensor to the range [0.0, 1.0].
    
    If maximum - minimum is within numerical epsilon, returns an all-zero map.
    """
    if isinstance(heatmap, torch.Tensor):
        arr = heatmap.detach().cpu().to(torch.float32).numpy()
    else:
        arr = np.asarray(heatmap, dtype=np.float32)

    min_val = float(np.min(arr))
    max_val = float(np.max(arr))
    diff = max_val - min_val

    if diff > eps:
        normalized = (arr - min_val) / diff
    else:
        normalized = np.zeros_like(arr)

    return np.clip(normalized, 0.0, 1.0).astype(np.float32)


def bilinear_upsample_heatmap(
    heatmap: Union[torch.Tensor, np.ndarray],
    target_size: tuple[int, int],
) -> np.ndarray:
    """Upsample a 2D (H_feat, W_feat) or 3D (T, H_feat, W_feat) heatmap to target_size (H, W).
    
    Uses bilinear interpolation without aligning corners.
    """
    if isinstance(heatmap, np.ndarray):
        t_heat = torch.from_numpy(heatmap).float()
    else:
        t_heat = heatmap.float()

    orig_dim = t_heat.dim()
    if orig_dim == 2:
        # (H_f, W_f) -> (1, 1, H_f, W_f)
        t_heat = t_heat.unsqueeze(0).unsqueeze(0)
    elif orig_dim == 3:
        # (T, H_f, W_f) -> (T, 1, H_f, W_f)
        t_heat = t_heat.unsqueeze(1)
    elif orig_dim == 4:
        pass
    else:
        raise ValueError(f"Expected 2D or 3D heatmap, got shape {tuple(t_heat.shape)}")

    target_h, target_w = target_size
    upsampled = F.interpolate(
        t_heat,
        size=(target_h, target_w),
        mode="bilinear",
        align_corners=False,
    )

    if orig_dim == 2:
        return upsampled[0, 0].detach().cpu().numpy()
    elif orig_dim == 3:
        return upsampled[:, 0].detach().cpu().numpy()
    return upsampled.detach().cpu().numpy()


def heatmap_to_jet_image(heatmap: np.ndarray) -> np.ndarray:
    """Convert a normalized [0, 1] 2D float heatmap into an RGB Jet color image."""
    norm = normalize_heatmap(heatmap)
    uint8_heat = np.uint8(np.clip(norm * 255.0, 0, 255))
    bgr_heat = cv2.applyColorMap(uint8_heat, cv2.COLORMAP_JET)
    return cv2.cvtColor(bgr_heat, cv2.COLOR_BGR2RGB)


def apply_colormap_on_image(
    image: Union[Image.Image, np.ndarray],
    heatmap: np.ndarray,
    alpha: float = 0.58,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """Overlay a normalized [0, 1] heatmap onto an image using Jet colormap and alpha blending.
    
    Parameters
    ----------
    image:
        RGB PIL Image or numpy array (H, W, 3).
    heatmap:
        2D float array with values in [0, 1]. Will be bilinearly resized if shapes differ.
    alpha:
        Weight for the original image in alpha blending: alpha * img + (1 - alpha) * heat.
        Defaults to 0.58 (matching existing DeepTrace baseline).
    colormap:
        OpenCV colormap flag, defaults to cv2.COLORMAP_JET.
        
    Returns
    -------
    np.ndarray:
        RGB uint8 overlay array (H, W, 3).
    """
    if isinstance(image, Image.Image):
        img_np = np.asarray(image.convert("RGB"), dtype=np.uint8)
    else:
        img_np = np.asarray(image, dtype=np.uint8)
        if img_np.ndim == 2:
            img_np = cv2.cvtColor(img_np, cv2.COLOR_GRAY2RGB)
        elif img_np.shape[2] == 4:
            img_np = img_np[:, :, :3]

    img_h, img_w = img_np.shape[:2]

    # Ensure heatmap matches image spatial resolution
    if heatmap.shape != (img_h, img_w):
        heatmap = bilinear_upsample_heatmap(heatmap, target_size=(img_h, img_w))

    norm_heat = normalize_heatmap(heatmap)
    uint8_heat = np.uint8(np.clip(norm_heat * 255.0, 0, 255))
    bgr_color = cv2.applyColorMap(uint8_heat, colormap)
    rgb_color = cv2.cvtColor(bgr_color, cv2.COLOR_BGR2RGB)

    blended = cv2.addWeighted(img_np, float(alpha), rgb_color, float(1.0 - alpha), 0)
    return blended


def encode_image_to_base64(
    image: Union[Image.Image, np.ndarray],
    image_format: str = "JPEG",
    quality: int = 82,
) -> str:
    """Encode an image array or PIL Image to a base64 data URL."""
    if isinstance(image, np.ndarray):
        pil_img = Image.fromarray(image)
    else:
        pil_img = image

    buf = BytesIO()
    pil_img.save(buf, format=image_format, quality=quality, optimize=True)
    b64_str = base64.b64encode(buf.getvalue()).decode("ascii")
    mime = "jpeg" if image_format.upper() in ("JPEG", "JPG") else image_format.lower()
    return f"data:image/{mime};base64,{b64_str}"


def create_composite_visualization(
    image: Union[Image.Image, np.ndarray],
    heatmap: np.ndarray,
    overlay: np.ndarray,
    title: Optional[str] = None,
    attention_weight: Optional[float] = None,
) -> np.ndarray:
    """Create a 3-panel composite visualization: [Original | Jet Heatmap | Overlay]."""
    if isinstance(image, Image.Image):
        img_np = np.asarray(image.convert("RGB"), dtype=np.uint8)
    else:
        img_np = np.asarray(image, dtype=np.uint8)

    h, w = img_np.shape[:2]
    jet_img = heatmap_to_jet_image(heatmap)
    if jet_img.shape[:2] != (h, w):
        jet_img = cv2.resize(jet_img, (w, h), interpolation=cv2.INTER_LINEAR)
    if overlay.shape[:2] != (h, w):
        overlay = cv2.resize(overlay, (w, h), interpolation=cv2.INTER_LINEAR)

    # Horizontal stack
    composite = np.concatenate([img_np, jet_img, overlay], axis=1)

    # Optional banner text
    banner_text = []
    if title:
        banner_text.append(title)
    if attention_weight is not None:
        banner_text.append(f"Temporal Attn: {attention_weight:.4f}")

    if banner_text:
        text = " | ".join(banner_text)
        # Create header band
        header_h = 36
        total_w = composite.shape[1]
        header = np.zeros((header_h, total_w, 3), dtype=np.uint8)
        cv2.putText(
            header,
            text,
            (16, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        composite = np.concatenate([header, composite], axis=0)

    return composite


__all__ = [
    "normalize_heatmap",
    "bilinear_upsample_heatmap",
    "heatmap_to_jet_image",
    "apply_colormap_on_image",
    "encode_image_to_base64",
    "create_composite_visualization",
]
