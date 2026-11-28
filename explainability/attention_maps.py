"""Temporal attention extraction, analysis, and visualization utilities."""

from __future__ import annotations

from typing import Any, List, Optional, Union

import cv2
import numpy as np
import torch
import torch.nn as nn


def extract_temporal_attention(
    model: nn.Module,
    sequence_tensor: torch.Tensor,
) -> np.ndarray:
    """Extract temporal attention weights from a sequence model.
    
    Parameters
    ----------
    model:
        Model with an attention pooling mechanism (e.g. HybridModel).
    sequence_tensor:
        Tensor of shape (B, T, C, H, W) or (T, C, H, W).
        
    Returns
    -------
    np.ndarray:
        Attention weights of shape (B, T) or (T,).
    """
    model.eval()
    if sequence_tensor.dim() == 4:
        sequence_tensor = sequence_tensor.unsqueeze(0)

    device = next(model.parameters()).device
    tensor = sequence_tensor.to(device)

    with torch.no_grad():
        outputs = model(tensor)
        if isinstance(outputs, tuple) and len(outputs) >= 2:
            attn = outputs[1]
        elif hasattr(model, "attention_pool") and hasattr(model, "_extract_frame_features"):
            # Fallback direct extraction
            B, T, C, H, W = tensor.shape
            x_flat = tensor.view(B * T, C, H, W)
            feats_flat = model._extract_frame_features(x_flat)
            feats = feats_flat.view(B, T, -1)
            lstm_out, _ = model.bilstm(feats)
            _, attn = model.attention_pool(lstm_out)
        else:
            raise ValueError("Model does not expose temporal attention weights.")

    attn_np = attn.detach().cpu().numpy()
    if sequence_tensor.size(0) == 1:
        return attn_np[0]
    return attn_np


def rank_temporal_frames(
    attention_weights: Union[torch.Tensor, np.ndarray],
    top_k: Optional[int] = None,
) -> List[dict[str, Any]]:
    """Rank frame indices by descending temporal attention weight.
    
    Returns a list of dicts: [{"rank": 1, "frame_index": idx, "attention_weight": val}, ...]
    """
    if isinstance(attention_weights, torch.Tensor):
        weights = attention_weights.detach().cpu().numpy()
    else:
        weights = np.asarray(attention_weights)

    if weights.ndim > 1:
        weights = weights[0]

    T = len(weights)
    k = T if top_k is None else min(top_k, T)
    sorted_indices = np.argsort(weights)[::-1]

    results = []
    for rank, idx in enumerate(sorted_indices[:k]):
        results.append(
            {
                "rank": rank + 1,
                "frame_index": int(idx),
                "attention_weight": float(weights[idx]),
            }
        )
    return results


def render_attention_bar_chart(
    attention_weights: Union[torch.Tensor, np.ndarray],
    width: int = 500,
    height: int = 200,
    title: str = "Temporal Attention Distribution",
) -> np.ndarray:
    """Render an attention bar chart as an RGB uint8 image using OpenCV."""
    if isinstance(attention_weights, torch.Tensor):
        weights = attention_weights.detach().cpu().numpy()
    else:
        weights = np.asarray(attention_weights)

    if weights.ndim > 1:
        weights = weights[0]

    T = len(weights)
    img = np.ones((height, width, 3), dtype=np.uint8) * 255  # white background

    # Title
    cv2.putText(
        img,
        title,
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (40, 40, 40),
        1,
        cv2.LINE_AA,
    )

    # Margins
    margin_x = 40
    margin_y_bottom = 40
    margin_y_top = 50
    chart_w = width - 2 * margin_x
    chart_h = height - margin_y_top - margin_y_bottom

    max_w = max(float(np.max(weights)), 1e-6)
    bar_width = max(4, int(chart_w / max(1, T) * 0.7))
    step = chart_w / max(1, T)

    # Draw bars
    top_idx = int(np.argmax(weights))
    for i, w in enumerate(weights):
        cx = int(margin_x + i * step + step / 2)
        bar_h = int((w / max_w) * chart_h)
        top_y = height - margin_y_bottom - bar_h
        bottom_y = height - margin_y_bottom
        left_x = cx - bar_width // 2
        right_x = cx + bar_width // 2

        # Highlight top attention bar in red/orange, others in deep blue
        color = (30, 80, 230) if i == top_idx else (180, 100, 30)  # BGR

        cv2.rectangle(img, (left_x, top_y), (right_x, bottom_y), color, -1)
        cv2.rectangle(img, (left_x, top_y), (right_x, bottom_y), (60, 60, 60), 1)

        # Label frame number
        cv2.putText(
            img,
            f"F{i}",
            (cx - 10, height - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (80, 80, 80),
            1,
            cv2.LINE_AA,
        )

    # Draw baseline
    cv2.line(
        img,
        (margin_x, height - margin_y_bottom),
        (width - margin_x, height - margin_y_bottom),
        (100, 100, 100),
        1,
    )

    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


__all__ = [
    "extract_temporal_attention",
    "rank_temporal_frames",
    "render_attention_bar_chart",
]
