"""5-landmark similarity face alignment to 299x299 for standardized model input."""

from __future__ import annotations

import logging
from typing import Any

import cv2
import numpy as np
from PIL import Image

from image.face_detector import detect_faces_mtcnn, select_largest_face

logger = logging.getLogger(__name__)

# Standard 5-point facial landmark reference template (ArcFace/MTCNN standard on 112x112)
REFERENCE_LANDMARKS_112 = np.array(
    [
        [38.2946, 51.6963],  # left eye
        [73.5318, 51.5014],  # right eye
        [56.0252, 71.7366],  # nose
        [41.5493, 92.3655],  # mouth left
        [70.7299, 92.2041],  # mouth right
    ],
    dtype=np.float32,
)


def get_reference_landmarks(target_size: int = 299) -> np.ndarray:
    """Scale reference 5 landmarks to the desired square output size."""
    scale = float(target_size) / 112.0
    return REFERENCE_LANDMARKS_112 * scale


def align_face_5landmarks(
    image: Image.Image | np.ndarray,
    landmarks: np.ndarray | None = None,
    box: list[float] | None = None,
    target_size: int = 299,
) -> Image.Image:
    """Align a face using 5 facial landmarks via similarity transform to target_size x target_size.

    If landmarks are missing or transform estimation fails, falls back gracefully
    to bounding-box crop with context padding, resized to target_size.
    """
    if isinstance(image, Image.Image):
        rgb_array = np.asarray(image.convert("RGB"))
    else:
        rgb_array = np.asarray(image)

    img_h, img_w = rgb_array.shape[:2]

    if landmarks is not None:
        src_pts = np.asarray(landmarks, dtype=np.float32)
        if src_pts.shape == (5, 2):
            dst_pts = get_reference_landmarks(target_size)
            M, _ = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.LMEDS)
            if M is not None:
                aligned = cv2.warpAffine(
                    rgb_array,
                    M,
                    (target_size, target_size),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REFLECT_101,
                )
                return Image.fromarray(aligned, mode="RGB")

    # Graceful fallback: crop bounding box with 20% margin
    if box is not None and len(box) == 4:
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        w, h = max(1, x2 - x1), max(1, y2 - y1)
        pad_x, pad_y = int(w * 0.2), int(h * 0.2)
        crop_x1 = max(0, x1 - pad_x)
        crop_y1 = max(0, y1 - pad_y)
        crop_x2 = min(img_w, x2 + pad_x)
        crop_y2 = min(img_h, y2 + pad_y)
        cropped = rgb_array[crop_y1:crop_y2, crop_x1:crop_x2]
        if cropped.size > 0:
            resized = cv2.resize(
                cropped,
                (target_size, target_size),
                interpolation=cv2.INTER_LINEAR,
            )
            return Image.fromarray(resized, mode="RGB")

    # Last resort fallback: center crop resized to target_size
    short_edge = min(img_h, img_w)
    start_y = max(0, (img_h - short_edge) // 2)
    start_x = max(0, (img_w - short_edge) // 2)
    center_crop = rgb_array[start_y : start_y + short_edge, start_x : start_x + short_edge]
    resized = cv2.resize(
        center_crop,
        (target_size, target_size),
        interpolation=cv2.INTER_LINEAR,
    )
    return Image.fromarray(resized, mode="RGB")


def extract_and_align_largest_face(
    image: Image.Image | np.ndarray,
    device: str = "cpu",
    target_size: int = 299,
    source_info: str = "image",
) -> tuple[Image.Image | None, dict[str, Any]]:
    """Detect all faces in an image, select the largest, and align to target_size."""
    faces = detect_faces_mtcnn(image, device=device)
    if not faces:
        logger.warning(f"No face detected in {source_info}; skipping frame.")
        return None, {"status": "no_face_detected", "face_count": 0}

    selected = select_largest_face(faces, source_info=source_info)
    if selected is None:
        return None, {"status": "no_face_selected", "face_count": len(faces)}

    aligned = align_face_5landmarks(
        image=image,
        landmarks=selected.get("landmarks"),
        box=selected.get("box"),
        target_size=target_size,
    )

    metadata = {
        "status": "face_aligned",
        "face_count": len(faces),
        "selected_box": selected.get("box"),
        "detection_probability": selected.get("probability", 0.0),
        "has_landmarks": selected.get("landmarks") is not None,
        "target_size": target_size,
    }
    return aligned, metadata


__all__ = [
    "REFERENCE_LANDMARKS_112",
    "align_face_5landmarks",
    "extract_and_align_largest_face",
    "get_reference_landmarks",
]
