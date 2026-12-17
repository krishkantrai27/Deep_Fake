"""Face candidate detection adapter with MTCNN and Haar cascade support."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from app.services.xception_detector import detect_largest_face_crop

logger = logging.getLogger(__name__)

_MTCNN_INSTANCES: dict[str, Any] = {}


def get_mtcnn_detector(device: str = "cpu"):
    """Lazy initialization of MTCNN face detector."""
    key = str(device)
    if key not in _MTCNN_INSTANCES:
        try:
            from facenet_pytorch import MTCNN
            _MTCNN_INSTANCES[key] = MTCNN(
                keep_all=True,
                device=key,
                post_process=False,
                select_largest=False,
            )
        except Exception as exc:
            logger.warning(f"Could not initialize MTCNN on device {key}: {exc}")
            return None
    return _MTCNN_INSTANCES[key]


def detect_faces_mtcnn(
    image: Image.Image | np.ndarray,
    device: str = "cpu",
    min_face_size: int = 20,
) -> list[dict[str, Any]]:
    """Detect faces and 5 facial landmarks using MTCNN.

    Returns a list of face candidate dicts:
      - box: [x1, y1, x2, y2]
      - probability: float
      - landmarks: np.ndarray shape (5, 2)
      - area: float (width * height)
    """
    if isinstance(image, np.ndarray):
        pil_image = Image.fromarray(image).convert("RGB")
    else:
        pil_image = image.convert("RGB")

    detector = get_mtcnn_detector(device=device)
    if detector is None:
        return []

    try:
        boxes, probs, landmarks = detector.detect(pil_image, landmarks=True)
    except Exception as exc:
        logger.warning(f"MTCNN detection error: {exc}")
        return []

    if boxes is None or len(boxes) == 0:
        return []

    faces: list[dict[str, Any]] = []
    for i, box in enumerate(boxes):
        prob = float(probs[i]) if probs is not None and probs[i] is not None else 0.0
        lm = landmarks[i] if landmarks is not None and landmarks[i] is not None else None
        x1, y1, x2, y2 = [float(v) for v in box]
        width = max(0.0, x2 - x1)
        height = max(0.0, y2 - y1)
        area = width * height
        if width < min_face_size or height < min_face_size:
            continue
        faces.append({
            "box": [x1, y1, x2, y2],
            "probability": prob,
            "landmarks": np.asarray(lm, dtype=np.float32) if lm is not None else None,
            "area": area,
        })

    return faces


def select_largest_face(
    faces: list[dict[str, Any]],
    source_info: str = "frame",
) -> dict[str, Any] | None:
    """Select the largest face from candidate detections, logging multiple-face warnings."""
    if not faces:
        logger.warning(f"No face detected in {source_info}.")
        return None

    if len(faces) > 1:
        logger.warning(
            f"Multiple faces detected ({len(faces)}) in {source_info}; "
            "selecting largest face."
        )

    return max(faces, key=lambda f: f["area"])


def inspect_face_image(image: Image.Image) -> dict[str, Any]:
    """Inspect face candidates via Haar-cascade (preserves legacy compatibility)."""
    _, review = detect_largest_face_crop(image.convert("RGB"))
    review["interpretation"] = (
        "The OpenCV Haar-cascade detector is unavailable in this runtime. No face count, "
        "authenticity score, landmarks, or manipulation localization was computed."
        if review["status"] == "unavailable"
        else (
            "A Haar-cascade candidate count is a basic face-detection observation, not a face "
            "authenticity score. Landmarks and manipulation localization were not computed."
        )
    )
    return review


def inspect_face_candidates(path: str | Path) -> dict[str, Any]:
    """Inspect face candidates from a file path."""
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        image.load()
    return inspect_face_image(image)


__all__ = [
    "detect_faces_mtcnn",
    "detect_largest_face_crop",
    "get_mtcnn_detector",
    "inspect_face_candidates",
    "inspect_face_image",
    "select_largest_face",
]
