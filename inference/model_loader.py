"""Validated checkpoint loader exposed under the inference package.

Loads checkpoint from weights/ (+ sidecar JSON); if checkpoint missing or untrusted => returns None (verdict withheld).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from app.config import WEIGHTS_DIR, XCEPTION_CHECKPOINT
from app.services.xception_detector import (
    XceptionDetector,
    XceptionModelError,
    get_xception_detector,
)

logger = logging.getLogger(__name__)

PREFERRED_CHECKPOINTS = [
    "hybrid.pth",
    "real_baseline_xception_fft.pth",
    "xception_fft.pth",
    "fft_fusion_xception.pth",
    "real_baseline_xception.pth",
    "xception.pth",
    "baseline_xception.pth",
]


def load_sidecar(checkpoint_path: Path | str) -> Optional[Dict[str, Any]]:
    """Load sidecar JSON metadata associated with a checkpoint file."""
    path = Path(checkpoint_path)
    sidecar_path = path.with_suffix(".json")
    if sidecar_path.is_file():
        try:
            with open(sidecar_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.warning("Failed to load sidecar metadata from %s: %s", sidecar_path, e)
    return None


def get_active_checkpoint_path() -> Optional[Path]:
    """Find the best available checkpoint in weights/."""
    # First check if XCEPTION_CHECKPOINT exists
    if XCEPTION_CHECKPOINT.is_file():
        return XCEPTION_CHECKPOINT

    # Check preferred candidates in weights directory
    for candidate in PREFERRED_CHECKPOINTS:
        cand_path = WEIGHTS_DIR / candidate
        if cand_path.is_file():
            return cand_path

    return None


def load_trained_detector() -> Tuple[Optional[Any], Optional[Dict[str, Any]], Optional[Path]]:
    """
    Load the trained detector and its sidecar metadata.
    If checkpoint missing or untrusted => returns (None, None, None) ensuring 'verdict withheld'.
    """
    ckpt_path = get_active_checkpoint_path()
    if ckpt_path is None or not ckpt_path.is_file():
        return None, None, None

    sidecar = load_sidecar(ckpt_path)

    try:
        detector = get_xception_detector(ckpt_path)
        if detector is None:
            return None, None, None
        return detector, sidecar, ckpt_path
    except (XceptionModelError, Exception) as e:
        logger.warning("Checkpoint at %s could not be loaded safely: %s", ckpt_path, e)
        return None, None, None


__all__ = [
    "XCEPTION_CHECKPOINT",
    "get_xception_detector",
    "load_sidecar",
    "get_active_checkpoint_path",
    "load_trained_detector",
    "PREFERRED_CHECKPOINTS",
]
