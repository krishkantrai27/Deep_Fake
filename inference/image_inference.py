"""Static-image prediction adapter for the validated Xception checkpoint."""

from pathlib import Path
from typing import Any, Dict

from inference.model_loader import load_trained_detector
from app.services.xception_detector import XceptionModelError


def predict_image(path: str | Path) -> Dict[str, Any]:
    detector, sidecar, ckpt_path = load_trained_detector()
    if detector is None:
        raise XceptionModelError(
            "Image prediction requires a trained, validated Xception checkpoint."
        )
    result = detector.predict(path)
    if sidecar:
        result["sidecar"] = sidecar
        result["model_id"] = sidecar.get("model_id") or Path(ckpt_path).stem
    return result


__all__ = ["predict_image"]
