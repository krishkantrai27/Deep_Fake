"""Runtime inference and Grad-CAM adapter for trained Phase 2/3 spatial checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
from PIL import Image, ImageOps
import torch

from app.services.xception_detector import (
    IMAGE_SIZE,
    NORMALIZATION_MEAN,
    NORMALIZATION_STD,
    XceptionModelError,
    _sha256_file,
)
from explainability.gradcam import GradCAM
from explainability.heatmap_generator import encode_image_to_base64
from frequency.fft import fft_channel
from image.face_aligner import align_face_5landmarks, extract_and_align_largest_face
from models import create_detector_model, get_model_spec
from video.frame_extractor import sample_uniform_frames


class TrainedSpatialDetector:
    """Inference and Grad-CAM wrapper for trained spatial 3ch or 4ch checkpoints."""

    def __init__(
        self,
        model: torch.nn.Module,
        model_name: str,
        input_channels: int,
        checkpoint: Mapping[str, Any],
        checkpoint_path: str | Path,
        device: torch.device,
    ) -> None:
        self.model = model
        self.model_name = model_name
        self.input_channels = input_channels
        self.checkpoint = checkpoint
        self.checkpoint_path = Path(checkpoint_path)
        self.checkpoint_sha256 = _sha256_file(self.checkpoint_path)
        self.device = device
        self.model.eval()
        self.model.to(self.device)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        device: torch.device | None = None,
    ) -> "TrainedSpatialDetector":
        """Load a trained spatial checkpoint saved by train_single_baseline."""
        path = Path(checkpoint_path)
        dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        try:
            payload = torch.load(path, map_location=dev, weights_only=True)
        except (OSError, RuntimeError, ValueError, TypeError) as error:
            raise XceptionModelError(f"Could not load trained spatial checkpoint: {error}") from error

        if not isinstance(payload, Mapping) or "model_state_dict" not in payload or "model_name" not in payload:
            raise XceptionModelError("Trained spatial checkpoint must contain model_name and model_state_dict")

        model_name = str(payload["model_name"])
        try:
            spec = get_model_spec(model_name)
        except ValueError as error:
            raise XceptionModelError(str(error)) from error
        if spec.is_temporal:
            raise XceptionModelError(f"Model {model_name!r} is temporal and requires ProposedHybridDetector")

        model = create_detector_model(model_name, pretrained=False)
        try:
            model.load_state_dict(payload["model_state_dict"], strict=True)
        except RuntimeError as error:
            raise XceptionModelError(f"Could not load weights for {model_name}: {error}") from error
        model.to(dev)
        model.eval()
        return cls(
            model=model,
            model_name=model_name,
            input_channels=spec.input_channels,
            checkpoint=payload,
            checkpoint_path=path,
            device=dev,
        )

    def _preprocess_frame(self, image: Image.Image) -> tuple[Image.Image, torch.Tensor, dict[str, Any]]:
        rgb_image = image.convert("RGB")
        aligned_face, face_meta = extract_and_align_largest_face(
            rgb_image,
            device=str(self.device),
            target_size=IMAGE_SIZE,
            source_info="api_input",
        )
        if aligned_face is None:
            aligned_face = align_face_5landmarks(
                rgb_image,
                landmarks=None,
                box=None,
                target_size=IMAGE_SIZE,
            )
            face_meta = {
                "detector": "MTCNN",
                "status": "no_face_detected",
                "detected_face_count": 0,
                "selected_crop": "center_crop_fallback",
                "alignment": "center_crop_299x299",
            }
        else:
            face_meta = {
                "detector": "MTCNN",
                "status": "face_detected",
                "detected_face_count": int(face_meta.get("face_count", 1)),
                "selected_crop": "mtcnn_5pt_aligned_299x299",
                "alignment": "mtcnn_5pt_similarity_299x299",
                "detection_probability": face_meta.get("detection_probability"),
            }

        rgb_arr = np.asarray(aligned_face, dtype=np.float32) / 255.0
        rgb_tensor = torch.from_numpy(rgb_arr).permute(2, 0, 1).contiguous()
        for c in range(3):
            rgb_tensor[c] = (rgb_tensor[c] - NORMALIZATION_MEAN[c]) / NORMALIZATION_STD[c]

        if self.input_channels == 4:
            fft_map = fft_channel(aligned_face)
            fft_tensor = torch.from_numpy(fft_map).unsqueeze(0).to(dtype=torch.float32)
            tensor = torch.cat([rgb_tensor, fft_tensor], dim=0)
        else:
            tensor = rgb_tensor

        return aligned_face, tensor, face_meta

    def _classify_probability(self, prob_fake: float) -> tuple[str, str, str]:
        thresholds = self.checkpoint.get("thresholds")
        if isinstance(thresholds, Mapping):
            real_max = thresholds.get("real_max_probability", 0.25)
            fake_min = thresholds.get("fake_min_probability", 0.75)
        else:
            real_max = 0.25
            fake_min = 0.75

        if real_max is None or fake_min is None:
            return "not_determined", "Insufficient evidence", "calibrated_probability_only"
        if prob_fake <= float(real_max):
            return "likely_real", "Likely original", "classified"
        if prob_fake >= float(fake_min):
            return "likely_fake", "Likely deepfake", "classified"
        return "suspicious", "Suspicious", "classified"

    def _model_metadata(self, aggregation_method: str) -> dict[str, Any]:
        thresholds = self.checkpoint.get("thresholds")
        if not isinstance(thresholds, Mapping):
            thresholds = {"real_max_probability": 0.25, "fake_min_probability": 0.75}
        val_auc = float(self.checkpoint.get("validation_auc", 0.5))
        return {
            "model_name": self.model_name,
            "architecture": self.model_name,
            "backbone": f"{self.model_name} ({self.input_channels}ch)",
            "input_channels": self.input_channels,
            "checkpoint_path": self.checkpoint_path.name,
            "checkpoint_sha256": self.checkpoint_sha256,
            "inference_device": str(self.device),
            "validation_auc": val_auc,
            "calibration": f"model sigmoid score (val_auc={val_auc:.4f})",
            "aggregation_method": aggregation_method,
            "thresholds": {
                "real_max_probability": thresholds.get("real_max_probability", 0.25),
                "fake_min_probability": thresholds.get("fake_min_probability", 0.75),
            },
            "test_metrics": self.checkpoint.get("test_video_metrics") or self.checkpoint.get("test_metrics"),
        }

    def predict(self, image_path: str | Path) -> dict[str, Any]:
        """Run still-image prediction and Grad-CAM explanation on an image file."""
        try:
            with Image.open(image_path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
                image.load()
        except (OSError, ValueError) as error:
            raise XceptionModelError(f"Trained spatial detector could not decode image: {error}") from error
        return self.predict_image(image, include_explainability=True)

    def predict_frame(self, image: Image.Image) -> dict[str, Any]:
        """Run single-frame prediction without generating a Grad-CAM image."""
        return self.predict_image(image, include_explainability=False)

    def predict_image(
        self,
        image: Image.Image,
        include_explainability: bool = True,
    ) -> dict[str, Any]:
        """Run spatial inference and optional Grad-CAM on a single PIL image."""
        aligned_face, tensor, face_meta = self._preprocess_frame(image)
        batch_tensor = tensor.unsqueeze(0).to(self.device)

        if include_explainability:
            cam_engine = GradCAM(model=self.model, device=self.device)
            cam_result = cam_engine.generate(
                batch_tensor,
                source_images=aligned_face,
                alpha=0.58,
            )
            prob_fake = float(np.asarray(cam_result.probabilities).reshape(-1)[0])
            overlay_arr = cam_result.overlays[0] if cam_result.overlays is not None and cam_result.overlays.ndim == 4 else cam_result.overlays
            overlay_url = (
                encode_image_to_base64(overlay_arr, image_format="JPEG", quality=82)
                if overlay_arr is not None
                else None
            )
            explainability = {
                "status": "generated" if overlay_url else "not_generated",
                "method": cam_result.method,
                "target": "fake-class logit",
                "target_layer": cam_result.target_layer_name,
                "applied_to": "aligned_face_299x299",
                "model_input_description": face_meta["selected_crop"].replace("_", " "),
                "overlay_data_url": overlay_url,
                "overlay_width": IMAGE_SIZE,
                "overlay_height": IMAGE_SIZE,
                "interpretation": (
                    f"Grad-CAM overlay from {cam_result.target_layer_name} highlights face regions "
                    "influencing the fake-class logit. This is model attention, not pixel-level manipulation proof."
                ),
            }
        else:
            with torch.inference_mode():
                logits = self.model(batch_tensor)
                prob_fake = float(torch.sigmoid(logits.reshape(-1)[0]).item())
            explainability = None

        decision, verdict, status = self._classify_probability(prob_fake)
        return {
            "status": status,
            "decision": decision,
            "verdict": verdict,
            "deepfake_probability": prob_fake,
            "authenticity_probability": 1.0 - prob_fake,
            "frames_used": 1,
            "aggregation_method": "single_frame",
            "model": self._model_metadata("single_frame"),
            "face_review": face_meta,
            "explainability": explainability,
            "limitations": [
                "Predictions reflect the trained checkpoint distribution and may degrade under unseen domains or heavy compression.",
                "Grad-CAM highlights model attention regions rather than exact pixel-level manipulation masks.",
            ],
        }

    def predict_video(
        self,
        video_path: str | Path,
        *,
        num_frames: int = 16,
        max_heatmaps: int = 4,
    ) -> dict[str, Any]:
        """Run frame-level spatial inference with mean probability aggregation across sampled video frames."""
        sampled = sample_uniform_frames(video_path, num_frames=num_frames)
        if not sampled:
            return {
                "status": "no_frames_analyzed",
                "decision": "not_determined",
                "verdict": "Insufficient evidence",
                "deepfake_probability": None,
                "authenticity_probability": None,
                "frames_used": 0,
                "aggregation_method": "mean_frame_probability",
                "model": self._model_metadata("mean_frame_probability"),
                "heatmap_urls": [],
                "top_frames": [],
                "attention_weights": [],
                "face_review": {
                    "detector": "MTCNN",
                    "status": "no_face_detected",
                    "detected_face_count": 0,
                    "selected_crop": "none",
                    "alignment": "not_performed",
                },
                "explainability": {
                    "status": "not_generated",
                    "method": "Grad-CAM",
                    "reason": "No usable video frames were decoded.",
                },
            }

        frame_scores: list[tuple[float, int, Image.Image, torch.Tensor, dict[str, Any]]] = []
        for item in sampled:
            aligned_face, tensor, face_meta = self._preprocess_frame(item["image"])
            with torch.inference_mode():
                logits = self.model(tensor.unsqueeze(0).to(self.device))
                prob = float(torch.sigmoid(logits.reshape(-1)[0]).item())
            frame_scores.append((prob, int(item["frame_index"]), aligned_face, tensor, face_meta))

        prob_fake = float(sum(item[0] for item in frame_scores) / len(frame_scores))
        decision, verdict, status = self._classify_probability(prob_fake)
        ranked = sorted(enumerate(frame_scores), key=lambda pair: pair[1][0], reverse=True)

        cam_engine = GradCAM(model=self.model, device=self.device)
        heatmap_urls: list[str] = []
        top_frames_payload: list[dict[str, Any]] = []
        target_layer_name = ""
        for rank_idx, (slot_idx, (f_prob, f_idx, aligned_face, tensor, _)) in enumerate(ranked[:max_heatmaps], start=1):
            cam_res = cam_engine.generate(
                tensor.unsqueeze(0).to(self.device),
                source_images=aligned_face,
                alpha=0.58,
            )
            target_layer_name = cam_res.target_layer_name
            overlay_arr = cam_res.overlays[0] if cam_res.overlays is not None and cam_res.overlays.ndim == 4 else cam_res.overlays
            overlay_url = (
                encode_image_to_base64(overlay_arr, image_format="JPEG", quality=82)
                if overlay_arr is not None
                else None
            )
            if overlay_url:
                heatmap_urls.append(overlay_url)
            top_frames_payload.append({
                "rank": rank_idx,
                "sampled_slot": slot_idx,
                "frame_index": f_idx,
                "attention_weight": round(f_prob, 6),
                "overlay_data_url": overlay_url,
            })

        total_faces = sum(int(item[4].get("detected_face_count", 0)) for item in frame_scores)
        summary_face_review = {
            "detector": "MTCNN",
            "status": "face_detected" if total_faces > 0 else "no_face_detected",
            "detected_face_count": total_faces,
            "selected_crop": "mtcnn_5pt_aligned_299x299" if total_faces > 0 else "center_crop_fallback",
            "alignment": "mtcnn_5pt_similarity_299x299",
        }
        primary_explainability = {
            "status": "generated" if heatmap_urls else "not_generated",
            "method": "Grad-CAM",
            "target": "fake-class logit",
            "target_layer": target_layer_name,
            "applied_to": "top_scored_aligned_frames",
            "overlay_data_url": heatmap_urls[0] if heatmap_urls else None,
            "overlay_width": IMAGE_SIZE,
            "overlay_height": IMAGE_SIZE,
            "interpretation": (
                f"Grad-CAM from {target_layer_name} on highest-scoring sampled frames. "
                "Video P(Fake) is computed via mean_frame_probability."
            ),
        }

        return {
            "status": status,
            "decision": decision,
            "verdict": verdict,
            "deepfake_probability": prob_fake,
            "authenticity_probability": 1.0 - prob_fake,
            "frames_used": len(frame_scores),
            "frame_indices": [item[1] for item in frame_scores],
            "aggregation_method": "mean_frame_probability",
            "model": self._model_metadata("mean_frame_probability"),
            "face_review": summary_face_review,
            "face_reviews": [item[4] for item in frame_scores],
            "attention_weights": [round(item[0], 6) for item in frame_scores],
            "top_frames": top_frames_payload,
            "heatmap_urls": heatmap_urls,
            "explainability": primary_explainability,
            "limitations": [
                "Video P(Fake) uses frame-level mean probability aggregation without temporal sequence modeling.",
                "Grad-CAM highlights model attention on highest-scoring frames rather than pixel-level tampering proof.",
            ],
        }


__all__ = ["TrainedSpatialDetector"]
