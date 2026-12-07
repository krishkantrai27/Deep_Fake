"""Runtime adapter for the proposed 4-channel Xception + BiLSTM + Attention Hybrid model."""

from __future__ import annotations

import logging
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
from explainability.gradcam import GradCAM, TemporalGradCAM
from explainability.heatmap_generator import encode_image_to_base64
from frequency.fft import fft_channel
from image.face_aligner import align_face_5landmarks, extract_and_align_largest_face
from models.hybrid import create_hybrid_model
from video.frame_extractor import sample_uniform_frames

logger = logging.getLogger(__name__)


class ProposedHybridDetector:
    """Inference and Grad-CAM wrapper for the trained HybridBiLSTMAttention checkpoint."""

    def __init__(
        self,
        model: torch.nn.Module,
        checkpoint: Mapping[str, Any],
        checkpoint_path: str | Path,
        device: torch.device,
    ) -> None:
        self.model = model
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
    ) -> "ProposedHybridDetector":
        """Load a saved hybrid checkpoint from disk."""
        path = Path(checkpoint_path)
        dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        try:
            payload = torch.load(path, map_location=dev, weights_only=True)
        except (OSError, RuntimeError, ValueError, TypeError) as error:
            raise XceptionModelError(f"Could not load proposed hybrid checkpoint: {error}") from error

        if not isinstance(payload, Mapping) or "model_state_dict" not in payload:
            raise XceptionModelError("Proposed hybrid checkpoint must contain model_state_dict")

        model = create_hybrid_model(pretrained=False)
        try:
            model.load_state_dict(payload["model_state_dict"], strict=True)
        except RuntimeError as error:
            raise XceptionModelError(f"Could not load hybrid model weights: {error}") from error
        model.to(dev)
        model.eval()
        return cls(model=model, checkpoint=payload, checkpoint_path=path, device=dev)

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

        fft_map = fft_channel(aligned_face)
        fft_tensor = torch.from_numpy(fft_map).unsqueeze(0).to(dtype=torch.float32)
        tensor_4ch = torch.cat([rgb_tensor, fft_tensor], dim=0)
        return aligned_face, tensor_4ch, face_meta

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
        return {
            "architecture": "HybridBiLSTMAttention",
            "backbone": "timm:legacy_xception (4ch RGB+FFT)",
            "checkpoint_path": self.checkpoint_path.name,
            "checkpoint_sha256": self.checkpoint_sha256,
            "inference_device": str(self.device),
            "validation_auc": float(self.checkpoint.get("validation_auc", 0.5)),
            "calibration": "model sigmoid score with operating thresholds",
            "aggregation_method": aggregation_method,
            "thresholds": {
                "real_max_probability": thresholds.get("real_max_probability", 0.25),
                "fake_min_probability": thresholds.get("fake_min_probability", 0.75),
            },
            "test_metrics": self.checkpoint.get("test_video_metrics") or self.checkpoint.get("metrics"),
        }

    def predict(self, image_path: str | Path) -> dict[str, Any]:
        """Run still-image prediction and Grad-CAM explanation on an image file."""
        try:
            with Image.open(image_path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
                image.load()
        except (OSError, ValueError) as error:
            raise XceptionModelError(f"Hybrid detector could not decode image: {error}") from error
        return self.predict_image(image)

    def predict_frame(self, image: Image.Image) -> dict[str, Any]:
        """Run single-frame prediction without generating a Grad-CAM image."""
        return self.predict_image(image, include_explainability=False)

    def predict_image(
        self,
        image: Image.Image,
        include_explainability: bool = True,
    ) -> dict[str, Any]:
        """Run 4-channel HybridModel inference and Grad-CAM on a single PIL image."""
        aligned_face, tensor_4ch, face_meta = self._preprocess_frame(image)
        seq_tensor = tensor_4ch.unsqueeze(0).unsqueeze(0).to(self.device)

        if include_explainability:
            cam_engine = GradCAM(model=self.model, device=self.device)
            cam_result = cam_engine.generate(
                seq_tensor,
                source_images=aligned_face,
                alpha=0.58,
            )
            prob_fake = float(cam_result.probabilities[0, 0])
            overlay_arr = cam_result.overlays[0] if cam_result.overlays is not None else None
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
                logits, _ = self.model(seq_tensor)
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
                "Predictions reflect the checkpoint training distribution and may degrade under unseen generators or heavy re-encoding.",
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
        """Run T-frame temporal BiLSTM+Attention inference and TemporalGradCAM on a video."""
        sampled = sample_uniform_frames(video_path, num_frames=num_frames)
        if not sampled:
            return {
                "status": "no_frames_analyzed",
                "decision": "not_determined",
                "verdict": "Insufficient evidence",
                "deepfake_probability": None,
                "authenticity_probability": None,
                "frames_used": 0,
                "aggregation_method": "bilstm_temporal_attention_pooling",
                "model": self._model_metadata("bilstm_temporal_attention_pooling"),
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

        aligned_pils: list[Image.Image] = []
        frame_tensors: list[torch.Tensor] = []
        frame_indices: list[int] = []
        face_metas: list[dict[str, Any]] = []

        for item in sampled:
            aligned_face, tensor_4ch, face_meta = self._preprocess_frame(item["image"])
            aligned_pils.append(aligned_face)
            frame_tensors.append(tensor_4ch)
            frame_indices.append(int(item["frame_index"]))
            face_metas.append(face_meta)

        seq_tensor = torch.stack(frame_tensors, dim=0).unsqueeze(0).to(self.device)
        temporal_cam = TemporalGradCAM(model=self.model, device=self.device)
        cam_result = temporal_cam.generate_sequence(
            seq_tensor,
            source_frames=aligned_pils,
            alpha=0.58,
        )

        prob_fake = float(cam_result.probabilities[0, 0])
        decision, verdict, status = self._classify_probability(prob_fake)
        attn_weights = (
            [round(float(w), 6) for w in cam_result.attention_weights.tolist()]
            if cam_result.attention_weights is not None
            else []
        )

        heatmap_urls: list[str] = []
        top_frames_payload: list[dict[str, Any]] = []
        for top_info in cam_result.top_frames[:max_heatmaps]:
            overlay_url = (
                encode_image_to_base64(top_info.overlay, image_format="JPEG", quality=82)
                if top_info.overlay is not None
                else None
            )
            if overlay_url:
                heatmap_urls.append(overlay_url)
            top_frames_payload.append({
                "rank": top_info.rank,
                "sampled_slot": top_info.frame_index,
                "frame_index": frame_indices[top_info.frame_index],
                "attention_weight": round(float(top_info.attention_weight), 6),
                "overlay_data_url": overlay_url,
            })

        primary_explainability = {
            "status": "generated" if heatmap_urls else "not_generated",
            "method": cam_result.method,
            "target": "fake-class logit",
            "target_layer": cam_result.target_layer_name,
            "applied_to": "top_temporal_attention_aligned_frames",
            "overlay_data_url": heatmap_urls[0] if heatmap_urls else None,
            "overlay_width": IMAGE_SIZE,
            "overlay_height": IMAGE_SIZE,
            "interpretation": (
                f"Temporal Grad-CAM on {cam_result.target_layer_name} ranked by learned BiLSTM "
                "attention weights across sampled frames. Video-level P(Fake) is computed via "
                "bilstm_temporal_attention_pooling rather than naive frame-probability averaging."
            ),
        }

        total_faces = sum(int(m.get("detected_face_count", 0)) for m in face_metas)
        summary_face_review = {
            "detector": "MTCNN",
            "status": "face_detected" if total_faces > 0 else "no_face_detected",
            "detected_face_count": total_faces,
            "selected_crop": "mtcnn_5pt_aligned_299x299" if total_faces > 0 else "center_crop_fallback",
            "alignment": "mtcnn_5pt_similarity_299x299",
        }

        return {
            "status": status,
            "decision": decision,
            "verdict": verdict,
            "deepfake_probability": prob_fake,
            "authenticity_probability": 1.0 - prob_fake,
            "frames_used": len(aligned_pils),
            "frame_indices": frame_indices,
            "aggregation_method": "bilstm_temporal_attention_pooling",
            "model": self._model_metadata("bilstm_temporal_attention_pooling"),
            "face_review": summary_face_review,
            "face_reviews": face_metas,
            "attention_weights": attn_weights,
            "top_frames": top_frames_payload,
            "heatmap_urls": heatmap_urls,
            "explainability": primary_explainability,
            "limitations": [
                "Video P(Fake) uses learned BiLSTM temporal attention pooling over uniformly sampled frames.",
                "Grad-CAM heatmaps show model attention on top-weighted frames, not pixel-level tampering proof.",
            ],
        }


__all__ = ["ProposedHybridDetector"]
