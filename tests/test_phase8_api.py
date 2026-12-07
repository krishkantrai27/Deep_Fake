"""Phase 8 API contract tests.

Requirements:
1. Valid request -> returns: label, prob_fake, frames_used, heatmap_urls, model_id
2. Bad file type (not in jpg/png/webp/mp4/avi/mov) -> returns 422
3. No-face image -> appropriate response
4. Oversize file -> returns 413
5. No checkpoint available -> verdict withheld
"""

from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from PIL import Image
import numpy as np

from app.main import app
from app.config import MAX_UPLOAD_BYTES, XCEPTION_CHECKPOINT
from video.preprocess import create_synthetic_face_video


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def sample_image_bytes():
    """Create a simple valid PNG image."""
    img = Image.new("RGB", (299, 299), color=(128, 128, 128))
    buf = BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf.getvalue()


@pytest.fixture
def face_image_bytes():
    """Use an existing face crop from demo or data if available, or generate synthetic face-like."""
    demo_crop = Path("demo/crops/crop_01.png")
    if demo_crop.is_file():
        with open(demo_crop, "rb") as f:
            return f.read()
    # Fallback to simple RGB
    img = Image.new("RGB", (299, 299), color=(200, 150, 120))
    buf = BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf.getvalue()


class TestPhase8APIContract:
    def test_valid_image_returns_contract_fields(self, client, face_image_bytes):
        """Valid upload should return: label, prob_fake, frames_used, heatmap_urls, model_id."""
        response = client.post(
            "/api/analyze",
            files={"file": ("face_test.png", face_image_bytes, "image/png")},
            data={"case_title": "Test Case", "investigator": "Test Analyst"},
        )
        assert response.status_code == 200
        data = response.json()

        # Phase 8 contract required keys:
        assert "label" in data
        assert "prob_fake" in data
        assert "frames_used" in data
        assert "heatmap_urls" in data
        assert "model_id" in data

        # Value types:
        assert isinstance(data["frames_used"], int)
        assert data["frames_used"] >= 1
        assert isinstance(data["heatmap_urls"], list)
        if data["prob_fake"] is not None:
            assert 0.0 <= data["prob_fake"] <= 1.0

    def test_predict_endpoint_alias(self, client, face_image_bytes):
        """Verify /api/predict alias functions identically to /api/analyze."""
        response = client.post(
            "/api/predict",
            files={"file": ("face_test.png", face_image_bytes, "image/png")},
        )
        assert response.status_code == 200
        data = response.json()
        assert "label" in data
        assert "prob_fake" in data
        assert "frames_used" in data
        assert "heatmap_urls" in data
        assert "model_id" in data

    def test_bad_file_type_returns_422(self, client):
        """Unsupported file extension (e.g. .txt, .exe, .pdf) returns 422."""
        response = client.post(
            "/api/analyze",
            files={"file": ("document.txt", b"plain text data", "text/plain")},
        )
        assert response.status_code == 422

    def test_disallowed_extension_even_if_valid_media_returns_422(self, client):
        """Types outside the Phase 8 accepted set (jpg/png/webp/mp4/avi/mov) return 422."""
        response = client.post(
            "/api/analyze",
            files={"file": ("audio.wav", b"RIFF....WAVE", "audio/wav")},
        )
        assert response.status_code == 422

    def test_oversize_file_returns_413(self, client):
        """File larger than MAX_UPLOAD_BYTES returns 413."""
        with patch("app.api.routes.MAX_UPLOAD_BYTES", 100):
            large_content = b"x" * 200
            response = client.post(
                "/api/analyze",
                files={"file": ("large.png", large_content, "image/png")},
            )
            assert response.status_code == 413

    def test_no_face_image_handling(self, client, sample_image_bytes):
        """Plain uniform image without faces should be handled gracefully without crashing."""
        response = client.post(
            "/api/analyze",
            files={"file": ("noface.png", sample_image_bytes, "image/png")},
        )
        assert response.status_code == 200
        data = response.json()
        assert "verdict" in data
        assert "label" in data
        assert "prob_fake" in data

    def test_no_checkpoint_withholds_verdict(self, client, face_image_bytes):
        """When checkpoint cannot be loaded or is untrusted, verdict is withheld."""
        with patch("app.services.forensics.get_xception_detector", return_value=None):
            response = client.post(
                "/api/analyze",
                files={"file": ("face_test.png", face_image_bytes, "image/png")},
            )
            assert response.status_code == 200
            data = response.json()
            assert data["label"] == "withheld"
            assert data["prob_fake"] is None
            assert data["verdict"] == "Insufficient evidence"

    def test_default_checkpoint_targets_proposed_hybrid_not_public_ffhq(self):
        assert XCEPTION_CHECKPOINT.name == "hybrid.pth"

    def test_valid_video_returns_pfake_heatmap_and_temporal_aggregation(self, client, tmp_path):
        video_path = create_synthetic_face_video(
            tmp_path / "api_test_video.mp4",
            num_frames=4,
            has_face=True,
            seed=42,
        )
        video_bytes = video_path.read_bytes()
        response = client.post(
            "/api/analyze",
            files={"file": ("api_test_video.mp4", video_bytes, "video/mp4")},
            data={"case_title": "Video Test", "investigator": "Test Analyst"},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["media_type"] == "video"
        assert data["model_id"] == "hybrid"
        assert data["aggregation_method"] == "bilstm_temporal_attention_pooling"
        assert data["frames_used"] >= 1
        assert data["prob_fake"] is not None
        assert 0.0 <= data["prob_fake"] <= 1.0
        assert isinstance(data["heatmap_urls"], list)
        assert len(data["heatmap_urls"]) >= 1
        assert data["heatmap_urls"][0].startswith("data:image/jpeg;base64,")
