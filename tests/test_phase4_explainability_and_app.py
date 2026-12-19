from __future__ import annotations

import csv
from io import BytesIO
import json
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import torch

from app.main import app
from explainability.generate_demo_overlays import generate_demo_gradcam_overlays
from models import create_detector_model


def test_gradcam_overlays_with_trained_spatial_checkpoint_and_failure_case(tmp_path: Path) -> None:
    img_dir = tmp_path / "imgs"
    img_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []
    rng = np.random.default_rng(11)

    for idx in range(6):
        real_arr = np.full((64, 64, 3), 25, dtype=np.uint8) + rng.integers(0, 15, size=(64, 64, 3), dtype=np.uint8)
        real_path = img_dir / f"real_{idx}.png"
        Image.fromarray(real_arr.clip(0, 255).astype(np.uint8), mode="RGB").save(real_path)
        rows.append({"path": str(real_path), "label": "0", "label_name": "real"})

        fake_arr = (
            real_arr.copy()
            if idx == 5
            else np.full((64, 64, 3), 225, dtype=np.uint8) - rng.integers(0, 15, size=(64, 64, 3), dtype=np.uint8)
        )
        fake_path = img_dir / f"fake_{idx}.png"
        Image.fromarray(fake_arr.clip(0, 255).astype(np.uint8), mode="RGB").save(fake_path)
        rows.append({"path": str(fake_path), "label": "1", "label_name": "fake"})

    test_csv = tmp_path / "test.csv"
    with test_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["path", "label", "label_name"])
        writer.writeheader()
        writer.writerows(rows)

    model = create_detector_model("xception_fft", pretrained=False)
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
        last_linear = model.backbone.fc
        last_linear.bias.fill_(-10.0)
        conv_w = model.backbone.conv1.weight
        conv_w.fill_(0.0)
        conv_w[0, 0].fill_(1.0)
        last_linear.weight[0, 0] = 5.0

    ckpt_path = tmp_path / "trained_xception_fft.pth"
    torch.save(
        {
            "model_name": "xception_fft",
            "input_channels": 4,
            "is_temporal": False,
            "model_state_dict": model.state_dict(),
            "best_epoch": 1,
            "validation_auc": 0.90,
        },
        ckpt_path,
    )

    out_dir = tmp_path / "gradcam_out"
    manifest = generate_demo_gradcam_overlays(
        output_dir=str(out_dir),
        test_csv=str(test_csv),
        weights_path=str(ckpt_path),
        device="cpu",
        num_per_class=3,
        max_failure_scan=20,
    )

    assert manifest["model_name"] == "xception_fft"
    assert manifest["total_samples"] == 6
    for rec in manifest["samples"]:
        assert rec["true_label"] in {"real", "fake"}
        assert rec["predicted_label"] in {"real", "fake"}
        assert 0.0 <= rec["prob_fake"] <= 1.0
        assert (out_dir / rec["overlay_file"]).is_file()
        assert (out_dir / rec["composite_file"]).is_file()
        assert (out_dir / rec["heatmap_file"]).is_file()

    assert manifest["failure_case"]["status"] == "found"
    assert manifest["failure_case"]["is_correct"] is False
    assert (out_dir / "failure_case.png").is_file()
    assert (out_dir / "failure_case_composite.png").is_file()
    assert (out_dir / "summary.json").is_file()


def test_fastapi_serves_trained_spatial_checkpoint_and_reports_health(tmp_path: Path) -> None:
    model = create_detector_model("xception_fft", pretrained=False)
    ckpt_path = tmp_path / "real_baseline_xception_fft.pth"
    torch.save(
        {
            "model_name": "xception_fft",
            "input_channels": 4,
            "is_temporal": False,
            "model_state_dict": model.state_dict(),
            "best_epoch": 2,
            "validation_auc": 0.88,
            "test_video_metrics": {"auc": 0.87, "ece": 0.05, "brier": 0.12},
        },
        ckpt_path,
    )

    buf = BytesIO()
    Image.new("RGB", (299, 299), color=(140, 120, 110)).save(buf, format="PNG")
    png_bytes = buf.getvalue()

    with (
        patch("app.config.XCEPTION_CHECKPOINT", ckpt_path),
        patch("app.api.routes.XCEPTION_CHECKPOINT", ckpt_path),
        patch("app.services.forensics.XCEPTION_CHECKPOINT", ckpt_path),
        patch("inference.model_loader.XCEPTION_CHECKPOINT", ckpt_path),
        patch("app.api.routes.get_active_checkpoint_path", return_value=ckpt_path),
    ):
        with TestClient(app) as client:
            health_res = client.get("/api/health")
            assert health_res.status_code == 200
            health_data = health_res.json()
            assert health_data["checkpoint"]["status"] == "loaded"
            assert health_data["checkpoint"]["model_name"] == "xception_fft"
            assert health_data["checkpoint"]["validation_auc"] == 0.88
            assert health_data["modalities"]["audio_deepfake"] == "not_configured"

            analyze_res = client.post(
                "/api/analyze",
                files={"file": ("probe.png", png_bytes, "image/png")},
                data={"case_title": "Phase 4 Probe", "investigator": "Analyst"},
            )
            assert analyze_res.status_code == 200
            payload = analyze_res.json()
            assert payload["prob_fake"] is not None
            assert 0.0 <= payload["prob_fake"] <= 1.0
            assert payload["frames_used"] == 1
            assert len(payload["heatmap_urls"]) >= 1
            assert payload["model_id"] == "real_baseline_xception_fft"


def test_readme_matches_configured_capabilities() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    readme_text = (repo_root / "README.md").read_text(encoding="utf-8")
    for expected in (
        "configs/data.yaml",
        "datasets/data_layer.py",
        "training/phase3_experiments.py",
        "explainability/generate_demo_overlays.py",
        "TrainedSpatialDetector",
        "ProposedHybridDetector",
        "/health",
        "audio_deepfake",
    ):
        assert expected in readme_text
