from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

from datasets.ingest import ManifestRecord
from models import (
    create_detector_model,
    select_efficientnet_fft_model,
)
from training.generalization import run_cross_source_evaluation
from training.phase3_experiments import (
    DEFAULT_PHASE3_SEEDS,
    build_phase3_model_suite,
    run_phase3_experiments,
)
from training.train_baselines import train_single_baseline


def _make_separable_splits(
    root: Path,
    *,
    num_videos_per_split: int = 4,
    frames_per_video: int = 2,
    image_size: int = 32,
    image_only: bool = False,
) -> dict[str, list[ManifestRecord]]:
    rng = np.random.default_rng(77)
    splits: dict[str, list[ManifestRecord]] = {"train": [], "val": [], "test": []}
    counter = 0

    for split_name in ("train", "val", "test"):
        for idx in range(num_videos_per_split):
            label = idx % 2
            label_name = "fake" if label == 1 else "real"
            manip = "Deepfakes" if label == 1 else "original"
            ident = f"{split_name}_id_{counter:04d}"
            vid = f"{split_name}_vid_{counter:04d}"
            vid_dir = root / split_name / vid
            vid_dir.mkdir(parents=True, exist_ok=True)
            counter += 1

            frame_count = 1 if image_only else frames_per_video
            for f_idx in range(frame_count):
                base = np.full((image_size, image_size, 3), 220 if label == 1 else 30, dtype=np.uint8)
                if label == 1:
                    base[::2, ::2, :] = 60
                noise = rng.integers(-12, 13, size=(image_size, image_size, 3))
                arr = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
                frame_path = vid_dir / f"frame_{f_idx:05d}.png"
                Image.fromarray(arr, mode="RGB").save(frame_path)
                splits[split_name].append(
                    ManifestRecord(
                        path=str(frame_path),
                        label=label,
                        label_name=label_name,
                        identity_id=ident,
                        target_identity_id="",
                        dataset="FF++_c23" if not image_only else "HF_Images",
                        manipulation=manip,
                        compression="image" if image_only else "c23",
                        source="FaceForensics++" if not image_only else "HF_Images",
                        license="research",
                        video_id=vid,
                        group_id=ident,
                        frame_index=f_idx,
                    )
                )
    return splits


def test_efficientnet_b0_and_b4_memory_selection_and_forward() -> None:
    assert select_efficientnet_fft_model("cpu") == "efficientnet_b0_fft"
    assert select_efficientnet_fft_model("cuda", vram_gb=15.0) == "efficientnet_b0_fft"
    assert select_efficientnet_fft_model("cuda", vram_gb=24.0) == "efficientnet_b4_fft"

    suite_t4 = build_phase3_model_suite("cuda", vram_gb=15.0)
    assert suite_t4 == [
        "resnet50",
        "xception",
        "xception_fft",
        "efficientnet_b0_fft",
        "xception_late_fusion",
        "hybrid",
    ]

    for name in ("efficientnet_b0_fft", "efficientnet_b4_fft"):
        model = create_detector_model(name, pretrained=False)
        model.eval()
        with torch.inference_mode():
            logits = model(torch.randn(2, 4, 64, 64))
        assert logits.shape == (2,)
        assert torch.isfinite(logits).all()


def test_epoch_checkpoint_and_resume_recovers_training(tmp_path: Path) -> None:
    splits = _make_separable_splits(tmp_path / "data", num_videos_per_split=4, frames_per_video=1, image_size=32)
    weights_dir = tmp_path / "weights"
    results_dir = tmp_path / "results"

    first = train_single_baseline(
        "xception",
        splits,
        epochs=1,
        batch_size=4,
        seed=42,
        device="cpu",
        image_size=32,
        weights_dir=weights_dir,
        results_dir=results_dir,
        artifact_tag="resume_probe",
        enforce_sanity_gate=False,
        n_bootstrap=20,
        resume=True,
        checkpoint_every_epoch=True,
    )
    resume_ckpt = weights_dir / "resume_probe_resume.pth"
    assert resume_ckpt.is_file()
    assert first["resumed_from_epoch"] is None
    assert len(first["epoch_history"]) == 1

    resumed = train_single_baseline(
        "xception",
        splits,
        epochs=3,
        batch_size=4,
        seed=42,
        device="cpu",
        image_size=32,
        weights_dir=weights_dir,
        results_dir=results_dir,
        artifact_tag="resume_probe",
        enforce_sanity_gate=False,
        n_bootstrap=20,
        resume=True,
        checkpoint_every_epoch=True,
    )
    assert resumed["resumed_from_epoch"] == 1
    assert len(resumed["epoch_history"]) == 3
    assert [row["epoch"] for row in resumed["epoch_history"]] == [1, 2, 3]


def test_cross_source_evaluation_drops_under_200_prints_counts_and_skips_temporal_on_image(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    large_root = tmp_path / "large_target"
    large_root.mkdir(parents=True, exist_ok=True)
    real_img = large_root / "shared_real.png"
    fake_img = large_root / "shared_fake.png"
    Image.fromarray(np.full((32, 32, 3), 40, dtype=np.uint8)).save(real_img)
    Image.fromarray(np.full((32, 32, 3), 220, dtype=np.uint8)).save(fake_img)

    large_records: list[ManifestRecord] = []
    for idx in range(205):
        for is_fake in (0, 1):
            large_records.append(
                ManifestRecord(
                    path=str(fake_img if is_fake else real_img),
                    label=is_fake,
                    label_name="fake" if is_fake else "real",
                    identity_id=f"large_id_{idx}_{is_fake}",
                    target_identity_id="",
                    dataset="Celeb-DF-v2",
                    manipulation="Celeb-synthesis" if is_fake else "Celeb-real",
                    compression="c23",
                    source="Celeb-DF-v2",
                    license="research",
                    video_id=f"large_vid_{idx}_{is_fake}",
                    group_id=f"large_grp_{idx}_{is_fake}",
                    frame_index=0,
                )
            )

    small_records: list[ManifestRecord] = []
    for idx in range(20):
        for is_fake in (0, 1):
            small_records.append(
                ManifestRecord(
                    path=str(fake_img if is_fake else real_img),
                    label=is_fake,
                    label_name="fake" if is_fake else "real",
                    identity_id=f"small_id_{idx}_{is_fake}",
                    target_identity_id="",
                    dataset="HF-Small-Images",
                    manipulation="fake" if is_fake else "original",
                    compression="image",
                    source="HF-Small-Images",
                    license="research",
                    video_id=f"small_img_{idx}_{is_fake}",
                    group_id=f"small_grp_{idx}_{is_fake}",
                    frame_index=0,
                )
            )

    models_by_name = {
        "xception": create_detector_model("xception", pretrained=False),
        "hybrid": create_detector_model("hybrid", pretrained=False),
    }

    payload = run_cross_source_evaluation(
        "FF++_c23",
        {
            "Celeb-DF-v2": large_records,
            "HF-Small-Images": small_records,
        },
        models_by_name,
        results_dir=tmp_path / "results",
        device="cpu",
        batch_size=32,
        seq_len=1,
        image_size=32,
        min_samples_per_class=200,
        n_bootstrap=30,
        seed=42,
    )

    out_text = capsys.readouterr().out
    assert "[cross_source:Celeb-DF-v2]" in out_text
    assert "real=205, fake=205" in out_text
    assert "[cross_source:HF-Small-Images]" in out_text
    assert "real=20, fake=20" in out_text

    assert len(payload["main_table"]) == 2
    assert all(row["eval_source"] == "Celeb-DF-v2" for row in payload["main_table"])
    for row in payload["main_table"]:
        assert "auc_ci_low" in row
        assert "auc_ci_high" in row
        assert "ece" in row
        assert "brier" in row

    assert len(payload["dropped_below_min_samples"]) == 1
    assert payload["dropped_below_min_samples"][0]["eval_source"] == "HF-Small-Images"
    assert "fewer than 200 test samples per class" in payload["dropped_below_min_samples"][0]["dropped_reason"]

    assert len(payload["skipped_temporal"]) == 1
    assert payload["skipped_temporal"][0]["model"] == "hybrid"
    assert payload["skipped_temporal"][0]["status"] == "not_applicable"

    with Path(payload["main_table_csv"]).open("r", encoding="utf-8") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) == 2
    assert all(r["eval_source"] == "Celeb-DF-v2" for r in csv_rows)


def test_phase3_end_to_end_3_seeds_ablations_calibration_and_robustness(tmp_path: Path) -> None:
    splits = _make_separable_splits(
        tmp_path / "video_data",
        num_videos_per_split=4,
        frames_per_video=2,
        image_size=32,
        image_only=False,
    )
    results_dir = tmp_path / "results_video"
    weights_dir = tmp_path / "weights_video"

    summary = run_phase3_experiments(
        splits,
        train_source_name="FF++_c23",
        models=("resnet50", "xception", "xception_fft", "efficientnet_b0_fft", "xception_late_fusion", "hybrid"),
        ablations=("fft", "bilstm", "attention"),
        seeds=DEFAULT_PHASE3_SEEDS,
        epochs=1,
        batch_size=4,
        grad_accum_steps=1,
        lr=1e-4,
        device="cpu",
        image_size=32,
        seq_len=2,
        pretrained=False,
        weights_dir=weights_dir,
        results_dir=results_dir,
        enforce_sanity_gate=False,
        n_bootstrap=20,
        jpeg_qualities=(95, 50),
        blur_sigmas=(0.0, 1.5),
        run_robustness=True,
    )

    assert summary["seeds"] == [42, 101, 202]
    assert summary["skipped_models"] == {}
    assert set(summary["models"].keys()) == {
        "resnet50",
        "xception",
        "xception_fft",
        "efficientnet_b0_fft",
        "xception_late_fusion",
        "hybrid",
    }
    for m_name, m_data in summary["models"].items():
        assert len(m_data["runs"]) == 3
        for metric_key in ("auc", "ece", "brier"):
            assert "mean" in m_data["video_summary"][metric_key]
            assert "std" in m_data["video_summary"][metric_key]

    assert Path(summary["model_comparison_csv"]).is_file()
    assert (results_dir / "ablation_summary.json").is_file()
    for abl_name in ("fft", "bilstm", "attention"):
        assert (results_dir / f"ablation_{abl_name}.json").is_file()
        assert abl_name in summary["ablations"]["ablations"]

    assert summary["robustness"] is not None
    assert Path(summary["robustness"]["csv_path"]).is_file()
    assert Path(summary["robustness"]["jpeg_plot"]).is_file()
    assert Path(summary["robustness"]["blur_plot"]).is_file()
    with Path(summary["robustness"]["csv_path"]).open("r", encoding="utf-8") as fh:
        rob_rows = list(csv.DictReader(fh))
    assert len(rob_rows) > 0
    assert "brier" in rob_rows[0]
    assert "ece" in rob_rows[0]


def test_phase3_image_only_skips_temporal_models_and_temporal_ablations(tmp_path: Path) -> None:
    img_splits = _make_separable_splits(
        tmp_path / "img_data",
        num_videos_per_split=4,
        frames_per_video=1,
        image_size=32,
        image_only=True,
    )
    summary = run_phase3_experiments(
        img_splits,
        train_source_name="HF_Images",
        models=("xception", "xception_fft", "hybrid"),
        ablations=("fft", "bilstm", "attention"),
        seeds=(42, 101),
        epochs=1,
        batch_size=4,
        grad_accum_steps=1,
        device="cpu",
        image_size=32,
        pretrained=False,
        weights_dir=tmp_path / "w_img",
        results_dir=tmp_path / "r_img",
        enforce_sanity_gate=False,
        n_bootstrap=20,
        run_robustness=False,
    )
    assert "hybrid" in summary["skipped_models"]
    assert summary["skipped_models"]["hybrid"]["status"] == "not_applicable"
    assert summary["ablations"]["ablations"]["bilstm"]["skipped"] is True
    assert summary["ablations"]["ablations"]["attention"]["skipped"] is True
    assert "variants" in summary["ablations"]["ablations"]["fft"]
