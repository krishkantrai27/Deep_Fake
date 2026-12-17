from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from datasets.ingest import ManifestRecord
from datasets.splits import split_by_identity, write_splits
from training.diagnostics import DIAGNOSTIC_ORDER
from training.real_baseline import (
    Gate3FailedError,
    assert_non_synthetic_splits,
    evaluate_gate_3,
    run_real_baseline_xception,
)
from training.train_baselines import SanityGateError


def test_assert_non_synthetic_splits_rejects_synthetic_fixtures() -> None:
    rec = ManifestRecord(
        path="tests/fixtures/fake.png",
        label=1,
        label_name="fake",
        identity_id="id_1",
        target_identity_id="",
        dataset="synthetic_dummy",
        manipulation="Deepfakes",
        compression="c23",
        source="synthetic_dummy",
        license="internal",
        video_id="vid_1",
        group_id="grp_1",
    )
    with pytest.raises(ValueError, match="refuses synthetic fixtures"):
        assert_non_synthetic_splits({"train": [rec], "val": [], "test": []})


def test_real_baseline_xception_runner_outputs_ci_brier_and_frame_csv(tmp_path: Path) -> None:
    img_root = tmp_path / "cache" / "ffpp_c23"
    img_root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)

    base_real = rng.integers(0, 70, size=(64, 64, 3), dtype=np.uint8)
    base_real[:, :, 2] = 220
    base_fake = rng.integers(0, 70, size=(64, 64, 3), dtype=np.uint8)
    base_fake[:, :, 0] = 220

    records: list[ManifestRecord] = []
    for vid_idx in range(250):
        ident = f"actor_{vid_idx:04d}"
        for is_fake in (0, 1):
            vid = f"vid_{vid_idx:04d}_{is_fake}"
            for f_idx in range(2):
                arr = (base_fake if is_fake else base_real).copy()
                arr[0, 0, 0] = vid_idx % 256
                arr[0, 1, 0] = f_idx
                arr[0, 2, 0] = is_fake
                p = img_root / f"{vid}_{f_idx}.png"
                Image.fromarray(arr, mode="RGB").save(p)
                records.append(
                    ManifestRecord(
                        path=str(p),
                        label=is_fake,
                        label_name="fake" if is_fake else "real",
                        identity_id=ident,
                        target_identity_id="",
                        dataset="FF++_c23",
                        manipulation="Deepfakes" if is_fake else "original",
                        compression="c23",
                        source="FaceForensics++",
                        license="FF++_research",
                        video_id=vid,
                        group_id=f"grp_{ident}",
                        frame_index=f_idx,
                    )
                )

    splits_dir = tmp_path / "splits"
    splits = split_by_identity(records, seed=42, min_videos_per_class=20)
    write_splits(splits, output_dir=splits_dir, small=True)

    weights_dir = tmp_path / "weights"
    results_dir = tmp_path / "results"
    out = run_real_baseline_xception(
        splits_dir=splits_dir,
        data_root=tmp_path,
        weights_dir=weights_dir,
        results_dir=results_dir,
        small=True,
        epochs=2,
        batch_size=32,
        lr=1e-4,
        weight_decay=1e-5,
        seed=42,
        device="cpu",
        image_size=64,
        pretrained=False,
        patience=2,
        n_bootstrap=1000,
    )

    out_json = results_dir / "real_baseline_xception.json"
    baseline_json = results_dir / "baseline.json"
    preds_baseline_csv = results_dir / "preds_baseline.csv"
    cfg_json = results_dir / "real_baseline_xception_config.json"
    ckpt_file = weights_dir / "real_baseline_xception.pth"
    assert out_json.is_file()
    assert baseline_json.is_file()
    assert preds_baseline_csv.is_file()
    assert cfg_json.is_file()
    assert ckpt_file.is_file()

    with preds_baseline_csv.open("r", encoding="utf-8") as handle:
        pb_reader = csv.DictReader(handle)
        assert pb_reader.fieldnames == ["video_id", "frame_id", "label", "score"]
        pb_rows = list(pb_reader)
    assert len(pb_rows) > 0

    saved = json.loads(out_json.read_text(encoding="utf-8"))
    assert saved["seed"] == 42
    assert len(saved["checkpoint_sha256"]) == 64
    assert "commit_hash" in saved
    assert len(saved["epoch_history"]) >= 1
    assert saved["small"] is True

    for metric_key in ("accuracy", "precision", "recall", "f1", "auc", "eer", "ece", "brier", "confusion_matrix"):
        assert metric_key in saved["frame_metrics"]
        assert metric_key in saved["video_metrics"]
        assert metric_key in saved

    assert len(saved["video_metrics"]["auc_ci_95"]) == 2
    assert len(saved["frame_metrics"]["auc_ci_95"]) == 2
    assert len(saved["auc_ci_95"]) == 2

    frame_csv = Path(out["predictions_csv"]["test_frames"])
    video_csv = Path(out["predictions_csv"]["test"])
    assert frame_csv.is_file()
    assert video_csv.is_file()

    with frame_csv.open("r", encoding="utf-8") as handle:
        f_reader = csv.DictReader(handle)
        assert f_reader.fieldnames == ["video_id", "frame_id", "label", "score"]
        f_rows = list(f_reader)
    assert len(f_rows) == saved["sample_counts"]["frame"]["total"]

    with video_csv.open("r", encoding="utf-8") as handle:
        v_reader = csv.DictReader(handle)
        assert v_reader.fieldnames == ["video_id", "frame_ids", "label", "score"]
        v_rows = list(v_reader)
    assert len(v_rows) == saved["sample_counts"]["video"]["total"]
    assert saved["gate_3"]["passed"] is True
    assert saved["gate_3"]["status"] == "PASSED"


def test_gate_3_diagnoses_generalization_or_data_and_fails_loudly() -> None:
    dummy_rec_r = ManifestRecord(
        path="a.png",
        label=0,
        label_name="real",
        identity_id="id1",
        target_identity_id="",
        dataset="FF++_c23",
        manipulation="original",
        compression="c23",
        source="FaceForensics++",
        license="FF++_research",
        video_id="vid1",
        group_id="grp1",
    )
    dummy_rec_f = ManifestRecord(
        path="b.png",
        label=1,
        label_name="fake",
        identity_id="id2",
        target_identity_id="",
        dataset="FF++_c23",
        manipulation="Deepfakes",
        compression="c23",
        source="FaceForensics++",
        license="FF++_research",
        video_id="vid2",
        group_id="grp2",
    )
    splits = {"train": [dummy_rec_r, dummy_rec_f], "val": [dummy_rec_r, dummy_rec_f], "test": [dummy_rec_r, dummy_rec_f]}
    failing_payload = {
        "epoch_history": [
            {"epoch": 1, "train_loss": 0.42, "val_loss": 0.69, "val_frame_auc": 0.58, "val_video_auc": 0.60, "lr": 1e-4},
            {"epoch": 2, "train_loss": 0.18, "val_loss": 0.72, "val_frame_auc": 0.59, "val_video_auc": 0.61, "lr": 9e-5},
        ],
        "val_video_metrics": {"auc": 0.61},
        "val_metrics": {"auc": 0.59},
        "video_metrics": {"auc": 0.60, "auc_ci_95": [0.48, 0.72]},
        "frame_metrics": {"auc": 0.58, "auc_ci_95": [0.46, 0.70]},
    }
    gate3 = evaluate_gate_3(failing_payload, splits, overfit_passed=True, min_val_auc=0.80, diag_val_auc=0.65)
    assert gate3["passed"] is False
    assert gate3["status"] == "FAILED_GENERALIZATION_OR_DATA"
    assert "generalization or data quality, not training code" in gate3["diagnosis"]
    assert len(gate3["train_vs_val_curves"]) == 2
    assert gate3["dataset_sizes"]["val"]["videos_total"] == 2
    assert "overfit_test_checks_a_through_g_passed" in gate3["checks_verified"]
    assert Gate3FailedError.__name__ == "Gate3FailedError"


def test_chance_auc_runs_ordered_eight_step_diagnostics(tmp_path: Path) -> None:
    img_root = tmp_path / "cache" / "dfdc_probe"
    img_root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123)

    records: list[ManifestRecord] = []
    for vid_idx in range(420):
        ident = f"probe_actor_{vid_idx:04d}"
        is_fake = vid_idx % 2
        vid = f"probe_vid_{vid_idx:04d}"
        for f_idx in range(1):
            arr = rng.integers(90, 160, size=(32, 32, 3), dtype=np.uint8)
            arr[0, 0, 0] = vid_idx & 0xFF
            arr[0, 1, 0] = (vid_idx >> 8) & 0xFF
            arr[0, 2, 0] = f_idx
            p = img_root / f"{vid}_{f_idx}.png"
            Image.fromarray(arr, mode="RGB").save(p)
            records.append(
                ManifestRecord(
                    path=str(p),
                    label=is_fake,
                    label_name="fake" if is_fake else "real",
                    identity_id=ident,
                    target_identity_id="",
                    dataset="DFDC",
                    manipulation="DFDC_synthesis" if is_fake else "DFDC_real",
                    compression="variable",
                    source="DFDC",
                    license="DFDC_terms",
                    video_id=vid,
                    group_id=f"grp_{ident}",
                    frame_index=f_idx,
                )
            )

    splits_dir = tmp_path / "splits"
    splits = split_by_identity(records, seed=42, min_videos_per_class=20)
    write_splits(splits, output_dir=splits_dir, small=True)

    results_dir = tmp_path / "results"
    weights_dir = tmp_path / "weights"
    with pytest.raises(SanityGateError):
        run_real_baseline_xception(
            splits_dir=splits_dir,
            data_root=tmp_path,
            weights_dir=weights_dir,
            results_dir=results_dir,
            small=True,
            epochs=4,
            batch_size=32,
            lr=1e-4,
            weight_decay=1e-5,
            seed=42,
            device="cpu",
            image_size=32,
            pretrained=False,
            patience=5,
            n_bootstrap=50,
            enforce_sanity_gate=True,
        )

    diag_file = results_dir / "real_baseline_xception_diagnostics.json"
    assert diag_file.is_file()
    diag_data = json.loads(diag_file.read_text(encoding="utf-8"))
    ordered = diag_data["ordered_diagnostics"]
    assert tuple(ordered["order"]) == DIAGNOSTIC_ORDER
    assert [c["name"] for c in ordered["checks"]] == list(DIAGNOSTIC_ORDER)
    for item in ordered["checks"]:
        assert isinstance(item["passed"], bool)
        assert isinstance(item["finding"], str) and len(item["finding"]) > 0
