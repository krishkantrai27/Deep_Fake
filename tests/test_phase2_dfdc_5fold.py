from __future__ import annotations

import csv
import hashlib
import json
import logging
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import pytest

from datasets.dfdc_sample import run_dfdc_phase1_pipeline
from datasets.ingest import ManifestRecord
from datasets.splits import stratified_group_kfold_split
from training.cv_5fold import (
    MIN_FOLD_MEAN_VAL_AUC_DEFAULT,
    main as cv_5fold_main,
    run_5fold_cv,
)
from training.diagnostics import DIAGNOSTIC_ORDER
from training.metrics import bootstrap_auc_ci, compute_all_metrics
from training.train_baselines import SanityGateError
from video.preprocess import create_synthetic_face_video

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_no_face_videos_logged_and_surviving_min_real_gate(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    dfdc_root = tmp_path / "dfdc"
    sample_dir = dfdc_root / "train_sample_videos"
    sample_dir.mkdir(parents=True, exist_ok=True)

    face_vid = create_synthetic_face_video(tmp_path / "_tmpl_face.mp4", num_frames=16, width=48, height=48, has_face=True, seed=3)
    noface_vid = create_synthetic_face_video(tmp_path / "_tmpl_noface.mp4", num_frames=16, width=48, height=48, has_face=False, seed=4)
    face_bytes = face_vid.read_bytes()
    noface_bytes = noface_vid.read_bytes()
    face_vid.unlink()
    noface_vid.unlink()

    meta: dict[str, dict[str, str]] = {}
    for idx in range(52):
        rname = f"real_{idx:03d}.mp4"
        is_noface = idx in (0, 1)
        (sample_dir / rname).write_bytes(noface_bytes if is_noface else face_bytes)
        meta[rname] = {"label": "REAL", "split": "train", "original": ""}
        fname = f"fake_{idx:03d}.mp4"
        (sample_dir / fname).write_bytes(noface_bytes if idx == 2 else face_bytes)
        meta[fname] = {"label": "FAKE", "split": "train", "original": rname}

    (sample_dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")

    def _mock_align(image: Image.Image, device: str = "cpu", target_size: int = 299, source_info: str = ""):
        vid_prefix = source_info.split(" ")[0]
        if vid_prefix.startswith(("real_000", "real_001", "fake_002")):
            return None, {"status": "no_face", "face_count": 0}
        digest = hashlib.sha256(source_info.encode("utf-8")).digest()
        arr = np.asarray(image.convert("RGB").resize((target_size, target_size))).copy()
        arr[0, 0, :] = list(digest[:3])
        arr[0, 1, :] = list(digest[3:6])
        return Image.fromarray(arr, mode="RGB"), {"status": "ok", "face_count": 1}

    caplog.set_level(logging.WARNING, logger="video.preprocess")
    with patch("video.preprocess.extract_and_align_largest_face", side_effect=_mock_align):
        res = run_dfdc_phase1_pipeline(
            dfdc_root=dfdc_root,
            manifest_path=tmp_path / "manifest.csv",
            cached_manifest_path=tmp_path / "cached.csv",
            cache_dir=tmp_path / "cache",
            splits_dir=tmp_path / "splits",
            num_frames=16,
            target_size=48,
            device="cpu",
            min_valid_frames=8,
            n_folds=5,
            seed=42,
            min_test_real_videos=10,
        )

    assert res["preprocess_summary"]["no_face_video_count"] == 3
    no_face_ids = res["preprocess_summary"]["no_face_video_ids"]
    assert len(no_face_ids) == 3
    for prefix in ("real_000", "real_001", "fake_002"):
        assert any(vid.startswith(prefix) for vid in no_face_ids)
    assert res["preprocess_summary"]["surviving_real_videos"] == 50
    assert res["preprocess_summary"]["surviving_fake_videos"] == 51
    assert "MTCNN found no face in 3 videos" in caplog.text
    for expected_id in no_face_ids:
        assert expected_id in caplog.text

    with patch("video.preprocess.extract_and_align_largest_face", side_effect=_mock_align):
        with pytest.raises(ValueError, match="minimum test REAL video gate failed"):
            run_dfdc_phase1_pipeline(
                dfdc_root=dfdc_root,
                manifest_path=tmp_path / "manifest2.csv",
                cached_manifest_path=tmp_path / "cached2.csv",
                cache_dir=tmp_path / "cache",
                splits_dir=tmp_path / "splits2",
                num_frames=16,
                target_size=48,
                device="cpu",
                min_valid_frames=8,
                n_folds=5,
                seed=42,
                min_test_real_videos=11,
            )


def test_bootstrap_auc_ci_resamples_at_video_level_not_frame_level() -> None:
    rng = np.random.default_rng(7)
    base_video_scores = [0.18, 0.30, 0.44, 0.56, 0.67, 0.25, 0.39, 0.53, 0.63, 0.78, 0.85, 0.92]
    base_video_labels = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]

    vids_16: list[str] = []
    probs_16: list[float] = []
    labels_16: list[int] = []
    for idx, (sc, lbl) in enumerate(zip(base_video_scores, base_video_labels)):
        vid = f"vid_{idx:02d}"
        for _ in range(16):
            vids_16.append(vid)
            probs_16.append(float(np.clip(sc + rng.normal(0.0, 0.002), 0.01, 0.99)))
            labels_16.append(lbl)

    vids_64 = vids_16 * 4
    probs_64 = probs_16 * 4
    labels_64 = labels_16 * 4

    v_auc_16, v_lo_16, v_hi_16 = bootstrap_auc_ci(
        probs_16,
        labels_16,
        video_ids=vids_16,
        aggregate="video",
        n_bootstrap=400,
        seed=42,
    )
    v_auc_64, v_lo_64, v_hi_64 = bootstrap_auc_ci(
        probs_64,
        labels_64,
        video_ids=vids_64,
        aggregate="video",
        n_bootstrap=400,
        seed=42,
    )
    c_auc_16, c_lo_16, c_hi_16 = bootstrap_auc_ci(
        probs_16,
        labels_16,
        video_ids=vids_16,
        aggregate="frame",
        n_bootstrap=400,
        seed=42,
    )
    c_auc_64, c_lo_64, c_hi_64 = bootstrap_auc_ci(
        probs_64,
        labels_64,
        video_ids=vids_64,
        aggregate="frame",
        n_bootstrap=400,
        seed=42,
    )
    f_auc_64, f_lo_64, f_hi_64 = bootstrap_auc_ci(
        probs_64,
        labels_64,
        video_ids=None,
        n_bootstrap=400,
        seed=42,
    )

    assert (v_auc_16, v_lo_16, v_hi_16) == (v_auc_64, v_lo_64, v_hi_64)
    assert (c_auc_16, c_lo_16, c_hi_16) == (c_auc_64, c_lo_64, c_hi_64)
    assert (v_hi_64 - v_lo_64) > (f_hi_64 - f_lo_64)
    assert (c_hi_64 - c_lo_64) > (f_hi_64 - f_lo_64)


def test_compute_all_metrics_includes_required_phase2_fields() -> None:
    metrics = compute_all_metrics([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1])
    for key in ("auc", "balanced_accuracy", "f1", "ece", "brier"):
        assert key in metrics


def test_cv_5fold_predictions_metrics_resume_and_065_sanity_gate(tmp_path: Path) -> None:
    img_root = tmp_path / "imgs"
    img_root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(23)
    records: list[ManifestRecord] = []

    for grp_idx in range(15):
        real_arr = np.full((32, 32, 3), 30, dtype=np.uint8) + rng.integers(0, 12, size=(32, 32, 3), dtype=np.uint8)
        for frame_idx in range(2):
            r_path = img_root / f"real_{grp_idx:02d}_f{frame_idx}.png"
            Image.fromarray(real_arr.clip(0, 255).astype(np.uint8), mode="RGB").save(r_path)
            records.append(
                ManifestRecord(
                    path=str(r_path),
                    label=0,
                    label_name="real",
                    identity_id=f"r_{grp_idx}.mp4",
                    target_identity_id="",
                    dataset="dfdc_train_sample",
                    manipulation="DFDC_real",
                    compression="variable",
                    source="dfdc_train_sample",
                    license="dfdc",
                    video_id=f"vid_r_{grp_idx:02d}",
                    group_id=f"grp_{grp_idx:02d}.mp4",
                    frame_index=frame_idx,
                )
            )
        for k in range(3):
            fake_arr = np.full((32, 32, 3), 225, dtype=np.uint8) - rng.integers(0, 12, size=(32, 32, 3), dtype=np.uint8)
            for frame_idx in range(2):
                f_path = img_root / f"fake_{grp_idx:02d}_{k}_f{frame_idx}.png"
                Image.fromarray(fake_arr.clip(0, 255).astype(np.uint8), mode="RGB").save(f_path)
                records.append(
                    ManifestRecord(
                        path=str(f_path),
                        label=1,
                        label_name="fake",
                        identity_id=f"f_{grp_idx}_{k}.mp4",
                        target_identity_id=f"grp_{grp_idx:02d}.mp4",
                        dataset="dfdc_train_sample",
                        manipulation="DFDC_synthesis",
                        compression="variable",
                        source="dfdc_train_sample",
                        license="dfdc",
                        video_id=f"vid_f_{grp_idx:02d}_{k}",
                        group_id=f"grp_{grp_idx:02d}.mp4",
                        frame_index=frame_idx,
                    )
                )

    folds = stratified_group_kfold_split(records, n_splits=5, seed=42, min_test_real_videos=3)
    weights_dir = tmp_path / "weights"
    results_dir = tmp_path / "results"

    first_run = run_5fold_cv(
        "xception",
        folds,
        epochs=1,
        batch_size=8,
        grad_accum_steps=1,
        seed=42,
        device="cpu",
        image_size=32,
        pretrained=False,
        weights_dir=weights_dir,
        results_dir=results_dir,
        enforce_sanity_gate=False,
        n_bootstrap=30,
        min_test_real_videos=3,
    )
    assert first_run["n_folds"] == 5
    combined_csv = Path(first_run["combined_predictions_csv"])
    assert combined_csv.is_file()
    with combined_csv.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == ["video_id", "fold", "frame_id", "label", "score"]
        rows = list(reader)
    assert len(rows) == 120

    for fold_entry in first_run["folds"]:
        f_metrics = fold_entry["metrics"]
        for req_key in ("auc", "balanced_accuracy", "f1", "ece", "brier"):
            assert req_key in f_metrics
        assert (weights_dir / f"cv_xception_fold{fold_entry['fold']}_resume.pth").is_file()

    (results_dir / "cv_xception_fold4.json").unlink()
    resumed_run = run_5fold_cv(
        "xception",
        folds,
        epochs=2,
        batch_size=8,
        grad_accum_steps=1,
        seed=42,
        device="cpu",
        image_size=32,
        pretrained=False,
        weights_dir=weights_dir,
        results_dir=results_dir,
        enforce_sanity_gate=True,
        min_fold_mean_val_auc=MIN_FOLD_MEAN_VAL_AUC_DEFAULT,
        n_bootstrap=30,
        min_test_real_videos=3,
        resume=True,
    )
    assert resumed_run["epochs"] == 2
    assert (results_dir / "cv_xception_fold4.json").is_file()
    fold4_payload = json.loads((results_dir / "cv_xception_fold4.json").read_text(encoding="utf-8"))
    assert fold4_payload["resumed_from_epoch"] == 1

    low_eval = {
        "metrics": {
            "auc": 0.58,
            "balanced_accuracy": 0.55,
            "accuracy": 0.55,
            "precision": 0.6,
            "recall": 0.6,
            "f1": 0.6,
            "eer": 0.42,
            "ece": 0.12,
            "brier": 0.24,
            "sample_counts": {"total": 24, "real": 6, "fake": 18},
        },
        "video_metrics": {
            "auc": 0.58,
            "balanced_accuracy": 0.55,
            "accuracy": 0.55,
            "precision": 0.6,
            "recall": 0.6,
            "f1": 0.6,
            "eer": 0.42,
            "ece": 0.12,
            "brier": 0.24,
            "sample_counts": {"total": 12, "real": 3, "fake": 9},
        },
        "video_predictions": [
            {"video_id": f"v{i}", "frame_ids": "0;1", "label": 1 if i >= 3 else 0, "score": 0.6 if i >= 3 else 0.4}
            for i in range(12)
        ],
        "frame_predictions": [
            {"video_id": f"v{i // 2}", "frame_id": str(i % 2), "label": 1 if i >= 6 else 0, "score": 0.6 if i >= 6 else 0.4}
            for i in range(24)
        ],
        "loss": 0.65,
        "probabilities": [0.6 if i >= 6 else 0.4 for i in range(24)],
        "labels": [1 if i >= 6 else 0 for i in range(24)],
        "video_ids": [f"v{i // 2}" for i in range(24)],
    }

    with patch("training.train_baselines.evaluate_baseline", return_value=low_eval), patch(
        "training.cv_5fold.evaluate_baseline", return_value=low_eval
    ):
        with pytest.raises(SanityGateError, match="fold-mean validation AUC"):
            run_5fold_cv(
                "xception_fft",
                folds,
                epochs=1,
                batch_size=8,
                grad_accum_steps=1,
                seed=42,
                device="cpu",
                image_size=32,
                pretrained=False,
                weights_dir=weights_dir,
                results_dir=results_dir,
                enforce_sanity_gate=True,
                min_fold_mean_val_auc=MIN_FOLD_MEAN_VAL_AUC_DEFAULT,
                n_bootstrap=20,
                min_test_real_videos=3,
                resume=False,
            )

    diag_path = results_dir / "cv_5fold_xception_fft_diagnostics.json"
    assert diag_path.is_file()
    diag_payload = json.loads(diag_path.read_text(encoding="utf-8"))
    assert diag_payload["diagnostic_order"] == list(DIAGNOSTIC_ORDER)
    cv_failed = json.loads((results_dir / "cv_5fold_xception_fft.json").read_text(encoding="utf-8"))
    assert cv_failed["sanity_gate"]["passed"] is False


def test_old_synthetic_fixtures_removed_and_unused_by_training_eval_or_paper_scripts() -> None:
    import ast

    for rel_dir in ("faces", "fake", "real", "train", "test", "validation"):
        assert not (REPO_ROOT / "datasets" / rel_dir).exists()
    assert not (REPO_ROOT / "datasets" / "dummy.py").exists()
    assert (REPO_ROOT / "tests" / "fixtures" / "dummy.py").is_file()

    marker_guard_files = {
        "make_paper_assets.py",
        "data_layer.py",
        "phase1_pipeline.py",
        "real_baseline.py",
    }
    forbidden_refs = (
        "datasets/faces",
        "datasets\\faces",
        "datasets/fake",
        "datasets/real",
        "datasets/train",
        "datasets/test",
        "datasets/validation",
        "datasets.dummy",
        "tests/fixtures",
        "tests\\fixtures",
        "tests.fixtures",
    )
    for folder_name in ("training", "datasets", "scripts", "explainability", "inference"):
        folder = REPO_ROOT / folder_name
        for py_file in folder.rglob("*.py"):
            content = py_file.read_text(encoding="utf-8-sig")
            tree = ast.parse(content, filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    assert "dummy" not in node.module and "fixtures" not in node.module, f"Forbidden import in {py_file}: {node.module}"
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        assert "dummy" not in alias.name and "fixtures" not in alias.name, f"Forbidden import in {py_file}: {alias.name}"
            if py_file.name in marker_guard_files:
                continue
            for token in forbidden_refs:
                assert token not in content, f"Forbidden fixture reference {token!r} in {py_file}"
