from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import pytest

from datasets.data_layer import DEFAULT_CONFIG_PATH, load_data_config, run_data_layer_pipeline
from datasets.dfdc_sample import (
    build_dfdc_train_sample_manifest,
    collect_dfdc_phase1_face_stats,
    resolve_kaggle_cache_dir,
    run_dfdc_phase1_pipeline,
)
from datasets.ingest import ManifestRecord
from datasets.splits import (
    MIN_TEST_REAL_VIDEOS_PER_FOLD,
    stratified_group_kfold_split,
    verify_fold_zero_group_overlap,
)
from training.cv_5fold import load_5fold_splits, run_5fold_cv
from video.preprocess import create_synthetic_face_video


def _fake_align(image: Image.Image, device: str = "cpu", target_size: int = 299, source_info: str = ""):
    digest = hashlib.sha256(source_info.encode("utf-8")).digest()
    arr = np.asarray(image.convert("RGB").resize((target_size, target_size))).copy()
    arr[0, 0, :] = list(digest[:3])
    arr[0, 1, :] = list(digest[3:6])
    return Image.fromarray(arr, mode="RGB"), {"status": "ok", "face_count": 1}


def _build_400_video_dfdc_fixture(root: Path) -> Path:
    train_dir = root / "train_sample_videos"
    test_dir = root / "test_videos"
    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    (test_dir / "unlabeled_test.mp4").write_bytes(b"unlabeled")

    base_real_vid = create_synthetic_face_video(
        root / "_tmpl_real.mp4",
        num_frames=16,
        width=48,
        height=48,
        has_face=True,
        seed=1,
    )
    base_fake_vid = create_synthetic_face_video(
        root / "_tmpl_fake.mp4",
        num_frames=16,
        width=48,
        height=48,
        has_face=True,
        seed=2,
    )
    real_bytes = base_real_vid.read_bytes()
    fake_bytes = base_fake_vid.read_bytes()
    base_real_vid.unlink()
    base_fake_vid.unlink()

    meta: dict[str, dict[str, str]] = {}
    real_names: list[str] = []
    for idx in range(77):
        name = f"real_{idx:03d}.mp4"
        (train_dir / name).write_bytes(real_bytes)
        meta[name] = {"label": "REAL", "split": "train", "original": ""}
        real_names.append(name)

    for idx in range(323):
        name = f"fake_{idx:03d}.mp4"
        orig_name = real_names[idx % 77]
        (train_dir / name).write_bytes(fake_bytes)
        meta[name] = {"label": "FAKE", "split": "train", "original": orig_name}

    (train_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return root


def test_configs_data_yaml_dfdc_primary_and_disabled_second_source() -> None:
    cfg = load_data_config(DEFAULT_CONFIG_PATH)
    by_name = {s.name: s for s in cfg.sources}
    assert "dfdc_train_sample" in by_name
    primary = by_name["dfdc_train_sample"]
    assert primary.enabled is True
    assert primary.kind == "video"
    assert primary.balance_classes is False
    assert primary.split_strategy == "stratified_group_5fold"
    assert primary.n_folds == 5
    assert primary.min_test_real_videos == 10
    assert primary.max_frames_per_video == 16
    assert primary.split_seed == 42

    disabled_sources = [s for s in cfg.sources if not s.enabled]
    assert len(disabled_sources) >= 1
    assert resolve_kaggle_cache_dir("/kaggle/working/cache").name == "cache"


def test_dfdc_manifest_group_id_and_excludes_test_videos(tmp_path: Path) -> None:
    root = tmp_path / "dfdc"
    train_dir = root / "train_sample_videos"
    test_dir = root / "test_videos"
    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    (train_dir / "orig_01.mp4").write_bytes(b"real")
    (train_dir / "fake_01.mp4").write_bytes(b"fake")
    (test_dir / "secret_test.mp4").write_bytes(b"unlabeled")
    (train_dir / "metadata.json").write_text(
        json.dumps(
            {
                "orig_01.mp4": {"label": "REAL", "split": "train", "original": None},
                "fake_01.mp4": {"label": "FAKE", "split": "train", "original": "orig_01.mp4"},
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="test_videos"):
        build_dfdc_train_sample_manifest(test_dir)

    manifest_out = tmp_path / "manifest.csv"
    records, summary = build_dfdc_train_sample_manifest(root, output_manifest_path=manifest_out)
    assert summary["total_videos"] == 2
    assert summary["real_videos"] == 1
    assert summary["fake_videos"] == 1

    with manifest_out.open("r", encoding="utf-8") as fh:
        rows = {Path(r["path"]).name: r for r in csv.DictReader(fh)}
    assert "secret_test.mp4" not in rows
    assert rows["orig_01.mp4"]["group_id"] == "orig_01.mp4"
    assert rows["fake_01.mp4"]["group_id"] == "orig_01.mp4"
    assert rows["fake_01.mp4"]["original"] == "orig_01.mp4"
    assert rows["orig_01.mp4"]["license"] == "Kaggle DFDC competition rules"
    assert rows["fake_01.mp4"]["license"] == "Kaggle DFDC competition rules"
    assert {r.group_id for r in records} == {"orig_01.mp4"}


def test_dfdc_400_videos_5fold_stratified_group_cv_and_cache_resume(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dfdc_root = _build_400_video_dfdc_fixture(tmp_path / "dfdc_corpus")
    cache_dir = tmp_path / "kaggle_working_cache"
    splits_dir = tmp_path / "splits"
    manifest_csv = tmp_path / "manifests" / "manifest.csv"
    cached_csv = tmp_path / "manifests" / "cached.csv"

    with patch("video.preprocess.extract_and_align_largest_face", side_effect=_fake_align):
        res_first = run_dfdc_phase1_pipeline(
            dfdc_root=dfdc_root,
            manifest_path=manifest_csv,
            cached_manifest_path=cached_csv,
            cache_dir=cache_dir,
            splits_dir=splits_dir,
            num_frames=16,
            target_size=64,
            device="cpu",
            min_valid_frames=8,
            n_folds=5,
            seed=42,
            min_test_real_videos=10,
        )
        res_second = run_dfdc_phase1_pipeline(
            dfdc_root=dfdc_root,
            manifest_path=manifest_csv,
            cached_manifest_path=cached_csv,
            cache_dir=cache_dir,
            splits_dir=splits_dir,
            num_frames=16,
            target_size=64,
            device="cpu",
            min_valid_frames=8,
            n_folds=5,
            seed=42,
            min_test_real_videos=10,
        )

    out_text = capsys.readouterr().out
    for fold_idx in range(5):
        assert f"[fold_{fold_idx}]" in out_text

    assert res_first["manifest_summary"]["real_videos"] == 77
    assert res_first["manifest_summary"]["fake_videos"] == 323
    assert res_first["preprocess_summary"]["total_cached_frames"] == 400 * 16
    assert res_second["preprocess_summary"]["resumed_videos_skipped"] == 400

    folds = load_5fold_splits(splits_dir, n_folds=5, min_test_real_videos=10)
    verify_fold_zero_group_overlap(folds, check_frame_hashes=True)

    total_test_real = 0
    total_test_fake = 0
    for fold_idx, fold_dict in enumerate(folds):
        fold_stats = res_first["folds"][fold_idx]["splits"]
        assert fold_stats["test"]["videos_real"] >= 10
        total_test_real += fold_stats["test"]["videos_real"]
        total_test_fake += fold_stats["test"]["videos_fake"]

        tr_groups = {r.group_id for r in fold_dict["train"]}
        va_groups = {r.group_id for r in fold_dict["val"]}
        te_groups = {r.group_id for r in fold_dict["test"]}
        assert tr_groups.isdisjoint(va_groups)
        assert tr_groups.isdisjoint(te_groups)
        assert va_groups.isdisjoint(te_groups)
        assert len(tr_groups) > 0 and len(va_groups) > 0 and len(te_groups) > 0

    assert total_test_real == 77
    assert total_test_fake == 323

    cfg_path = tmp_path / "dfdc_data.yaml"
    cfg_path.write_text(
        f"""
defaults:
  cache_dir: {cache_dir}
  splits_dir: {tmp_path / "yaml_splits"}
  manifests_dir: {tmp_path / "yaml_manifests"}
  target_size: 64
  min_valid_frames: 8
  max_class_drop_rate: 0.25
  balance_classes: false

sources:
  - name: dfdc_train_sample
    enabled: true
    kind: video
    path: {dfdc_root}
    hf_dataset_id: null
    license_note: "DFDC train_sample_videos"
    max_videos_per_class: 500
    max_frames_per_video: 16
    split_seed: 42
    has_group_ids: true
    balance_classes: false
    split_strategy: stratified_group_5fold
    n_folds: 5
    min_test_real_videos: 10
""".strip(),
        encoding="utf-8",
    )
    yaml_res = run_data_layer_pipeline(config_path=cfg_path, device="cpu")
    assert yaml_res["split_strategy"] == "stratified_group_5fold"
    assert len(yaml_res["folds"]) == 5


def test_5fold_gate_fails_loudly_below_10_real_videos() -> None:
    records: list[ManifestRecord] = []
    for idx in range(25):
        records.append(
            ManifestRecord(
                path=f"real_{idx}.png",
                label=0,
                label_name="real",
                identity_id=f"real_{idx}.mp4",
                target_identity_id="",
                dataset="dfdc_train_sample",
                manipulation="DFDC_real",
                compression="variable",
                source="dfdc_train_sample",
                license="dfdc",
                video_id=f"vid_r_{idx}",
                group_id=f"grp_{idx}.mp4",
            )
        )
        records.append(
            ManifestRecord(
                path=f"fake_{idx}.png",
                label=1,
                label_name="fake",
                identity_id=f"fake_{idx}.mp4",
                target_identity_id=f"grp_{idx}.mp4",
                dataset="dfdc_train_sample",
                manipulation="DFDC_synthesis",
                compression="variable",
                source="dfdc_train_sample",
                license="dfdc",
                video_id=f"vid_f_{idx}",
                group_id=f"grp_{idx}.mp4",
            )
        )

    with pytest.raises(ValueError, match="minimum test REAL video gate failed"):
        stratified_group_kfold_split(
            records,
            n_splits=5,
            seed=42,
            min_test_real_videos=MIN_TEST_REAL_VIDEOS_PER_FOLD,
        )


def test_5fold_cv_class_weighted_loss_video_metrics_mean_std_and_ci(tmp_path: Path) -> None:
    img_root = tmp_path / "imgs"
    img_root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(19)
    records: list[ManifestRecord] = []

    for grp_idx in range(15):
        real_arr = np.full((32, 32, 3), 35, dtype=np.uint8) + rng.integers(0, 15, size=(32, 32, 3), dtype=np.uint8)
        r_path = img_root / f"real_{grp_idx:02d}.png"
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
                frame_index=0,
            )
        )
        for k in range(3):
            fake_arr = np.full((32, 32, 3), 220, dtype=np.uint8) - rng.integers(0, 15, size=(32, 32, 3), dtype=np.uint8)
            f_path = img_root / f"fake_{grp_idx:02d}_{k}.png"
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
                    frame_index=0,
                )
            )

    folds = stratified_group_kfold_split(
        records,
        n_splits=5,
        seed=42,
        min_test_real_videos=3,
    )
    cv_res = run_5fold_cv(
        "xception",
        folds,
        epochs=1,
        batch_size=8,
        grad_accum_steps=1,
        seed=42,
        device="cpu",
        image_size=32,
        pretrained=False,
        weights_dir=tmp_path / "weights",
        results_dir=tmp_path / "results",
        enforce_sanity_gate=False,
        n_bootstrap=30,
        min_test_real_videos=3,
    )
    assert cv_res["n_folds"] == 5
    assert len(cv_res["folds"]) == 5
    assert cv_res["folds"][0]["pos_weight"] < 0.5
    assert "mean" in cv_res["video_summary"]["auc"]
    assert "std" in cv_res["video_summary"]["auc"]
    assert len(cv_res["pooled_test_video_auc_ci_95"]) == 2
    assert cv_res["pooled_test_videos"] == 60


def test_collect_dfdc_phase1_face_stats_repairs_null_metadata_and_logs_multiface(tmp_path: Path) -> None:
    dfdc_root = tmp_path / "dfdc_stats"
    train_dir = dfdc_root / "train_sample_videos"
    train_dir.mkdir(parents=True, exist_ok=True)

    base_vid = create_synthetic_face_video(
        tmp_path / "_tmpl.mp4",
        num_frames=16,
        width=48,
        height=48,
        has_face=True,
        seed=9,
    )
    vid_bytes = base_vid.read_bytes()
    base_vid.unlink()

    meta: dict[str, dict[str, str]] = {}
    for idx in range(12):
        rname = f"real_{idx:03d}.mp4"
        (train_dir / rname).write_bytes(vid_bytes)
        meta[rname] = {"label": "REAL", "split": "train", "original": ""}
        fname = f"fake_{idx:03d}.mp4"
        (train_dir / fname).write_bytes(vid_bytes)
        meta[fname] = {"label": "FAKE", "split": "train", "original": rname}
    (train_dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")

    def _stats_align(image: Image.Image, device: str = "cpu", target_size: int = 299, source_info: str = ""):
        if source_info.startswith("fake_000"):
            return None, {"status": "no_face_detected", "face_count": 0}
        digest = hashlib.sha256(source_info.encode("utf-8")).digest()
        arr = np.asarray(image.convert("RGB").resize((target_size, target_size))).copy()
        arr[0, 0, :] = list(digest[:3])
        arr[0, 1, :] = list(digest[3:6])
        face_count = 2 if source_info.startswith("real_000") and "(frame 0)" in source_info else 1
        return Image.fromarray(arr, mode="RGB"), {"status": "face_aligned", "face_count": face_count}

    splits_dir = tmp_path / "splits"
    results_dir = tmp_path / "results"
    with patch("video.preprocess.extract_and_align_largest_face", side_effect=_stats_align):
        res_pipe = run_dfdc_phase1_pipeline(
            dfdc_root=dfdc_root,
            manifest_path=tmp_path / "manifests" / "manifest.csv",
            cached_manifest_path=tmp_path / "manifests" / "cached.csv",
            cache_dir=tmp_path / "cache",
            splits_dir=splits_dir,
            results_dir=results_dir,
            num_frames=16,
            target_size=48,
            device="cpu",
            min_valid_frames=8,
            n_folds=5,
            seed=42,
            min_test_real_videos=2,
        )

    summary_path = Path(res_pipe["cv_summary_path"])
    summary_payload = json.loads(summary_path.read_text(encoding="utf-8"))
    summary_payload["metadata"].update(
        {
            "no_face_video_count": None,
            "no_face_video_ids": None,
            "surviving_real_videos": None,
            "surviving_fake_videos": None,
            "min_test_real_videos_revalidated": None,
        }
    )
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    with patch("video.preprocess.extract_and_align_largest_face", side_effect=_stats_align):
        repaired = collect_dfdc_phase1_face_stats(
            dfdc_root=dfdc_root,
            manifest_path=tmp_path / "manifests" / "manifest.csv",
            splits_dir=splits_dir,
            results_dir=results_dir,
            num_frames=16,
            target_size=48,
            device="cpu",
            min_valid_frames=8,
            min_test_real_videos=2,
        )

    assert repaired["cv_summary_updated"] is True
    assert repaired["min_test_real_videos_revalidated"] is True
    assert repaired["no_face_video_count"] == 1
    assert repaired["surviving_real_videos"] == 12
    assert repaired["surviving_fake_videos"] == 11
    assert repaired["total_multi_face_frames"] == 1
    assert repaired["videos_with_multi_face_frames"] == 1

    fixed_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    for key in (
        "no_face_video_count",
        "no_face_video_ids",
        "surviving_real_videos",
        "surviving_fake_videos",
        "min_test_real_videos_revalidated",
    ):
        assert fixed_summary["metadata"][key] is not None

    face_stats = json.loads((results_dir / "phase1_face_stats.json").read_text(encoding="utf-8"))
    assert face_stats["total_videos"] == 24
    assert face_stats["multi_face_counts_complete"] is True
    by_name = {entry["source_filename"]: entry for entry in face_stats["videos"]}
    assert by_name["real_000.mp4"]["valid_frames"] == 16
    assert by_name["real_000.mp4"]["multi_face_frames"] == 1
    assert by_name["fake_000.mp4"]["valid_frames"] == 0
    assert by_name["fake_000.mp4"]["dropped"] is True
