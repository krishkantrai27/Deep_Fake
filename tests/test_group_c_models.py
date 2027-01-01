from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from datasets.ingest import ManifestRecord
from datasets.sequence import SequenceDataset, select_deterministic_frame_indices
from datasets.splits import stratified_group_kfold_split
from training.cv_5fold import run_5fold_cv


def _make_video_frame_records(
    root: Path,
    *,
    num_groups: int = 10,
    frames_per_video: int = 5,
    image_size: int = 32,
) -> list[ManifestRecord]:
    rng = np.random.default_rng(123)
    root.mkdir(parents=True, exist_ok=True)
    records: list[ManifestRecord] = []

    for grp_idx in range(num_groups):
        real_vid = f"real_{grp_idx:02d}"
        for f_idx in range(frames_per_video):
            arr = np.full((image_size, image_size, 3), 30, dtype=np.uint8) + rng.integers(
                0, 12, size=(image_size, image_size, 3), dtype=np.uint8
            )
            p = root / f"{real_vid}_f{f_idx:02d}.png"
            Image.fromarray(arr.clip(0, 255).astype(np.uint8), mode="RGB").save(p)
            records.append(
                ManifestRecord(
                    path=str(p),
                    label=0,
                    label_name="real",
                    identity_id=f"{real_vid}.mp4",
                    target_identity_id="",
                    dataset="dfdc_train_sample",
                    manipulation="DFDC_real",
                    compression="variable",
                    source="dfdc_train_sample",
                    license="Kaggle DFDC competition rules",
                    video_id=real_vid,
                    group_id=f"grp_{grp_idx:02d}.mp4",
                    frame_index=f_idx * 20,
                )
            )

        fake_vid = f"fake_{grp_idx:02d}"
        for f_idx in range(frames_per_video):
            arr = np.full((image_size, image_size, 3), 220, dtype=np.uint8) - rng.integers(
                0, 12, size=(image_size, image_size, 3), dtype=np.uint8
            )
            p = root / f"{fake_vid}_f{f_idx:02d}.png"
            Image.fromarray(arr.clip(0, 255).astype(np.uint8), mode="RGB").save(p)
            records.append(
                ManifestRecord(
                    path=str(p),
                    label=1,
                    label_name="fake",
                    identity_id=f"{fake_vid}.mp4",
                    target_identity_id=f"grp_{grp_idx:02d}.mp4",
                    dataset="dfdc_train_sample",
                    manipulation="DFDC_synthesis",
                    compression="variable",
                    source="dfdc_train_sample",
                    license="Kaggle DFDC competition rules",
                    video_id=fake_vid,
                    group_id=f"grp_{grp_idx:02d}.mp4",
                    frame_index=f_idx * 20,
                )
            )

    return records


def test_select_deterministic_frame_indices_repeats_when_shorter_and_subsamples_when_longer() -> None:
    assert select_deterministic_frame_indices(1, 8) == [0, 0, 0, 0, 0, 0, 0, 0]
    assert select_deterministic_frame_indices(5, 8) == [0, 1, 1, 2, 2, 3, 3, 4]
    assert select_deterministic_frame_indices(8, 8) == [0, 1, 2, 3, 4, 5, 6, 7]
    assert select_deterministic_frame_indices(10, 16) == [
        0, 1, 1, 2, 2, 3, 4, 4, 5, 5, 6, 7, 7, 8, 8, 9
    ]
    assert select_deterministic_frame_indices(16, 8) == [0, 2, 4, 6, 9, 11, 13, 15]
    with pytest.raises(ValueError, match="positive"):
        select_deterministic_frame_indices(0, 8)


def test_sequence_dataset_uniform_video_repeats_fewer_than_t_deterministically(tmp_path: Path) -> None:
    records = _make_video_frame_records(tmp_path / "imgs", num_groups=2, frames_per_video=5, image_size=32)
    ds_a = SequenceDataset(
        records,
        seq_len=8,
        data_root=tmp_path,
        is_train=False,
        image_size=32,
        sample_mode="uniform_video",
    )
    ds_b = SequenceDataset(
        records,
        seq_len=8,
        data_root=tmp_path,
        is_train=False,
        image_size=32,
        sample_mode="uniform_video",
    )
    assert len(ds_a) == 4
    frames_a, label_a, meta_a = ds_a[0]
    frames_b, label_b, meta_b = ds_b[0]
    assert frames_a.shape == (8, 4, 32, 32)
    assert int(label_a.item()) == int(label_b.item())
    assert meta_a["frame_ids"] == meta_b["frame_ids"]
    frame_id_list = [int(x) for x in meta_a["frame_ids"].split(";")]
    assert len(frame_id_list) == 8
    assert frame_id_list == sorted(frame_id_list)
    assert frame_id_list == [0, 20, 20, 40, 40, 60, 60, 80]


@pytest.mark.parametrize("model_name", ["resnet50", "efficientnet_b0_fft", "hybrid"])
def test_group_c_smoke_1fold_1epoch_logs_train_time(tmp_path: Path, model_name: str) -> None:
    records = _make_video_frame_records(tmp_path / "imgs", num_groups=10, frames_per_video=5, image_size=32)
    folds = stratified_group_kfold_split(records, n_splits=5, seed=42, min_test_real_videos=2)
    weights_dir = tmp_path / "smoke_weights"
    results_dir = tmp_path / "smoke_results"

    smoke = run_5fold_cv(
        model_name,
        folds,
        epochs=1,
        batch_size=4,
        grad_accum_steps=2,
        seed=42,
        device="cpu",
        image_size=32,
        seq_len=8 if model_name == "hybrid" else None,
        pretrained=False,
        weights_dir=weights_dir,
        results_dir=results_dir,
        enforce_sanity_gate=False,
        n_bootstrap=20,
        min_test_real_videos=2,
        selected_folds=[0],
        sequence_sample_mode="uniform_video",
        resume=False,
    )

    assert smoke["partial_run"] is True
    assert smoke["selected_folds"] == [0]
    assert len(smoke["folds"]) == 1
    assert smoke["folds"][0]["train_time_seconds"] is not None
    assert smoke["folds"][0]["train_time_seconds"] >= 0.0
    assert (weights_dir / f"cv_{model_name}_fold0.pth").is_file()
    fold_json = json.loads((results_dir / f"cv_{model_name}_fold0.json").read_text(encoding="utf-8"))
    assert fold_json["train_time_seconds"] >= 0.0
    assert not (results_dir / f"cv_5fold_{model_name}.json").exists()


def test_group_c_full_5fold_logs_per_fold_and_total_train_time(tmp_path: Path) -> None:
    records = _make_video_frame_records(tmp_path / "imgs", num_groups=10, frames_per_video=2, image_size=32)
    folds = stratified_group_kfold_split(records, n_splits=5, seed=42, min_test_real_videos=2)
    weights_dir = tmp_path / "weights"
    results_dir = tmp_path / "results"

    res = run_5fold_cv(
        "efficientnet_b0_fft",
        folds,
        epochs=1,
        batch_size=4,
        grad_accum_steps=2,
        seed=42,
        device="cpu",
        image_size=32,
        pretrained=False,
        weights_dir=weights_dir,
        results_dir=results_dir,
        enforce_sanity_gate=False,
        n_bootstrap=20,
        min_test_real_videos=2,
        resume=False,
    )

    assert res["total_train_time_seconds"] is not None
    assert res["mean_fold_train_time_seconds"] is not None
    assert len(res["folds"]) == 5
    for fold_entry in res["folds"]:
        assert fold_entry["train_time_seconds"] >= 0.0
