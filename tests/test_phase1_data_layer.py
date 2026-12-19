from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
from PIL import Image
import pytest

from datasets.data_layer import (
    DEFAULT_CONFIG_PATH,
    NO_GROUP_IDS_LIMITATION,
    filter_models_for_sources,
    load_data_config,
    run_data_layer_pipeline,
)
from datasets.ingest import ManifestRecord, load_manifest
from datasets.splits import split_by_identity, verify_no_identity_leakage
from training.train_baselines import run_all_baselines
from video.preprocess import create_synthetic_face_video


def _fake_align(image: Image.Image, device: str = "cpu", target_size: int = 299, source_info: str = ""):
    digest = abs(hash(source_info))
    arr = np.asarray(image.convert("RGB").resize((target_size, target_size))).copy()
    arr[0, 0, :] = [digest & 0xFF, (digest >> 8) & 0xFF, (digest >> 16) & 0xFF]
    arr[1, 1, :] = [(digest >> 3) & 0xFF, (digest >> 11) & 0xFF, (digest >> 19) & 0xFF]
    return Image.fromarray(arr, mode="RGB"), {"status": "ok", "face_count": 1}


def _make_distinct_image(seed: int, size: int = 64, *, is_fake: bool = False) -> Image.Image:
    rng = np.random.default_rng(seed)
    base = np.full((size, size, 3), 210 if is_fake else 40, dtype=np.uint8)
    if is_fake:
        base[::2, ::2, :] = 65
    noise = rng.integers(-15, 16, size=(size, size, 3))
    arr = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def test_configs_data_yaml_valid_schema() -> None:
    cfg = load_data_config(DEFAULT_CONFIG_PATH)
    assert len(cfg.sources) >= 3
    for src in cfg.sources:
        assert src.name
        assert src.kind in {"video", "image"}
        assert bool(src.path or src.hf_dataset_id)
        assert src.license_note
        assert src.max_videos_per_class > 0
        assert src.max_frames_per_video >= 1
        assert isinstance(src.split_seed, int)


def test_kaggle_local_source_balanced_capped_subset_cache_and_zero_overlap(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    video_root = tmp_path / "kaggle_videos"
    for idx in range(12):
        grp_dir = video_root / "real" / f"person_{idx:03d}"
        create_synthetic_face_video(
            grp_dir / f"real_clip_{idx:03d}.mp4",
            num_frames=6,
            width=64,
            height=64,
            has_face=True,
            seed=100 + idx,
        )
    for idx in range(15):
        grp_dir = video_root / "fake" / f"fake_person_{idx:03d}"
        create_synthetic_face_video(
            grp_dir / f"fake_clip_{idx:03d}.mp4",
            num_frames=6,
            width=64,
            height=64,
            has_face=True,
            seed=500 + idx,
        )

    cfg_path = tmp_path / "data.yaml"
    cfg_path.write_text(
        f"""
defaults:
  cache_dir: {tmp_path / "cache"}
  splits_dir: {tmp_path / "splits"}
  manifests_dir: {tmp_path / "manifests"}
  target_size: 299
  min_valid_frames: 4
  max_class_drop_rate: 0.25
  balance_classes: true

sources:
  - name: kaggle_video_src
    enabled: true
    kind: video
    path: {video_root}
    hf_dataset_id: null
    license_note: "Academic research test config"
    max_videos_per_class: 6
    max_frames_per_video: 4
    split_seed: 42
    has_group_ids: true
""".strip(),
        encoding="utf-8",
    )

    with (
        patch("video.preprocess.extract_and_align_largest_face", side_effect=_fake_align),
        patch("datasets.data_layer.extract_and_align_largest_face", side_effect=_fake_align),
    ):
        result_first = run_data_layer_pipeline(config_path=cfg_path, device="cpu")
        result_second = run_data_layer_pipeline(config_path=cfg_path, device="cpu")

    captured = capsys.readouterr().out
    assert "[train]" in captured
    assert "[val]" in captured
    assert "[test]" in captured
    assert "source=kaggle_video_src:" in captured

    src_rep = result_first["source_reports"]["kaggle_video_src"]
    assert src_rep["per_class"]["real"]["kept"] == 6
    assert src_rep["per_class"]["fake"]["kept"] == 6
    assert src_rep["has_group_ids"] is True
    assert src_rep["temporal_models_applicable"] is True
    assert result_second["source_reports"]["kaggle_video_src"]["cache_hits"] == 12

    splits_loaded = {
        name: load_manifest(tmp_path / "splits" / f"{name}.csv")
        for name in ("train", "val", "test")
    }
    verify_no_identity_leakage(splits_loaded, check_frame_hashes=True)

    for split_name in ("train", "val", "test"):
        groups_a = {r.group_id for r in splits_loaded[split_name]}
        for other_name in ("train", "val", "test"):
            if other_name != split_name:
                assert groups_a.isdisjoint({r.group_id for r in splits_loaded[other_name]})

    sample_rec = splits_loaded["train"][0]
    assert Path(sample_rec.path).is_file()
    assert Path(sample_rec.spectral_path).is_file()
    with Image.open(sample_rec.path) as crop_img:
        assert crop_img.size == (299, 299)
    assert np.load(sample_rec.spectral_path).shape == (299, 299)


def test_huggingface_streaming_loader_and_image_only_skips_temporal_models(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    stream_calls: list[dict[str, Any]] = []

    class _FakeStreamingDataset:
        features = None

        def __init__(self) -> None:
            self.iterated_rows = 0

        def shuffle(self, seed: int, buffer_size: int) -> "_FakeStreamingDataset":
            return self

        def __iter__(self):
            for idx in range(5000):
                self.iterated_rows += 1
                is_fake = idx % 2 == 1
                yield {
                    "image": _make_distinct_image(1000 + idx, size=64, is_fake=is_fake),
                    "label": 1 if is_fake else 0,
                }

    fake_stream = _FakeStreamingDataset()

    def _mock_load_dataset(dataset_id: str, *args: Any, **kwargs: Any) -> _FakeStreamingDataset:
        stream_calls.append({"dataset_id": dataset_id, "kwargs": kwargs})
        return fake_stream

    cfg_path = tmp_path / "hf_image_only.yaml"
    cfg_path.write_text(
        f"""
defaults:
  cache_dir: {tmp_path / "cache"}
  splits_dir: {tmp_path / "splits"}
  manifests_dir: {tmp_path / "manifests"}
  target_size: 64
  max_class_drop_rate: 0.25
  balance_classes: true

sources:
  - name: hf_img_only
    enabled: true
    kind: image
    path: null
    hf_dataset_id: org/mock-deepfake-images
    hf_split: train
    license_note: "Public HF research dataset without group IDs"
    max_videos_per_class: 10
    max_images_per_class: 10
    max_frames_per_video: 1
    split_seed: 42
    has_group_ids: false
    shuffle_buffer_size: 16
    max_stream_scan: 5000
""".strip(),
        encoding="utf-8",
    )

    with patch("datasets.data_layer.extract_and_align_largest_face", side_effect=_fake_align):
        res = run_data_layer_pipeline(
            config_path=cfg_path,
            device="cpu",
            dataset_loader=_mock_load_dataset,
        )

    out_text = capsys.readouterr().out
    assert stream_calls[0]["kwargs"]["streaming"] is True
    assert fake_stream.iterated_rows < 100
    assert res["source_reports"]["hf_img_only"]["per_class"]["real"]["kept"] == 10
    assert res["source_reports"]["hf_img_only"]["per_class"]["fake"]["kept"] == 10
    assert res["source_reports"]["hf_img_only"]["has_group_ids"] is False
    assert NO_GROUP_IDS_LIMITATION in res["limitations"][0]
    assert res["applicability"]["temporal_models_applicable"] is False
    assert "hybrid" in res["applicability"]["skipped_models"]
    assert res["applicability"]["skipped_models"]["hybrid"]["status"] == "not_applicable"
    assert "Temporal models marked not applicable and skipped" in out_text

    summary_json = json.loads((tmp_path / "splits" / "split_summary.json").read_text(encoding="utf-8"))
    assert summary_json["metadata"]["applicability"]["temporal_models_applicable"] is False
    assert summary_json["metadata"]["limitations"]

    splits_loaded = {
        name: load_manifest(tmp_path / "splits" / f"{name}.csv")
        for name in ("train", "val", "test")
    }
    verify_no_identity_leakage(splits_loaded, check_frame_hashes=True)

    comparison = run_all_baselines(
        splits_loaded,
        models=("xception", "hybrid"),
        epochs=1,
        batch_size=4,
        seed=42,
        device="cpu",
        image_size=64,
        pretrained=False,
        weights_dir=tmp_path / "weights",
        results_dir=tmp_path / "results",
        enforce_sanity_gate=False,
    )
    assert "xception" in comparison["models"]
    assert "hybrid" not in comparison["models"]
    assert comparison["skipped_models"]["hybrid"]["status"] == "not_applicable"
    assert comparison["skipped_models"]["hybrid"]["skipped"] is True


def test_union_find_couples_identities_and_filter_models_for_sources() -> None:
    applicable, skipped = filter_models_for_sources(
        ("xception", "xception_fft", "hybrid", "hybrid_no_bilstm"),
        ["image"],
    )
    assert applicable == ["xception", "xception_fft"]
    assert set(skipped.keys()) == {"hybrid", "hybrid_no_bilstm"}

    records: list[ManifestRecord] = []
    for pair_idx in range(10):
        src = f"actor_{pair_idx * 2:03d}"
        tgt = f"actor_{pair_idx * 2 + 1:03d}"
        records.append(
            ManifestRecord(
                path=f"real_{pair_idx}.png",
                label=0,
                label_name="real",
                identity_id=src,
                target_identity_id="",
                dataset="test_ds",
                manipulation="original",
                compression="c23",
                source="test_ds",
                license="research",
                video_id=f"vid_r_{pair_idx}",
                group_id=f"grp_{pair_idx}",
            )
        )
        records.append(
            ManifestRecord(
                path=f"fake_{pair_idx}.png",
                label=1,
                label_name="fake",
                identity_id=src,
                target_identity_id=tgt,
                dataset="test_ds",
                manipulation="Deepfakes",
                compression="c23",
                source="test_ds",
                license="research",
                video_id=f"vid_f_{pair_idx}",
                group_id=f"grp_{pair_idx}",
            )
        )

    splits = split_by_identity(records, seed=42)
    verify_no_identity_leakage(splits)
    for pair_idx in range(10):
        real_split = next(s for s, recs in splits.items() if any(r.video_id == f"vid_r_{pair_idx}" for r in recs))
        fake_split = next(s for s, recs in splits.items() if any(r.video_id == f"vid_f_{pair_idx}" for r in recs))
        assert real_split == fake_split
