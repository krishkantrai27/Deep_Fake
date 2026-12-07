from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from datasets.ingest import ManifestRecord
from video.preprocess import (
    VideoDropRateExceededError,
    create_synthetic_face_video,
    preprocess_manifest_cache,
)


def _record_for_video(
    video_path: Path,
    *,
    video_id: str,
    label: int,
    dataset: str = "FF++_c23",
) -> ManifestRecord:
    return ManifestRecord(
        path=str(video_path),
        label=label,
        label_name="fake" if label == 1 else "real",
        identity_id=f"id_{video_id}",
        target_identity_id="",
        dataset=dataset,
        manipulation="Deepfakes" if label == 1 else "original",
        compression="c23",
        source="FaceForensics++",
        license="FF++_research",
        video_id=video_id,
        group_id=f"grp_{video_id}",
    )


def test_preprocess_manifest_cache_float16_resumable_and_partial_drop(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    videos_dir = tmp_path / "videos"
    cache_root = tmp_path / "data" / "cache"

    records: list[ManifestRecord] = []
    for idx in range(5):
        vp = create_synthetic_face_video(
            videos_dir / f"real_{idx}.mp4",
            num_frames=16,
            has_face=True,
            seed=10 + idx,
        )
        records.append(_record_for_video(vp, video_id=f"real_{idx:03d}", label=0))

    for idx in range(5):
        has_face = idx != 4
        vp = create_synthetic_face_video(
            videos_dir / f"fake_{idx}.mp4",
            num_frames=16,
            has_face=has_face,
            seed=50 + idx,
        )
        records.append(_record_for_video(vp, video_id=f"fake_{idx:03d}", label=1))

    out_manifest = tmp_path / "cached_frames.csv"
    frames, summary = preprocess_manifest_cache(
        records,
        cache_root=cache_root,
        num_frames=16,
        target_size=299,
        device="cpu",
        min_valid_frames=8,
        max_class_drop_rate=0.20,
        output_manifest_path=out_manifest,
    )

    assert out_manifest.is_file()
    assert summary["per_class"]["real"]["total"] == 5
    assert summary["per_class"]["real"]["dropped"] == 0
    assert summary["per_class"]["fake"]["total"] == 5
    assert summary["per_class"]["fake"]["dropped"] == 1
    assert summary["per_class"]["fake"]["drop_rate"] == pytest.approx(0.20)
    assert summary["resumed_videos_skipped"] == 0
    assert len(frames) == 9 * 16

    sample_dir = cache_root / "FF++_c23" / "real_000"
    assert sample_dir.is_dir()
    pngs = sorted(sample_dir.glob("*_face.png"))
    npys = sorted(sample_dir.glob("*_fft.npy"))
    assert len(pngs) == 16
    assert len(npys) == 16
    with Image.open(pngs[0]) as crop_img:
        assert crop_img.size == (299, 299)
    fft_arr = np.load(npys[0])
    assert fft_arr.shape == (299, 299)
    assert fft_arr.dtype == np.float16

    assert "No face detected" in caplog.text
    assert "Dropping video fake_004" in caplog.text
    assert "Preprocess drop count [fake]: dropped=1 / total=5" in caplog.text

    kept_records = [r for r in records if r.video_id != "fake_004"]
    frames_resumed, summary_resumed = preprocess_manifest_cache(
        kept_records,
        cache_root=cache_root,
        num_frames=16,
        target_size=299,
        device="cpu",
        min_valid_frames=8,
        max_class_drop_rate=0.20,
    )
    assert summary_resumed["resumed_videos_skipped"] == 9
    assert len(frames_resumed) == 9 * 16


def test_preprocess_manifest_cache_fails_when_drop_rate_exceeds_20_percent(tmp_path: Path) -> None:
    videos_dir = tmp_path / "videos"
    cache_root = tmp_path / "cache"

    records = []
    for idx in range(3):
        vp = create_synthetic_face_video(
            videos_dir / f"real_{idx}.mp4",
            num_frames=16,
            has_face=(idx != 2),
            seed=100 + idx,
        )
        records.append(_record_for_video(vp, video_id=f"real_{idx:03d}", label=0))

    for idx in range(3):
        vp = create_synthetic_face_video(
            videos_dir / f"fake_{idx}.mp4",
            num_frames=16,
            has_face=True,
            seed=200 + idx,
        )
        records.append(_record_for_video(vp, video_id=f"fake_{idx:03d}", label=1))

    with pytest.raises(VideoDropRateExceededError, match="exceeded 20%"):
        preprocess_manifest_cache(
            records,
            cache_root=cache_root,
            num_frames=16,
            target_size=299,
            device="cpu",
            min_valid_frames=8,
            max_class_drop_rate=0.20,
        )
