from __future__ import annotations

import csv
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import pytest

from datasets.ingest import ManifestRecord, load_manifest, load_raw_manifest
from datasets.phase1_pipeline import assert_real_records, run_phase1_pipeline
from datasets.splits import (
    MIN_VIDEOS_PER_CLASS,
    class_ratio_report,
    format_split_counts_summary,
    split_by_identity,
    verify_no_identity_leakage,
)
from video.preprocess import create_synthetic_face_video


def _write_raw_manifest(path: Path, rows: list[dict[str, str]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["path", "label", "group_id", "source", "license"])
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def test_load_raw_manifest_five_columns_and_validation(tmp_path: Path) -> None:
    vid_real = tmp_path / "videos" / "real_01.mp4"
    vid_fake = tmp_path / "videos" / "fake_01.mp4"
    vid_real.parent.mkdir(parents=True, exist_ok=True)
    vid_real.write_bytes(b"real")
    vid_fake.write_bytes(b"fake")

    manifest = _write_raw_manifest(
        tmp_path / "data" / "raw" / "manifest.csv",
        [
            {
                "path": "videos/real_01.mp4",
                "label": "0",
                "group_id": "person_001",
                "source": "DFDC",
                "license": "DFDC_terms",
            },
            {
                "path": "videos/fake_01.mp4",
                "label": "fake",
                "group_id": "person_001",
                "source": "CelebDF",
                "license": "CelebDF_terms",
            },
        ],
    )

    records = load_raw_manifest(manifest, data_root=tmp_path, verify_files_exist=True)
    assert len(records) == 2
    assert records[0].label == 0
    assert records[1].label == 1
    assert records[0].group_id == "person_001"
    assert records[1].source == "CelebDF"
    assert records[1].license == "CelebDF_terms"
    assert "/" not in records[0].video_id
    assert "\\" not in records[0].video_id

    same_records = load_manifest(manifest, data_root=tmp_path, verify_files_exist=True)
    assert same_records == records

    bad_manifest = tmp_path / "bad.csv"
    bad_manifest.write_text("path,label\na.mp4,0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required columns"):
        load_raw_manifest(bad_manifest)


def test_union_find_split_by_group_id_and_per_source_counts(tmp_path: Path) -> None:
    records: list[ManifestRecord] = []
    sources = ("DFDC", "CelebDF")
    for idx in range(1100):
        src_name = sources[idx % 2]
        grp = f"grp_{idx:04d}"
        for f_idx in range(2):
            records.append(
                ManifestRecord(
                    path=f"{src_name}/real_{idx:04d}_{f_idx}.png",
                    label=0,
                    label_name="real",
                    identity_id=grp,
                    target_identity_id="",
                    dataset=src_name,
                    manipulation="original",
                    compression="raw",
                    source=src_name,
                    license="research",
                    video_id=f"vid_r_{idx:04d}",
                    group_id=grp,
                    frame_index=f_idx,
                )
            )
            records.append(
                ManifestRecord(
                    path=f"{src_name}/fake_{idx:04d}_{f_idx}.png",
                    label=1,
                    label_name="fake",
                    identity_id=grp,
                    target_identity_id="",
                    dataset=src_name,
                    manipulation=src_name,
                    compression="raw",
                    source=src_name,
                    license="research",
                    video_id=f"vid_f_{idx:04d}",
                    group_id=grp,
                    frame_index=f_idx,
                )
            )

    splits = split_by_identity(records, seed=42, min_videos_per_class=MIN_VIDEOS_PER_CLASS)
    verify_no_identity_leakage(splits)

    for split_name in ("train", "val", "test"):
        groups = {rec.group_id for rec in splits[split_name]}
        for other_split in ("train", "val", "test"):
            if other_split != split_name:
                other_groups = {rec.group_id for rec in splits[other_split]}
                assert groups.isdisjoint(other_groups)

    report = class_ratio_report(splits)
    summary_text = format_split_counts_summary(report)
    for split_name in ("train", "val", "test"):
        assert report[split_name]["videos_real"] >= 100
        assert report[split_name]["videos_fake"] >= 100
        assert "DFDC" in report[split_name]["per_source_videos"]
        assert "CelebDF" in report[split_name]["per_source_videos"]
        assert report[split_name]["per_source_frames"]["DFDC"]["total"] > 0
        assert f"[{split_name}]" in summary_text
        assert "source=DFDC:" in summary_text
        assert "source=CelebDF:" in summary_text


def test_phase1_pipeline_extracts_t16_299_mtcnn_and_enforces_min_100(tmp_path: Path, capsys: object) -> None:
    raw_dir = tmp_path / "raw_videos"
    rows: list[dict[str, str]] = []
    for idx in range(20):
        is_fake = idx % 2 == 1
        vid_path = create_synthetic_face_video(
            raw_dir / f"clip_{idx:02d}.mp4",
            num_frames=18,
            width=64,
            height=64,
            has_face=True,
            seed=idx + 1,
        )
        rows.append(
            {
                "path": str(vid_path.relative_to(tmp_path)).replace("\\", "/"),
                "label": "1" if is_fake else "0",
                "group_id": f"grp_{idx:02d}",
                "source": "DFDC" if idx < 10 else "FFPP_c23",
                "license": "research_terms",
            }
        )

    raw_manifest = _write_raw_manifest(tmp_path / "data" / "raw" / "manifest.csv", rows)

    counter = {"n": 0}

    def _fake_align(image: Image.Image, device: str = "cpu", target_size: int = 299, source_info: str = ""):
        counter["n"] += 1
        idx_val = counter["n"]
        arr = np.asarray(image.convert("RGB").resize((target_size, target_size))).copy()
        arr[0, 0, :] = [idx_val & 0xFF, (idx_val >> 8) & 0xFF, (idx_val * 37) & 0xFF]
        arr[0, 1, :] = [(idx_val >> 16) & 0xFF, 255 - (idx_val & 0xFF), (idx_val * 73) & 0xFF]
        return Image.fromarray(arr, mode="RGB"), {"status": "ok", "face_count": 1}

    with patch("video.preprocess.extract_and_align_largest_face", side_effect=_fake_align):
        with pytest.raises(ValueError, match="minimum 100"):
            run_phase1_pipeline(
                raw_manifest=raw_manifest,
                data_root=tmp_path,
                cache_root=tmp_path / "cache",
                cached_manifest_path=tmp_path / "manifests" / "cached.csv",
                splits_dir=tmp_path / "splits",
                num_frames=16,
                target_size=299,
                device="cpu",
                min_valid_frames=8,
                min_videos_per_class=100,
                seed=42,
            )

        res = run_phase1_pipeline(
            raw_manifest=raw_manifest,
            data_root=tmp_path,
            cache_root=tmp_path / "cache2",
            cached_manifest_path=tmp_path / "manifests" / "cached2.csv",
            splits_dir=tmp_path / "splits2",
            num_frames=16,
            target_size=299,
            device="cpu",
            min_valid_frames=8,
            min_videos_per_class=1,
            seed=42,
        )

    captured = capsys.readouterr()
    assert "[train]" in captured.out
    assert "source=" in captured.out
    assert res["preprocess_summary"]["num_frames_sampled_per_video"] == 16
    assert res["preprocess_summary"]["total_cached_frames"] == 20 * 16

    cached_rows = load_manifest(tmp_path / "manifests" / "cached2.csv")
    sample_crop = Path(cached_rows[0].path)
    sample_spec = Path(cached_rows[0].spectral_path)
    assert sample_crop.is_file()
    assert sample_spec.is_file()
    with Image.open(sample_crop) as im:
        assert im.size == (299, 299)
    fft_arr = np.load(sample_spec)
    assert fft_arr.shape == (299, 299)

    summary_json = json.loads((tmp_path / "splits2" / "real_raw_summary.json").read_text(encoding="utf-8"))
    for split_name in ("train", "val", "test"):
        assert "per_source_videos" in summary_json["splits"][split_name]
        assert "per_source_frames" in summary_json["splits"][split_name]


def test_assert_real_records_rejects_synthetic_paths() -> None:
    rec = ManifestRecord(
        path="tests/fixtures/faces/sample_video_001_face/frame_00000_face.png",
        label=0,
        label_name="real",
        identity_id="id_1",
        target_identity_id="",
        dataset="face_crops",
        manipulation="original",
        compression="c23",
        source="preprocessed_faces",
        license="internal",
    )
    with pytest.raises(ValueError, match="Synthetic fixture record rejected"):
        assert_real_records([rec])
