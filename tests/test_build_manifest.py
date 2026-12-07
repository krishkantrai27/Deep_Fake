from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from datasets.build_manifest import (
    MANIFEST_FIELDNAMES,
    build_celebdf_manifest,
    build_dfdc_subset_manifest,
    build_ffpp_manifest,
    main,
    resolve_env_dataset_root,
    write_manifest_csv,
)
from datasets.ingest import load_group_manifest


def _touch_video(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"fake-mp4-header")
    return path


def test_missing_or_empty_env_root_fails_loudly(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for var in ("FFPP_ROOT", "CELEBDF_ROOT", "DFDC_ROOT"):
        monkeypatch.delenv(var, raising=False)
        with pytest.raises(ValueError, match=var):
            resolve_env_dataset_root(var)

        empty_dir = tmp_path / f"empty_{var}"
        empty_dir.mkdir()
        monkeypatch.setenv(var, str(empty_dir))
        with pytest.raises(ValueError, match=var):
            resolve_env_dataset_root(var)

        monkeypatch.setenv(var, str(tmp_path / f"missing_{var}"))
        with pytest.raises(FileNotFoundError, match=var):
            resolve_env_dataset_root(var)


def test_build_ffpp_manifest_couples_identities_and_respects_cap(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    ffpp_root = tmp_path / "ffpp"
    for ident in ("000", "001", "002", "003", "004", "005"):
        _touch_video(ffpp_root / "original_sequences" / "youtube" / "c23" / "videos" / f"{ident}.mp4")

    manips = ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures")
    pairs = [("000", "001"), ("002", "003"), ("004", "005")]
    for manip in manips:
        for src, tgt in pairs:
            _touch_video(ffpp_root / "manipulated_sequences" / manip / "c23" / "videos" / f"{src}_{tgt}.mp4")

    monkeypatch.setenv("FFPP_ROOT", str(ffpp_root))

    full_records = build_ffpp_manifest()
    assert len(full_records) == 6 + 4 * 3

    by_vid = {rec.video_id: rec for rec in full_records}
    assert by_vid["ffpp_original_000"].group_id == by_vid["ffpp_Deepfakes_000_001"].group_id
    assert by_vid["ffpp_original_001"].group_id == by_vid["ffpp_Deepfakes_000_001"].group_id
    assert by_vid["ffpp_Deepfakes_000_001"].identity_id == "ffpp_000"
    assert by_vid["ffpp_Deepfakes_000_001"].target_identity_id == "ffpp_001"
    assert by_vid["ffpp_Deepfakes_000_001"].source == "FaceForensics++"
    assert by_vid["ffpp_Deepfakes_000_001"].license == "FF++_research"

    out_csv = tmp_path / "ffpp_manifest.csv"
    write_manifest_csv(full_records, out_csv)
    with out_csv.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == MANIFEST_FIELDNAMES
        rows = list(reader)
    assert len(rows) == len(full_records)
    loaded = load_group_manifest(out_csv)
    assert len(loaded) == len(full_records)

    capped = build_ffpp_manifest(max_videos_per_class=4)
    assert sum(1 for r in capped if r.label == 0) == 4
    assert sum(1 for r in capped if r.label == 1) == 4
    assert {r.manipulation for r in capped if r.label == 1} == set(manips)


def test_build_celebdf_and_dfdc_manifests_and_cli(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    celeb_root = tmp_path / "celebdf"
    _touch_video(celeb_root / "Celeb-real" / "id0_0000.mp4")
    _touch_video(celeb_root / "YouTube-real" / "id1_0001.mp4")
    _touch_video(celeb_root / "Celeb-synthesis" / "id0_id1_0000.mp4")
    _touch_video(celeb_root / "Celeb-synthesis" / "id1_id2_0002.mp4")
    monkeypatch.setenv("CELEBDF_ROOT", str(celeb_root))

    celeb_records = build_celebdf_manifest(max_videos_per_class=2)
    assert all(r.source == "Celeb-DF-v2" for r in celeb_records)
    celeb_by_id = {r.video_id: r for r in celeb_records}
    assert celeb_by_id["celeb_Celeb-real_id0_0000"].group_id == celeb_by_id["celeb_synth_id0_id1_0000"].group_id

    dfdc_root = tmp_path / "dfdc"
    _touch_video(dfdc_root / "chunk0" / "orig_a.mp4")
    _touch_video(dfdc_root / "chunk0" / "fake_a1.mp4")
    _touch_video(dfdc_root / "chunk0" / "orig_b.mp4")
    _touch_video(dfdc_root / "chunk0" / "fake_b1.mp4")
    (dfdc_root / "chunk0" / "metadata.json").write_text(
        json.dumps(
            {
                "orig_a.mp4": {"label": "REAL"},
                "fake_a1.mp4": {"label": "FAKE", "original": "orig_a.mp4"},
                "orig_b.mp4": {"label": "REAL"},
                "fake_b1.mp4": {"label": "FAKE", "original": "orig_b.mp4"},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("DFDC_ROOT", str(dfdc_root))

    dfdc_records = build_dfdc_subset_manifest(max_videos_per_class=2)
    assert all(r.source == "DFDC" for r in dfdc_records)
    dfdc_by_id = {r.video_id: r for r in dfdc_records}
    assert dfdc_by_id["dfdc_orig_a"].group_id == dfdc_by_id["dfdc_fake_a1"].group_id
    assert dfdc_by_id["dfdc_orig_a"].group_id != dfdc_by_id["dfdc_orig_b"].group_id

    cli_out = tmp_path / "cli_celeb.csv"
    rc = main(["--dataset", "celebdf", "--output", str(cli_out), "--max-videos-per-class", "1"])
    assert rc == 0
    assert cli_out.is_file()
