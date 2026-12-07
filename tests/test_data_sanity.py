from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from datasets.ingest import ManifestRecord
from datasets.splits import split_by_identity, write_splits
from scripts.data_sanity import main as sanity_main, run_data_sanity


def _build_split_fixtures(
    tmp_path: Path,
    *,
    identical_classes: bool = False,
    num_identities: int = 24,
    frames_per_id: int = 8,
) -> tuple[Path, Path]:
    img_root = tmp_path / "imgs"
    img_root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)

    records: list[ManifestRecord] = []
    for idx in range(num_identities):
        is_fake = idx % 2 == 1
        ident = f"id_{idx:03d}"
        vid = f"vid_{idx:03d}"
        for f_idx in range(frames_per_id):
            if identical_classes:
                arr = np.full((64, 64, 3), 120, dtype=np.uint8)
                arr[10 + f_idx % 20, 10 + idx] = 200
            else:
                if is_fake:
                    arr = rng.integers(80, 240, size=(64, 64, 3), dtype=np.uint8)
                else:
                    yy, xx = np.mgrid[0:64, 0:64]
                    base = ((xx + yy * 2 + idx * 29 + f_idx * 7) % 256).astype(np.uint8)
                    arr = np.stack([base, base, base], axis=-1)

            fpath = img_root / f"{vid}_{f_idx:02d}.png"
            Image.fromarray(arr, mode="RGB").save(fpath)
            records.append(
                ManifestRecord(
                    path=str(fpath),
                    label=1 if is_fake else 0,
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
    splits = split_by_identity(records, seed=42)
    write_splits(splits, output_dir=splits_dir)
    return img_root, splits_dir


def test_data_sanity_gate_passes_and_writes_6x8_grids(
    tmp_path: Path,
    capsys: object,
) -> None:
    img_root, splits_dir = _build_split_fixtures(tmp_path, identical_classes=False)
    out_dir = tmp_path / "sanity_out"

    rc = sanity_main(
        [
            "--splits-dir",
            str(splits_dir),
            "--output-dir",
            str(out_dir),
            "--data-root",
            str(img_root),
            "--fft-min-frames",
            "50",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    compact_lines = [ln for ln in captured.out.splitlines() if ln.startswith("COMPACT_SANITY_JSON=")]
    assert len(compact_lines) == 1
    import json
    compact = json.loads(compact_lines[0].split("=", 1)[1])
    assert compact["class_counts_after_dataloader"]["labels_match_manifest"] is True
    assert "real" in compact["fft_energy_per_class"]
    assert "fake" in compact["fft_energy_per_class"]

    report_json = out_dir / "data_sanity_report.json"
    assert report_json.is_file()
    for split_name in ("train", "val", "test"):
        for cls_name in ("real", "fake"):
            grid_file = out_dir / f"{split_name}_{cls_name}_grid.png"
            assert grid_file.is_file()
            with Image.open(grid_file) as im:
                assert im.size == (8 * 96, 26 + 6 * 96)


def test_data_sanity_flags_identical_fft_energy_to_4_decimals(tmp_path: Path) -> None:
    img_root, splits_dir = _build_split_fixtures(tmp_path, identical_classes=True)
    out_dir = tmp_path / "sanity_identical"

    summary = run_data_sanity(
        splits_dir=splits_dir,
        output_dir=out_dir,
        data_root=img_root,
        fft_min_frames_for_flag=100,
    )
    assert summary["channel_and_fft_stats"]["fft_energy_identical_flag"] is True
    assert summary["passed"] is False
    assert summary["dataloader_audit"]["labels_match_manifest"] is True
