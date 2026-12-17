"""Phase 1 end-to-end real video pipeline from data/raw/manifest.csv to identity-disjoint splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import config
from datasets.ingest import ManifestRecord, load_raw_manifest
from datasets.splits import (
    MIN_VIDEOS_PER_CLASS,
    class_ratio_report,
    format_split_counts_summary,
    split_by_identity,
    validate_min_videos_per_class,
    verify_no_identity_leakage,
    write_splits,
)
from video.preprocess import MAX_CLASS_DROP_RATE_DEFAULT, MIN_VALID_FRAMES_DEFAULT, preprocess_manifest_cache

SYNTHETIC_PATH_MARKERS = ("synthetic_dummy", "face_crops", "sample_videos", "tests/fixtures", "tests\\fixtures")


def assert_real_records(records: Sequence[ManifestRecord]) -> None:
    """Reject synthetic or test-fixture records from entering the Phase 1 real pipeline."""
    for rec in records:
        haystack = " ".join(
            [
                rec.path,
                rec.dataset,
                rec.source,
                rec.license,
                rec.identity_id,
                rec.group_id,
            ]
        ).lower()
        if any(marker in haystack for marker in SYNTHETIC_PATH_MARKERS):
            raise ValueError(f"Synthetic fixture record rejected in Phase 1 pipeline: {rec.path}")


def run_phase1_pipeline(
    *,
    raw_manifest: Path = config.DATA_DIR / "raw" / "manifest.csv",
    data_root: Path | None = None,
    cache_root: Path = config.DATA_DIR / "cache",
    cached_manifest_path: Path = config.MANIFESTS_DIR / "phase1_cached.csv",
    splits_dir: Path = config.SPLITS_DIR,
    num_frames: int = 16,
    target_size: int = 299,
    device: str = config.DEVICE,
    min_valid_frames: int = MIN_VALID_FRAMES_DEFAULT,
    max_drop_rate: float = MAX_CLASS_DROP_RATE_DEFAULT,
    min_videos_per_class: int = MIN_VIDEOS_PER_CLASS,
    seed: int = config.SEED,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Read raw manifest, cache aligned crops & FFT maps, and write validated 80:10:10 splits."""
    raw_records = load_raw_manifest(
        raw_manifest,
        data_root=data_root,
        verify_files_exist=True,
    )
    assert_real_records(raw_records)

    frame_records, preprocess_summary = preprocess_manifest_cache(
        raw_records,
        cache_root=cache_root,
        data_root=data_root,
        num_frames=num_frames,
        target_size=target_size,
        device=device,
        min_valid_frames=min_valid_frames,
        max_class_drop_rate=max_drop_rate,
        overwrite=overwrite,
        output_manifest_path=cached_manifest_path,
    )

    splits = split_by_identity(
        frame_records,
        train_ratio=0.8,
        val_ratio=0.1,
        test_ratio=0.1,
        seed=seed,
        min_videos_per_class=min_videos_per_class,
        check_frame_hashes=True,
    )
    verify_no_identity_leakage(splits, data_root=data_root, check_frame_hashes=True)
    validate_min_videos_per_class(splits, min_videos_per_class=min_videos_per_class)

    written = write_splits(
        splits,
        output_dir=splits_dir,
        min_videos_per_class=min_videos_per_class,
        dataset_name="real_raw",
        small=False,
        seed=seed,
        data_root=data_root,
        check_frame_hashes=True,
    )
    report = class_ratio_report(splits)
    summary_text = format_split_counts_summary(report)
    print(summary_text)

    return {
        "raw_manifest": str(raw_manifest),
        "cached_manifest": str(cached_manifest_path),
        "preprocess_summary": preprocess_summary,
        "split_report": report,
        "written": {k: str(v) for k, v in written.items()},
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Phase 1 real video pipeline from data/raw/manifest.csv."
    )
    parser.add_argument(
        "--raw-manifest",
        type=Path,
        default=config.DATA_DIR / "raw" / "manifest.csv",
        help="Input raw video manifest CSV (path,label,group_id,source,license)",
    )
    parser.add_argument("--data-root", type=Path, default=None, help="Optional base directory for relative video paths")
    parser.add_argument("--cache-root", type=Path, default=config.DATA_DIR / "cache", help="Disk cache root directory")
    parser.add_argument(
        "--cached-manifest",
        type=Path,
        default=config.MANIFESTS_DIR / "phase1_cached.csv",
        help="Output frame-level cached manifest CSV",
    )
    parser.add_argument("--splits-dir", type=Path, default=config.SPLITS_DIR, help="Output directory for 80/10/10 splits")
    parser.add_argument("--num-frames", type=int, default=16, help="Uniform frames sampled per video")
    parser.add_argument("--target-size", type=int, default=299, help="MTCNN aligned face crop size")
    parser.add_argument("--device", type=str, default=config.DEVICE, help="Execution device (cpu or cuda)")
    parser.add_argument("--min-valid-frames", type=int, default=MIN_VALID_FRAMES_DEFAULT)
    parser.add_argument("--max-drop-rate", type=float, default=MAX_CLASS_DROP_RATE_DEFAULT)
    parser.add_argument("--min-videos-per-class", type=int, default=MIN_VIDEOS_PER_CLASS)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    result = run_phase1_pipeline(
        raw_manifest=args.raw_manifest,
        data_root=args.data_root,
        cache_root=args.cache_root,
        cached_manifest_path=args.cached_manifest,
        splits_dir=args.splits_dir,
        num_frames=args.num_frames,
        target_size=args.target_size,
        device=args.device,
        min_valid_frames=args.min_valid_frames,
        max_drop_rate=args.max_drop_rate,
        min_videos_per_class=args.min_videos_per_class,
        seed=args.seed,
        overwrite=args.overwrite,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
