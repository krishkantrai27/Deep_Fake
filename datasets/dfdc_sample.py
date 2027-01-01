"""DFDC train_sample_videos Phase 1 manifest, /kaggle/working caching, and 5-fold StratifiedGroupKFold pipeline."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Sequence

import config
from core.constants import FAKE_LABEL, REAL_LABEL
from datasets.ingest import ManifestRecord, derive_safe_video_id, write_manifest
from datasets.splits import (
    DEFAULT_CV_FOLDS,
    MIN_TEST_REAL_VIDEOS_PER_FOLD,
    format_5fold_counts_summary,
    stratified_group_kfold_split,
    summarize_5fold_splits,
    validate_min_test_real_videos,
    write_5fold_splits,
)
from video.preprocess import (
    collect_manifest_face_stats,
    preprocess_manifest_cache,
    write_phase1_face_stats,
)

DFDC_MANIFEST_COLUMNS = [
    "path",
    "label",
    "label_name",
    "split",
    "original",
    "group_id",
    "identity_id",
    "target_identity_id",
    "video_id",
    "dataset",
    "manipulation",
    "compression",
    "source",
    "license",
]


def resolve_kaggle_cache_dir(cache_dir: str | Path | None = None) -> Path:
    """Resolve disk cache directory, preferring /kaggle/working/cache when running on Kaggle."""
    if cache_dir is not None:
        raw = str(cache_dir)
        if raw.replace("\\", "/").startswith("/kaggle/working") and not Path("/kaggle/working").is_dir():
            return config.DATA_DIR / "cache"
        return Path(cache_dir)
    if Path("/kaggle/working").is_dir():
        return Path("/kaggle/working/cache")
    return config.DATA_DIR / "cache"


def _resolve_dfdc_sample_dir(dfdc_root: str | Path) -> Path:
    root = Path(dfdc_root)
    if root.name == "test_videos" or "test_videos" in root.parts:
        raise ValueError("DFDC test_videos has no labels and must not be used.")
    if not root.is_dir():
        raise FileNotFoundError(f"DFDC directory not found: {root}")
    nested = root / "train_sample_videos"
    if (nested / "metadata.json").is_file():
        return nested
    if (root / "metadata.json").is_file():
        return root
    raise FileNotFoundError(
        f"Expected metadata.json in {root} or {nested}; test_videos is unlabeled and excluded."
    )


def build_dfdc_train_sample_manifest(
    dfdc_root: str | Path,
    *,
    output_manifest_path: str | Path | None = None,
    source_name: str = "dfdc_train_sample",
    license_note: str = "Kaggle DFDC competition rules",
) -> tuple[list[ManifestRecord], dict[str, Any]]:
    """Build manifest.csv from DFDC train_sample_videos metadata.json with exact group_id rules."""
    sample_dir = _resolve_dfdc_sample_dir(dfdc_root)
    meta_path = sample_dir / "metadata.json"
    meta_data = json.loads(meta_path.read_text(encoding="utf-8"))

    records: list[ManifestRecord] = []
    manifest_rows: list[dict[str, Any]] = []

    for filename, info in sorted(meta_data.items()):
        clean_name = Path(filename).name
        if "test_videos" in Path(filename).parts:
            continue
        video_path = sample_dir / clean_name
        if not video_path.is_file():
            raise FileNotFoundError(f"DFDC metadata entry references missing video: {video_path}")

        raw_label = str(info.get("label", "")).strip().upper()
        if raw_label not in {"REAL", "FAKE"}:
            raise ValueError(f"DFDC entry {clean_name!r} has invalid or missing label {raw_label!r}")

        is_fake = raw_label == "FAKE"
        split_val = str(info.get("split") or "train").strip()
        raw_original = str(info.get("original") or "").strip()
        if is_fake:
            if not raw_original:
                raise ValueError(f"DFDC FAKE entry {clean_name!r} is missing 'original' field in metadata.json")
            orig_name = Path(raw_original).name
            group_id = orig_name
            target_identity_id = orig_name
        else:
            orig_name = Path(raw_original).name if raw_original else ""
            group_id = clean_name
            target_identity_id = ""

        label_int = FAKE_LABEL if is_fake else REAL_LABEL
        label_name = "fake" if is_fake else "real"
        video_id = derive_safe_video_id(clean_name)
        manipulation = "DFDC_synthesis" if is_fake else "DFDC_real"

        rec = ManifestRecord(
            path=str(video_path.resolve()),
            label=label_int,
            label_name=label_name,
            identity_id=clean_name,
            target_identity_id=target_identity_id,
            dataset=source_name,
            manipulation=manipulation,
            compression="variable",
            source=source_name,
            license=license_note,
            video_id=video_id,
            group_id=group_id,
        )
        records.append(rec)
        manifest_rows.append(
            {
                "path": rec.path,
                "label": rec.label,
                "label_name": rec.label_name,
                "split": split_val,
                "original": orig_name,
                "group_id": rec.group_id,
                "identity_id": rec.identity_id,
                "target_identity_id": rec.target_identity_id,
                "video_id": rec.video_id,
                "dataset": rec.dataset,
                "manipulation": rec.manipulation,
                "compression": rec.compression,
                "source": rec.source,
                "license": rec.license,
            }
        )

    if not records:
        raise ValueError(f"No labeled entries discovered in {meta_path}")

    if output_manifest_path is not None:
        out = Path(output_manifest_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=DFDC_MANIFEST_COLUMNS)
            writer.writeheader()
            writer.writerows(manifest_rows)

    summary = {
        "sample_dir": str(sample_dir),
        "metadata_path": str(meta_path),
        "total_videos": len(records),
        "real_videos": sum(1 for r in records if r.label == REAL_LABEL),
        "fake_videos": sum(1 for r in records if r.label == FAKE_LABEL),
        "unique_groups": len({r.group_id for r in records}),
        "manifest_path": str(output_manifest_path) if output_manifest_path else None,
    }
    return records, summary


def _resolve_phase1_results_dir(
    results_dir: str | Path | None,
    splits_dir: str | Path,
) -> Path:
    if results_dir is not None:
        return Path(results_dir)
    if Path("/kaggle/working").is_dir():
        return Path("/kaggle/working/results")
    if Path(splits_dir).resolve() != config.SPLITS_DIR.resolve():
        return Path(splits_dir).parent / "results"
    return config.RESULTS_DIR


def collect_dfdc_phase1_face_stats(
    *,
    dfdc_root: str | Path,
    manifest_path: str | Path = config.MANIFESTS_DIR / "dfdc_train_sample_manifest.csv",
    splits_dir: str | Path = config.SPLITS_DIR,
    results_dir: str | Path | None = None,
    num_frames: int = 16,
    target_size: int = 299,
    device: str = config.DEVICE,
    min_valid_frames: int = 8,
    min_test_real_videos: int = MIN_TEST_REAL_VIDEOS_PER_FOLD,
) -> dict[str, Any]:
    """Run MTCNN face-count audit on DFDC train_sample_videos, repair null summary metadata, and write phase1_face_stats.json."""
    raw_records, manifest_summary = build_dfdc_train_sample_manifest(
        dfdc_root,
        output_manifest_path=manifest_path,
    )
    face_stats = collect_manifest_face_stats(
        raw_records,
        num_frames=num_frames,
        target_size=target_size,
        device=device,
        min_valid_frames=min_valid_frames,
    )

    resolved_results = _resolve_phase1_results_dir(results_dir, splits_dir)
    face_stats_path = write_phase1_face_stats(
        face_stats,
        output_path=resolved_results / "phase1_face_stats.json",
        extra_metadata={
            "source": "dfdc_train_sample",
            "license": "Kaggle DFDC competition rules",
            "manifest_summary": manifest_summary,
        },
    )

    splits_root = Path(splits_dir)
    summary_path = splits_root / "cv_5fold_summary.json"
    summary_updated = False
    revalidated = False
    if summary_path.is_file():
        from training.cv_5fold import load_5fold_splits

        folds = load_5fold_splits(
            splits_root,
            min_test_real_videos=min_test_real_videos,
        )
        validate_min_test_real_videos(folds, min_test_real_videos=min_test_real_videos)
        revalidated = True
        summary_payload = json.loads(summary_path.read_text(encoding="utf-8"))
        meta = dict(summary_payload.get("metadata") or {})
        compact_preprocess = {k: v for k, v in face_stats.items() if k != "per_video_stats"}
        meta.update(
            {
                "source": "dfdc_train_sample",
                "manifest_summary": manifest_summary,
                "preprocess_summary": compact_preprocess,
                "no_face_video_count": int(face_stats["no_face_video_count"]),
                "no_face_video_ids": list(face_stats["no_face_video_ids"]),
                "surviving_real_videos": int(face_stats["surviving_real_videos"]),
                "surviving_fake_videos": int(face_stats["surviving_fake_videos"]),
                "min_test_real_videos_revalidated": revalidated,
                "phase1_face_stats_path": str(face_stats_path),
                "test_videos_excluded": True,
            }
        )
        summary_payload["metadata"] = meta
        summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
        summary_updated = True

    return {
        "manifest_summary": manifest_summary,
        "phase1_face_stats_path": str(face_stats_path),
        "cv_summary_path": str(summary_path) if summary_updated else None,
        "cv_summary_updated": summary_updated,
        "min_test_real_videos_revalidated": revalidated,
        "no_face_video_count": int(face_stats["no_face_video_count"]),
        "no_face_video_ids": list(face_stats["no_face_video_ids"]),
        "surviving_real_videos": int(face_stats["surviving_real_videos"]),
        "surviving_fake_videos": int(face_stats["surviving_fake_videos"]),
        "total_multi_face_frames": int(face_stats["total_multi_face_frames"]),
        "videos_with_multi_face_frames": int(face_stats["videos_with_multi_face_frames"]),
    }


def run_dfdc_phase1_pipeline(
    *,
    dfdc_root: str | Path,
    manifest_path: str | Path = config.MANIFESTS_DIR / "dfdc_train_sample_manifest.csv",
    cached_manifest_path: str | Path = config.MANIFESTS_DIR / "dfdc_train_sample_cached.csv",
    cache_dir: str | Path | None = None,
    splits_dir: str | Path = config.SPLITS_DIR,
    results_dir: str | Path | None = None,
    num_frames: int = 16,
    target_size: int = 299,
    device: str = config.DEVICE,
    cutoff_ratio: float = 0.15,
    min_valid_frames: int = 8,
    max_drop_rate: float = 0.25,
    n_folds: int = DEFAULT_CV_FOLDS,
    seed: int = 42,
    min_test_real_videos: int = MIN_TEST_REAL_VIDEOS_PER_FOLD,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run DFDC train_sample_videos Phase 1: manifest, 16-frame MTCNN+FFT cache, and 5-fold StratifiedGroupKFold."""
    resolved_cache_dir = resolve_kaggle_cache_dir(cache_dir)
    raw_records, manifest_summary = build_dfdc_train_sample_manifest(
        dfdc_root,
        output_manifest_path=manifest_path,
    )

    frame_records, preprocess_summary = preprocess_manifest_cache(
        raw_records,
        cache_root=resolved_cache_dir,
        num_frames=num_frames,
        target_size=target_size,
        device=device,
        cutoff_ratio=cutoff_ratio,
        min_valid_frames=min_valid_frames,
        max_class_drop_rate=max_drop_rate,
        overwrite=overwrite,
        output_manifest_path=cached_manifest_path,
    )

    surviving_real = int(preprocess_summary.get("surviving_real_videos", 0))
    surviving_fake = int(preprocess_summary.get("surviving_fake_videos", 0))
    no_face_count = int(preprocess_summary.get("no_face_video_count", 0))
    no_face_ids = list(preprocess_summary.get("no_face_video_ids", []))
    print(
        f"MTCNN no-face videos: {no_face_count} {no_face_ids} | "
        f"surviving videos: real={surviving_real}, fake={surviving_fake}"
    )

    resolved_results = _resolve_phase1_results_dir(results_dir, splits_dir)
    face_stats_path = write_phase1_face_stats(
        preprocess_summary,
        output_path=resolved_results / "phase1_face_stats.json",
        extra_metadata={
            "source": "dfdc_train_sample",
            "license": "Kaggle DFDC competition rules",
            "manifest_summary": manifest_summary,
        },
    )

    folds = stratified_group_kfold_split(
        frame_records,
        n_splits=n_folds,
        seed=seed,
        min_test_real_videos=min_test_real_videos,
        check_frame_hashes=True,
    )
    validate_min_test_real_videos(folds, min_test_real_videos=min_test_real_videos)
    compact_preprocess = {k: v for k, v in preprocess_summary.items() if k != "per_video_stats"}
    written_cv = write_5fold_splits(
        folds,
        output_dir=splits_dir,
        seed=seed,
        min_test_real_videos=min_test_real_videos,
        check_frame_hashes=True,
        extra_metadata={
            "source": "dfdc_train_sample",
            "manifest_summary": manifest_summary,
            "preprocess_summary": compact_preprocess,
            "no_face_video_count": no_face_count,
            "no_face_video_ids": no_face_ids,
            "surviving_real_videos": surviving_real,
            "surviving_fake_videos": surviving_fake,
            "min_test_real_videos_revalidated": True,
            "phase1_face_stats_path": str(face_stats_path),
            "cache_dir": str(resolved_cache_dir),
            "test_videos_excluded": True,
        },
    )
    fold_reports = summarize_5fold_splits(folds)
    print(format_5fold_counts_summary(fold_reports))

    return {
        "manifest_summary": manifest_summary,
        "preprocess_summary": preprocess_summary,
        "phase1_face_stats_path": str(face_stats_path),
        "cv_summary_path": written_cv["summary_path"],
        "fold_files": written_cv["fold_files"],
        "folds": fold_reports,
        "cache_dir": str(resolved_cache_dir),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="DFDC train_sample_videos Phase 1 pipeline: manifest, MTCNN+FFT cache, and 5-fold StratifiedGroupKFold."
    )
    parser.add_argument("--dfdc-root", type=Path, required=True)
    parser.add_argument("--manifest-path", type=Path, default=config.MANIFESTS_DIR / "dfdc_train_sample_manifest.csv")
    parser.add_argument("--cached-manifest-path", type=Path, default=config.MANIFESTS_DIR / "dfdc_train_sample_cached.csv")
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--splits-dir", type=Path, default=config.SPLITS_DIR)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--num-frames", type=int, default=16)
    parser.add_argument("--target-size", type=int, default=299)
    parser.add_argument("--device", type=str, default=config.DEVICE)
    parser.add_argument("--min-valid-frames", type=int, default=8)
    parser.add_argument("--max-drop-rate", type=float, default=0.25)
    parser.add_argument("--n-folds", type=int, default=DEFAULT_CV_FOLDS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-test-real-videos", type=int, default=MIN_TEST_REAL_VIDEOS_PER_FOLD)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--face-stats-only", action="store_true")
    args = parser.parse_args(argv)

    if args.face_stats_only:
        result = collect_dfdc_phase1_face_stats(
            dfdc_root=args.dfdc_root,
            manifest_path=args.manifest_path,
            splits_dir=args.splits_dir,
            results_dir=args.results_dir,
            num_frames=args.num_frames,
            target_size=args.target_size,
            device=args.device,
            min_valid_frames=args.min_valid_frames,
            min_test_real_videos=args.min_test_real_videos,
        )
        print(json.dumps(result, indent=2))
        return 0

    result = run_dfdc_phase1_pipeline(
        dfdc_root=args.dfdc_root,
        manifest_path=args.manifest_path,
        cached_manifest_path=args.cached_manifest_path,
        cache_dir=args.cache_dir,
        splits_dir=args.splits_dir,
        results_dir=args.results_dir,
        num_frames=args.num_frames,
        target_size=args.target_size,
        device=args.device,
        min_valid_frames=args.min_valid_frames,
        max_drop_rate=args.max_drop_rate,
        n_folds=args.n_folds,
        seed=args.seed,
        min_test_real_videos=args.min_test_real_videos,
        overwrite=args.overwrite,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
