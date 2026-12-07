"""Dataset ingestion, preprocessing, caching, and identity-disjoint split pipelines for FF++ c23 and Celeb-DF v2."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import re
from typing import Any, Sequence

import config
from core.constants import FAKE_LABEL, REAL_LABEL
from datasets.ingest import ManifestRecord, write_group_manifest
from datasets.splits import (
    MIN_VIDEOS_PER_CLASS,
    class_ratio_report,
    log_split_counts,
    split_by_identity,
    validate_min_videos_per_class,
    verify_no_identity_leakage,
    write_splits,
)
from video.preprocess import process_single_video

logger = logging.getLogger(__name__)

FFPP_MANIPULATIONS = ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures")
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
_CELEB_SYNTH_RE = re.compile(r"^(id\d+)_(id\d+)_(.+)$")
_CELEB_REAL_RE = re.compile(r"^(id\d+)_(.+)$")


def _list_videos(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        p
        for p in directory.rglob("*")
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )


def _resolve_existing_dir(root: Path, candidates: Sequence[Path]) -> Path | None:
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return None


def _parse_ffpp_identities(stem: str, is_fake: bool) -> tuple[str, str, str]:
    parts = stem.split("_")
    if is_fake and len(parts) >= 2:
        src = f"ffpp_{parts[0]}"
        tgt = f"ffpp_{parts[1]}"
        pair_key = "_".join(sorted((parts[0], parts[1])))
        return src, tgt, f"ffpp_pair_{pair_key}"
    ident = f"ffpp_{parts[0]}" if parts else f"ffpp_{stem}"
    return ident, "", ident


def _parse_celeb_df_identities(stem: str, subdir_name: str) -> tuple[str, str, str]:
    synth_match = _CELEB_SYNTH_RE.match(stem)
    if synth_match:
        src = f"celeb_{synth_match.group(1)}"
        tgt = f"celeb_{synth_match.group(2)}"
        pair_key = "_".join(sorted((synth_match.group(1), synth_match.group(2))))
        return src, tgt, f"celeb_pair_{pair_key}"
    real_match = _CELEB_REAL_RE.match(stem)
    if real_match:
        ident = f"celeb_{real_match.group(1)}"
        return ident, "", ident
    ident = f"celeb_{subdir_name.lower()}_{stem}"
    return ident, "", ident


def build_ffpp_c23_manifest(
    ffpp_root: str | Path,
    *,
    require_all_manipulations: bool = True,
) -> list[ManifestRecord]:
    """Discover FF++ c23 originals and all four manipulations and return video-level ManifestRecords."""
    root = Path(ffpp_root)
    if not root.is_dir():
        raise FileNotFoundError(f"FF++ c23 root directory not found: {root}")

    records: list[ManifestRecord] = []

    orig_dir = _resolve_existing_dir(
        root,
        [
            root / "original_sequences" / "youtube" / "c23" / "videos",
            root / "original_sequences" / "youtube" / "c23",
            root / "original_sequences" / "c23" / "videos",
            root / "original" / "c23" / "videos",
            root / "original",
        ],
    )
    orig_videos = _list_videos(orig_dir) if orig_dir is not None else []
    if not orig_videos:
        raise ValueError(f"FF++ c23 original videos not found under {root}")

    for video_path in orig_videos:
        stem = video_path.stem
        src_id, tgt_id, grp_id = _parse_ffpp_identities(stem, is_fake=False)
        records.append(
            ManifestRecord(
                path=str(video_path.resolve()),
                label=REAL_LABEL,
                label_name="real",
                identity_id=src_id,
                target_identity_id=tgt_id,
                dataset="FF++_c23",
                manipulation="original",
                compression="c23",
                source="FaceForensics++",
                license="FF++_research",
                video_id=f"ffpp_original_{stem}",
                group_id=grp_id,
            )
        )

    missing_manipulations: list[str] = []
    for manip in FFPP_MANIPULATIONS:
        manip_dir = _resolve_existing_dir(
            root,
            [
                root / "manipulated_sequences" / manip / "c23" / "videos",
                root / "manipulated_sequences" / manip / "c23",
                root / manip / "c23" / "videos",
                root / manip,
            ],
        )
        manip_videos = _list_videos(manip_dir) if manip_dir is not None else []
        if not manip_videos:
            missing_manipulations.append(manip)
            continue

        for video_path in manip_videos:
            stem = video_path.stem
            src_id, tgt_id, grp_id = _parse_ffpp_identities(stem, is_fake=True)
            records.append(
                ManifestRecord(
                    path=str(video_path.resolve()),
                    label=FAKE_LABEL,
                    label_name="fake",
                    identity_id=src_id,
                    target_identity_id=tgt_id,
                    dataset="FF++_c23",
                    manipulation=manip,
                    compression="c23",
                    source="FaceForensics++",
                    license="FF++_research",
                    video_id=f"ffpp_{manip}_{stem}",
                    group_id=grp_id,
                )
            )

    if require_all_manipulations and missing_manipulations:
        raise ValueError(
            "FF++ c23 pipeline requires all four manipulations "
            f"({', '.join(FFPP_MANIPULATIONS)}); missing or empty: {', '.join(missing_manipulations)}"
        )

    return records


def build_celeb_df_v2_manifest(celeb_root: str | Path) -> list[ManifestRecord]:
    """Discover Celeb-DF v2 real and synthesized videos and return video-level ManifestRecords."""
    root = Path(celeb_root)
    if not root.is_dir():
        raise FileNotFoundError(f"Celeb-DF v2 root directory not found: {root}")

    records: list[ManifestRecord] = []

    real_subdirs = ("Celeb-real", "YouTube-real")
    real_count = 0
    for subdir in real_subdirs:
        videos = _list_videos(root / subdir)
        for video_path in videos:
            stem = video_path.stem
            src_id, tgt_id, grp_id = _parse_celeb_df_identities(stem, subdir)
            records.append(
                ManifestRecord(
                    path=str(video_path.resolve()),
                    label=REAL_LABEL,
                    label_name="real",
                    identity_id=src_id,
                    target_identity_id=tgt_id,
                    dataset="Celeb-DF-v2",
                    manipulation=subdir,
                    compression="c23",
                    source="Celeb-DF-v2",
                    license="Celeb-DF_research",
                    video_id=f"celeb_{subdir}_{stem}",
                    group_id=grp_id,
                )
            )
            real_count += 1

    if real_count == 0:
        raise ValueError(f"Celeb-DF v2 real videos (Celeb-real / YouTube-real) not found under {root}")

    fake_dir = root / "Celeb-synthesis"
    fake_videos = _list_videos(fake_dir)
    if not fake_videos:
        raise ValueError(f"Celeb-DF v2 fake videos (Celeb-synthesis) not found under {root}")

    for video_path in fake_videos:
        stem = video_path.stem
        src_id, tgt_id, grp_id = _parse_celeb_df_identities(stem, "Celeb-synthesis")
        records.append(
            ManifestRecord(
                path=str(video_path.resolve()),
                label=FAKE_LABEL,
                label_name="fake",
                identity_id=src_id,
                target_identity_id=tgt_id,
                dataset="Celeb-DF-v2",
                manipulation="Celeb-synthesis",
                compression="c23",
                source="Celeb-DF-v2",
                license="Celeb-DF_research",
                video_id=f"celeb_synth_{stem}",
                group_id=grp_id,
            )
        )

    return records


def preprocess_and_cache_splits(
    video_splits: dict[str, list[ManifestRecord]],
    *,
    cache_dir: str | Path = config.FACES_DIR,
    num_frames: int = config.NUM_FRAMES,
    target_size: int = config.IMAGE_SIZE,
    device: str = config.DEVICE,
    cutoff_ratio: float = 0.15,
    overwrite: bool = False,
) -> tuple[dict[str, list[ManifestRecord]], dict[str, Any]]:
    """Preprocess split videos with T=16 uniform sampling, MTCNN 299x299 alignment, and disk caching."""
    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)

    frame_splits: dict[str, list[ManifestRecord]] = {"train": [], "val": [], "test": []}
    stats: dict[str, Any] = {
        "num_frames": num_frames,
        "target_size": target_size,
        "splits": {},
    }

    for split_name in ("train", "val", "test"):
        video_records = video_splits.get(split_name, [])
        split_cache_dir = cache_root / split_name
        split_frames: list[ManifestRecord] = []
        videos_ok = 0
        videos_skipped = 0
        total_cache_hits = 0

        for v_rec in video_records:
            res = process_single_video(
                video_path=Path(v_rec.path),
                output_faces_dir=split_cache_dir,
                num_frames=num_frames,
                device=device,
                target_size=target_size,
                video_id=v_rec.effective_video_id(),
                cache_spectral=True,
                cutoff_ratio=cutoff_ratio,
                overwrite=overwrite,
            )
            total_cache_hits += int(res["cache_hits"])
            if not res["crop_paths"]:
                videos_skipped += 1
                continue

            videos_ok += 1
            for frame_idx, crop_p, spec_p in zip(
                res["frame_indices"],
                res["crop_paths"],
                res["spectral_paths"],
            ):
                split_frames.append(
                    ManifestRecord(
                        path=crop_p,
                        label=v_rec.label,
                        label_name=v_rec.label_name,
                        identity_id=v_rec.identity_id,
                        target_identity_id=v_rec.target_identity_id,
                        dataset=v_rec.dataset,
                        manipulation=v_rec.manipulation,
                        compression=v_rec.compression,
                        source=v_rec.source,
                        license=v_rec.license,
                        video_id=v_rec.effective_video_id(),
                        group_id=v_rec.effective_group_id(),
                        spectral_path=spec_p,
                        frame_index=int(frame_idx),
                    )
                )

        frame_splits[split_name] = split_frames
        stats["splits"][split_name] = {
            "videos_input": len(video_records),
            "videos_aligned": videos_ok,
            "videos_skipped": videos_skipped,
            "frames_cached": len(split_frames),
            "cache_hits": total_cache_hits,
        }

    return frame_splits, stats


def run_dataset_pipeline(
    *,
    ffpp_root: str | Path | None = None,
    celeb_df_root: str | Path | None = None,
    group_manifest_path: str | Path = config.MANIFESTS_DIR / "group_manifest.csv",
    splits_dir: str | Path = config.SPLITS_DIR,
    cache_dir: str | Path = config.FACES_DIR,
    num_frames: int = config.NUM_FRAMES,
    target_size: int = config.IMAGE_SIZE,
    device: str = config.DEVICE,
    seed: int = config.SEED,
    min_videos_per_class: int = MIN_VIDEOS_PER_CLASS,
    cutoff_ratio: float = 0.15,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run end-to-end FF++ c23 / Celeb-DF v2 ingestion, identity-disjoint splitting, and frame+FFT caching."""
    if ffpp_root is None and celeb_df_root is None:
        raise ValueError("Provide at least one dataset root (--ffpp-root or --celeb-df-root).")

    all_videos: list[ManifestRecord] = []
    if ffpp_root is not None:
        all_videos.extend(build_ffpp_c23_manifest(ffpp_root, require_all_manipulations=True))
    if celeb_df_root is not None:
        all_videos.extend(build_celeb_df_v2_manifest(celeb_df_root))

    manifest_out = write_group_manifest(all_videos, group_manifest_path)

    video_splits = split_by_identity(
        all_videos,
        train_ratio=0.8,
        val_ratio=0.1,
        test_ratio=0.1,
        seed=seed,
        min_videos_per_class=min_videos_per_class,
    )
    verify_no_identity_leakage(video_splits)
    video_report = class_ratio_report(video_splits)
    log_split_counts(video_report)

    frame_splits, cache_stats = preprocess_and_cache_splits(
        video_splits,
        cache_dir=cache_dir,
        num_frames=num_frames,
        target_size=target_size,
        device=device,
        cutoff_ratio=cutoff_ratio,
        overwrite=overwrite,
    )

    verify_no_identity_leakage(frame_splits)
    validate_min_videos_per_class(frame_splits, min_videos_per_class=min_videos_per_class)
    written = write_splits(
        frame_splits,
        output_dir=splits_dir,
        min_videos_per_class=min_videos_per_class,
    )
    frame_report = class_ratio_report(frame_splits)

    return {
        "group_manifest": str(manifest_out),
        "splits_written": {k: str(v) for k, v in written.items()},
        "video_split_report": video_report,
        "frame_split_report": frame_report,
        "cache_stats": cache_stats,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build FF++ c23 & Celeb-DF v2 group manifest, identity-disjoint 80:10:10 splits, and cached 299x299 MTCNN + FFT frames."
    )
    parser.add_argument("--ffpp-root", type=Path, default=None, help="Root directory of FaceForensics++ c23 dataset")
    parser.add_argument("--celeb-df-root", type=Path, default=None, help="Root directory of Celeb-DF v2 dataset")
    parser.add_argument("--group-manifest", type=Path, default=config.MANIFESTS_DIR / "group_manifest.csv")
    parser.add_argument("--splits-dir", type=Path, default=config.SPLITS_DIR)
    parser.add_argument("--cache-dir", type=Path, default=config.FACES_DIR)
    parser.add_argument("--num-frames", type=int, default=config.NUM_FRAMES)
    parser.add_argument("--target-size", type=int, default=config.IMAGE_SIZE)
    parser.add_argument("--device", type=str, default=config.DEVICE)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--min-videos-per-class", type=int, default=MIN_VIDEOS_PER_CLASS)
    parser.add_argument("--cutoff-ratio", type=float, default=0.15)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    result = run_dataset_pipeline(
        ffpp_root=args.ffpp_root,
        celeb_df_root=args.celeb_df_root,
        group_manifest_path=args.group_manifest,
        splits_dir=args.splits_dir,
        cache_dir=args.cache_dir,
        num_frames=args.num_frames,
        target_size=args.target_size,
        device=args.device,
        seed=args.seed,
        min_videos_per_class=args.min_videos_per_class,
        cutoff_ratio=args.cutoff_ratio,
        overwrite=args.overwrite,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
