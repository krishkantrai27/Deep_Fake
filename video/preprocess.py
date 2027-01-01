"""Video preprocessing CLI and pipeline: uniform keyframe sampling, MTCNN face detection,

5-landmark similarity alignment to 299x299, and disk caching of aligned frames and FFT spectral maps.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import shutil
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw

import config
from datasets.ingest import ManifestRecord, derive_safe_video_id, load_manifest, write_manifest
from frequency.fft import fft_channel
from image.face_aligner import extract_and_align_largest_face
from video.frame_extractor import sample_uniform_frames

MIN_VALID_FRAMES_DEFAULT = 8
MAX_CLASS_DROP_RATE_DEFAULT = 0.20


class VideoDropRateExceededError(RuntimeError):
    """Raised when video drop rate for a class exceeds the allowed threshold."""

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("video.preprocess")


def create_synthetic_face_video(
    output_path: str | Path,
    num_frames: int = 16,
    fps: float = 10.0,
    width: int = 320,
    height: int = 320,
    has_face: bool = True,
    seed: int = 42,
) -> Path:
    """Generate synthetic test video with detectable facial features or background noise."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
    rng = np.random.default_rng(seed)

    for i in range(num_frames):
        img = Image.new("RGB", (width, height), (220, 220, 225))
        draw = ImageDraw.Draw(img)

        if has_face:
            dx = int(np.sin(i / 2.0) * 8.0)
            dy = int(np.cos(i / 2.0) * 5.0)
            draw.ellipse([80 + dx, 60 + dy, 240 + dx, 260 + dy], fill=(230, 190, 160))
            draw.ellipse([115 + dx, 120 + dy, 145 + dx, 140 + dy], fill=(255, 255, 255), outline=(0, 0, 0))
            draw.ellipse([125 + dx, 125 + dy, 135 + dx, 135 + dy], fill=(50, 30, 20))
            draw.ellipse([175 + dx, 120 + dy, 205 + dx, 140 + dy], fill=(255, 255, 255), outline=(0, 0, 0))
            draw.ellipse([185 + dx, 125 + dy, 195 + dx, 135 + dy], fill=(50, 30, 20))
            draw.polygon([(160 + dx, 150 + dy), (150 + dx, 190 + dy), (170 + dx, 190 + dy)], fill=(210, 160, 130))
            draw.chord([130 + dx, 200 + dy, 190 + dx, 230 + dy], start=0, end=180, fill=(180, 70, 70))
        else:
            noise = rng.integers(0, 255, (width, height, 3), dtype=np.uint8)
            img = Image.fromarray(noise)

        frame_bgr = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
        writer.write(frame_bgr)

    writer.release()
    return out_path


def cache_spectral_map(
    aligned_face: Image.Image,
    spectral_path: Path,
    *,
    cutoff_ratio: float = 0.15,
    overwrite: bool = False,
    dtype: Any = np.float32,
) -> Path:
    """Compute and cache a 2D-FFT high-pass spectral map as a .npy file."""
    if spectral_path.is_file() and not overwrite:
        return spectral_path
    spectral_path.parent.mkdir(parents=True, exist_ok=True)
    spectral_map = fft_channel(aligned_face, cutoff_ratio=cutoff_ratio)
    np.save(spectral_path, spectral_map.astype(dtype, copy=False))
    return spectral_path


def _read_complete_cache(
    video_crop_dir: Path,
    *,
    cache_spectral: bool,
    min_valid_frames: int,
) -> dict[str, Any] | None:
    marker_path = video_crop_dir / "_cache_complete.json"
    if not marker_path.is_file():
        return None
    try:
        meta = json.loads(marker_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    crop_paths = [Path(p) for p in meta.get("crop_paths", [])]
    spectral_paths = [Path(p) for p in meta.get("spectral_paths", [])]
    if len(crop_paths) < max(1, min_valid_frames):
        return None
    if not all(p.is_file() for p in crop_paths):
        return None
    if cache_spectral and (len(spectral_paths) != len(crop_paths) or not all(p.is_file() for p in spectral_paths)):
        return None
    return meta


def process_single_video(
    video_path: Path,
    output_faces_dir: Path,
    num_frames: int = config.NUM_FRAMES,
    device: str = config.DEVICE,
    target_size: int = config.IMAGE_SIZE,
    *,
    video_id: str | None = None,
    cache_spectral: bool = True,
    cutoff_ratio: float = 0.15,
    overwrite: bool = False,
    spectral_dtype: Any = np.float32,
    min_valid_frames: int = 0,
) -> dict[str, Any]:
    """Sample uniform frames, align largest MTCNN face to 299x299, and cache crops and spectral maps."""
    video_name = video_id or video_path.stem
    result: dict[str, Any] = {
        "video_path": str(video_path),
        "video_name": video_name,
        "frames_sampled": 0,
        "faces_aligned": 0,
        "valid_frames_detected": 0,
        "frames_skipped": 0,
        "missed_frame_indices": [],
        "multi_face_frames": 0,
        "multi_face_frame_indices": [],
        "frame_face_counts": {},
        "spectral_maps_cached": 0,
        "cache_hits": 0,
        "video_skipped_resumed": False,
        "dropped": False,
        "frame_indices": [],
        "crop_paths": [],
        "spectral_paths": [],
        "status": "failed",
    }

    video_crop_dir = output_faces_dir / video_name
    if not overwrite:
        cached_meta = _read_complete_cache(
            video_crop_dir,
            cache_spectral=cache_spectral,
            min_valid_frames=min_valid_frames,
        )
        if cached_meta is not None:
            result["frames_sampled"] = int(cached_meta.get("frames_sampled", len(cached_meta["crop_paths"])))
            result["faces_aligned"] = len(cached_meta["crop_paths"])
            result["valid_frames_detected"] = int(cached_meta.get("valid_frames", len(cached_meta["crop_paths"])))
            result["frames_skipped"] = int(cached_meta.get("frames_skipped", 0))
            result["missed_frame_indices"] = list(cached_meta.get("missed_frame_indices", []))
            result["multi_face_frames"] = cached_meta.get("multi_face_frames")
            result["multi_face_frame_indices"] = list(cached_meta.get("multi_face_frame_indices", []))
            result["frame_face_counts"] = dict(cached_meta.get("frame_face_counts", {}))
            result["spectral_maps_cached"] = len(cached_meta.get("spectral_paths", []))
            result["cache_hits"] = len(cached_meta["crop_paths"])
            result["video_skipped_resumed"] = True
            result["frame_indices"] = list(cached_meta.get("frame_indices", []))
            result["crop_paths"] = list(cached_meta["crop_paths"])
            result["spectral_paths"] = list(cached_meta.get("spectral_paths", []))
            result["status"] = "cached"
            return result

    try:
        frames = sample_uniform_frames(video_path, num_frames=num_frames)
    except Exception as exc:
        logger.warning("Error sampling frames from video %s: %s", video_path, exc)
        if min_valid_frames > 0:
            result["dropped"] = True
        return result

    result["frames_sampled"] = len(frames)
    if not frames:
        logger.warning("No usable frames decoded from video %s; skipping.", video_path)
        if min_valid_frames > 0:
            result["dropped"] = True
        return result

    video_crop_dir.mkdir(parents=True, exist_ok=True)

    aligned_crops: list[Path] = []
    cached_spectral: list[Path] = []
    frame_indices: list[int] = []
    missed_indices: list[int] = []
    multi_face_frame_indices: list[int] = []
    frame_face_counts: dict[str, int] = {}
    cache_hits = 0

    for frame_info in frames:
        idx = int(frame_info["frame_index"])
        crop_path = video_crop_dir / f"frame_{idx:05d}_face.png"
        spectral_path = video_crop_dir / f"frame_{idx:05d}_fft.npy"

        if not overwrite and crop_path.is_file() and (not cache_spectral or spectral_path.is_file()):
            aligned_crops.append(crop_path)
            frame_indices.append(idx)
            if cache_spectral:
                cached_spectral.append(spectral_path)
            cache_hits += 1
            continue

        aligned_face: Image.Image | None = None
        if not overwrite and crop_path.is_file():
            with Image.open(crop_path) as existing:
                aligned_face = existing.convert("RGB")
                aligned_face.load()
        else:
            image = frame_info["image"]
            aligned_face, align_meta = extract_and_align_largest_face(
                image=image,
                device=device,
                target_size=target_size,
                source_info=f"{video_name} (frame {idx})",
            )
            if aligned_face is not None:
                face_count = int(align_meta.get("face_count", 1))
                frame_face_counts[str(idx)] = face_count
                if face_count > 1:
                    multi_face_frame_indices.append(idx)
                aligned_face.save(crop_path, format="PNG")
            else:
                frame_face_counts[str(idx)] = 0
                logger.warning("No face detected in %s frame %d; skipping frame.", video_name, idx)
                missed_indices.append(idx)

        if aligned_face is not None:
            aligned_crops.append(crop_path)
            frame_indices.append(idx)
            if cache_spectral:
                cache_spectral_map(
                    aligned_face,
                    spectral_path,
                    cutoff_ratio=cutoff_ratio,
                    overwrite=overwrite,
                    dtype=spectral_dtype,
                )
                cached_spectral.append(spectral_path)

    multi_face_count: int | None = (
        len(multi_face_frame_indices) if cache_hits == 0 else None
    )
    result["faces_aligned"] = len(aligned_crops)
    result["valid_frames_detected"] = len(aligned_crops)
    result["frames_skipped"] = len(missed_indices)
    result["missed_frame_indices"] = missed_indices
    result["multi_face_frames"] = multi_face_count
    result["multi_face_frame_indices"] = multi_face_frame_indices
    result["frame_face_counts"] = frame_face_counts
    result["spectral_maps_cached"] = len(cached_spectral)
    result["cache_hits"] = cache_hits
    result["frame_indices"] = frame_indices
    result["crop_paths"] = [str(p) for p in aligned_crops]
    result["spectral_paths"] = [str(p) for p in cached_spectral]

    if min_valid_frames > 0 and len(aligned_crops) < min_valid_frames:
        logger.warning(
            "Dropping video %s: %d valid aligned frames < minimum %d.",
            video_name,
            len(aligned_crops),
            min_valid_frames,
        )
        shutil.rmtree(video_crop_dir, ignore_errors=True)
        result["dropped"] = True
        result["crop_paths"] = []
        result["spectral_paths"] = []
        result["frame_indices"] = []
        result["faces_aligned"] = 0
        result["spectral_maps_cached"] = 0
        result["status"] = "dropped_too_few_frames"
        return result

    if aligned_crops:
        marker = {
            "video_id": video_name,
            "frames_sampled": result["frames_sampled"],
            "valid_frames": len(aligned_crops),
            "frames_skipped": result["frames_skipped"],
            "missed_frame_indices": missed_indices,
            "multi_face_frames": multi_face_count,
            "multi_face_frame_indices": multi_face_frame_indices,
            "frame_face_counts": frame_face_counts,
            "frame_indices": frame_indices,
            "crop_paths": result["crop_paths"],
            "spectral_paths": result["spectral_paths"],
        }
        (video_crop_dir / "_cache_complete.json").write_text(
            json.dumps(marker, indent=2),
            encoding="utf-8",
        )
    result["status"] = "success" if aligned_crops else "no_faces_detected"
    return result


def run_preprocessing_pipeline(
    video_paths: Sequence[Path],
    output_faces_dir: Path = config.FACES_DIR,
    demo_crops_dir: Path = config.DEMO_DIR / "crops",
    subset: int | None = 20,
    num_frames: int = config.NUM_FRAMES,
    device: str = config.DEVICE,
    target_size: int = config.IMAGE_SIZE,
    *,
    cache_spectral: bool = True,
    cutoff_ratio: float = 0.15,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Batch preprocess video collection with crop and spectral map disk caching."""
    output_faces_dir.mkdir(parents=True, exist_ok=True)
    demo_crops_dir.mkdir(parents=True, exist_ok=True)

    selected_paths = list(video_paths)[:subset] if subset is not None else list(video_paths)
    results = []
    all_saved_crops: list[Path] = []

    for v_path in selected_paths:
        res = process_single_video(
            video_path=v_path,
            output_faces_dir=output_faces_dir,
            num_frames=num_frames,
            device=device,
            target_size=target_size,
            cache_spectral=cache_spectral,
            cutoff_ratio=cutoff_ratio,
            overwrite=overwrite,
        )
        results.append(res)
        all_saved_crops.extend(Path(p) for p in res["crop_paths"])

    demo_crops_saved: list[str] = []
    for i, crop_p in enumerate(all_saved_crops[:8]):
        target_demo_p = demo_crops_dir / f"crop_{i + 1:02d}.png"
        try:
            with Image.open(crop_p) as c_img:
                c_img.save(target_demo_p, format="PNG")
            demo_crops_saved.append(str(target_demo_p))
        except Exception as exc:
            logger.warning("Could not copy sample crop to demo folder: %s", exc)

    total_videos = len(selected_paths)
    videos_with_crops = sum(1 for r in results if r["faces_aligned"] > 0)
    success_rate = (videos_with_crops / total_videos * 100.0) if total_videos > 0 else 0.0

    summary = {
        "total_videos_found": total_videos,
        "videos_processed": total_videos,
        "videos_with_crops": videos_with_crops,
        "success_rate_percent": round(success_rate, 2),
        "total_frames_sampled": sum(r["frames_sampled"] for r in results),
        "total_faces_aligned": sum(r["faces_aligned"] for r in results),
        "total_spectral_maps_cached": sum(r["spectral_maps_cached"] for r in results),
        "total_cache_hits": sum(r["cache_hits"] for r in results),
        "demo_crops_saved": len(demo_crops_saved),
        "demo_crops_paths": demo_crops_saved,
        "output_faces_dir": str(output_faces_dir),
    }

    logger.info(
        "Preprocessing summary: %d/%d videos yielded crops (%.1f%%). %d faces aligned to %dx%d; %d spectral maps cached.",
        videos_with_crops,
        total_videos,
        success_rate,
        summary["total_faces_aligned"],
        target_size,
        target_size,
        summary["total_spectral_maps_cached"],
    )
    return summary


def discover_or_create_videos(
    video_dir: Path | None = None,
    subset: int = 20,
    seed: int = config.SEED,
) -> list[Path]:
    """Find video files in video_dir/data, or generate synthetic sample videos if none exist."""
    candidate_paths: list[Path] = []

    if video_dir is not None and video_dir.is_dir():
        for ext in config.ALLOWED_EXTENSIONS["video"]:
            candidate_paths.extend(video_dir.rglob(f"*{ext}"))

    if not candidate_paths:
        search_dirs = [config.DATA_DIR, config.BASE_DIR / "datasets"]
        for s_dir in search_dirs:
            if s_dir.is_dir():
                for ext in config.ALLOWED_EXTENSIONS["video"]:
                    candidate_paths.extend(s_dir.rglob(f"*{ext}"))

    candidate_paths = sorted({p.resolve() for p in candidate_paths if p.is_file()})

    if not candidate_paths:
        sample_dir = config.DATA_DIR / "sample_videos"
        sample_dir.mkdir(parents=True, exist_ok=True)
        logger.info("No existing video files found; creating %d sample face videos in %s.", subset, sample_dir)
        for i in range(subset):
            has_face = (i != 0) if subset > 5 else True
            v_name = f"sample_video_{i + 1:03d}_{'face' if has_face else 'noface'}.mp4"
            v_path = create_synthetic_face_video(
                output_path=sample_dir / v_name,
                num_frames=8,
                has_face=has_face,
                seed=seed + i,
            )
            candidate_paths.append(v_path)

    return candidate_paths[:subset]


def preprocess_manifest_cache(
    manifest_records: Sequence[ManifestRecord],
    *,
    cache_root: str | Path = config.DATA_DIR / "cache",
    data_root: str | Path | None = None,
    num_frames: int = 16,
    target_size: int = 299,
    device: str = config.DEVICE,
    cutoff_ratio: float = 0.15,
    min_valid_frames: int = MIN_VALID_FRAMES_DEFAULT,
    max_class_drop_rate: float = MAX_CLASS_DROP_RATE_DEFAULT,
    overwrite: bool = False,
    output_manifest_path: str | Path | None = None,
) -> tuple[list[ManifestRecord], dict[str, Any]]:
    """Extract T=16 aligned PNG crops and float16 FFT NPYs under data/cache/<dataset>/<video_id>/."""
    if not manifest_records:
        raise ValueError("Manifest contains no video records to preprocess.")

    cache_base = Path(cache_root)
    cache_base.mkdir(parents=True, exist_ok=True)
    root_base = Path(data_root) if data_root is not None else config.BASE_DIR

    frame_records: list[ManifestRecord] = []
    class_stats: dict[str, dict[str, Any]] = {
        "real": {"total": 0, "kept": 0, "dropped": 0, "drop_rate": 0.0},
        "fake": {"total": 0, "kept": 0, "dropped": 0, "drop_rate": 0.0},
    }
    no_face_video_ids: list[str] = []
    dropped_video_ids: list[str] = []
    per_video_stats: list[dict[str, Any]] = []
    resumed_videos = 0
    total_frames_skipped = 0

    for rec in manifest_records:
        cls_key = "real" if rec.label == 0 else "fake"
        class_stats[cls_key]["total"] += 1

        ds_dir = (rec.dataset or rec.source or "unknown").replace(" ", "_")
        raw_vid = (rec.video_id or "").strip()
        if not raw_vid or "/" in raw_vid or "\\" in raw_vid or ":" in raw_vid:
            vid_id = derive_safe_video_id(rec.path)
        else:
            vid_id = raw_vid
        ds_cache_dir = cache_base / ds_dir

        raw_video_path = Path(rec.path)
        if not raw_video_path.is_file() and not raw_video_path.is_absolute():
            candidate = root_base / raw_video_path
            if candidate.is_file():
                raw_video_path = candidate

        res = process_single_video(
            video_path=raw_video_path,
            output_faces_dir=ds_cache_dir,
            num_frames=num_frames,
            device=device,
            target_size=target_size,
            video_id=vid_id,
            cache_spectral=True,
            cutoff_ratio=cutoff_ratio,
            overwrite=overwrite,
            spectral_dtype=np.float16,
            min_valid_frames=min_valid_frames,
        )

        total_frames_skipped += int(res["frames_skipped"])
        if res["video_skipped_resumed"]:
            resumed_videos += 1

        valid_detected = int(res.get("valid_frames_detected", res["faces_aligned"]))
        if valid_detected == 0:
            no_face_video_ids.append(vid_id)

        is_dropped = bool(res["dropped"] or int(res["faces_aligned"]) < min_valid_frames)
        per_video_stats.append(
            {
                "video_id": vid_id,
                "source_filename": Path(rec.path).name,
                "label": cls_key,
                "group_id": rec.effective_group_id(),
                "frames_sampled": int(res["frames_sampled"]),
                "valid_frames": valid_detected,
                "frames_skipped_no_face": int(res["frames_skipped"]),
                "multi_face_frames": res.get("multi_face_frames"),
                "multi_face_frame_indices": list(res.get("multi_face_frame_indices", [])),
                "dropped": is_dropped,
                "status": str(res["status"]),
            }
        )

        if is_dropped:
            class_stats[cls_key]["dropped"] += 1
            dropped_video_ids.append(vid_id)
            continue

        class_stats[cls_key]["kept"] += 1
        for frame_idx, crop_p, spec_p in zip(
            res["frame_indices"],
            res["crop_paths"],
            res["spectral_paths"],
        ):
            frame_records.append(
                replace(
                    rec,
                    path=crop_p,
                    spectral_path=spec_p,
                    frame_index=int(frame_idx),
                    video_id=vid_id,
                    group_id=rec.effective_group_id(),
                )
            )

    if no_face_video_ids:
        logger.warning(
            "MTCNN found no face in %d videos: %s",
            len(no_face_video_ids),
            ", ".join(no_face_video_ids),
        )
    else:
        logger.info("MTCNN found faces in all %d videos (0 no-face videos).", len(manifest_records))

    if dropped_video_ids:
        logger.warning(
            "Dropped %d videos failing min_valid_frames=%d: %s",
            len(dropped_video_ids),
            min_valid_frames,
            ", ".join(dropped_video_ids),
        )

    exceeded: list[str] = []
    for cls_key in ("real", "fake"):
        st = class_stats[cls_key]
        if st["total"] > 0:
            st["drop_rate"] = st["dropped"] / st["total"]
        logger.info(
            "Preprocess drop count [%s]: dropped=%d / total=%d surviving=%d (drop_rate=%.2f%%)",
            cls_key,
            st["dropped"],
            st["total"],
            st["kept"],
            st["drop_rate"] * 100.0,
        )
        if st["total"] > 0 and st["drop_rate"] > max_class_drop_rate:
            exceeded.append(
                f"{cls_key}={st['dropped']}/{st['total']} ({st['drop_rate']:.1%})"
            )

    if exceeded:
        raise VideoDropRateExceededError(
            f"GATE FAILED: Video drop rate exceeded {max_class_drop_rate:.0%} threshold: "
            + ", ".join(exceeded)
        )

    if output_manifest_path is not None:
        write_manifest(frame_records, output_manifest_path)

    multi_counts = [entry["multi_face_frames"] for entry in per_video_stats]
    all_multi_measured = all(val is not None for val in multi_counts)
    total_multi_face_frames: int | None = (
        sum(int(val) for val in multi_counts if val is not None) if all_multi_measured else None
    )
    videos_with_multi_face_frames: int | None = (
        sum(1 for val in multi_counts if val is not None and int(val) > 0) if all_multi_measured else None
    )

    summary: dict[str, Any] = {
        "cache_root": str(cache_base),
        "num_frames_sampled_per_video": num_frames,
        "min_valid_frames": min_valid_frames,
        "max_class_drop_rate": max_class_drop_rate,
        "resumed_videos_skipped": resumed_videos,
        "total_frames_skipped_no_face": total_frames_skipped,
        "no_face_video_count": len(no_face_video_ids),
        "no_face_video_ids": no_face_video_ids,
        "dropped_video_count": len(dropped_video_ids),
        "dropped_video_ids": dropped_video_ids,
        "surviving_real_videos": class_stats["real"]["kept"],
        "surviving_fake_videos": class_stats["fake"]["kept"],
        "total_cached_frames": len(frame_records),
        "total_multi_face_frames": total_multi_face_frames,
        "videos_with_multi_face_frames": videos_with_multi_face_frames,
        "per_class": class_stats,
        "per_video_stats": per_video_stats,
        "output_manifest_path": str(output_manifest_path) if output_manifest_path else None,
    }
    return frame_records, summary


def collect_manifest_face_stats(
    manifest_records: Sequence[ManifestRecord],
    *,
    data_root: str | Path | None = None,
    num_frames: int = 16,
    target_size: int = 299,
    device: str = config.DEVICE,
    min_valid_frames: int = MIN_VALID_FRAMES_DEFAULT,
) -> dict[str, Any]:
    """Run MTCNN across manifest videos to record per-video valid and multi-face frame counts without modifying cache."""
    if not manifest_records:
        raise ValueError("Manifest contains no video records to inspect.")

    root_base = Path(data_root) if data_root is not None else config.BASE_DIR
    class_stats: dict[str, dict[str, int]] = {
        "real": {"total": 0, "kept": 0, "dropped": 0},
        "fake": {"total": 0, "kept": 0, "dropped": 0},
    }
    no_face_video_ids: list[str] = []
    dropped_video_ids: list[str] = []
    per_video_stats: list[dict[str, Any]] = []
    total_frames_skipped = 0
    total_valid_frames = 0

    for rec in manifest_records:
        cls_key = "real" if rec.label == 0 else "fake"
        class_stats[cls_key]["total"] += 1

        raw_vid = (rec.video_id or "").strip()
        if not raw_vid or "/" in raw_vid or "\\" in raw_vid or ":" in raw_vid:
            vid_id = derive_safe_video_id(rec.path)
        else:
            vid_id = raw_vid

        raw_video_path = Path(rec.path)
        if not raw_video_path.is_file() and not raw_video_path.is_absolute():
            candidate = root_base / raw_video_path
            if candidate.is_file():
                raw_video_path = candidate

        frames_sampled = 0
        valid_frames = 0
        frames_skipped = 0
        multi_face_indices: list[int] = []
        status = "success"

        try:
            frames = sample_uniform_frames(raw_video_path, num_frames=num_frames)
        except Exception as exc:
            logger.warning("Error sampling frames from video %s: %s", raw_video_path, exc)
            frames = []
            status = "failed"

        frames_sampled = len(frames)
        if not frames:
            status = "failed"
        else:
            for frame_info in frames:
                idx = int(frame_info["frame_index"])
                aligned_face, align_meta = extract_and_align_largest_face(
                    image=frame_info["image"],
                    device=device,
                    target_size=target_size,
                    source_info=f"{vid_id} (frame {idx})",
                )
                if aligned_face is not None:
                    valid_frames += 1
                    face_count = int(align_meta.get("face_count", 1))
                    if face_count > 1:
                        multi_face_indices.append(idx)
                else:
                    frames_skipped += 1

        total_frames_skipped += frames_skipped
        is_dropped = min_valid_frames > 0 and valid_frames < min_valid_frames
        if valid_frames == 0:
            no_face_video_ids.append(vid_id)
            if status == "success":
                status = "no_faces_detected"
        elif is_dropped:
            status = "dropped_too_few_frames"

        if is_dropped:
            class_stats[cls_key]["dropped"] += 1
            dropped_video_ids.append(vid_id)
        else:
            class_stats[cls_key]["kept"] += 1
            total_valid_frames += valid_frames

        per_video_stats.append(
            {
                "video_id": vid_id,
                "source_filename": Path(rec.path).name,
                "label": cls_key,
                "group_id": rec.effective_group_id(),
                "frames_sampled": frames_sampled,
                "valid_frames": valid_frames,
                "frames_skipped_no_face": frames_skipped,
                "multi_face_frames": len(multi_face_indices),
                "multi_face_frame_indices": multi_face_indices,
                "dropped": is_dropped,
                "status": status,
            }
        )

    total_multi = sum(int(entry["multi_face_frames"]) for entry in per_video_stats)
    videos_multi = sum(1 for entry in per_video_stats if int(entry["multi_face_frames"]) > 0)

    return {
        "num_frames_sampled_per_video": num_frames,
        "min_valid_frames": min_valid_frames,
        "total_videos": len(manifest_records),
        "total_frames_skipped_no_face": total_frames_skipped,
        "no_face_video_count": len(no_face_video_ids),
        "no_face_video_ids": no_face_video_ids,
        "dropped_video_count": len(dropped_video_ids),
        "dropped_video_ids": dropped_video_ids,
        "surviving_real_videos": class_stats["real"]["kept"],
        "surviving_fake_videos": class_stats["fake"]["kept"],
        "total_cached_frames": total_valid_frames,
        "total_multi_face_frames": total_multi,
        "videos_with_multi_face_frames": videos_multi,
        "per_class": class_stats,
        "per_video_stats": per_video_stats,
    }


def write_phase1_face_stats(
    preprocess_summary: dict[str, Any],
    output_path: str | Path = config.RESULTS_DIR / "phase1_face_stats.json",
    *,
    extra_metadata: dict[str, Any] | None = None,
) -> Path:
    """Write per-video valid frame and multi-face frame counts to results/phase1_face_stats.json."""
    per_video = list(preprocess_summary.get("per_video_stats", []))
    multi_known = [
        entry.get("multi_face_frames")
        for entry in per_video
        if entry.get("multi_face_frames") is not None
    ]
    all_measured = bool(per_video) and len(multi_known) == len(per_video)

    payload: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "total_videos": len(per_video),
        "surviving_real_videos": int(preprocess_summary.get("surviving_real_videos", 0)),
        "surviving_fake_videos": int(preprocess_summary.get("surviving_fake_videos", 0)),
        "no_face_video_count": int(preprocess_summary.get("no_face_video_count", 0)),
        "no_face_video_ids": list(preprocess_summary.get("no_face_video_ids", [])),
        "dropped_video_count": int(preprocess_summary.get("dropped_video_count", 0)),
        "dropped_video_ids": list(preprocess_summary.get("dropped_video_ids", [])),
        "total_frames_skipped_no_face": int(preprocess_summary.get("total_frames_skipped_no_face", 0)),
        "total_multi_face_frames": sum(int(v) for v in multi_known) if all_measured else None,
        "videos_with_multi_face_frames": (
            sum(1 for v in multi_known if int(v) > 0) if all_measured else None
        ),
        "multi_face_counts_complete": all_measured,
        "videos": per_video,
    }
    if extra_metadata:
        payload["metadata"] = dict(extra_metadata)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Video uniform keyframe sampling and 299x299 MTCNN face alignment.")
    parser.add_argument("--manifest", type=Path, default=None, help="Input video manifest CSV to preprocess and cache")
    parser.add_argument("--data-root", type=Path, default=None, help="Optional root for relative paths in manifest")
    parser.add_argument("--cache-root", type=Path, default=config.DATA_DIR / "cache", help="Cache directory root")
    parser.add_argument("--output-manifest", type=Path, default=None, help="Output frame-level manifest CSV")
    parser.add_argument("--min-valid-frames", type=int, default=MIN_VALID_FRAMES_DEFAULT)
    parser.add_argument("--max-drop-rate", type=float, default=MAX_CLASS_DROP_RATE_DEFAULT)
    parser.add_argument("--video-dir", type=Path, default=None, help="Directory containing videos")
    parser.add_argument("--subset", type=int, default=20, help="Maximum number of videos to process")
    parser.add_argument("--num-frames", type=int, default=16, help="Uniform frames to sample per video")
    parser.add_argument("--device", type=str, default=config.DEVICE, help="Execution device (cpu or cuda)")
    parser.add_argument("--target-size", type=int, default=299, help="Aligned face crop size (default 299)")
    parser.add_argument("--faces-dir", type=Path, default=config.FACES_DIR, help="Destination directory for cached face crops")
    parser.add_argument("--demo-dir", type=Path, default=config.DEMO_DIR / "crops", help="Destination for demo sample crops")
    parser.add_argument("--no-spectral", action="store_true", help="Skip caching 2D-FFT spectral maps")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing cached frames and spectral maps")
    args = parser.parse_args(argv)

    if args.manifest is not None:
        manifest_records = load_manifest(args.manifest)
        _, summary = preprocess_manifest_cache(
            manifest_records,
            cache_root=args.cache_root,
            data_root=args.data_root,
            num_frames=args.num_frames,
            target_size=args.target_size,
            device=args.device,
            min_valid_frames=args.min_valid_frames,
            max_class_drop_rate=args.max_drop_rate,
            overwrite=args.overwrite,
            output_manifest_path=args.output_manifest,
        )
        print(json.dumps(summary, indent=2))
        return 0

    videos = discover_or_create_videos(args.video_dir, subset=args.subset)
    summary = run_preprocessing_pipeline(
        video_paths=videos,
        output_faces_dir=args.faces_dir,
        demo_crops_dir=args.demo_dir,
        subset=args.subset,
        num_frames=args.num_frames,
        device=args.device,
        target_size=args.target_size,
        cache_spectral=not args.no_spectral,
        overwrite=args.overwrite,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
