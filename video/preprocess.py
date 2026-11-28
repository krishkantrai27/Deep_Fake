"""Video preprocessing CLI and pipeline: uniform keyframe sampling, MTCNN face detection,

5-landmark similarity alignment to 299x299, and crop caching to data/faces/.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys
from typing import Any, Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw

import config
from image.face_aligner import extract_and_align_largest_face
from video.frame_extractor import sample_uniform_frames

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
    """Helper to generate synthetic test videos with detectable faces or non-faces."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
    rng = np.random.default_rng(seed)

    for i in range(num_frames):
        img = Image.new("RGB", (width, height), (220, 220, 225))
        draw = ImageDraw.Draw(img)

        if has_face:
            # Slight head wobble for temporal realism
            dx = int(np.sin(i / 2.0) * 8.0)
            dy = int(np.cos(i / 2.0) * 5.0)

            # Face oval
            draw.ellipse([80 + dx, 60 + dy, 240 + dx, 260 + dy], fill=(230, 190, 160))
            # Eyes
            draw.ellipse([115 + dx, 120 + dy, 145 + dx, 140 + dy], fill=(255, 255, 255), outline=(0, 0, 0))
            draw.ellipse([125 + dx, 125 + dy, 135 + dx, 135 + dy], fill=(50, 30, 20))
            draw.ellipse([175 + dx, 120 + dy, 205 + dx, 140 + dy], fill=(255, 255, 255), outline=(0, 0, 0))
            draw.ellipse([185 + dx, 125 + dy, 195 + dx, 135 + dy], fill=(50, 30, 20))
            # Nose
            draw.polygon([(160 + dx, 150 + dy), (150 + dx, 190 + dy), (170 + dx, 190 + dy)], fill=(210, 160, 130))
            # Mouth
            draw.chord([130 + dx, 200 + dy, 190 + dx, 230 + dy], start=0, end=180, fill=(180, 70, 70))
        else:
            # Noise / background with no face
            noise = rng.integers(0, 255, (width, height, 3), dtype=np.uint8)
            img = Image.fromarray(noise)

        frame_bgr = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
        writer.write(frame_bgr)

    writer.release()
    return out_path


def process_single_video(
    video_path: Path,
    output_faces_dir: Path,
    num_frames: int = 16,
    device: str = "cpu",
    target_size: int = 299,
) -> dict[str, Any]:
    """Process a single video: uniform frame sampling, MTCNN detect, alignment to 299x299, and caching.

    Never crashes on corrupt, empty, or face-less videos; logs warnings and records stats.
    """
    video_name = video_path.stem
    result: dict[str, Any] = {
        "video_path": str(video_path),
        "video_name": video_name,
        "frames_sampled": 0,
        "faces_aligned": 0,
        "crop_paths": [],
        "status": "failed",
    }

    try:
        frames = sample_uniform_frames(video_path, num_frames=num_frames)
    except Exception as exc:
        logger.warning(f"Error sampling frames from corrupt/unsupported video {video_path}: {exc}")
        return result

    result["frames_sampled"] = len(frames)
    if not frames:
        logger.warning(f"No usable frames decoded from video {video_path}; skipping.")
        return result

    video_crop_dir = output_faces_dir / video_name
    video_crop_dir.mkdir(parents=True, exist_ok=True)

    aligned_crops = []
    for frame_info in frames:
        idx = frame_info["frame_index"]
        image = frame_info["image"]
        aligned_face, meta = extract_and_align_largest_face(
            image=image,
            device=device,
            target_size=target_size,
            source_info=f"{video_name} (frame {idx})",
        )
        if aligned_face is not None:
            crop_filename = f"frame_{idx:05d}_face.png"
            crop_path = video_crop_dir / crop_filename
            aligned_face.save(crop_path, format="PNG")
            aligned_crops.append(crop_path)

    result["faces_aligned"] = len(aligned_crops)
    result["crop_paths"] = [str(p) for p in aligned_crops]
    result["status"] = "success" if aligned_crops else "no_faces_detected"
    return result


def run_preprocessing_pipeline(
    video_paths: Sequence[Path],
    output_faces_dir: Path = config.FACES_DIR,
    demo_crops_dir: Path = config.DEMO_DIR / "crops",
    subset: int = 20,
    num_frames: int = config.NUM_FRAMES,
    device: str = config.DEVICE,
    target_size: int = config.IMAGE_SIZE,
) -> dict[str, Any]:
    """Batch preprocess video collection with crop caching and demo crop exports."""
    output_faces_dir.mkdir(parents=True, exist_ok=True)
    demo_crops_dir.mkdir(parents=True, exist_ok=True)

    selected_paths = list(video_paths)[:subset]
    results = []
    all_saved_crops: list[Path] = []

    for v_path in selected_paths:
        res = process_single_video(
            video_path=v_path,
            output_faces_dir=output_faces_dir,
            num_frames=num_frames,
            device=device,
            target_size=target_size,
        )
        results.append(res)
        all_saved_crops.extend([Path(p) for p in res["crop_paths"]])

    # Save 8 sample crops to demo/crops/
    demo_crops_saved: list[str] = []
    for i, crop_p in enumerate(all_saved_crops[:8]):
        target_demo_p = demo_crops_dir / f"crop_{i + 1:02d}.png"
        try:
            with Image.open(crop_p) as c_img:
                c_img.save(target_demo_p, format="PNG")
            demo_crops_saved.append(str(target_demo_p))
        except Exception as exc:
            logger.warning(f"Could not copy sample crop to demo folder: {exc}")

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
        "demo_crops_saved": len(demo_crops_saved),
        "demo_crops_paths": demo_crops_saved,
        "output_faces_dir": str(output_faces_dir),
    }

    logger.info(
        f"Preprocessing summary: {videos_with_crops}/{total_videos} videos yielded crops "
        f"({success_rate:.1f}%). {summary['total_faces_aligned']} total faces aligned to {target_size}x{target_size}."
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

    # If no videos found in repository, generate sample videos so pipeline works out of the box
    if not candidate_paths:
        sample_dir = config.DATA_DIR / "sample_videos"
        sample_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"No existing video files found; creating {subset} sample face videos in {sample_dir}.")
        for i in range(subset):
            # 95%+ have faces, 1 has no face to verify skip behavior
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


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Video uniform keyframe sampling and 299x299 MTCNN face alignment.")
    parser.add_argument("--video-dir", type=Path, default=None, help="Directory containing videos")
    parser.add_argument("--subset", type=int, default=20, help="Maximum number of videos to process")
    parser.add_argument("--num-frames", type=int, default=config.NUM_FRAMES, help="Uniform frames to sample per video")
    parser.add_argument("--device", type=str, default=config.DEVICE, help="Execution device (cpu or cuda)")
    parser.add_argument("--target-size", type=int, default=config.IMAGE_SIZE, help="Aligned face crop size (default 299)")
    parser.add_argument("--faces-dir", type=Path, default=config.FACES_DIR, help="Destination directory for cached face crops")
    parser.add_argument("--demo-dir", type=Path, default=config.DEMO_DIR / "crops", help="Destination for demo sample crops")
    args = parser.parse_args(argv)

    videos = discover_or_create_videos(args.video_dir, subset=args.subset)
    summary = run_preprocessing_pipeline(
        video_paths=videos,
        output_faces_dir=args.faces_dir,
        demo_crops_dir=args.demo_dir,
        subset=args.subset,
        num_frames=args.num_frames,
        device=args.device,
        target_size=args.target_size,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
