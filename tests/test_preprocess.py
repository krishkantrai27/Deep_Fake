"""Phase 3 tests: uniform keyframe sampling, MTCNN face detection, 5-landmark alignment to 299x299, and video preprocessing pipeline."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageDraw

from image.face_aligner import (
    align_face_5landmarks,
    extract_and_align_largest_face,
    get_reference_landmarks,
)
from image.face_detector import detect_faces_mtcnn, select_largest_face
from video.frame_extractor import sample_uniform_frames
from video.preprocess import create_synthetic_face_video, process_single_video, run_preprocessing_pipeline


def _make_synthetic_face_image(width: int = 320, height: int = 320, dx: int = 0, dy: int = 0) -> Image.Image:
    """Create a synthetic image with detectable facial features."""
    img = Image.new("RGB", (width, height), (220, 220, 225))
    draw = ImageDraw.Draw(img)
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
    return img


class FaceAlignmentAndPreprocessTests(unittest.TestCase):
    def test_reference_landmarks_scale(self) -> None:
        ref_299 = get_reference_landmarks(299)
        self.assertEqual(ref_299.shape, (5, 2))
        self.assertAlmostEqual(float(ref_299[0, 0]), 38.2946 * (299.0 / 112.0), places=3)

    def test_align_face_5landmarks_produces_exact_square_crop(self) -> None:
        img = _make_synthetic_face_image()
        landmarks = np.array([
            [130.0, 130.0],
            [190.0, 130.0],
            [160.0, 170.0],
            [140.0, 215.0],
            [180.0, 215.0],
        ], dtype=np.float32)
        aligned = align_face_5landmarks(img, landmarks=landmarks, target_size=299)
        self.assertEqual(aligned.size, (299, 299))
        self.assertEqual(aligned.mode, "RGB")

    def test_align_face_fallback_on_missing_landmarks(self) -> None:
        img = _make_synthetic_face_image()
        aligned = align_face_5landmarks(img, landmarks=None, box=[80, 60, 240, 260], target_size=299)
        self.assertEqual(aligned.size, (299, 299))

    def test_extract_and_align_largest_face_on_dummy_image(self) -> None:
        img = _make_synthetic_face_image()
        aligned, meta = extract_and_align_largest_face(img, target_size=299)
        self.assertIsNotNone(aligned)
        assert aligned is not None
        self.assertEqual(aligned.size, (299, 299))
        self.assertEqual(meta["status"], "face_aligned")
        self.assertGreaterEqual(meta["face_count"], 1)
        self.assertTrue(meta["has_landmarks"])

    def test_no_face_logs_warning_and_skips(self) -> None:
        noise = Image.fromarray(np.zeros((200, 200, 3), dtype=np.uint8))
        aligned, meta = extract_and_align_largest_face(noise, target_size=299)
        self.assertIsNone(aligned)
        self.assertEqual(meta["status"], "no_face_detected")

    def test_multiple_faces_selects_largest(self) -> None:
        # Create image with two faces: one large, one small
        composite = Image.new("RGB", (640, 360), (220, 220, 225))
        face_large = _make_synthetic_face_image(320, 320)
        face_small = _make_synthetic_face_image(320, 320).resize((100, 100))
        composite.paste(face_large, (0, 20))
        composite.paste(face_small, (350, 100))

        faces = detect_faces_mtcnn(composite)
        if len(faces) > 1:
            largest = select_largest_face(faces)
            self.assertIsNotNone(largest)
            assert largest is not None
            self.assertEqual(largest["area"], max(f["area"] for f in faces))

    def test_corrupt_video_handling_does_not_crash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_video = Path(tmp) / "corrupt.mp4"
            bad_video.write_bytes(b"not a valid video stream content")
            frames = sample_uniform_frames(bad_video, num_frames=8)
            self.assertEqual(frames, [])

            out_dir = Path(tmp) / "faces"
            res = process_single_video(bad_video, out_dir, num_frames=8)
            self.assertEqual(res["status"], "failed")
            self.assertEqual(res["faces_aligned"], 0)

    def test_two_video_smoke_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            video1 = create_synthetic_face_video(tmp_path / "video1.mp4", num_frames=6, has_face=True, seed=1)
            video2 = create_synthetic_face_video(tmp_path / "video2.mp4", num_frames=6, has_face=True, seed=2)

            faces_dir = tmp_path / "faces"
            demo_dir = tmp_path / "demo_crops"

            summary = run_preprocessing_pipeline(
                video_paths=[video1, video2],
                output_faces_dir=faces_dir,
                demo_crops_dir=demo_dir,
                subset=2,
                num_frames=4,
                device="cpu",
                target_size=299,
            )

            self.assertEqual(summary["total_videos_found"], 2)
            self.assertEqual(summary["videos_with_crops"], 2)
            self.assertEqual(summary["success_rate_percent"], 100.0)
            self.assertGreater(summary["total_faces_aligned"], 0)

            crops = list(faces_dir.rglob("*.png"))
            self.assertGreater(len(crops), 0)
            with Image.open(crops[0]) as sample_crop:
                self.assertEqual(sample_crop.size, (299, 299))

    def test_t16_uniform_sampling_and_spectral_disk_caching(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            video_path = create_synthetic_face_video(
                tmp_path / "sample_t16.mp4",
                num_frames=20,
                has_face=True,
                seed=7,
            )
            out_dir = tmp_path / "cache"
            first = process_single_video(
                video_path=video_path,
                output_faces_dir=out_dir,
                num_frames=16,
                device="cpu",
                target_size=299,
                video_id="ffpp_test_000",
                cache_spectral=True,
            )
            self.assertEqual(first["frames_sampled"], 16)
            self.assertEqual(first["faces_aligned"], 16)
            self.assertEqual(first["spectral_maps_cached"], 16)
            self.assertEqual(first["cache_hits"], 0)

            spec = np.load(first["spectral_paths"][0])
            self.assertEqual(spec.shape, (299, 299))
            self.assertEqual(spec.dtype, np.float32)
            self.assertGreaterEqual(float(spec.min()), 0.0)
            self.assertLessEqual(float(spec.max()), 1.0)

            second = process_single_video(
                video_path=video_path,
                output_faces_dir=out_dir,
                num_frames=16,
                device="cpu",
                target_size=299,
                video_id="ffpp_test_000",
                cache_spectral=True,
            )
            self.assertEqual(second["cache_hits"], 16)
            self.assertEqual(second["crop_paths"], first["crop_paths"])
            self.assertEqual(second["spectral_paths"], first["spectral_paths"])


if __name__ == "__main__":
    unittest.main()
