"""Phase 4 tests: FF++ c23-only training guard, 500+ video cross-dataset eval, robustness curves, and 95% AUC CIs."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from datasets.ingest import ManifestRecord
from models import create_detector_model
from training.generalization import (
    assert_ffpp_c23_only_train_split,
    build_dfdc_manifest,
    build_ffpp_c40_manifest,
    run_generalization_benchmark,
    validate_target_dataset_counts,
)
from training.metrics import bootstrap_auc_ci
from training.robustness import (
    FixedGaussianBlur,
    FixedJpegCompression,
    run_robustness_curves,
)


def _make_target_records(
    img_real: Path,
    img_fake: Path,
    dataset_name: str,
    n_per_class: int,
    prefix: str,
) -> list[ManifestRecord]:
    records: list[ManifestRecord] = []
    for i in range(n_per_class):
        records.append(
            ManifestRecord(
                path=str(img_real),
                label=0,
                label_name="real",
                identity_id=f"{prefix}_real_id_{i:04d}",
                target_identity_id="",
                dataset=dataset_name,
                manipulation="original",
                compression="c40" if "c40" in dataset_name else "c23",
                source="test",
                license="test",
                video_id=f"{prefix}_real_vid_{i:04d}",
                group_id=f"{prefix}_real_grp_{i:04d}",
                frame_index=0,
            )
        )
        records.append(
            ManifestRecord(
                path=str(img_fake),
                label=1,
                label_name="fake",
                identity_id=f"{prefix}_fake_id_{i:04d}",
                target_identity_id="",
                dataset=dataset_name,
                manipulation="Deepfakes",
                compression="c40" if "c40" in dataset_name else "c23",
                source="test",
                license="test",
                video_id=f"{prefix}_fake_vid_{i:04d}",
                group_id=f"{prefix}_fake_grp_{i:04d}",
                frame_index=0,
            )
        )
    return records


class Phase4GeneralizationAndRobustnessTests(unittest.TestCase):
    def test_bootstrap_auc_ci_bounds_and_determinism(self) -> None:
        probs = [0.1, 0.2, 0.35, 0.4, 0.6, 0.75, 0.85, 0.95] * 10
        labels = [0, 0, 0, 0, 1, 1, 1, 1] * 10
        auc1, low1, high1 = bootstrap_auc_ci(probs, labels, n_bootstrap=200, seed=42)
        auc2, low2, high2 = bootstrap_auc_ci(probs, labels, n_bootstrap=200, seed=42)
        self.assertEqual((auc1, low1, high1), (auc2, low2, high2))
        self.assertGreaterEqual(low1, 0.0)
        self.assertLessEqual(low1, auc1)
        self.assertLessEqual(auc1, high1)
        self.assertLessEqual(high1, 1.0)

    def test_ffpp_c23_only_train_guard(self) -> None:
        valid_train = [
            ManifestRecord(
                path="a.png",
                label=0,
                label_name="real",
                identity_id="ffpp_000",
                target_identity_id="",
                dataset="FF++_c23",
                manipulation="original",
                compression="c23",
                source="FaceForensics++",
                license="test",
                video_id="v0",
                group_id="ffpp_000",
            )
        ]
        assert_ffpp_c23_only_train_split(valid_train)

        invalid_train = [
            ManifestRecord(
                path="b.png",
                label=1,
                label_name="fake",
                identity_id="celeb_000",
                target_identity_id="",
                dataset="Celeb-DF-v2",
                manipulation="Celeb-synthesis",
                compression="c23",
                source="Celeb-DF-v2",
                license="test",
                video_id="v1",
                group_id="celeb_000",
            )
        ]
        with self.assertRaises(ValueError):
            assert_ffpp_c23_only_train_split(invalid_train)

    def test_ffpp_c40_and_dfdc_manifest_discovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ffpp_c40 = root / "ffpp"
            orig = ffpp_c40 / "original_sequences" / "youtube" / "c40" / "videos"
            orig.mkdir(parents=True)
            (orig / "000.mp4").write_bytes(b"v")
            for manip in ("Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"):
                m_dir = ffpp_c40 / "manipulated_sequences" / manip / "c40" / "videos"
                m_dir.mkdir(parents=True)
                (m_dir / "000_001.mp4").write_bytes(b"v")
            c40_recs = build_ffpp_c40_manifest(ffpp_c40)
            self.assertEqual(len(c40_recs), 5)
            self.assertTrue(all(r.compression == "c40" for r in c40_recs))

            dfdc_dir = root / "dfdc"
            dfdc_dir.mkdir(parents=True)
            (dfdc_dir / "clip_a.mp4").write_bytes(b"v")
            (dfdc_dir / "clip_b.mp4").write_bytes(b"v")
            (dfdc_dir / "metadata.json").write_text(
                json.dumps({
                    "clip_a.mp4": {"label": "REAL", "original": None},
                    "clip_b.mp4": {"label": "FAKE", "original": "clip_a.mp4"},
                }),
                encoding="utf-8",
            )
            dfdc_recs = build_dfdc_manifest(dfdc_dir)
            self.assertEqual(len(dfdc_recs), 2)
            self.assertEqual(sum(r.label for r in dfdc_recs), 1)

    def test_target_validation_fails_below_500_videos_per_class_and_detects_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_r = root / "real.png"
            img_f = root / "fake.png"
            Image.new("RGB", (64, 64), (20, 20, 20)).save(img_r)
            Image.new("RGB", (64, 64), (220, 220, 220)).save(img_f)

            train = _make_target_records(img_r, img_f, "FF++_c23", 10, "ffpp_train")
            too_small = {
                "FF++ c40": _make_target_records(img_r, img_f, "FF++ c40", 50, "c40"),
                "Celeb-DF-v2": _make_target_records(img_r, img_f, "Celeb-DF-v2", 500, "celeb"),
                "DFDC": _make_target_records(img_r, img_f, "DFDC", 500, "dfdc"),
            }
            with self.assertRaises(ValueError):
                validate_target_dataset_counts(too_small, train, min_videos_per_class=500)

            leaking_target = {
                "FF++ c40": [train[0]] + _make_target_records(img_r, img_f, "FF++ c40", 500, "c40"),
            }
            with self.assertRaises(AssertionError):
                validate_target_dataset_counts(leaking_target, train, min_videos_per_class=500)

    def test_generalization_benchmark_with_500_videos_per_class_and_robustness_curves(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_r = root / "real.png"
            img_f = root / "fake.png"
            arr_r = np.full((64, 64, 3), 35, dtype=np.uint8)
            arr_f = np.full((64, 64, 3), 215, dtype=np.uint8)
            Image.fromarray(arr_r).save(img_r)
            Image.fromarray(arr_f).save(img_f)

            train = _make_target_records(img_r, img_f, "FF++_c23", 10, "ffpp_train")
            targets = {
                "FF++ c40": _make_target_records(img_r, img_f, "FF++ c40", 500, "c40"),
                "Celeb-DF-v2": _make_target_records(img_r, img_f, "Celeb-DF-v2", 500, "celeb"),
                "DFDC": _make_target_records(img_r, img_f, "DFDC", 500, "dfdc"),
            }

            models = {
                "xception": create_detector_model("xception", pretrained=False),
                "xception_fft": create_detector_model("xception_fft", pretrained=False),
            }

            gen_payload = run_generalization_benchmark(
                train,
                targets,
                models,
                results_dir=root / "results",
                device="cpu",
                batch_size=256,
                image_size=64,
                min_videos_per_class=500,
                n_bootstrap=100,
                seed=42,
            )

            self.assertTrue((root / "results" / "generalization.csv").is_file())
            self.assertTrue((root / "results" / "generalization.json").is_file())
            with (root / "results" / "generalization.csv").open(newline="", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 6)
            for row in rows:
                self.assertEqual(int(row["videos_real"]), 500)
                self.assertEqual(int(row["videos_fake"]), 500)
                self.assertEqual(int(row["videos_total"]), 1000)
                self.assertLessEqual(float(row["auc_ci_low"]), float(row["auc"]))
                self.assertLessEqual(float(row["auc"]), float(row["auc_ci_high"]))
                self.assertTrue(Path(row["predictions_csv"]).is_file())

            self.assertIn("sample_counts", gen_payload)

            pert_jpeg = FixedJpegCompression(50)(Image.open(img_r))
            pert_blur = FixedGaussianBlur(1.5)(Image.open(img_r))
            self.assertEqual(pert_jpeg.size, (64, 64))
            self.assertEqual(pert_blur.size, (64, 64))

            rob_records = _make_target_records(img_r, img_f, "FF++_c23", 12, "rob")
            rob_payload = run_robustness_curves(
                rob_records,
                models,
                jpeg_qualities=(95, 60, 30),
                blur_sigmas=(0.0, 1.5, 3.0),
                results_dir=root / "results",
                device="cpu",
                batch_size=24,
                image_size=64,
                n_bootstrap=100,
                seed=42,
            )
            self.assertTrue((root / "results" / "robustness_curves.csv").is_file())
            self.assertTrue((root / "results" / "robustness_curves.json").is_file())
            self.assertTrue((root / "results" / "robustness_jpeg.png").is_file())
            self.assertTrue((root / "results" / "robustness_blur.png").is_file())
            self.assertEqual(len(rob_payload["results"]), 12)


if __name__ == "__main__":
    unittest.main()
