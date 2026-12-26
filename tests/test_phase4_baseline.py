"""Unit tests for Phase 4: Baseline Spatial CNN (models/, training/)."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from app.services.xception_detector import (
    IMAGE_SIZE,
    get_xception_detector,
    validate_checkpoint_contract,
)
from models.xception_model import BaselineSpatialCNN, create_baseline_model, create_model
from training.augmentation import (
    RandomJpegCompression,
    get_train_transforms,
    get_val_transforms,
)
from training.evaluation import evaluate_baseline
from training.losses import WeightedBCEWithLogitsLoss, compute_pos_weight, get_weighted_bce_loss
from training.metrics import (
    calculate_auc,
    calculate_eer,
    calculate_roc_curve,
    compute_all_metrics,
    plot_roc_curve,
    save_baseline_results,
)
from training.train_baseline import parse_args, train_baseline


class BaselineModelTests(unittest.TestCase):
    def test_baseline_model_output_shape_and_logits(self):
        model = create_baseline_model(pretrained=False)
        model.eval()
        dummy_input = torch.randn(2, 3, IMAGE_SIZE, IMAGE_SIZE)
        with torch.inference_mode():
            logits = model(dummy_input)
        self.assertEqual(logits.shape, torch.Size([2]))
        # Model returns unconstrained logits from Linear layer, no Sigmoid module
        self.assertFalse(any(isinstance(m, torch.nn.Sigmoid) for m in model.modules()))

    def test_raw_create_model_timm_contract(self):
        model = create_model(pretrained=False, num_classes=1)
        dummy_input = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)
        with torch.inference_mode():
            out = model(dummy_input)
        self.assertEqual(out.shape, torch.Size([1, 1]))


class AugmentationTests(unittest.TestCase):
    def test_random_jpeg_compression_preserves_rgb_mode(self):
        aug = RandomJpegCompression(quality_min=60, quality_max=95, p=1.0)
        img = Image.new("RGB", (64, 64), color=(128, 64, 32))
        compressed = aug(img)
        self.assertEqual(compressed.mode, "RGB")
        self.assertEqual(compressed.size, (64, 64))

    def test_train_transforms_output_tensor(self):
        transforms = get_train_transforms(image_size=IMAGE_SIZE)
        img = Image.new("RGB", (100, 100), color=(200, 100, 50))
        tensor = transforms(img)
        self.assertEqual(tensor.shape, torch.Size([3, IMAGE_SIZE, IMAGE_SIZE]))
        self.assertFalse(torch.isnan(tensor).any())

    def test_val_transforms_deterministic_resize(self):
        transforms = get_val_transforms(image_size=IMAGE_SIZE)
        img = Image.new("RGB", (50, 80), color=(10, 20, 30))
        tensor = transforms(img)
        self.assertEqual(tensor.shape, torch.Size([3, IMAGE_SIZE, IMAGE_SIZE]))


class LossTests(unittest.TestCase):
    def test_pos_weight_computation(self):
        labels = [0, 0, 0, 1]  # 3 reals, 1 fake
        self.assertAlmostEqual(compute_pos_weight(labels), 3.0)

        balanced = [0, 1, 0, 1]
        self.assertAlmostEqual(compute_pos_weight(balanced), 1.0)

    def test_weighted_bce_loss_forward(self):
        loss_fn = WeightedBCEWithLogitsLoss(pos_weight=2.0)
        logits = torch.tensor([0.5, -0.5])
        targets = torch.tensor([1.0, 0.0])
        loss = loss_fn(logits, targets)
        self.assertTrue(loss.item() > 0)
        self.assertFalse(torch.isnan(loss))


class MetricTests(unittest.TestCase):
    def test_auc_and_eer_perfect_separation(self):
        probs = [0.05, 0.10, 0.85, 0.95]
        labels = [0, 0, 1, 1]
        auc = calculate_auc(probs, labels)
        eer, thresh = calculate_eer(probs, labels)
        self.assertAlmostEqual(auc, 1.0)
        self.assertAlmostEqual(eer, 0.0)

    def test_per_manipulation_recall(self):
        probs = [0.1, 0.9, 0.2, 0.8, 0.85]
        labels = [0, 1, 0, 1, 1]
        manips = ["original", "Deepfakes", "original", "Face2Face", "Deepfakes"]
        metrics = compute_all_metrics(probs, labels, manipulations=manips, threshold=0.5)

        self.assertIn("per_manipulation_recall", metrics)
        # Deepfakes: 2 fakes, both scored >= 0.5 -> recall 1.0
        self.assertAlmostEqual(metrics["per_manipulation_recall"]["Deepfakes"], 1.0)
        # Face2Face: 1 fake, scored 0.8 -> recall 1.0
        self.assertAlmostEqual(metrics["per_manipulation_recall"]["Face2Face"], 1.0)
        self.assertEqual(metrics["accuracy"], 1.0)

    def test_roc_curve_png_generation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_png = Path(tmpdir) / "roc.png"
            fpr = [0.0, 0.1, 0.5, 1.0]
            tpr = [0.0, 0.8, 0.9, 1.0]
            plot_roc_curve(fpr, tpr, auc_score=0.92, eer_score=0.10, output_path=out_png)
            self.assertTrue(out_png.is_file())
            self.assertGreater(out_png.stat().st_size, 500)


class EndToEndBaselineTests(unittest.TestCase):
    def test_end_to_end_train_baseline_and_inference_compatibility(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            from tests.fixtures.dummy import create_dummy_dataset

            dummy_root, dummy_manifest = create_dummy_dataset(root / "fixture_data", num_identities=12, seed=42)
            checkpoint_path = root / "weights" / "baseline_xception.pth"
            sidecar_path = root / "weights" / "baseline_xception.json"
            results_path = root / "results" / "baseline.json"
            roc_path = root / "results" / "baseline_roc.png"
            splits_dir = root / "splits"

            args = parse_args([
                "--data-root", str(dummy_root),
                "--manifest", str(dummy_manifest),
                "--splits-dir", str(splits_dir),
                "--output", str(checkpoint_path),
                "--sidecar", str(sidecar_path),
                "--results-json", str(results_path),
                "--roc-png", str(roc_path),
                "--subset", "24",
                "--epochs", "1",
                "--batch-size", "8",
                "--device", "cpu",
                "--seed", "42",
            ])

            result = train_baseline(args)

            # 1. Output files exist
            self.assertTrue(checkpoint_path.is_file(), "Checkpoint was not created")
            self.assertTrue(sidecar_path.is_file(), "Sidecar JSON was not created")
            self.assertTrue(results_path.is_file(), "Results JSON was not created")
            self.assertTrue(roc_path.is_file(), "ROC PNG was not created")

            # 2. Results JSON content
            results_data = json.loads(results_path.read_text(encoding="utf-8"))
            self.assertIn("accuracy", results_data)
            self.assertIn("auc", results_data)
            self.assertIn("eer", results_data)
            self.assertIn("per_manipulation_recall", results_data)

            # 3. Checkpoint contract validation
            ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            validate_checkpoint_contract(ckpt)

            # 4. Sidecar JSON content
            sidecar_data = json.loads(sidecar_path.read_text(encoding="utf-8"))
            self.assertEqual(sidecar_data["architecture"], "timm:legacy_xception")
            self.assertEqual(sidecar_data["seed"], 42)
            self.assertIn("date", sidecar_data)
            self.assertIn("metrics", sidecar_data)

            # 5. Existing inference compatibility: load checkpoint via get_xception_detector
            detector = get_xception_detector(checkpoint_path)
            self.assertIsNotNone(detector, "get_xception_detector failed to load checkpoint")

            # Predict on a test image
            sample_img_path = root / "sample.png"
            Image.new("RGB", (299, 299), color=(120, 150, 180)).save(sample_img_path)
            pred = detector.predict(sample_img_path)
            self.assertIn("decision", pred)
            self.assertIn("deepfake_probability", pred)


if __name__ == "__main__":
    unittest.main()
