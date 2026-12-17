"""Phase 9: Comprehensive test suite for cross-dataset generalization.

Verifies:
1. Strict data split hygiene: asserts ZERO target-dataset identity IDs appear in train split.
2. Assert target dataset names do NOT appear in the train split (no target-domain training).
3. ECE (Expected Calibration Error) and reliability bin calculation accuracy and range.
4. Model loading contract for Baseline, Fusion, and Hybrid architectures.
5. Evaluation execution contract across all target domains.
6. Verification of generated artifacts: results/cross_dataset.csv, results/cross_dataset.png,
   and results/reliability_diagram.png.
"""

from __future__ import annotations

import csv
from pathlib import Path
import tempfile
import unittest

from PIL import Image
import torch

import config
from datasets.ingest import ManifestRecord, load_manifest
from training.cross_dataset import (
    ALL_EVAL_DATASETS,
    TARGET_DATASETS,
    calculate_ece,
    compute_calibration_bins,
    ensure_cross_datasets,
    evaluate_model_on_records,
    load_all_models,
    render_cross_dataset_bar_chart,
    render_reliability_diagram,
    run_cross_dataset_evaluation,
)


class Phase9CrossDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp_dir = tempfile.TemporaryDirectory()
        cls.benchmarks = ensure_cross_datasets(data_dir=Path(cls._tmp_dir.name), seed=42)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp_dir.cleanup()

    def test_no_target_dataset_ids_in_train_split(self) -> None:
        """CRITICAL: Assert zero target-dataset identity IDs exist in the train split."""
        train_csv = config.SPLITS_DIR / "train.csv"
        if not train_csv.is_file():
            self.skipTest("Real splits/train.csv not yet generated (synthetic splits quarantined)")

        train_records = load_manifest(train_csv)
        self.assertGreater(len(train_records), 0, "Train split must not be empty")

        train_identities: set[str] = set()
        train_datasets: set[str] = set()
        for r in train_records:
            train_identities.update(r.involved_identities())
            train_datasets.add(r.dataset)

        # Check each target evaluation dataset
        for target_name in TARGET_DATASETS:
            self.assertIn(target_name, self.benchmarks, f"Missing benchmark: {target_name}")
            target_records = self.benchmarks[target_name]
            self.assertGreater(len(target_records), 0, f"Benchmark {target_name} must have records")

            target_identities: set[str] = set()
            for tr in target_records:
                target_identities.update(tr.involved_identities())

            # 1. Assert zero identity overlap between train split and target dataset
            intersection = train_identities.intersection(target_identities)
            self.assertEqual(
                len(intersection),
                0,
                f"Data leakage detected! Target dataset '{target_name}' identities found in train split: {intersection}",
            )

            # 2. Assert target dataset name never appears in train split
            self.assertNotIn(
                target_name,
                train_datasets,
                f"Target dataset '{target_name}' must not be trained on! Found in train split datasets.",
            )

    def test_ece_calculation_range_and_correctness(self) -> None:
        """Verify ECE is bounded in [0, 1] and correctly measures calibration."""
        # Empty case
        self.assertEqual(calculate_ece([], []), 0.0)

        # Perfect calibration case: predictions 0.1 on label 0, 0.9 on label 1
        probs_good = [0.1] * 10 + [0.9] * 10
        labels_good = [0] * 10 + [1] * 10
        ece_good = calculate_ece(probs_good, labels_good, n_bins=10)
        self.assertGreaterEqual(ece_good, 0.0)
        self.assertLessEqual(ece_good, 0.15)

        # Severely miscalibrated case: predicts 0.99 for all 0s and 0.01 for all 1s
        probs_bad = [0.99] * 10 + [0.01] * 10
        labels_bad = [0] * 10 + [1] * 10
        ece_bad = calculate_ece(probs_bad, labels_bad, n_bins=10)
        self.assertGreaterEqual(ece_bad, 0.8)
        self.assertLessEqual(ece_bad, 1.0)

    def test_reliability_bins_structure(self) -> None:
        """Verify calibration bins partition [0, 1] into 10 bins and cover all samples."""
        probs = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95]
        labels = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
        bins = compute_calibration_bins(probs, labels, n_bins=10)
        self.assertEqual(len(bins), 10)

        total_samples = sum(b["count"] for b in bins)
        self.assertEqual(total_samples, len(probs))

        for b in bins:
            self.assertIn("lower", b)
            self.assertIn("upper", b)
            self.assertIn("mean_confidence", b)
            self.assertIn("accuracy", b)
            self.assertGreaterEqual(b["mean_confidence"], 0.0)
            self.assertLessEqual(b["mean_confidence"], 1.0)
            self.assertGreaterEqual(b["accuracy"], 0.0)
            self.assertLessEqual(b["accuracy"], 1.0)

    def test_all_models_load_successfully(self) -> None:
        """Verify baseline, fusion, and hybrid models load properly."""
        models = load_all_models(device="cpu")
        self.assertIn("baseline", models)
        self.assertIn("fusion", models)
        self.assertIn("hybrid", models)

        for name, m in models.items():
            self.assertIsInstance(m, torch.nn.Module, f"{name} is not a nn.Module")
            self.assertFalse(m.training, f"{name} should be in eval mode")

    def test_evaluate_model_on_records_contract(self) -> None:
        """Verify evaluate_model_on_records produces all contract fields."""
        models = load_all_models(device="cpu")
        c40_records = self.benchmarks["FF++ c40"][:4]

        # Evaluate baseline
        res_base = evaluate_model_on_records(
            model=models["baseline"],
            records=c40_records,
            model_type="baseline",
            device="cpu",
        )
        for key in ("accuracy", "auc", "eer", "f1", "ece", "brier_score", "samples"):
            self.assertIn(key, res_base)
            self.assertTrue(isinstance(res_base[key], (int, float)))

        # Evaluate hybrid
        res_hybrid = evaluate_model_on_records(
            model=models["hybrid"],
            records=c40_records,
            model_type="hybrid",
            device="cpu",
            seq_len=4,
        )
        self.assertIn("accuracy", res_hybrid)
        # SequenceDataset forms label-consistent sequences (1 real window + 1 fake window = 2)
        self.assertGreater(res_hybrid["samples"], 0)
        self.assertLessEqual(res_hybrid["samples"], len(c40_records))

    def test_cross_dataset_csv_and_visualizations_exist(self) -> None:
        """Verify results/cross_dataset.csv and visualization PNG files exist and are valid."""
        csv_path = Path("results/cross_dataset.csv")
        if not csv_path.is_file():
            self.skipTest("Real results/cross_dataset.csv not yet generated (synthetic results quarantined)")

        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        self.assertGreater(len(rows), 0, "results/cross_dataset.csv must not be empty")

        # Verify all 3 models are present
        models_in_csv = {r["model"] for r in rows}
        self.assertEqual(models_in_csv, {"baseline", "fusion", "hybrid"})

        # Verify all target datasets are evaluated
        datasets_in_csv = {r["eval_dataset"] for r in rows}
        for ds in TARGET_DATASETS:
            self.assertIn(ds, datasets_in_csv)

        # Verify bar chart
        chart_path = Path("results/cross_dataset.png")
        self.assertTrue(chart_path.is_file(), "results/cross_dataset.png must exist")
        with Image.open(chart_path) as im:
            self.assertGreater(im.width, 500)
            self.assertGreater(im.height, 400)

        # Verify reliability diagram
        diag_path = Path("results/reliability_diagram.png")
        self.assertTrue(diag_path.is_file(), "results/reliability_diagram.png must exist")
        with Image.open(diag_path) as im:
            self.assertGreater(im.width, 500)
            self.assertGreater(im.height, 400)


if __name__ == "__main__":
    unittest.main()
