"""Phase 3 tests: controlled single-change ablations across 3 seeds with mean and std reporting."""

from __future__ import annotations

import json
from pathlib import Path
import statistics
import tempfile
import unittest

import torch

from models import ABLATION_MODEL_REGISTRY, create_detector_model
from tests.test_phase2_baselines import _create_separable_video_splits
from training.ablation import (
    ABLATION_SPECS,
    run_all_ablations,
    summarize_paired_deltas,
    summarize_scalar_runs,
)


class Phase3AblationTests(unittest.TestCase):
    def test_ablation_model_variants_contract(self) -> None:
        self.assertEqual(
            set(ABLATION_MODEL_REGISTRY.keys()),
            {"xception_late_fusion", "hybrid_no_bilstm", "hybrid_mean_pool"},
        )

        late_model = create_detector_model("xception_late_fusion", pretrained=False)
        late_model.eval()
        with torch.inference_mode():
            late_logits = late_model(torch.randn(2, 4, 64, 64))
        self.assertEqual(late_logits.shape, (2,))
        self.assertTrue(torch.isfinite(late_logits).all())

        no_bilstm = create_detector_model("hybrid_no_bilstm", pretrained=False)
        self.assertIsNone(no_bilstm.bilstm)
        no_bilstm.eval()
        with torch.inference_mode():
            logits_nb, attn_nb = no_bilstm(torch.randn(2, 3, 4, 64, 64))
        self.assertEqual(logits_nb.shape, (2, 1))
        self.assertEqual(attn_nb.shape, (2, 3))
        self.assertTrue(torch.allclose(attn_nb.sum(dim=1), torch.ones(2), atol=1e-5))

        mean_pool = create_detector_model("hybrid_mean_pool", pretrained=False)
        self.assertIsNone(mean_pool.attention_pool)
        mean_pool.eval()
        with torch.inference_mode():
            logits_mp, attn_mp = mean_pool(torch.randn(2, 4, 4, 64, 64))
        self.assertEqual(logits_mp.shape, (2, 1))
        self.assertTrue(torch.allclose(attn_mp, torch.full((2, 4), 0.25), atol=1e-6))

    def test_mean_and_std_aggregation_math(self) -> None:
        runs = [{"auc": 0.70, "accuracy": 0.60}, {"auc": 0.80, "accuracy": 0.70}, {"auc": 0.90, "accuracy": 0.80}]
        summary = summarize_scalar_runs(runs, keys=("auc", "accuracy"))
        self.assertAlmostEqual(summary["auc"]["mean"], 0.8, places=4)
        self.assertAlmostEqual(summary["auc"]["std"], round(statistics.stdev([0.7, 0.8, 0.9]), 4), places=4)

        treat = [{"auc": 0.75, "accuracy": 0.65}, {"auc": 0.85, "accuracy": 0.75}, {"auc": 0.95, "accuracy": 0.85}]
        deltas = summarize_paired_deltas(runs, treat, keys=("auc", "accuracy"))
        self.assertAlmostEqual(deltas["auc"]["mean"], 0.05, places=4)
        self.assertAlmostEqual(deltas["auc"]["std"], 0.0, places=4)

    def test_all_four_controlled_ablations_run_3_seeds_and_save_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            splits = _create_separable_video_splits(
                root / "data",
                num_videos_per_split=4,
                frames_per_video=2,
                image_size=64,
                separable=True,
            )
            summary = run_all_ablations(
                splits,
                ablations=tuple(ABLATION_SPECS.keys()),
                seeds=(42, 101, 202),
                epochs=3,
                batch_size=4,
                lr=5e-4,
                weight_decay=1e-5,
                device="cpu",
                image_size=64,
                seq_len=2,
                pretrained=False,
                weights_dir=root / "weights",
                results_dir=root / "results",
                enforce_sanity_gate=True,
            )

            self.assertEqual(summary["seeds"], [42, 101, 202])
            self.assertTrue((root / "results" / "ablation_summary.json").is_file())

            for name, spec in ABLATION_SPECS.items():
                out_file = root / "results" / f"ablation_{name}.json"
                self.assertTrue(out_file.is_file(), f"Missing {out_file}")
                data = json.loads(out_file.read_text(encoding="utf-8"))
                self.assertEqual(data["seeds"], [42, 101, 202])
                self.assertIn("delta_treatment_minus_baseline", data)
                self.assertIn("auc", data["delta_treatment_minus_baseline"]["video"])

                for variant_name in (spec.baseline_model, spec.treatment_model):
                    variant = data["variants"][variant_name]
                    self.assertEqual(len(variant["runs"]), 3)
                    for metric in ("accuracy", "precision", "recall", "f1", "auc", "eer", "ece", "loss"):
                        self.assertIn("mean", variant["video_summary"][metric])
                        self.assertIn("std", variant["video_summary"][metric])
                    for run in variant["runs"]:
                        self.assertEqual(len(run["checkpoint_sha256"]), 64)
                        self.assertTrue(Path(run["predictions_csv"]["test"]).is_file())


if __name__ == "__main__":
    unittest.main()
