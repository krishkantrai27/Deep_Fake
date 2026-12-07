"""Phase 2 tests: 6 baseline/proposed models, video-level aggregation, reproducibility, and sanity gate."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest

from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from datasets.ingest import ManifestRecord
from datasets.sequence import SequenceDataset
from models import MODEL_REGISTRY, create_detector_model
from training.metrics import aggregate_frame_predictions_by_video, compute_all_metrics
from training.train_baselines import (
    ALL_BASELINE_MODELS,
    SanityGateError,
    is_chance_auc_within_tolerance,
    main as train_baselines_main,
    run_all_baselines,
    train_single_baseline,
)


def _create_separable_video_splits(
    root: Path,
    *,
    num_videos_per_split: int = 4,
    frames_per_video: int = 2,
    image_size: int = 64,
    separable: bool = True,
) -> dict[str, list[ManifestRecord]]:
    rng = np.random.default_rng(123)
    splits: dict[str, list[ManifestRecord]] = {"train": [], "val": [], "test": []}
    vid_counter = 0

    for split_name in ("train", "val", "test"):
        for cls_idx in range(num_videos_per_split):
            label = cls_idx % 2
            label_name = "fake" if label == 1 else "real"
            manip = "Deepfakes" if label == 1 else "original"
            ident = f"{split_name}_id_{vid_counter:03d}"
            video_id = f"{split_name}_vid_{vid_counter:03d}"
            vid_dir = root / split_name / video_id
            vid_dir.mkdir(parents=True, exist_ok=True)
            vid_counter += 1

            for f_idx in range(frames_per_video):
                if separable:
                    base = np.full((image_size, image_size, 3), 30 if label == 0 else 220, dtype=np.uint8)
                    if label == 1:
                        base[::2, ::2, :] = 60
                    noise = rng.integers(-10, 11, size=(image_size, image_size, 3))
                    arr = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
                else:
                    arr = np.full((image_size, image_size, 3), 128, dtype=np.uint8)

                frame_path = vid_dir / f"frame_{f_idx:05d}.png"
                Image.fromarray(arr, mode="RGB").save(frame_path)
                splits[split_name].append(
                    ManifestRecord(
                        path=str(frame_path),
                        label=label,
                        label_name=label_name,
                        identity_id=ident,
                        target_identity_id="",
                        dataset="synthetic_separable",
                        manipulation=manip,
                        compression="c23",
                        source="test",
                        license="test",
                        video_id=video_id,
                        group_id=ident,
                        frame_index=f_idx,
                    )
                )
    return splits


class Phase2BaselinesTests(unittest.TestCase):
    def test_all_six_models_instantiate_and_forward(self) -> None:
        self.assertEqual(tuple(MODEL_REGISTRY.keys()), ALL_BASELINE_MODELS)
        for name, spec in MODEL_REGISTRY.items():
            model = create_detector_model(name, pretrained=False)
            model.eval()
            if spec.is_temporal:
                x = torch.randn(2, 2, spec.input_channels, 64, 64)
                with torch.inference_mode():
                    out = model(x)
                self.assertIsInstance(out, tuple)
                logits, attn = out
                self.assertEqual(logits.shape, (2, 1))
                self.assertEqual(attn.shape, (2, 2))
            else:
                x = torch.randn(2, spec.input_channels, 64, 64)
                with torch.inference_mode():
                    logits = model(x)
                self.assertEqual(logits.shape, (2,))
                self.assertTrue(torch.isfinite(logits).all())

    def test_efficientnet_b4_fft_4th_channel_initialization(self) -> None:
        model = create_detector_model("efficientnet_b4_fft", pretrained=False)
        stem_conv = model.backbone.features[0][0]
        self.assertEqual(stem_conv.in_channels, 4)
        rgb_mean = stem_conv.weight[:, :3, :, :].mean(dim=1, keepdim=True)
        self.assertTrue(torch.allclose(stem_conv.weight[:, 3:4, :, :], rgb_mean, atol=1e-6))

    def test_sequence_dataset_groups_strictly_by_video_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            splits = _create_separable_video_splits(Path(tmp), num_videos_per_split=4, frames_per_video=3)
            ds = SequenceDataset(splits["train"], seq_len=4, is_train=False, image_size=64)
            self.assertEqual(len(ds), 4)
            seen_videos = set()
            for idx in range(len(ds)):
                _, _, meta = ds[idx]
                seen_videos.add(meta["video_id"])
            self.assertEqual(len(seen_videos), 4)

    def test_video_mean_aggregation_and_ece_metric(self) -> None:
        video_ids = ["v0", "v0", "v1", "v1"]
        frame_ids = ["0", "1", "0", "1"]
        probs = [0.1, 0.3, 0.7, 0.9]
        labels = [0, 0, 1, 1]
        manips = ["original", "original", "Deepfakes", "Deepfakes"]
        rows, video_metrics = aggregate_frame_predictions_by_video(
            video_ids, frame_ids, probs, labels, manipulations=manips
        )
        self.assertEqual(len(rows), 2)
        self.assertAlmostEqual(rows[0]["score"], 0.2, places=5)
        self.assertAlmostEqual(rows[1]["score"], 0.8, places=5)
        self.assertEqual(rows[0]["frame_ids"], "0;1")
        self.assertEqual(video_metrics["auc"], 1.0)
        self.assertEqual(video_metrics["accuracy"], 1.0)
        self.assertIn("ece", video_metrics)
        self.assertIn("confusion_matrix", video_metrics)

        frame_metrics = compute_all_metrics(probs, labels, manipulations=manips)
        self.assertIn("ece", frame_metrics)

    def test_sanity_gate_fails_loudly_on_uninformative_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            splits = _create_separable_video_splits(
                root / "data",
                num_videos_per_split=4,
                frames_per_video=2,
                image_size=64,
                separable=False,
            )
            with self.assertRaises(SanityGateError):
                train_single_baseline(
                    "xception",
                    splits,
                    epochs=2,
                    batch_size=4,
                    lr=1e-4,
                    seed=42,
                    device="cpu",
                    image_size=64,
                    weights_dir=root / "weights",
                    results_dir=root / "results",
                    enforce_sanity_gate=True,
                )

    def test_all_six_models_pass_sanity_gate_and_log_artifacts_on_separable_data(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            splits = _create_separable_video_splits(
                root / "data",
                num_videos_per_split=6,
                frames_per_video=2,
                image_size=64,
                separable=True,
            )
            comparison = run_all_baselines(
                splits,
                models=ALL_BASELINE_MODELS,
                epochs=4,
                batch_size=4,
                lr=5e-4,
                weight_decay=1e-5,
                seed=42,
                device="cpu",
                image_size=64,
                seq_len=2,
                pretrained=False,
                weights_dir=root / "weights",
                results_dir=root / "results",
                enforce_sanity_gate=True,
            )

            self.assertTrue((root / "results" / "baselines_comparison.json").is_file())
            for model_name in ALL_BASELINE_MODELS:
                entry = comparison["models"][model_name]
                self.assertEqual(len(entry["checkpoint_sha256"]), 64)
                self.assertTrue(entry["sanity_gate"]["passed"], f"{model_name} failed sanity gate")
                self.assertGreater(entry["sanity_gate"]["val_video_auc"], 0.5)

                video_metrics = entry["test_video_metrics"]
                for key in ("accuracy", "precision", "recall", "f1", "auc", "eer", "ece", "confusion_matrix"):
                    self.assertIn(key, video_metrics)

                pred_csv = Path(entry["predictions_csv"]["test"])
                self.assertTrue(pred_csv.is_file())
                with pred_csv.open(newline="", encoding="utf-8") as fh:
                    reader = csv.DictReader(fh)
                    self.assertEqual(reader.fieldnames, ["video_id", "frame_ids", "label", "score"])
                    rows = list(reader)
                    self.assertEqual(len(rows), 6)

                result_json = root / "results" / f"{model_name}.json"
                self.assertTrue(result_json.is_file())
                parsed = json.loads(result_json.read_text(encoding="utf-8"))
                self.assertIn("config", parsed)
                self.assertEqual(parsed["config"]["seed"], 42)

    def test_sanity_gate_fires_after_epoch_3_within_0_05_and_cli_exits_nonzero(self) -> None:
        self.assertTrue(is_chance_auc_within_tolerance(0.54))
        self.assertTrue(is_chance_auc_within_tolerance(0.46))
        self.assertFalse(is_chance_auc_within_tolerance(0.56))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            splits_dir = root / "splits"
            splits = _create_separable_video_splits(
                root / "data",
                num_videos_per_split=4,
                frames_per_video=2,
                image_size=64,
                separable=False,
            )
            rng = np.random.default_rng(99)
            for rec_list in splits.values():
                for rec in rec_list:
                    iid_arr = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
                    Image.fromarray(iid_arr, mode="RGB").save(rec.path)

            from datasets.splits import write_splits

            write_splits(splits, output_dir=splits_dir)

            with patch(
                "training.train_baselines.evaluate_baseline",
                return_value={
                    "metrics": {"auc": 0.54},
                    "video_metrics": {"auc": 0.53},
                    "loss": 0.69,
                    "probabilities": [0.5, 0.51],
                    "labels": [0, 1],
                },
            ):
                with self.assertRaises(SanityGateError) as ctx:
                    train_single_baseline(
                        "xception",
                        splits,
                        epochs=5,
                        batch_size=4,
                        seed=42,
                        device="cpu",
                        image_size=64,
                        weights_dir=root / "weights",
                        results_dir=root / "results",
                        enforce_sanity_gate=True,
                    )
                self.assertIn("after epoch 3", str(ctx.exception))

                exit_code = train_baselines_main(
                    [
                        "--splits-dir",
                        str(splits_dir),
                        "--data-root",
                        str(root / "data"),
                        "--weights-dir",
                        str(root / "cli_weights"),
                        "--results-dir",
                        str(root / "cli_results"),
                        "--models",
                        "xception",
                        "--epochs",
                        "4",
                        "--batch-size",
                        "4",
                        "--image-size",
                        "64",
                        "--min-videos-per-class",
                        "1",
                    ]
                )
                self.assertEqual(exit_code, 1)


if __name__ == "__main__":
    unittest.main()
