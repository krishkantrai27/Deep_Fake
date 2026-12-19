from __future__ import annotations

import csv
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import pytest

from datasets.ingest import ManifestRecord
from datasets.splits import split_by_identity, write_splits
from training.diagnostics import DIAGNOSTIC_ORDER
from training.real_baseline import Gate3FailedError, main as real_baseline_main, run_phase2_baselines
from training.train_baselines import SanityGateError, train_single_baseline


def _build_phase2_splits(
    tmp_path: Path,
    *,
    num_actors: int = 220,
    separable: bool = True,
) -> tuple[Path, dict[str, list[ManifestRecord]]]:
    img_root = tmp_path / "cache" / "phase2_ds"
    img_root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(17)

    base_real = rng.integers(10, 75, size=(64, 64, 3), dtype=np.uint8)
    base_real[:, :, 2] = 220
    base_fake = rng.integers(10, 75, size=(64, 64, 3), dtype=np.uint8)
    base_fake[:, :, 0] = 220
    base_fake[::2, ::2, 1] = 230

    records: list[ManifestRecord] = []
    for idx in range(num_actors):
        ident = f"actor_{idx:04d}"
        for is_fake in (0, 1):
            vid = f"vid_{idx:04d}_{is_fake}"
            arr = (
                (base_fake if is_fake else base_real).copy()
                if separable
                else rng.integers(90, 160, size=(64, 64, 3), dtype=np.uint8)
            )
            arr[0, 0, 0] = idx % 256
            arr[0, 1, 0] = (idx >> 8) % 256
            arr[0, 2, 0] = is_fake
            img_path = img_root / f"{vid}_0.png"
            Image.fromarray(arr, mode="RGB").save(img_path)
            records.append(
                ManifestRecord(
                    path=str(img_path),
                    label=is_fake,
                    label_name="fake" if is_fake else "real",
                    identity_id=ident,
                    target_identity_id="",
                    dataset="FF++_c23",
                    manipulation="Deepfakes" if is_fake else "original",
                    compression="c23",
                    source="FaceForensics++",
                    license="FF++_research",
                    video_id=vid,
                    group_id=f"grp_{ident}",
                    frame_index=0,
                )
            )

    splits_dir = tmp_path / "splits"
    splits = split_by_identity(records, seed=42, min_videos_per_class=20)
    write_splits(splits, output_dir=splits_dir, small=True)
    return splits_dir, splits


def test_phase2_runs_xception_and_xception_fft_with_grad_accum_and_artifacts(tmp_path: Path) -> None:
    splits_dir, _ = _build_phase2_splits(tmp_path, num_actors=220, separable=True)
    weights_dir = tmp_path / "weights"
    results_dir = tmp_path / "results"

    rc = real_baseline_main(
        [
            "--splits-dir",
            str(splits_dir),
            "--data-root",
            str(tmp_path),
            "--weights-dir",
            str(weights_dir),
            "--results-dir",
            str(results_dir),
            "--small",
            "--epochs",
            "2",
            "--batch-size",
            "16",
            "--grad-accum-steps",
            "2",
            "--lr",
            "1e-4",
            "--seed",
            "42",
            "--device",
            "cpu",
            "--image-size",
            "64",
            "--no-pretrained",
            "--min-val-auc",
            "0.80",
            "--n-bootstrap",
            "50",
        ]
    )
    assert rc == 0

    summary = json.loads((results_dir / "phase2_baselines_summary.json").read_text(encoding="utf-8"))
    assert summary["all_passed"] is True
    assert set(summary["models"].keys()) == {"xception", "xception_fft"}

    for model_name in ("xception", "xception_fft"):
        payload = json.loads((results_dir / f"real_baseline_{model_name}.json").read_text(encoding="utf-8"))
        cfg = payload["config"]
        assert cfg["optimizer"] == "AdamW"
        assert cfg["scheduler"] == "CosineAnnealingLR"
        assert cfg["lr"] == 1e-4
        assert cfg["seed"] == 42
        assert cfg["grad_accum_steps"] == 2
        assert cfg["effective_batch_size"] == 32
        assert cfg["use_amp"] is False
        assert payload["gate_3"]["passed"] is True

        for csv_key in ("val", "val_frames", "test", "test_frames"):
            csv_path = Path(payload["predictions_csv"][csv_key])
            assert csv_path.is_file()
            with csv_path.open("r", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            assert len(rows) > 0

    assert (results_dir / "preds_baseline.csv").is_file()
    assert (results_dir / "preds_xception_fft.csv").is_file()
    assert (results_dir / "baseline.json").is_file()


def test_phase2_stops_when_val_auc_below_0_80(tmp_path: Path) -> None:
    splits_dir, splits = _build_phase2_splits(tmp_path, num_actors=220, separable=True)
    weights_dir = tmp_path / "weights"
    results_dir = tmp_path / "results"

    fake_eval = {
        "metrics": {"auc": 0.68, "accuracy": 0.65, "precision": 0.65, "recall": 0.65, "f1": 0.65, "eer": 0.35, "ece": 0.1, "brier": 0.22, "confusion_matrix": [[5, 3], [3, 5]], "sample_counts": {"total": 16, "real": 8, "fake": 8}},
        "video_metrics": {"auc": 0.68, "accuracy": 0.65, "precision": 0.65, "recall": 0.65, "f1": 0.65, "eer": 0.35, "ece": 0.1, "brier": 0.22, "confusion_matrix": [[5, 3], [3, 5]], "sample_counts": {"total": 16, "real": 8, "fake": 8}},
        "video_predictions": [
            {"video_id": f"v{i}", "frame_ids": "0", "label": i % 2, "score": 0.6 if i % 2 else 0.4}
            for i in range(16)
        ],
        "frame_predictions": [
            {"video_id": f"v{i}", "frame_id": "0", "label": i % 2, "score": 0.6 if i % 2 else 0.4}
            for i in range(16)
        ],
        "loss": 0.61,
        "probabilities": [0.6 if i % 2 else 0.4 for i in range(16)],
        "labels": [i % 2 for i in range(16)],
    }

    with patch("training.train_baselines.evaluate_baseline", return_value=fake_eval):
        with pytest.raises(Gate3FailedError, match="below 0.80"):
            run_phase2_baselines(
                models=("xception",),
                splits_dir=splits_dir,
                data_root=tmp_path,
                weights_dir=weights_dir,
                results_dir=results_dir,
                small=True,
                epochs=2,
                batch_size=16,
                grad_accum_steps=2,
                device="cpu",
                image_size=64,
                pretrained=False,
                min_val_auc=0.80,
                n_bootstrap=20,
            )

        with pytest.raises(SanityGateError, match="stop gate"):
            train_single_baseline(
                "xception",
                splits,
                epochs=1,
                batch_size=16,
                grad_accum_steps=2,
                device="cpu",
                image_size=64,
                pretrained=False,
                weights_dir=weights_dir,
                results_dir=results_dir,
                min_val_auc=0.80,
                n_bootstrap=20,
                artifact_tag="stop_gate_probe",
            )

    saved_xception = json.loads((results_dir / "real_baseline_xception.json").read_text(encoding="utf-8"))
    assert saved_xception["gate_3"]["passed"] is False
    assert Path(saved_xception["predictions_csv"]["test_frames"]).is_file()


def test_phase2_chance_auc_prints_ordered_eight_step_diagnostics(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    splits_dir, _ = _build_phase2_splits(tmp_path, num_actors=220, separable=False)
    weights_dir = tmp_path / "weights"
    results_dir = tmp_path / "results"

    with pytest.raises(SanityGateError):
        run_phase2_baselines(
            models=("xception",),
            splits_dir=splits_dir,
            data_root=tmp_path,
            weights_dir=weights_dir,
            results_dir=results_dir,
            small=True,
            epochs=2,
            batch_size=32,
            grad_accum_steps=2,
            device="cpu",
            image_size=32,
            pretrained=False,
            min_val_auc=0.80,
            n_bootstrap=20,
        )

    out_text = capsys.readouterr().out
    assert "Ordered Chance-AUC Diagnostics (1-8):" in out_text
    for check_name in DIAGNOSTIC_ORDER:
        assert check_name in out_text

    diag_json = json.loads((results_dir / "real_baseline_xception_diagnostics.json").read_text(encoding="utf-8"))
    assert diag_json["ordered_diagnostics"]["order"] == list(DIAGNOSTIC_ORDER)
    assert len(diag_json["ordered_diagnostics"]["checks"]) == 8


def test_grad_accum_invalid_raises_value_error(tmp_path: Path) -> None:
    _, splits = _build_phase2_splits(tmp_path, num_actors=220, separable=True)
    with pytest.raises(ValueError, match="grad_accum_steps must be >= 1"):
        train_single_baseline(
            "xception",
            splits,
            epochs=1,
            batch_size=8,
            grad_accum_steps=0,
            device="cpu",
            image_size=32,
            weights_dir=tmp_path / "w",
            results_dir=tmp_path / "r",
        )
