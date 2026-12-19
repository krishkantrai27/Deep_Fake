"""Stratified grouped 5-fold cross-validation trainer and evaluator with video-level mean/std and 95% AUC CIs."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Sequence

import config
from datasets.ingest import ManifestRecord, load_manifest
from datasets.splits import (
    MIN_TEST_REAL_VIDEOS_PER_FOLD,
    validate_min_test_real_videos,
    verify_fold_zero_group_overlap,
)
from training.ablation import METRIC_KEYS, summarize_scalar_runs
from training.metrics import bootstrap_auc_ci
from training.train_baselines import train_single_baseline


def load_5fold_splits(
    splits_dir: str | Path = config.SPLITS_DIR,
    *,
    n_folds: int = 5,
    data_root: str | Path | None = None,
    min_test_real_videos: int = MIN_TEST_REAL_VIDEOS_PER_FOLD,
) -> list[dict[str, list[ManifestRecord]]]:
    """Load fold_0..fold_{k-1} train/val/test CSVs and assert zero group overlap and min real gate."""
    root = Path(splits_dir)
    folds: list[dict[str, list[ManifestRecord]]] = []
    for fold_idx in range(n_folds):
        fold_dir = root / f"fold_{fold_idx}"
        fold_dict: dict[str, list[ManifestRecord]] = {}
        for split_name in ("train", "val", "test"):
            csv_path = fold_dir / f"{split_name}.csv"
            if not csv_path.is_file():
                raise FileNotFoundError(f"Missing fold split CSV: {csv_path}")
            fold_dict[split_name] = load_manifest(csv_path, data_root=data_root)
        folds.append(fold_dict)

    verify_fold_zero_group_overlap(folds)
    validate_min_test_real_videos(folds, min_test_real_videos=min_test_real_videos)
    return folds


def run_5fold_cv(
    model_name: str,
    folds: Sequence[dict[str, list[ManifestRecord]]],
    *,
    epochs: int = 15,
    batch_size: int = 16,
    grad_accum_steps: int = 2,
    lr: float = 1e-4,
    weight_decay: float = 1e-5,
    seed: int = 42,
    patience: int = 4,
    device: str = config.DEVICE,
    image_size: int = config.IMAGE_SIZE,
    seq_len: int | None = None,
    pretrained: bool = True,
    workers: int = 0,
    data_root: str | Path | None = None,
    weights_dir: str | Path = config.WEIGHTS_DIR,
    results_dir: str | Path = config.RESULTS_DIR,
    use_amp: bool | None = None,
    resume: bool = True,
    enforce_sanity_gate: bool = True,
    n_bootstrap: int = 1000,
    min_test_real_videos: int = MIN_TEST_REAL_VIDEOS_PER_FOLD,
) -> dict[str, Any]:
    """Train and evaluate a model across 5 StratifiedGroupKFold splits using class-weighted BCE."""
    verify_fold_zero_group_overlap(folds)
    validate_min_test_real_videos(folds, min_test_real_videos=min_test_real_videos)

    r_dir = Path(results_dir)
    w_dir = Path(weights_dir)
    r_dir.mkdir(parents=True, exist_ok=True)
    w_dir.mkdir(parents=True, exist_ok=True)

    fold_runs: list[dict[str, Any]] = []
    pooled_scores: list[float] = []
    pooled_labels: list[int] = []

    for fold_idx, fold_splits in enumerate(folds):
        artifact_tag = f"cv_{model_name}_fold{fold_idx}"
        payload = train_single_baseline(
            model_name,
            fold_splits,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            seed=seed,
            device=device,
            image_size=image_size,
            seq_len=seq_len,
            pretrained=pretrained,
            workers=workers,
            data_root=data_root,
            weights_dir=w_dir,
            results_dir=r_dir,
            enforce_sanity_gate=enforce_sanity_gate,
            artifact_tag=artifact_tag,
            early_stopping_patience=patience,
            n_bootstrap=n_bootstrap,
            use_amp=use_amp,
            grad_accum_steps=grad_accum_steps,
            resume=resume,
            checkpoint_every_epoch=True,
        )
        fold_runs.append(payload)

        test_pred_csv = Path(payload["predictions_csv"]["test"])
        with test_pred_csv.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                pooled_scores.append(float(row["score"]))
                pooled_labels.append(int(row["label"]))

    video_metrics_per_fold = [r["test_video_metrics"] for r in fold_runs]
    video_summary = summarize_scalar_runs(video_metrics_per_fold, keys=METRIC_KEYS)

    pooled_auc, pooled_ci_low, pooled_ci_high = (
        bootstrap_auc_ci(
            pooled_scores,
            pooled_labels,
            n_bootstrap=n_bootstrap,
            confidence=0.95,
            seed=seed,
        )
        if pooled_scores and len(set(pooled_labels)) >= 2
        else (0.5, 0.5, 0.5)
    )

    out_payload = {
        "model_name": model_name,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "strategy": "StratifiedGroupKFold",
        "n_folds": len(folds),
        "seed": seed,
        "std_ddof": 1,
        "min_test_real_videos": min_test_real_videos,
        "video_summary": video_summary,
        "pooled_test_video_auc": pooled_auc,
        "pooled_test_video_auc_ci_95": [pooled_ci_low, pooled_ci_high],
        "pooled_test_videos": len(pooled_scores),
        "folds": [
            {
                "fold": idx,
                "pos_weight": run["config"]["pos_weight"],
                "checkpoint": run["checkpoint"],
                "checkpoint_sha256": run["checkpoint_sha256"],
                "predictions_csv": run["predictions_csv"],
                "test_video_metrics": run["test_video_metrics"],
            }
            for idx, run in enumerate(fold_runs)
        ],
    }

    out_path = r_dir / f"cv_5fold_{model_name}.json"
    out_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    return out_payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run 5-fold StratifiedGroupKFold training and evaluation.")
    parser.add_argument("--model", type=str, default="xception_fft")
    parser.add_argument("--splits-dir", type=Path, default=config.SPLITS_DIR)
    parser.add_argument("--data-root", type=Path, default=config.BASE_DIR)
    parser.add_argument("--weights-dir", type=Path, default=config.WEIGHTS_DIR)
    parser.add_argument("--results-dir", type=Path, default=config.RESULTS_DIR)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--min-test-real-videos", type=int, default=MIN_TEST_REAL_VIDEOS_PER_FOLD)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum-steps", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--device", type=str, default=config.DEVICE)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--allow-chance-auc", action="store_true")
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    args = parser.parse_args(argv)

    folds = load_5fold_splits(
        args.splits_dir,
        n_folds=args.n_folds,
        data_root=args.data_root,
        min_test_real_videos=args.min_test_real_videos,
    )
    payload = run_5fold_cv(
        args.model,
        folds,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        lr=args.lr,
        seed=args.seed,
        patience=args.patience,
        device=args.device,
        pretrained=not args.no_pretrained,
        data_root=args.data_root,
        weights_dir=args.weights_dir,
        results_dir=args.results_dir,
        use_amp=False if args.no_amp else None,
        resume=not args.no_resume,
        enforce_sanity_gate=not args.allow_chance_auc,
        n_bootstrap=args.n_bootstrap,
        min_test_real_videos=args.min_test_real_videos,
    )
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
