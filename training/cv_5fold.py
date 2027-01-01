"""Stratified grouped 5-fold cross-validation trainer and evaluator for DFDC real data."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import statistics
from typing import Any, Sequence

import torch

import config
from datasets.ingest import ManifestRecord, load_manifest
from datasets.sequence import get_sequence_dataloaders
from datasets.splits import (
    MIN_TEST_REAL_VIDEOS_PER_FOLD,
    count_videos_and_frames,
    validate_min_test_real_videos,
    verify_fold_zero_group_overlap,
)
from models import create_detector_model, default_sequence_length, get_model_spec
from training.ablation import METRIC_KEYS, summarize_scalar_runs
from training.dataset_loader import get_dataloaders
from training.diagnostics import DIAGNOSTIC_ORDER, diagnose_chance_baseline, format_diagnostics_report
from training.evaluation import evaluate_baseline
from training.losses import compute_pos_weight, get_weighted_bce_loss
from training.metrics import bootstrap_auc_ci, save_frame_predictions_csv, sha256_file
from training.train_baselines import SanityGateError, train_single_baseline

logger = logging.getLogger(__name__)

DEFAULT_CV_MODELS: tuple[str, ...] = ("xception", "xception_fft")
GROUP_C_CV_MODELS: tuple[str, ...] = ("resnet50", "efficientnet_b0_fft", "hybrid")
DEFAULT_HYBRID_SEQ_LEN = 8
MIN_FOLD_MEAN_VAL_AUC_DEFAULT = 0.65


def resolve_kaggle_output_dir(
    subdir_name: str,
    explicit_dir: str | Path | None = None,
) -> Path:
    """Resolve output directory, preferring /kaggle/working/<subdir> when running on Kaggle."""
    if explicit_dir is not None:
        return Path(explicit_dir)
    if Path("/kaggle/working").is_dir():
        return Path("/kaggle/working") / subdir_name
    if subdir_name == "weights":
        return config.WEIGHTS_DIR
    if subdir_name == "results":
        return config.RESULTS_DIR
    return config.BASE_DIR / subdir_name


def _try_load_completed_fold(
    fold_json_path: Path,
    *,
    expected_model: str,
    expected_seed: int,
    expected_epochs: int,
    expected_seq_len: int | None = None,
) -> dict[str, Any] | None:
    if not fold_json_path.is_file():
        return None
    try:
        payload = json.loads(fold_json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    cfg = payload.get("config") or {}
    if payload.get("model_name") != expected_model:
        return None
    if int(cfg.get("seed", -1)) != int(expected_seed):
        return None
    if int(cfg.get("epochs", -1)) != int(expected_epochs):
        return None
    if expected_seq_len is not None and bool(cfg.get("is_temporal", False)):
        if int(cfg.get("seq_len", -1)) != int(expected_seq_len):
            return None

    ckpt_path = Path(str(payload.get("checkpoint", "")))
    if not ckpt_path.is_file():
        return None
    expected_hash = str(payload.get("checkpoint_sha256", ""))
    if not expected_hash or sha256_file(ckpt_path) != expected_hash:
        return None

    preds_map = payload.get("predictions_csv") or {}
    for key in ("test", "test_frames"):
        pred_file = Path(str(preds_map.get(key, "")))
        if not pred_file.is_file():
            return None
    return payload


def _extract_fold_metrics_summary(run_payload: dict[str, Any]) -> dict[str, Any]:
    val_vid = run_payload.get("val_video_metrics") or {}
    val_frm = run_payload.get("val_metrics") or {}
    test_vid = run_payload.get("test_video_metrics") or {}
    return {
        "val_auc": float(val_vid.get("auc", val_frm.get("auc", 0.5))),
        "auc": float(test_vid.get("auc", 0.5)),
        "balanced_accuracy": float(test_vid.get("balanced_accuracy", 0.5)),
        "f1": float(test_vid.get("f1", 0.0)),
        "ece": float(test_vid.get("ece", 0.0)),
        "brier": float(test_vid.get("brier", 0.0)),
        "auc_ci_95": list(test_vid.get("auc_ci_95", [0.5, 0.5])),
        "accuracy": float(test_vid.get("accuracy", 0.0)),
        "eer": float(test_vid.get("eer", 0.5)),
        "sample_counts": dict(test_vid.get("sample_counts", {})),
    }


def _diagnose_failed_cv_fold(
    *,
    model_name: str,
    fold_idx: int,
    fold_splits: dict[str, list[ManifestRecord]],
    run_payload: dict[str, Any],
    batch_size: int,
    lr: float,
    weight_decay: float,
    image_size: int,
    seq_len: int | None,
    device: str,
    data_root: str | Path | None,
    results_dir: Path,
    sequence_sample_mode: str = "uniform_video",
) -> dict[str, Any]:
    spec = get_model_spec(model_name)
    torch_device = torch.device(
        device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
    )
    resolved_seq_len = seq_len if seq_len is not None else DEFAULT_HYBRID_SEQ_LEN
    if spec.is_temporal:
        loaders = get_sequence_dataloaders(
            fold_splits,
            seq_len=resolved_seq_len,
            batch_size=min(batch_size, max(len(fold_splits.get("train", [])), 1)),
            num_workers=0,
            image_size=image_size,
            data_root=data_root,
            sample_mode=sequence_sample_mode,
        )
    else:
        loaders = get_dataloaders(
            fold_splits,
            batch_size=batch_size,
            num_workers=0,
            image_size=image_size,
            data_root=data_root,
            use_fft=(spec.input_channels == 4),
        )

    model = create_detector_model(model_name, pretrained=False).to(torch_device)
    ckpt_path = Path(str(run_payload.get("checkpoint", "")))
    if ckpt_path.is_file():
        ckpt = torch.load(ckpt_path, map_location="cpu")
        if "model_state_dict" in ckpt:
            model.load_state_dict(ckpt["model_state_dict"])

    train_labels = [r.label for r in fold_splits.get("train", [])]
    pos_weight = compute_pos_weight(train_labels) if train_labels else 1.0
    criterion = get_weighted_bce_loss(pos_weight=pos_weight, device=torch_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(int(run_payload.get("config", {}).get("epochs", 1)), 1),
        eta_min=1e-6,
    )
    val_loader = loaders.get("val")
    val_eval = (
        evaluate_baseline(model, val_loader, device=torch_device, criterion=criterion, compute_roc=False)
        if val_loader is not None
        else {"metrics": {}, "video_metrics": {}, "video_predictions": [], "probabilities": [], "labels": []}
    )
    ordered = diagnose_chance_baseline(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=criterion,
        train_loader=loaders.get("train"),
        val_loader=val_loader,
        splits=fold_splits,
        val_eval=val_eval,
        train_losses=list(run_payload.get("train_losses", [])),
        device=torch_device,
        data_root=data_root,
    )
    report_text = format_diagnostics_report(ordered)
    print(report_text)

    diag_payload = {
        "model_name": model_name,
        "worst_fold": fold_idx,
        "diagnostic_order": list(DIAGNOSTIC_ORDER),
        "ordered_diagnostics": ordered,
        "report": report_text,
    }
    diag_path = results_dir / f"cv_5fold_{model_name}_diagnostics.json"
    diag_path.parent.mkdir(parents=True, exist_ok=True)
    diag_path.write_text(json.dumps(diag_payload, indent=2), encoding="utf-8")
    return diag_payload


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
    epochs: int = 6,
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
    weights_dir: str | Path | None = None,
    results_dir: str | Path | None = None,
    use_amp: bool | None = None,
    resume: bool = True,
    enforce_sanity_gate: bool = True,
    min_fold_mean_val_auc: float = MIN_FOLD_MEAN_VAL_AUC_DEFAULT,
    n_bootstrap: int = 1000,
    min_test_real_videos: int = MIN_TEST_REAL_VIDEOS_PER_FOLD,
    selected_folds: Sequence[int] | None = None,
    sequence_sample_mode: str = "uniform_video",
) -> dict[str, Any]:
    """Train and evaluate a model across 5 StratifiedGroupKFold splits using class-weighted BCE."""
    verify_fold_zero_group_overlap(folds)
    validate_min_test_real_videos(folds, min_test_real_videos=min_test_real_videos)

    spec = get_model_spec(model_name)
    resolved_seq_len = (
        int(seq_len)
        if seq_len is not None
        else (DEFAULT_HYBRID_SEQ_LEN if spec.is_temporal else None)
    )

    if selected_folds is not None:
        fold_targets = sorted({int(f) for f in selected_folds})
        for f in fold_targets:
            if f < 0 or f >= len(folds):
                raise ValueError(f"Requested fold {f} out of range [0, {len(folds) - 1}]")
    else:
        fold_targets = list(range(len(folds)))
    is_partial_run = len(fold_targets) < len(folds)

    r_dir = resolve_kaggle_output_dir("results", results_dir)
    w_dir = resolve_kaggle_output_dir("weights", weights_dir)
    r_dir.mkdir(parents=True, exist_ok=True)
    w_dir.mkdir(parents=True, exist_ok=True)

    fold_runs: list[dict[str, Any]] = []
    pooled_video_ids: list[str] = []
    pooled_scores: list[float] = []
    pooled_labels: list[int] = []
    pooled_frame_rows: list[dict[str, Any]] = []
    per_fold_surviving_counts: list[dict[str, int]] = []

    for fold_idx in fold_targets:
        fold_splits = folds[fold_idx]
        test_counts = count_videos_and_frames(fold_splits.get("test", []))
        per_fold_surviving_counts.append(
            {
                "fold": fold_idx,
                "test_videos_real": int(test_counts["videos_real"]),
                "test_videos_fake": int(test_counts["videos_fake"]),
                "test_frames": int(test_counts["frames_total"]),
            }
        )
        artifact_tag = f"cv_{model_name}_fold{fold_idx}"
        fold_json_path = r_dir / f"{artifact_tag}.json"
        completed_payload = (
            _try_load_completed_fold(
                fold_json_path,
                expected_model=model_name,
                expected_seed=seed,
                expected_epochs=epochs,
                expected_seq_len=resolved_seq_len,
            )
            if resume
            else None
        )
        if completed_payload is not None:
            logger.info("Resuming 5-fold CV [%s]: reusing completed fold %d.", model_name, fold_idx)
            payload = completed_payload
        else:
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
                seq_len=resolved_seq_len,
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
                fold_index=fold_idx,
                sequence_sample_mode=sequence_sample_mode,
            )
        fold_runs.append(payload)

        test_pred_csv = Path(payload["predictions_csv"]["test"])
        with test_pred_csv.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                pooled_video_ids.append(f"fold{fold_idx}::{row['video_id']}")
                pooled_scores.append(float(row["score"]))
                pooled_labels.append(int(row["label"]))

        test_frame_csv = Path(payload["predictions_csv"]["test_frames"])
        with test_frame_csv.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                pooled_frame_rows.append(
                    {
                        "video_id": row["video_id"],
                        "fold": row.get("fold", str(fold_idx)),
                        "frame_id": row["frame_id"],
                        "label": int(row["label"]),
                        "score": float(row["score"]),
                    }
                )

    if is_partial_run:
        fold_train_times = [
            float(run["train_time_seconds"])
            for run in fold_runs
            if run.get("train_time_seconds") is not None
        ]
        return {
            "model_name": model_name,
            "partial_run": True,
            "selected_folds": fold_targets,
            "seed": seed,
            "epochs": epochs,
            "seq_len": resolved_seq_len if spec.is_temporal else 1,
            "sequence_sample_mode": sequence_sample_mode if spec.is_temporal else None,
            "total_train_time_seconds": round(sum(fold_train_times), 3) if fold_train_times else None,
            "folds": [
                {
                    "fold": fold_idx,
                    "train_time_seconds": run.get("train_time_seconds"),
                    "checkpoint": run["checkpoint"],
                    "val_video_metrics": run.get("val_video_metrics", {}),
                    "test_video_metrics": run["test_video_metrics"],
                    "metrics": _extract_fold_metrics_summary(run),
                }
                for fold_idx, run in zip(fold_targets, fold_runs)
            ],
        }

    combined_frame_csv = save_frame_predictions_csv(
        pooled_frame_rows,
        r_dir / "predictions" / f"cv_5fold_{model_name}_predictions.csv",
        include_fold=True,
    )

    video_metrics_per_fold = [r["test_video_metrics"] for r in fold_runs]
    video_summary = summarize_scalar_runs(video_metrics_per_fold, keys=METRIC_KEYS)

    fold_val_aucs = [
        float((r.get("val_video_metrics") or {}).get("auc", (r.get("val_metrics") or {}).get("auc", 0.5)))
        for r in fold_runs
    ]
    fold_mean_val_auc = float(round(statistics.mean(fold_val_aucs), 4)) if fold_val_aucs else 0.5
    fold_std_val_auc = float(round(statistics.stdev(fold_val_aucs), 4)) if len(fold_val_aucs) >= 2 else 0.0
    sanity_passed = fold_mean_val_auc >= float(min_fold_mean_val_auc)

    pooled_auc, pooled_ci_low, pooled_ci_high = (
        bootstrap_auc_ci(
            pooled_scores,
            pooled_labels,
            video_ids=pooled_video_ids,
            aggregate="video",
            n_bootstrap=n_bootstrap,
            confidence=0.95,
            seed=seed,
        )
        if pooled_scores and len(set(pooled_labels)) >= 2
        else (0.5, 0.5, 0.5)
    )

    diagnostics_payload: dict[str, Any] | None = None
    if enforce_sanity_gate and not sanity_passed:
        worst_idx = min(range(len(fold_val_aucs)), key=lambda i: fold_val_aucs[i])
        diagnostics_payload = _diagnose_failed_cv_fold(
            model_name=model_name,
            fold_idx=worst_idx,
            fold_splits=folds[worst_idx],
            run_payload=fold_runs[worst_idx],
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            image_size=image_size,
            seq_len=resolved_seq_len,
            device=device,
            data_root=data_root,
            results_dir=r_dir,
            sequence_sample_mode=sequence_sample_mode,
        )

    fold_train_times = [
        float(run["train_time_seconds"])
        for run in fold_runs
        if run.get("train_time_seconds") is not None
    ]
    out_payload = {
        "model_name": model_name,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "strategy": "StratifiedGroupKFold",
        "n_folds": len(folds),
        "seed": seed,
        "epochs": epochs,
        "seq_len": resolved_seq_len if spec.is_temporal else 1,
        "sequence_sample_mode": sequence_sample_mode if spec.is_temporal else None,
        "std_ddof": 1,
        "min_test_real_videos": min_test_real_videos,
        "surviving_fold_counts": per_fold_surviving_counts,
        "combined_predictions_csv": str(combined_frame_csv),
        "total_train_time_seconds": round(sum(fold_train_times), 3) if fold_train_times else None,
        "mean_fold_train_time_seconds": round(statistics.mean(fold_train_times), 3) if fold_train_times else None,
        "video_summary": video_summary,
        "fold_val_aucs": fold_val_aucs,
        "fold_mean_val_auc": fold_mean_val_auc,
        "fold_std_val_auc": fold_std_val_auc,
        "pooled_test_video_auc": pooled_auc,
        "pooled_test_video_auc_ci_95": [pooled_ci_low, pooled_ci_high],
        "pooled_test_videos": len(pooled_scores),
        "sanity_gate": {
            "passed": sanity_passed,
            "min_fold_mean_val_auc": float(min_fold_mean_val_auc),
            "fold_mean_val_auc": fold_mean_val_auc,
            "fold_std_val_auc": fold_std_val_auc,
            "diagnostics": diagnostics_payload,
        },
        "folds": [
            {
                "fold": idx,
                "pos_weight": run["config"]["pos_weight"],
                "train_time_seconds": run.get("train_time_seconds"),
                "checkpoint": run["checkpoint"],
                "checkpoint_sha256": run["checkpoint_sha256"],
                "predictions_csv": run["predictions_csv"],
                "val_video_metrics": run.get("val_video_metrics", {}),
                "test_video_metrics": run["test_video_metrics"],
                "metrics": _extract_fold_metrics_summary(run),
            }
            for idx, run in enumerate(fold_runs)
        ],
    }

    out_path = r_dir / f"cv_5fold_{model_name}.json"
    out_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")

    if enforce_sanity_gate and not sanity_passed:
        raise SanityGateError(
            f"5-fold CV sanity gate failed for {model_name}: fold-mean validation AUC "
            f"{fold_mean_val_auc:.4f} < {float(min_fold_mean_val_auc):.2f}. "
            f"Ordered diagnostics saved to {r_dir / f'cv_5fold_{model_name}_diagnostics.json'}."
        )

    return out_payload


def run_phase2_dfdc_baselines(
    folds: Sequence[dict[str, list[ManifestRecord]]],
    *,
    models: Sequence[str] = DEFAULT_CV_MODELS,
    epochs: int = 6,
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
    weights_dir: str | Path | None = None,
    results_dir: str | Path | None = None,
    use_amp: bool | None = None,
    resume: bool = True,
    enforce_sanity_gate: bool = True,
    min_fold_mean_val_auc: float = MIN_FOLD_MEAN_VAL_AUC_DEFAULT,
    n_bootstrap: int = 1000,
    min_test_real_videos: int = MIN_TEST_REAL_VIDEOS_PER_FOLD,
) -> dict[str, Any]:
    """Run 5-fold StratifiedGroupKFold training and evaluation across requested baseline models."""
    r_dir = resolve_kaggle_output_dir("results", results_dir)
    model_results: dict[str, Any] = {}
    for model_name in models:
        model_results[model_name] = run_5fold_cv(
            model_name,
            folds,
            epochs=epochs,
            batch_size=batch_size,
            grad_accum_steps=grad_accum_steps,
            lr=lr,
            weight_decay=weight_decay,
            seed=seed,
            patience=patience,
            device=device,
            image_size=image_size,
            seq_len=seq_len,
            pretrained=pretrained,
            workers=workers,
            data_root=data_root,
            weights_dir=weights_dir,
            results_dir=r_dir,
            use_amp=use_amp,
            resume=resume,
            enforce_sanity_gate=enforce_sanity_gate,
            min_fold_mean_val_auc=min_fold_mean_val_auc,
            n_bootstrap=n_bootstrap,
            min_test_real_videos=min_test_real_videos,
        )

    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "strategy": "StratifiedGroupKFold",
        "n_folds": len(folds),
        "seed": seed,
        "epochs": epochs,
        "min_fold_mean_val_auc": float(min_fold_mean_val_auc),
        "models": {
            name: {
                "fold_mean_val_auc": res["fold_mean_val_auc"],
                "fold_std_val_auc": res["fold_std_val_auc"],
                "fold_test_aucs": [f["metrics"]["auc"] for f in res["folds"]],
                "test_video_auc_mean": res["video_summary"]["auc"]["mean"],
                "test_video_auc_std": res["video_summary"]["auc"]["std"],
                "pooled_test_video_auc": res["pooled_test_video_auc"],
                "pooled_test_video_auc_ci_95": res["pooled_test_video_auc_ci_95"],
                "combined_predictions_csv": res["combined_predictions_csv"],
                "sanity_gate": res["sanity_gate"]["passed"],
            }
            for name, res in model_results.items()
        },
    }
    summary_path = r_dir / "cv_5fold_summary_comparison.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run 5-fold StratifiedGroupKFold training and evaluation.")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--splits-dir", type=Path, default=config.SPLITS_DIR)
    parser.add_argument("--data-root", type=Path, default=config.BASE_DIR)
    parser.add_argument("--weights-dir", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--min-test-real-videos", type=int, default=MIN_TEST_REAL_VIDEOS_PER_FOLD)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum-steps", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--device", type=str, default=config.DEVICE)
    parser.add_argument("--image-size", type=int, default=config.IMAGE_SIZE)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--sequence-sample-mode", type=str, default="uniform_video", choices=["uniform_video", "chunked"])
    parser.add_argument("--folds", nargs="+", type=int, default=None)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--allow-chance-auc", action="store_true")
    parser.add_argument("--min-fold-mean-val-auc", type=float, default=MIN_FOLD_MEAN_VAL_AUC_DEFAULT)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    args = parser.parse_args(argv)

    target_models: list[str]
    if args.models:
        target_models = list(args.models)
    elif args.model:
        target_models = [args.model]
    else:
        target_models = list(DEFAULT_CV_MODELS)

    folds = load_5fold_splits(
        args.splits_dir,
        n_folds=args.n_folds,
        data_root=args.data_root,
        min_test_real_videos=args.min_test_real_videos,
    )

    try:
        if len(target_models) == 1:
            payload: dict[str, Any] = run_5fold_cv(
                target_models[0],
                folds,
                epochs=args.epochs,
                batch_size=args.batch_size,
                grad_accum_steps=args.grad_accum_steps,
                lr=args.lr,
                seed=args.seed,
                patience=args.patience,
                device=args.device,
                image_size=args.image_size,
                seq_len=args.seq_len,
                pretrained=not args.no_pretrained,
                workers=args.workers,
                data_root=args.data_root,
                weights_dir=args.weights_dir,
                results_dir=args.results_dir,
                use_amp=False if args.no_amp else None,
                resume=not args.no_resume,
                enforce_sanity_gate=not args.allow_chance_auc,
                min_fold_mean_val_auc=args.min_fold_mean_val_auc,
                n_bootstrap=args.n_bootstrap,
                min_test_real_videos=args.min_test_real_videos,
                selected_folds=args.folds,
                sequence_sample_mode=args.sequence_sample_mode,
            )
        else:
            payload = run_phase2_dfdc_baselines(
                folds,
                models=target_models,
                epochs=args.epochs,
                batch_size=args.batch_size,
                grad_accum_steps=args.grad_accum_steps,
                lr=args.lr,
                seed=args.seed,
                patience=args.patience,
                device=args.device,
                image_size=args.image_size,
                seq_len=args.seq_len,
                pretrained=not args.no_pretrained,
                workers=args.workers,
                data_root=args.data_root,
                weights_dir=args.weights_dir,
                results_dir=args.results_dir,
                use_amp=False if args.no_amp else None,
                resume=not args.no_resume,
                enforce_sanity_gate=not args.allow_chance_auc,
                min_fold_mean_val_auc=args.min_fold_mean_val_auc,
                n_bootstrap=args.n_bootstrap,
                min_test_real_videos=args.min_test_real_videos,
            )
    except SanityGateError as exc:
        logger.error("%s", exc)
        print(str(exc))
        return 1

    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
