"""Unified reproducible trainer for all six baseline and proposed models."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import statistics
from typing import Any, Sequence

import torch
import torch.nn as nn

import config
from datasets.ingest import ManifestRecord, load_manifest
from datasets.sequence import get_sequence_dataloaders
from datasets.splits import validate_min_videos_per_class, verify_no_identity_leakage
from models import MODEL_REGISTRY, create_detector_model, default_sequence_length, get_model_spec
from training.dataset_loader import get_dataloaders
from training.evaluation import evaluate_baseline
from training.losses import compute_pos_weight, get_weighted_bce_loss
from training.metrics import save_raw_predictions_csv, sha256_file
from utils.seed import set_seed

logger = logging.getLogger(__name__)

ALL_BASELINE_MODELS: tuple[str, ...] = (
    "vgg16",
    "resnet50",
    "xception",
    "xception_fft",
    "efficientnet_b4_fft",
    "hybrid",
)


class SanityGateError(RuntimeError):
    """Raised when a trained model stays at chance AUC (<= 0.50) on validation."""


def diagnose_chance_auc(
    model_name: str,
    val_eval: dict[str, Any],
    train_losses: Sequence[float],
    splits: dict[str, list[ManifestRecord]],
) -> dict[str, Any]:
    """Diagnose why a model achieved <= 0.50 validation AUC."""
    probs = [float(p) for p in val_eval.get("probabilities", [])]
    labels = [int(y) for y in val_eval.get("labels", [])]
    prob_std = statistics.pstdev(probs) if len(probs) > 1 else 0.0
    prob_min = min(probs) if probs else 0.0
    prob_max = max(probs) if probs else 0.0
    prob_mean = statistics.mean(probs) if probs else 0.0

    loss_delta = (
        float(train_losses[-1] - train_losses[0])
        if len(train_losses) >= 2
        else 0.0
    )

    findings: list[str] = []
    if len(set(labels)) < 2:
        findings.append("Validation split contains fewer than 2 classes.")
    if prob_std < 1e-4:
        findings.append(
            f"Prediction collapse detected (val prob std={prob_std:.6f}, mean={prob_mean:.4f})."
        )
    if len(train_losses) >= 2 and abs(loss_delta) < 1e-4:
        findings.append(
            f"Training loss did not decrease (delta={loss_delta:.6f}); check learning rate, frozen layers, or identical class inputs."
        )
    if len(splits.get("val", [])) < 20:
        findings.append(
            f"Validation split is tiny ({len(splits.get('val', []))} samples); check dataset size."
        )
    if not findings:
        findings.append(
            "Model predictions lack class discrimination on validation; inspect data labels, normalization, or learning rate."
        )

    return {
        "model_name": model_name,
        "val_prob_mean": round(prob_mean, 6),
        "val_prob_std": round(prob_std, 6),
        "val_prob_min": round(prob_min, 6),
        "val_prob_max": round(prob_max, 6),
        "train_loss_delta": round(loss_delta, 6),
        "findings": findings,
    }


def load_strict_splits(
    splits_dir: str | Path,
    *,
    data_root: str | Path | None = None,
    min_videos_per_class: int | None = None,
) -> dict[str, list[ManifestRecord]]:
    """Load train/val/test CSV splits, verify zero identity leakage, and validate minimums."""
    splits_path = Path(splits_dir)
    splits: dict[str, list[ManifestRecord]] = {}
    for split_name in ("train", "val", "test"):
        csv_path = splits_path / f"{split_name}.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(
                f"Required split file missing: {csv_path}. Run Phase 1 pipeline first."
            )
        splits[split_name] = load_manifest(csv_path, data_root=data_root)

    verify_no_identity_leakage(splits)
    if min_videos_per_class is not None:
        validate_min_videos_per_class(splits, min_videos_per_class=min_videos_per_class)
    return splits


def train_single_baseline(
    model_name: str,
    splits: dict[str, list[ManifestRecord]],
    *,
    epochs: int = 25,
    batch_size: int = 16,
    lr: float = 1e-4,
    weight_decay: float = 1e-5,
    seed: int = config.SEED,
    device: str = "cpu",
    image_size: int = config.IMAGE_SIZE,
    seq_len: int | None = None,
    pretrained: bool = False,
    workers: int = 0,
    data_root: str | Path | None = None,
    weights_dir: str | Path = config.WEIGHTS_DIR,
    results_dir: str | Path = config.RESULTS_DIR,
    enforce_sanity_gate: bool = True,
    artifact_tag: str | None = None,
) -> dict[str, Any]:
    """Train and evaluate one model under reproducible seed, config, and artifact logging."""
    spec = get_model_spec(model_name)
    artifact_stem = artifact_tag or model_name
    set_seed(seed, deterministic=True)
    torch_device = torch.device(
        device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
    )
    resolved_seq_len = seq_len if seq_len is not None else default_sequence_length(torch_device)

    if spec.is_temporal:
        loaders = get_sequence_dataloaders(
            splits,
            seq_len=resolved_seq_len,
            batch_size=min(batch_size, max(len(splits.get("train", [])), 1)),
            num_workers=workers,
            image_size=image_size,
            data_root=data_root,
        )
    else:
        loaders = get_dataloaders(
            splits,
            batch_size=batch_size,
            num_workers=workers,
            image_size=image_size,
            data_root=data_root,
            use_fft=(spec.input_channels == 4),
        )

    model = create_detector_model(model_name, pretrained=pretrained).to(torch_device)
    train_labels = [r.label for r in splits.get("train", [])]
    pos_weight = compute_pos_weight(train_labels) if train_labels else 1.0
    criterion = get_weighted_bce_loss(pos_weight=pos_weight, device=torch_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(epochs, 1),
        eta_min=1e-6,
    )

    best_val_auc = -1.0
    best_epoch = 1
    best_state: dict[str, Any] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    train_losses: list[float] = []

    train_loader = loaders.get("train")
    val_loader = loaders.get("val")
    test_loader = loaders.get("test")

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        batches = 0
        if train_loader is not None:
            for inputs, targets, _meta in train_loader:
                inputs = inputs.to(torch_device)
                targets = targets.to(torch_device)
                optimizer.zero_grad()
                out = model(inputs)
                logits = out[0] if isinstance(out, tuple) else out
                logits = logits.reshape(-1)
                targets_flat = targets.reshape(-1)
                loss = criterion(logits, targets_flat)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
                epoch_loss += float(loss.item())
                batches += 1

        scheduler.step()
        avg_train_loss = epoch_loss / max(batches, 1)
        train_losses.append(round(avg_train_loss, 6))

        val_eval_epoch = (
            evaluate_baseline(model, val_loader, device=torch_device, criterion=criterion, compute_roc=False)
            if val_loader is not None
            else {"metrics": {}, "video_metrics": {}}
        )
        val_score_auc = float(
            val_eval_epoch.get("video_metrics", {}).get(
                "auc",
                val_eval_epoch.get("metrics", {}).get("auc", 0.5),
            )
        )
        if val_score_auc >= best_val_auc:
            best_val_auc = val_score_auc
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)

    val_eval = (
        evaluate_baseline(model, val_loader, device=torch_device, criterion=criterion, compute_roc=True)
        if val_loader is not None
        else {"metrics": {}, "video_metrics": {}, "video_predictions": [], "loss": 0.0, "probabilities": [], "labels": []}
    )
    test_eval = (
        evaluate_baseline(model, test_loader, device=torch_device, criterion=criterion, compute_roc=True)
        if test_loader is not None
        else {"metrics": {}, "video_metrics": {}, "video_predictions": [], "loss": 0.0, "probabilities": [], "labels": []}
    )

    val_frame_auc = float(val_eval.get("metrics", {}).get("auc", 0.5))
    val_video_auc = float(val_eval.get("video_metrics", {}).get("auc", val_frame_auc))
    sanity_passed = max(val_frame_auc, val_video_auc) > 0.50 + 1e-4
    diagnostics = (
        None
        if sanity_passed
        else diagnose_chance_auc(model_name, val_eval, train_losses, splits)
    )

    run_config = {
        "model_name": model_name,
        "input_channels": spec.input_channels,
        "is_temporal": spec.is_temporal,
        "seq_len": resolved_seq_len if spec.is_temporal else 1,
        "image_size": image_size,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "optimizer": "AdamW",
        "scheduler": "CosineAnnealingLR",
        "pos_weight": round(float(pos_weight), 6),
        "seed": seed,
        "pretrained": pretrained,
        "device": str(torch_device),
    }

    w_dir = Path(weights_dir)
    w_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = w_dir / f"{artifact_stem}.pth"
    torch.save(
        {
            "model_name": model_name,
            "input_channels": spec.input_channels,
            "is_temporal": spec.is_temporal,
            "config": run_config,
            "model_state_dict": best_state,
            "best_epoch": best_epoch,
            "validation_auc": val_video_auc,
            "val_metrics": val_eval.get("metrics", {}),
            "val_video_metrics": val_eval.get("video_metrics", {}),
            "test_metrics": test_eval.get("metrics", {}),
            "test_video_metrics": test_eval.get("video_metrics", {}),
        },
        ckpt_path,
    )
    ckpt_hash = sha256_file(ckpt_path)

    r_dir = Path(results_dir)
    pred_dir = r_dir / "predictions"
    val_pred_csv = save_raw_predictions_csv(
        val_eval.get("video_predictions", []),
        pred_dir / f"{artifact_stem}_val_predictions.csv",
    )
    test_pred_csv = save_raw_predictions_csv(
        test_eval.get("video_predictions", []),
        pred_dir / f"{artifact_stem}_test_predictions.csv",
    )

    result_payload = {
        "model_name": model_name,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "config": run_config,
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": ckpt_hash,
        "best_epoch": best_epoch,
        "train_losses": train_losses,
        "val_loss": round(float(val_eval.get("loss", 0.0)), 6),
        "test_loss": round(float(test_eval.get("loss", 0.0)), 6),
        "val_metrics": val_eval.get("metrics", {}),
        "val_video_metrics": val_eval.get("video_metrics", {}),
        "test_metrics": test_eval.get("metrics", {}),
        "test_video_metrics": test_eval.get("video_metrics", {}),
        "predictions_csv": {
            "val": str(val_pred_csv),
            "test": str(test_pred_csv),
        },
        "sanity_gate": {
            "passed": sanity_passed,
            "val_frame_auc": val_frame_auc,
            "val_video_auc": val_video_auc,
            "diagnostics": diagnostics,
        },
    }

    r_dir.mkdir(parents=True, exist_ok=True)
    result_json_path = r_dir / f"{artifact_stem}.json"
    result_json_path.write_text(json.dumps(result_payload, indent=2), encoding="utf-8")

    sidecar_path = ckpt_path.with_suffix(".json")
    sidecar_path.write_text(
        json.dumps(
            {
                "model_name": model_name,
                "checkpoint": str(ckpt_path.resolve()),
                "checkpoint_sha256": ckpt_hash,
                "config": run_config,
                "test_video_metrics": test_eval.get("video_metrics", {}),
                "sanity_gate": result_payload["sanity_gate"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    if enforce_sanity_gate and not sanity_passed:
        raise SanityGateError(
            f"Sanity gate failed for {model_name}: validation AUC remained at chance "
            f"(frame_auc={val_frame_auc:.4f}, video_auc={val_video_auc:.4f}). "
            f"Diagnostics: {json.dumps(diagnostics)}"
        )

    return result_payload


def run_all_baselines(
    splits: dict[str, list[ManifestRecord]],
    *,
    models: Sequence[str] = ALL_BASELINE_MODELS,
    epochs: int = 25,
    batch_size: int = 16,
    lr: float = 1e-4,
    weight_decay: float = 1e-5,
    seed: int = config.SEED,
    device: str = "cpu",
    image_size: int = config.IMAGE_SIZE,
    seq_len: int | None = None,
    pretrained: bool = False,
    workers: int = 0,
    data_root: str | Path | None = None,
    weights_dir: str | Path = config.WEIGHTS_DIR,
    results_dir: str | Path = config.RESULTS_DIR,
    enforce_sanity_gate: bool = True,
) -> dict[str, Any]:
    """Train all requested baseline and hybrid models under identical splits, seed, and config."""
    verify_no_identity_leakage(splits)
    summary_models: dict[str, Any] = {}
    for model_name in models:
        summary_models[model_name] = train_single_baseline(
            model_name,
            splits,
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
            weights_dir=weights_dir,
            results_dir=results_dir,
            enforce_sanity_gate=enforce_sanity_gate,
        )

    comparison = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "image_size": image_size,
        "models": {
            name: {
                "checkpoint_sha256": payload["checkpoint_sha256"],
                "test_video_metrics": payload["test_video_metrics"],
                "test_frame_metrics": payload["test_metrics"],
                "val_video_metrics": payload["val_video_metrics"],
                "predictions_csv": payload["predictions_csv"],
                "sanity_gate": payload["sanity_gate"],
            }
            for name, payload in summary_models.items()
        },
    }
    comp_path = Path(results_dir) / "baselines_comparison.json"
    comp_path.parent.mkdir(parents=True, exist_ok=True)
    comp_path.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    return comparison


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train all 6 baselines (VGG-16, ResNet-50, Xception, Xception+FFT, EfficientNet-B4+FFT, Hybrid)."
    )
    parser.add_argument("--splits-dir", type=Path, default=config.SPLITS_DIR)
    parser.add_argument("--data-root", type=Path, default=config.BASE_DIR)
    parser.add_argument("--weights-dir", type=Path, default=config.WEIGHTS_DIR)
    parser.add_argument("--results-dir", type=Path, default=config.RESULTS_DIR)
    parser.add_argument("--models", nargs="+", default=list(ALL_BASELINE_MODELS))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--image-size", type=int, default=config.IMAGE_SIZE)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--min-videos-per-class", type=int, default=100)
    parser.add_argument("--allow-chance-auc", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    splits = load_strict_splits(
        args.splits_dir,
        data_root=args.data_root,
        min_videos_per_class=args.min_videos_per_class,
    )
    comparison = run_all_baselines(
        splits,
        models=args.models,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        seed=args.seed,
        device=args.device,
        image_size=args.image_size,
        seq_len=args.seq_len,
        pretrained=args.pretrained,
        workers=args.workers,
        data_root=args.data_root,
        weights_dir=args.weights_dir,
        results_dir=args.results_dir,
        enforce_sanity_gate=not args.allow_chance_auc,
    )
    print(json.dumps(comparison, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
