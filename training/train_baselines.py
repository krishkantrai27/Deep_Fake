"""Unified reproducible trainer for all six baseline and proposed models."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import Any, Sequence

import torch
import torch.nn as nn

import config
from datasets.ingest import ManifestRecord, load_manifest
from datasets.sequence import get_sequence_dataloaders
from datasets.splits import validate_min_videos_per_class, verify_no_identity_leakage
from models import MODEL_REGISTRY, create_detector_model, default_sequence_length, get_model_spec
from training.dataset_loader import get_dataloaders
from training.diagnostics import diagnose_chance_baseline, format_diagnostics_report
from training.evaluation import evaluate_baseline
from training.losses import compute_pos_weight, get_weighted_bce_loss
from training.metrics import (
    bootstrap_auc_ci,
    save_frame_predictions_csv,
    save_raw_predictions_csv,
    sha256_file,
)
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

SANITY_AFTER_EPOCH = 3
SANITY_CHANCE_TOLERANCE = 0.05


class SanityGateError(RuntimeError):
    """Raised when validation AUC stays near chance (within 0.05 of 0.50)."""


def is_chance_auc_within_tolerance(
    val_auc: float,
    *,
    tolerance: float = SANITY_CHANCE_TOLERANCE,
) -> bool:
    """Return True when validation AUC lies within tolerance of random chance (0.50)."""
    return abs(float(val_auc) - 0.5) <= tolerance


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


def _git_commit_hash(repo_root: Path = config.BASE_DIR) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _save_epoch_resume_checkpoint(resume_path: Path, payload: dict[str, Any]) -> None:
    resume_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = resume_path.with_suffix(".pth.tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, resume_path)


def _run_and_persist_ordered_diagnostics(
    *,
    model_name: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    criterion: nn.Module,
    train_loader: Any,
    val_loader: Any,
    splits: dict[str, list[ManifestRecord]],
    val_eval: dict[str, Any],
    train_losses: Sequence[float],
    torch_device: torch.device,
    data_root: str | Path | None,
    results_dir: str | Path,
    artifact_stem: str,
) -> dict[str, Any]:
    diagnostics = diagnose_chance_auc(model_name, val_eval, train_losses, splits)
    ordered_diagnostics = diagnose_chance_baseline(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        criterion=criterion,
        train_loader=train_loader,
        val_loader=val_loader,
        splits=splits,
        val_eval=val_eval,
        train_losses=train_losses,
        device=torch_device,
        data_root=data_root,
    )
    diagnostics["ordered_diagnostics"] = ordered_diagnostics
    print(format_diagnostics_report(ordered_diagnostics))
    diag_path = Path(results_dir) / f"{artifact_stem}_diagnostics.json"
    diag_path.parent.mkdir(parents=True, exist_ok=True)
    diag_path.write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    return diagnostics


def _infer_source_kinds_from_splits(splits: dict[str, list[ManifestRecord]]) -> list[str]:
    all_records = [rec for recs in splits.values() for rec in recs]
    if not all_records:
        return ["video"]
    kinds = {
        "image" if str(rec.compression).strip().lower() == "image" else "video"
        for rec in all_records
    }
    return sorted(kinds)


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
    early_stopping_patience: int | None = None,
    early_stopping_min_delta: float = 1e-4,
    n_bootstrap: int = 1000,
    frame_preds_csv_path: str | Path | None = None,
    source_kinds: Sequence[str] | None = None,
    use_amp: bool | None = None,
    grad_accum_steps: int = 1,
    min_val_auc: float | None = None,
    resume: bool = False,
    checkpoint_every_epoch: bool = True,
    fold_index: int | None = None,
    sequence_sample_mode: str = "uniform_video",
) -> dict[str, Any]:
    """Train and evaluate one model under reproducible seed, config, and artifact logging."""
    if grad_accum_steps < 1:
        raise ValueError(f"grad_accum_steps must be >= 1, got {grad_accum_steps}")
    spec = get_model_spec(model_name)
    resolved_kinds = list(source_kinds) if source_kinds is not None else _infer_source_kinds_from_splits(splits)
    if spec.is_temporal and not any(str(k).strip().lower() == "video" for k in resolved_kinds):
        return {
            "model_name": model_name,
            "status": "not_applicable",
            "applicable": False,
            "skipped": True,
            "is_temporal": True,
            "reason": "Source is image-only; temporal sequence models are not applicable.",
        }
    artifact_stem = artifact_tag or model_name
    set_seed(seed, deterministic=True)
    torch_device = torch.device(
        device if (device == "cpu" or torch.cuda.is_available()) else "cpu"
    )
    amp_enabled = (
        torch_device.type == "cuda"
        if use_amp is None
        else (bool(use_amp) and torch_device.type == "cuda")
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
            sample_mode=sequence_sample_mode,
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
    epochs_without_improvement = 0
    early_stopped_epoch: int | None = None
    best_state: dict[str, Any] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    train_losses: list[float] = []
    epoch_history: list[dict[str, Any]] = []
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    resume_path = Path(weights_dir) / f"{artifact_stem}_resume.pth"
    start_epoch = 1
    resumed_from_epoch: int | None = None
    accumulated_train_time = 0.0

    if resume and resume_path.is_file():
        resume_ckpt = torch.load(resume_path, map_location="cpu")
        if resume_ckpt.get("model_name") == model_name and int(resume_ckpt.get("seed", -1)) == int(seed):
            model.load_state_dict(resume_ckpt["model_state_dict"])
            optimizer.load_state_dict(resume_ckpt["optimizer_state_dict"])
            scheduler.load_state_dict(resume_ckpt["scheduler_state_dict"])
            if "scaler_state_dict" in resume_ckpt and amp_enabled:
                scaler.load_state_dict(resume_ckpt["scaler_state_dict"])
            best_val_auc = float(resume_ckpt.get("best_val_auc", -1.0))
            best_epoch = int(resume_ckpt.get("best_epoch", 1))
            epochs_without_improvement = int(resume_ckpt.get("epochs_without_improvement", 0))
            early_stopped_epoch = resume_ckpt.get("early_stopped_epoch")
            best_state = resume_ckpt.get("best_state", best_state)
            train_losses = list(resume_ckpt.get("train_losses", []))
            epoch_history = list(resume_ckpt.get("epoch_history", []))
            accumulated_train_time = float(resume_ckpt.get("accumulated_train_time_seconds", 0.0))
            resumed_from_epoch = int(resume_ckpt.get("epoch", 0))
            start_epoch = resumed_from_epoch + 1
            logger.info("Resumed [%s] seed=%d from epoch %d.", model_name, seed, resumed_from_epoch)

    train_loader = loaders.get("train")
    val_loader = loaders.get("val")
    test_loader = loaders.get("test")

    if early_stopped_epoch is None:
        for epoch in range(start_epoch, epochs + 1):
            epoch_t0 = time.perf_counter()
            model.train()
            epoch_loss = 0.0
            batches = 0
            if train_loader is not None:
                optimizer.zero_grad(set_to_none=True)
                for step_idx, (inputs, targets, _meta) in enumerate(train_loader, start=1):
                    inputs = inputs.to(torch_device)
                    targets = targets.to(torch_device)
                    with torch.amp.autocast(device_type=torch_device.type, enabled=amp_enabled):
                        out = model(inputs)
                        logits = out[0] if isinstance(out, tuple) else out
                        logits = logits.reshape(-1)
                        targets_flat = targets.reshape(-1)
                        raw_loss = criterion(logits.float(), targets_flat.float())
                    scaled_loss = raw_loss / grad_accum_steps
                    scaler.scale(scaled_loss).backward()
                    epoch_loss += float(raw_loss.item())
                    batches += 1
                    if step_idx % grad_accum_steps == 0:
                        scaler.unscale_(optimizer)
                        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)
                if batches > 0 and batches % grad_accum_steps != 0:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)

            current_lr = float(optimizer.param_groups[0]["lr"])
            scheduler.step()
            avg_train_loss = epoch_loss / max(batches, 1)
            train_losses.append(round(avg_train_loss, 6))

            val_eval_epoch = (
                evaluate_baseline(
                    model,
                    val_loader,
                    device=torch_device,
                    criterion=criterion,
                    compute_roc=False,
                    use_amp=amp_enabled,
                )
                if val_loader is not None
                else {"metrics": {}, "video_metrics": {}, "loss": 0.0}
            )
            val_epoch_loss = float(val_eval_epoch.get("loss", 0.0))
            val_epoch_frame_auc = float(val_eval_epoch.get("metrics", {}).get("auc", 0.5))
            val_score_auc = float(
                val_eval_epoch.get("video_metrics", {}).get(
                    "auc",
                    val_epoch_frame_auc,
                )
            )
            improved = val_score_auc > best_val_auc + early_stopping_min_delta
            if improved or best_val_auc < 0.0:
                best_val_auc = val_score_auc
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            epoch_elapsed = time.perf_counter() - epoch_t0
            accumulated_train_time += epoch_elapsed

            logger.info(
                "Epoch %d/%d [%s] | train_loss=%.4f | val_loss=%.4f | val_frame_auc=%.4f | val_video_auc=%.4f | lr=%.2e | time=%.2fs",
                epoch,
                epochs,
                model_name,
                avg_train_loss,
                val_epoch_loss,
                val_epoch_frame_auc,
                val_score_auc,
                current_lr,
                epoch_elapsed,
            )
            epoch_history.append(
                {
                    "epoch": epoch,
                    "train_loss": round(avg_train_loss, 6),
                    "val_loss": round(val_epoch_loss, 6),
                    "val_frame_auc": round(val_epoch_frame_auc, 4),
                    "val_video_auc": round(val_score_auc, 4),
                    "lr": current_lr,
                    "epoch_time_seconds": round(epoch_elapsed, 3),
                    "is_best": bool(improved or epoch == 1 and best_epoch == 1),
                }
            )
            if early_stopping_patience is not None and epochs_without_improvement >= early_stopping_patience:
                early_stopped_epoch = epoch

            if checkpoint_every_epoch:
                _save_epoch_resume_checkpoint(
                    resume_path,
                    {
                        "epoch": epoch,
                        "model_name": model_name,
                        "seed": seed,
                        "epochs": epochs,
                        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "scaler_state_dict": scaler.state_dict(),
                        "best_val_auc": best_val_auc,
                        "best_epoch": best_epoch,
                        "epochs_without_improvement": epochs_without_improvement,
                        "early_stopped_epoch": early_stopped_epoch,
                        "best_state": best_state,
                        "train_losses": train_losses,
                        "epoch_history": epoch_history,
                        "accumulated_train_time_seconds": accumulated_train_time,
                    },
                )

            if (
                enforce_sanity_gate
                and val_loader is not None
                and epoch > SANITY_AFTER_EPOCH
                and is_chance_auc_within_tolerance(val_score_auc)
                and is_chance_auc_within_tolerance(val_epoch_frame_auc)
            ):
                diagnostics = _run_and_persist_ordered_diagnostics(
                    model_name=model_name,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    criterion=criterion,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    splits=splits,
                    val_eval=val_eval_epoch,
                    train_losses=train_losses,
                    torch_device=torch_device,
                    data_root=data_root,
                    results_dir=results_dir,
                    artifact_stem=artifact_stem,
                )
                raise SanityGateError(
                    f"Sanity gate failed after epoch {SANITY_AFTER_EPOCH} (at epoch {epoch}) for {model_name}: "
                    f"validation AUC within {SANITY_CHANCE_TOLERANCE:.2f} of 0.50 "
                    f"(frame_auc={val_epoch_frame_auc:.4f}, video_auc={val_score_auc:.4f}). "
                    f"Diagnostics: {json.dumps(diagnostics)}"
                )

            if early_stopped_epoch is not None:
                logger.info(
                    "Early stopping [%s] at epoch %d (best val AUC %.4f at epoch %d).",
                    model_name,
                    epoch,
                    best_val_auc,
                    best_epoch,
                )
                break

    model.load_state_dict(best_state)

    val_eval = (
        evaluate_baseline(
            model,
            val_loader,
            device=torch_device,
            criterion=criterion,
            compute_roc=True,
            use_amp=amp_enabled,
        )
        if val_loader is not None
        else {"metrics": {}, "video_metrics": {}, "video_predictions": [], "frame_predictions": [], "loss": 0.0, "probabilities": [], "labels": []}
    )
    test_eval = (
        evaluate_baseline(
            model,
            test_loader,
            device=torch_device,
            criterion=criterion,
            compute_roc=True,
            use_amp=amp_enabled,
        )
        if test_loader is not None
        else {"metrics": {}, "video_metrics": {}, "video_predictions": [], "frame_predictions": [], "loss": 0.0, "probabilities": [], "labels": []}
    )

    test_frame_metrics = dict(test_eval.get("metrics", {}))
    test_video_metrics = dict(test_eval.get("video_metrics", {}))
    test_frame_probs = [float(p) for p in test_eval.get("probabilities", [])]
    test_frame_labels = [int(y) for y in test_eval.get("labels", [])]
    test_frame_vids = [str(v) for v in test_eval.get("video_ids", [])]
    if test_frame_probs and len(set(test_frame_labels)) >= 2:
        f_auc, f_lo, f_hi = bootstrap_auc_ci(
            test_frame_probs,
            test_frame_labels,
            video_ids=test_frame_vids if len(test_frame_vids) == len(test_frame_probs) else None,
            aggregate="frame",
            n_bootstrap=n_bootstrap,
            confidence=0.95,
            seed=seed,
        )
        test_frame_metrics["auc_ci_95"] = [f_lo, f_hi]
        test_frame_metrics["auc_bootstrap_point"] = f_auc

    test_vid_rows = test_eval.get("video_predictions", [])
    test_vid_probs = [float(r["score"]) for r in test_vid_rows]
    test_vid_labels = [int(r["label"]) for r in test_vid_rows]
    test_vid_ids = [str(r["video_id"]) for r in test_vid_rows]
    if test_vid_probs and len(set(test_vid_labels)) >= 2:
        v_auc, v_lo, v_hi = bootstrap_auc_ci(
            test_vid_probs,
            test_vid_labels,
            video_ids=test_vid_ids,
            aggregate="video",
            n_bootstrap=n_bootstrap,
            confidence=0.95,
            seed=seed,
        )
        test_video_metrics["auc_ci_95"] = [v_lo, v_hi]
        test_video_metrics["auc_bootstrap_point"] = v_auc

    val_frame_auc = float(val_eval.get("metrics", {}).get("auc", 0.5))
    val_video_auc = float(val_eval.get("video_metrics", {}).get("auc", val_frame_auc))
    within_chance_band = (
        is_chance_auc_within_tolerance(val_frame_auc)
        and is_chance_auc_within_tolerance(val_video_auc)
    )
    sanity_passed = (
        max(val_frame_auc, val_video_auc) > 0.50 + 1e-4
        and not (epochs > SANITY_AFTER_EPOCH and within_chance_band)
    )
    diagnostics: dict[str, Any] | None = None
    best_ckpt_val_auc = max(val_frame_auc, val_video_auc)
    min_val_auc_passed = True if min_val_auc is None else (best_ckpt_val_auc >= float(min_val_auc))
    if not sanity_passed or (not min_val_auc_passed and is_chance_auc_within_tolerance(best_ckpt_val_auc)):
        diagnostics = _run_and_persist_ordered_diagnostics(
            model_name=model_name,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            criterion=criterion,
            train_loader=train_loader,
            val_loader=val_loader,
            splits=splits,
            val_eval=val_eval,
            train_losses=train_losses,
            torch_device=torch_device,
            data_root=data_root,
            results_dir=results_dir,
            artifact_stem=artifact_stem,
        )

    git_commit_hash = _git_commit_hash()
    run_config = {
        "model_name": model_name,
        "input_channels": spec.input_channels,
        "is_temporal": spec.is_temporal,
        "seq_len": resolved_seq_len if spec.is_temporal else 1,
        "sequence_sample_mode": sequence_sample_mode if spec.is_temporal else None,
        "image_size": image_size,
        "epochs": epochs,
        "batch_size": batch_size,
        "grad_accum_steps": grad_accum_steps,
        "effective_batch_size": batch_size * grad_accum_steps,
        "use_amp": amp_enabled,
        "lr": lr,
        "weight_decay": weight_decay,
        "optimizer": "AdamW",
        "scheduler": "CosineAnnealingLR",
        "pos_weight": round(float(pos_weight), 6),
        "seed": seed,
        "pretrained": pretrained,
        "device": str(torch_device),
        "early_stopping_patience": early_stopping_patience,
        "min_val_auc": min_val_auc,
        "n_bootstrap": n_bootstrap,
        "git_commit_hash": git_commit_hash,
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
            "test_metrics": test_frame_metrics,
            "test_video_metrics": test_video_metrics,
        },
        ckpt_path,
    )
    ckpt_hash = sha256_file(ckpt_path)

    r_dir = Path(results_dir)
    pred_dir = r_dir / "predictions"
    val_frame_rows = val_eval.get("frame_predictions", [])
    test_frame_rows = test_eval.get("frame_predictions", [])
    if fold_index is not None:
        val_frame_rows = [{**row, "fold": int(fold_index)} for row in val_frame_rows]
        test_frame_rows = [{**row, "fold": int(fold_index)} for row in test_frame_rows]
    val_pred_csv = save_raw_predictions_csv(
        val_eval.get("video_predictions", []),
        pred_dir / f"{artifact_stem}_val_predictions.csv",
    )
    val_frame_pred_csv = save_frame_predictions_csv(
        val_frame_rows,
        pred_dir / f"{artifact_stem}_val_frame_predictions.csv",
        include_fold=(fold_index is not None),
    )
    test_pred_csv = save_raw_predictions_csv(
        test_eval.get("video_predictions", []),
        pred_dir / f"{artifact_stem}_test_predictions.csv",
    )
    test_frame_pred_csv = save_frame_predictions_csv(
        test_frame_rows,
        pred_dir / f"{artifact_stem}_test_frame_predictions.csv",
        include_fold=(fold_index is not None),
    )
    preds_map: dict[str, str] = {
        "val": str(val_pred_csv),
        "val_frames": str(val_frame_pred_csv),
        "test": str(test_pred_csv),
        "test_frames": str(test_frame_pred_csv),
    }
    if frame_preds_csv_path is not None:
        canonical_frame_csv = save_frame_predictions_csv(
            test_eval.get("frame_predictions", []),
            frame_preds_csv_path,
        )
        preds_map["preds_baseline"] = str(canonical_frame_csv)

    config_json_path = r_dir / f"{artifact_stem}_config.json"
    config_json_path.parent.mkdir(parents=True, exist_ok=True)
    config_json_path.write_text(json.dumps(run_config, indent=2), encoding="utf-8")

    result_payload = {
        "model_name": model_name,
        "fold": fold_index,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "git_commit_hash": git_commit_hash,
        "config": run_config,
        "config_path": str(config_json_path),
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": ckpt_hash,
        "resume_checkpoint": str(resume_path) if checkpoint_every_epoch else None,
        "resumed_from_epoch": resumed_from_epoch,
        "best_epoch": best_epoch,
        "early_stopped_epoch": early_stopped_epoch,
        "train_time_seconds": round(accumulated_train_time, 3),
        "epoch_history": epoch_history,
        "train_losses": train_losses,
        "val_loss": round(float(val_eval.get("loss", 0.0)), 6),
        "test_loss": round(float(test_eval.get("loss", 0.0)), 6),
        "val_metrics": val_eval.get("metrics", {}),
        "val_video_metrics": val_eval.get("video_metrics", {}),
        "test_metrics": test_frame_metrics,
        "test_video_metrics": test_video_metrics,
        "frame_metrics": test_frame_metrics,
        "video_metrics": test_video_metrics,
        "predictions_csv": preds_map,
        "sanity_gate": {
            "passed": sanity_passed and min_val_auc_passed,
            "val_frame_auc": val_frame_auc,
            "val_video_auc": val_video_auc,
            "min_val_auc": min_val_auc,
            "min_val_auc_passed": min_val_auc_passed,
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
                "seed": seed,
                "git_commit_hash": git_commit_hash,
                "checkpoint": str(ckpt_path.resolve()),
                "checkpoint_sha256": ckpt_hash,
                "train_time_seconds": round(accumulated_train_time, 3),
                "config": run_config,
                "test_video_metrics": test_video_metrics,
                "test_frame_metrics": test_frame_metrics,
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

    if not min_val_auc_passed:
        raise SanityGateError(
            f"Validation AUC stop gate triggered for {model_name}: "
            f"best_val_auc={best_ckpt_val_auc:.4f} < required {float(min_val_auc):.2f}."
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
    source_kinds: Sequence[str] | None = None,
    use_amp: bool | None = None,
    grad_accum_steps: int = 1,
    min_val_auc: float | None = None,
    resume: bool = False,
    checkpoint_every_epoch: bool = True,
    fold_index: int | None = None,
    sequence_sample_mode: str = "uniform_video",
) -> dict[str, Any]:
    """Train all requested baseline and hybrid models under identical splits, seed, and config."""
    verify_no_identity_leakage(splits)
    resolved_kinds = list(source_kinds) if source_kinds is not None else _infer_source_kinds_from_splits(splits)
    summary_models: dict[str, Any] = {}
    skipped_models: dict[str, Any] = {}
    for model_name in models:
        payload = train_single_baseline(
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
            source_kinds=resolved_kinds,
            use_amp=use_amp,
            grad_accum_steps=grad_accum_steps,
            min_val_auc=min_val_auc,
            resume=resume,
            checkpoint_every_epoch=checkpoint_every_epoch,
        )
        if payload.get("skipped"):
            skipped_models[model_name] = payload
            logger.info("Skipped temporal model %s: %s", model_name, payload.get("reason"))
        else:
            summary_models[model_name] = payload

    comparison = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "image_size": image_size,
        "source_kinds": resolved_kinds,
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
        "skipped_models": skipped_models,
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
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--min-val-auc", type=float, default=None)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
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
            use_amp=False if args.no_amp else None,
            grad_accum_steps=args.grad_accum_steps,
            min_val_auc=args.min_val_auc,
            resume=args.resume,
        )
    except SanityGateError as exc:
        logger.error("%s", exc)
        print(str(exc), file=sys.stderr)
        return 1
    print(json.dumps(comparison, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
