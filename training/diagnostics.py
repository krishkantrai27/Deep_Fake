"""Ordered 8-step diagnostic suite for chance-level deepfake baseline runs."""

from __future__ import annotations

from collections import defaultdict
import logging
from pathlib import Path
import statistics
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler

from datasets.ingest import ManifestRecord
from datasets.splits import verify_no_identity_leakage

logger = logging.getLogger(__name__)

DIAGNOSTIC_ORDER: tuple[str, ...] = (
    "label_mapping",
    "label_balance_per_batch",
    "normalization_stats",
    "backbone_frozen_or_not",
    "learning_rate",
    "shuffling",
    "train_val_leakage",
    "video_level_aggregation",
)


def _check_label_mapping(
    splits: Mapping[str, Sequence[ManifestRecord]],
    sample_targets: list[torch.Tensor],
    criterion: nn.Module,
) -> dict[str, Any]:
    split_stats: dict[str, dict[str, int]] = {}
    mismatches = 0
    invalid_labels: set[int] = set()
    for split_name in ("train", "val"):
        records = splits.get(split_name, [])
        reals = 0
        fakes = 0
        for rec in records:
            lbl = int(rec.label)
            if lbl == 0:
                reals += 1
            elif lbl == 1:
                fakes += 1
            else:
                invalid_labels.add(lbl)
            expected_name = "fake" if lbl == 1 else "real"
            if rec.label_name and rec.label_name.strip().lower() != expected_name:
                mismatches += 1
        split_stats[split_name] = {"real": reals, "fake": fakes}

    tensor_dtypes = sorted({str(t.dtype) for t in sample_targets}) if sample_targets else []
    tensor_vals = sorted(
        {int(round(float(v))) for t in sample_targets for v in t.reshape(-1).tolist()}
    )
    pos_weight_val = None
    if hasattr(criterion, "pos_weight") and getattr(criterion, "pos_weight") is not None:
        pos_weight_val = round(float(criterion.pos_weight.detach().cpu().mean().item()), 6)

    passed = (
        not invalid_labels
        and mismatches == 0
        and split_stats["train"]["real"] > 0
        and split_stats["train"]["fake"] > 0
        and split_stats["val"]["real"] > 0
        and split_stats["val"]["fake"] > 0
        and (not tensor_vals or set(tensor_vals).issubset({0, 1}))
    )
    finding = (
        f"train={split_stats['train']}, val={split_stats['val']}, "
        f"mismatches={mismatches}, dtypes={tensor_dtypes}, pos_weight={pos_weight_val}"
    )
    return {
        "name": "label_mapping",
        "passed": passed,
        "finding": finding,
        "details": {
            "split_stats": split_stats,
            "label_name_mismatches": mismatches,
            "invalid_labels": sorted(invalid_labels),
            "tensor_dtypes": tensor_dtypes,
            "tensor_values": tensor_vals,
            "pos_weight": pos_weight_val,
        },
    }


def _check_label_balance_per_batch(
    sample_targets: list[torch.Tensor],
) -> dict[str, Any]:
    batch_ratios: list[float] = []
    single_class_batches = 0
    for targets in sample_targets:
        flat = [int(round(float(v))) for v in targets.reshape(-1).tolist()]
        if not flat:
            continue
        fakes = sum(flat)
        ratio = fakes / len(flat)
        batch_ratios.append(ratio)
        if fakes == 0 or fakes == len(flat):
            single_class_batches += 1

    min_ratio = round(min(batch_ratios), 4) if batch_ratios else 0.0
    max_ratio = round(max(batch_ratios), 4) if batch_ratios else 0.0
    mean_ratio = round(statistics.mean(batch_ratios), 4) if batch_ratios else 0.0
    passed = bool(batch_ratios) and min_ratio < 1.0 and max_ratio > 0.0 and single_class_batches < len(batch_ratios)
    finding = (
        f"inspected_batches={len(batch_ratios)}, fake_ratio_min={min_ratio}, "
        f"max={max_ratio}, mean={mean_ratio}, single_class_batches={single_class_batches}"
    )
    return {
        "name": "label_balance_per_batch",
        "passed": passed,
        "finding": finding,
        "details": {
            "inspected_batches": len(batch_ratios),
            "fake_ratio_min": min_ratio,
            "fake_ratio_max": max_ratio,
            "fake_ratio_mean": mean_ratio,
            "single_class_batches": single_class_batches,
        },
    }


def _check_normalization_stats(
    sample_inputs: list[torch.Tensor],
    sample_targets: list[torch.Tensor],
) -> dict[str, Any]:
    if not sample_inputs:
        return {
            "name": "normalization_stats",
            "passed": False,
            "finding": "No input batches available to measure normalization stats.",
            "details": {},
        }

    stacked = torch.cat([x.detach().cpu().float() for x in sample_inputs], dim=0)
    targets_cat = torch.cat([y.detach().cpu().float().reshape(-1) for y in sample_targets], dim=0)
    channel_means = [round(float(stacked[:, c].mean().item()), 4) for c in range(stacked.size(1))]
    channel_stds = [round(float(stacked[:, c].std(unbiased=False).item()), 4) for c in range(stacked.size(1))]
    has_nan = bool(torch.isnan(stacked).any().item() or torch.isinf(stacked).any().item())

    real_mask = targets_cat < 0.5
    fake_mask = targets_cat >= 0.5
    real_mean = float(stacked[real_mask].mean().item()) if bool(real_mask.any().item()) else 0.0
    fake_mean = float(stacked[fake_mask].mean().item()) if bool(fake_mask.any().item()) else 0.0
    class_mean_diff = round(abs(fake_mean - real_mean), 6)

    passed = (
        not has_nan
        and all(s > 1e-4 for s in channel_stds)
        and all(-10.0 <= m <= 10.0 for m in channel_means)
    )
    finding = (
        f"channel_means={channel_means}, channel_stds={channel_stds}, "
        f"has_nan_or_inf={has_nan}, real_vs_fake_mean_diff={class_mean_diff}"
    )
    return {
        "name": "normalization_stats",
        "passed": passed,
        "finding": finding,
        "details": {
            "channel_means": channel_means,
            "channel_stds": channel_stds,
            "min": round(float(stacked.min().item()), 4),
            "max": round(float(stacked.max().item()), 4),
            "has_nan_or_inf": has_nan,
            "real_vs_fake_mean_diff": class_mean_diff,
        },
    }


def _check_backbone_frozen_or_not(
    model: nn.Module,
    criterion: nn.Module,
    sample_inputs: list[torch.Tensor],
    sample_targets: list[torch.Tensor],
    device: torch.device | str,
) -> dict[str, Any]:
    total_params = 0
    trainable_params = 0
    backbone_trainable = 0
    head_trainable = 0
    bn_layers = 0
    bn_tracking = 0

    for name, param in model.named_parameters():
        numel = int(param.numel())
        total_params += numel
        if param.requires_grad:
            trainable_params += numel
            if "head" in name or "classifier" in name or ".fc" in name or name.startswith("fc"):
                head_trainable += numel
            else:
                backbone_trainable += numel

    for mod in model.modules():
        if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            bn_layers += 1
            if mod.track_running_stats:
                bn_tracking += 1

    grad_norm_total = 0.0
    backbone_grad_norm = 0.0
    if sample_inputs and sample_targets and trainable_params > 0:
        was_training = model.training
        model.train()
        model.zero_grad(set_to_none=True)
        probe_x = sample_inputs[0].to(device)
        probe_y = sample_targets[0].to(device).reshape(-1)
        out = model(probe_x)
        logits = out[0] if isinstance(out, tuple) else out
        loss = criterion(logits.reshape(-1), probe_y)
        loss.backward()
        sq_total = 0.0
        sq_backbone = 0.0
        for name, param in model.named_parameters():
            if param.grad is None:
                continue
            g_sq = float(param.grad.detach().float().pow(2).sum().item())
            sq_total += g_sq
            if "head" not in name and "classifier" not in name and ".fc" not in name and not name.startswith("fc"):
                sq_backbone += g_sq
        grad_norm_total = round(sq_total ** 0.5, 6)
        backbone_grad_norm = round(sq_backbone ** 0.5, 6)
        model.zero_grad(set_to_none=True)
        model.train(was_training)

    passed = trainable_params > 0 and backbone_trainable > 0 and grad_norm_total > 0.0
    finding = (
        f"trainable={trainable_params}/{total_params}, backbone_trainable={backbone_trainable}, "
        f"head_trainable={head_trainable}, total_grad_norm={grad_norm_total}, backbone_grad_norm={backbone_grad_norm}"
    )
    return {
        "name": "backbone_frozen_or_not",
        "passed": passed,
        "finding": finding,
        "details": {
            "total_params": total_params,
            "trainable_params": trainable_params,
            "backbone_trainable_params": backbone_trainable,
            "head_trainable_params": head_trainable,
            "bn_layers": bn_layers,
            "bn_tracking": bn_tracking,
            "total_grad_norm": grad_norm_total,
            "backbone_grad_norm": backbone_grad_norm,
        },
    }


def _check_learning_rate(
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    train_losses: Sequence[float],
) -> dict[str, Any]:
    lrs = [float(group["lr"]) for group in optimizer.param_groups]
    last_lrs = (
        [float(v) for v in scheduler.get_last_lr()]
        if scheduler is not None and hasattr(scheduler, "get_last_lr")
        else lrs
    )
    loss_delta = (
        round(float(train_losses[-1] - train_losses[0]), 6)
        if len(train_losses) >= 2
        else 0.0
    )
    passed = all(lr > 0.0 for lr in lrs)
    finding = f"group_lrs={lrs}, scheduler_last_lrs={last_lrs}, train_loss_delta={loss_delta}"
    return {
        "name": "learning_rate",
        "passed": passed,
        "finding": finding,
        "details": {
            "optimizer": type(optimizer).__name__,
            "group_lrs": lrs,
            "scheduler": type(scheduler).__name__ if scheduler is not None else None,
            "scheduler_last_lrs": last_lrs,
            "train_loss_delta": loss_delta,
        },
    }


def _check_shuffling(
    train_loader: DataLoader | None,
    val_loader: DataLoader | None,
    sample_targets: list[torch.Tensor],
) -> dict[str, Any]:
    train_sampler = type(train_loader.sampler).__name__ if train_loader is not None else None
    val_sampler = type(val_loader.sampler).__name__ if val_loader is not None else None
    train_uses_random = bool(train_loader is not None and isinstance(train_loader.sampler, RandomSampler))
    val_uses_seq = bool(val_loader is None or isinstance(val_loader.sampler, SequentialSampler))

    flat_labels = [int(round(float(v))) for t in sample_targets for v in t.reshape(-1).tolist()]
    transitions = sum(
        1 for i in range(1, len(flat_labels)) if flat_labels[i] != flat_labels[i - 1]
    )
    passed = train_uses_random and val_uses_seq and (len(flat_labels) < 4 or transitions >= 2)
    finding = (
        f"train_sampler={train_sampler}, val_sampler={val_sampler}, "
        f"sample_label_transitions={transitions}/{max(len(flat_labels) - 1, 0)}"
    )
    return {
        "name": "shuffling",
        "passed": passed,
        "finding": finding,
        "details": {
            "train_sampler": train_sampler,
            "val_sampler": val_sampler,
            "train_uses_random_sampler": train_uses_random,
            "val_uses_sequential_sampler": val_uses_seq,
            "sample_label_transitions": transitions,
        },
    }


def _check_train_val_leakage(
    splits: Mapping[str, Sequence[ManifestRecord]],
    data_root: str | Path | None,
) -> dict[str, Any]:
    subset = {"train": list(splits.get("train", [])), "val": list(splits.get("val", []))}
    leakage_error: str | None = None
    try:
        verify_no_identity_leakage(
            subset,
            data_root=Path(data_root) if data_root is not None else None,
            check_frame_hashes=True,
        )
    except AssertionError as exc:
        leakage_error = str(exc)

    passed = leakage_error is None
    finding = "zero train/val identity, group, video, or hash overlap" if passed else leakage_error
    return {
        "name": "train_val_leakage",
        "passed": passed,
        "finding": finding,
        "details": {
            "leakage_detected": not passed,
            "error": leakage_error,
        },
    }


def _check_video_level_aggregation(
    val_eval: Mapping[str, Any],
    splits: Mapping[str, Sequence[ManifestRecord]],
) -> dict[str, Any]:
    val_records = splits.get("val", [])
    labels_by_vid: dict[str, set[int]] = defaultdict(set)
    for rec in val_records:
        labels_by_vid[rec.effective_video_id()].add(int(rec.label))

    mixed_label_videos = sorted(vid for vid, lbls in labels_by_vid.items() if len(lbls) > 1)
    frame_probs = [float(p) for p in val_eval.get("probabilities", [])]
    video_rows = list(val_eval.get("video_predictions", []))
    video_scores = [float(r["score"]) for r in video_rows]
    frame_auc = float(val_eval.get("metrics", {}).get("auc", 0.5))
    video_auc = float(val_eval.get("video_metrics", {}).get("auc", frame_auc))

    frame_std = round(statistics.pstdev(frame_probs), 6) if len(frame_probs) > 1 else 0.0
    video_std = round(statistics.pstdev(video_scores), 6) if len(video_scores) > 1 else 0.0
    passed = not mixed_label_videos and len(video_rows) > 0 and video_std > 1e-4

    finding = (
        f"val_videos={len(video_rows)}, val_frames={len(frame_probs)}, "
        f"mixed_label_videos={len(mixed_label_videos)}, frame_auc={frame_auc:.4f}, "
        f"video_auc={video_auc:.4f}, video_score_std={video_std}"
    )
    return {
        "name": "video_level_aggregation",
        "passed": passed,
        "finding": finding,
        "details": {
            "val_videos": len(video_rows),
            "val_frames": len(frame_probs),
            "mixed_label_videos": mixed_label_videos,
            "val_frame_auc": round(frame_auc, 4),
            "val_video_auc": round(video_auc, 4),
            "frame_score_std": frame_std,
            "video_score_std": video_std,
        },
    }


def diagnose_chance_baseline(
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    criterion: nn.Module,
    train_loader: DataLoader | None,
    val_loader: DataLoader | None,
    splits: Mapping[str, Sequence[ManifestRecord]],
    val_eval: Mapping[str, Any],
    train_losses: Sequence[float],
    device: torch.device | str = "cpu",
    data_root: str | Path | None = None,
    max_probe_batches: int = 8,
) -> dict[str, Any]:
    """Run and report all 8 chance-AUC diagnostic checks in prescribed order."""
    sample_inputs: list[torch.Tensor] = []
    sample_targets: list[torch.Tensor] = []
    if train_loader is not None:
        for batch_idx, (inputs, targets, _meta) in enumerate(train_loader):
            sample_inputs.append(inputs.detach().cpu())
            sample_targets.append(targets.detach().cpu())
            if batch_idx + 1 >= max_probe_batches:
                break

    checks = [
        _check_label_mapping(splits, sample_targets, criterion),
        _check_label_balance_per_batch(sample_targets),
        _check_normalization_stats(sample_inputs, sample_targets),
        _check_backbone_frozen_or_not(model, criterion, sample_inputs, sample_targets, device),
        _check_learning_rate(optimizer, scheduler, train_losses),
        _check_shuffling(train_loader, val_loader, sample_targets),
        _check_train_val_leakage(splits, data_root),
        _check_video_level_aggregation(val_eval, splits),
    ]

    for idx, item in enumerate(checks, start=1):
        logger.warning(
            "Chance-AUC Diagnostic %d/8 [%s] passed=%s | %s",
            idx,
            item["name"],
            item["passed"],
            item["finding"],
        )

    return {
        "order": list(DIAGNOSTIC_ORDER),
        "checks": checks,
        "by_name": {item["name"]: item for item in checks},
    }


def format_diagnostics_report(diagnostics: Mapping[str, Any]) -> str:
    """Format the 8 ordered chance-AUC diagnostic checks as a readable multi-line report."""
    checks = list(diagnostics.get("checks", []))
    lines = ["Ordered Chance-AUC Diagnostics (1-8):"]
    for idx, item in enumerate(checks, start=1):
        status = "PASS" if item.get("passed") else "FAIL"
        lines.append(f"  {idx}. [{status}] {item.get('name')}: {item.get('finding')}")
    return "\n".join(lines)
