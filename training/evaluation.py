"""Model evaluation logic for frame-level and sequence-level deepfake detection."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from training.metrics import (
    aggregate_frame_predictions_by_video,
    calculate_roc_curve,
    compute_all_metrics,
)


def _extract_meta_column(
    metadata: Any,
    key: str,
    batch_size: int,
    fallback: str,
) -> list[str]:
    if isinstance(metadata, dict) and key in metadata:
        vals = metadata[key]
        if isinstance(vals, (list, tuple)):
            return [str(v) for v in vals]
        return [str(vals)] * batch_size
    return [fallback] * batch_size


def evaluate_baseline(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device | str = "cpu",
    criterion: nn.Module | None = None,
    compute_roc: bool = True,
    use_amp: bool | None = None,
) -> dict[str, Any]:
    """Evaluate a frame-level or temporal model and compute frame- and video-level metrics."""
    model.eval()
    if criterion is None:
        criterion = nn.BCEWithLogitsLoss()
    torch_device = torch.device(device)
    amp_enabled = (torch_device.type == "cuda") if use_amp is None else (bool(use_amp) and torch_device.type == "cuda")

    total_loss = 0.0
    total_samples = 0
    all_logits: list[float] = []
    all_probabilities: list[float] = []
    all_labels: list[int] = []
    all_manipulations: list[str] = []
    all_video_ids: list[str] = []
    all_frame_ids: list[str] = []

    with torch.inference_mode():
        for batch_idx, batch in enumerate(dataloader):
            images, targets, metadata = batch
            images = images.to(torch_device)
            targets = targets.to(torch_device)

            with torch.amp.autocast(device_type=torch_device.type, enabled=amp_enabled):
                output = model(images)
                logits = output[0] if isinstance(output, tuple) else output
                if logits.dim() > 1 and logits.size(-1) == 1:
                    logits = logits.squeeze(-1)
                if targets.dim() > 1 and targets.size(-1) == 1:
                    targets = targets.squeeze(-1)
                loss = criterion(logits.float(), targets.float())

            logits = logits.float()
            batch_size = images.size(0)
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

            probs = torch.sigmoid(logits)

            all_logits.extend(logits.detach().cpu().flatten().tolist())
            all_probabilities.extend(probs.detach().cpu().flatten().tolist())
            all_labels.extend([int(round(float(t))) for t in targets.detach().cpu().flatten().tolist()])

            all_manipulations.extend(_extract_meta_column(metadata, "manipulation", batch_size, "unknown"))
            paths = _extract_meta_column(metadata, "path", batch_size, f"sample_{batch_idx}")
            vids = _extract_meta_column(metadata, "video_id", batch_size, "")
            fids = _extract_meta_column(metadata, "frame_ids", batch_size, "")
            if all(v == "" for v in fids):
                fids = _extract_meta_column(metadata, "frame_id", batch_size, "")
            for i in range(batch_size):
                all_video_ids.append(vids[i] if vids[i] else Path(paths[i]).parent.name)
                all_frame_ids.append(fids[i] if fids[i] else Path(paths[i]).stem)

    avg_loss = total_loss / max(total_samples, 1)

    metrics = compute_all_metrics(
        probabilities=all_probabilities,
        labels=all_labels,
        manipulations=all_manipulations,
    )
    metrics["loss"] = round(avg_loss, 4)

    video_predictions, video_metrics = aggregate_frame_predictions_by_video(
        video_ids=all_video_ids,
        frame_ids=all_frame_ids,
        probabilities=all_probabilities,
        labels=all_labels,
        manipulations=all_manipulations,
    )
    if video_metrics:
        video_metrics["loss"] = round(avg_loss, 4)

    fpr_list: list[float] = []
    tpr_list: list[float] = []
    thresholds_list: list[float] = []

    has_both_classes = any(y == 0 for y in all_labels) and any(y == 1 for y in all_labels)
    if compute_roc and has_both_classes:
        fpr_list, tpr_list, thresholds_list = calculate_roc_curve(all_probabilities, all_labels)

    frame_predictions = [
        {
            "video_id": vid,
            "frame_id": fid,
            "label": lbl,
            "score": round(float(prob), 6),
        }
        for vid, fid, lbl, prob in zip(all_video_ids, all_frame_ids, all_labels, all_probabilities)
    ]

    return {
        "metrics": metrics,
        "video_metrics": video_metrics,
        "video_predictions": video_predictions,
        "frame_predictions": frame_predictions,
        "loss": avg_loss,
        "logits": all_logits,
        "probabilities": all_probabilities,
        "labels": all_labels,
        "manipulations": all_manipulations,
        "video_ids": all_video_ids,
        "frame_ids": all_frame_ids,
        "fpr_list": fpr_list,
        "tpr_list": tpr_list,
        "thresholds_list": thresholds_list,
    }


__all__ = [
    "evaluate_baseline",
]
