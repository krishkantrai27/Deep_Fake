"""Evaluation metrics and visualization for deepfake detection models.

Computes accuracy, precision, recall, F1, ROC AUC, Equal Error Rate (EER),
and per-manipulation recall, generating results/baseline.json and ROC curve PNG.
"""

from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

CONFORMAL_ALPHA = 0.10


def calculate_auc(probabilities: Sequence[float], labels: Sequence[int]) -> float:
    """Calculate ROC Area Under Curve using rank sum (Mann-Whitney U statistic)."""
    if len(probabilities) != len(labels) or not probabilities:
        raise ValueError("AUC requires equally sized, non-empty probability and label sequences")
    positives = sum(label == 1 for label in labels)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        raise ValueError("AUC requires at least one example from each class")

    ordered = sorted(zip(probabilities, labels), key=lambda item: item[0])
    positive_rank_sum = 0.0
    index = 0
    while index < len(ordered):
        end = index + 1
        while end < len(ordered) and ordered[end][0] == ordered[index][0]:
            end += 1
        average_rank = ((index + 1) + end) / 2
        positive_rank_sum += average_rank * sum(
            label == 1 for _, label in ordered[index:end]
        )
        index = end
    return (positive_rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def calculate_roc_curve(
    probabilities: Sequence[float],
    labels: Sequence[int],
) -> tuple[list[float], list[float], list[float]]:
    """Compute False Positive Rates (FPR), True Positive Rates (TPR), and thresholds."""
    if len(probabilities) != len(labels) or not probabilities:
        raise ValueError("ROC curve requires non-empty sequences of equal length")
    positives = sum(1 for label in labels if label == 1)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        raise ValueError("ROC curve requires both positive and negative examples")

    sorted_indices = sorted(range(len(probabilities)), key=lambda i: probabilities[i], reverse=True)
    fpr_list: list[float] = [0.0]
    tpr_list: list[float] = [0.0]
    thresholds_list: list[float] = [float("inf")]

    tp = 0
    fp = 0
    prev_score = float("inf")

    for i in sorted_indices:
        score = probabilities[i]
        label = labels[i]
        if score != prev_score and prev_score != float("inf"):
            fpr_list.append(fp / negatives)
            tpr_list.append(tp / positives)
            thresholds_list.append(prev_score)
        if label == 1:
            tp += 1
        else:
            fp += 1
        prev_score = score

    fpr_list.append(1.0)
    tpr_list.append(1.0)
    thresholds_list.append(prev_score)
    return fpr_list, tpr_list, thresholds_list


def calculate_eer(
    probabilities: Sequence[float],
    labels: Sequence[int],
) -> tuple[float, float]:
    """Calculate Equal Error Rate (EER) where FPR == FNR (1 - TPR), returning (eer, threshold)."""
    fpr_list, tpr_list, thresholds = calculate_roc_curve(probabilities, labels)
    fnr_list = [1.0 - tpr for tpr in tpr_list]

    min_diff = float("inf")
    best_eer = 0.5
    best_thresh = 0.5

    for fpr, fnr, thresh in zip(fpr_list, fnr_list, thresholds):
        diff = abs(fpr - fnr)
        if diff < min_diff:
            min_diff = diff
            best_eer = (fpr + fnr) / 2.0
            best_thresh = thresh

    # Interpolate between consecutive points that bracket fpr - fnr = 0
    for i in range(len(fpr_list) - 1):
        diff1 = fpr_list[i] - fnr_list[i]
        diff2 = fpr_list[i + 1] - fnr_list[i + 1]
        if diff1 * diff2 <= 0 and diff1 != diff2:
            t = abs(diff1) / (abs(diff1) + abs(diff2))
            interp_fpr = fpr_list[i] + t * (fpr_list[i + 1] - fpr_list[i])
            interp_fnr = fnr_list[i] + t * (fnr_list[i + 1] - fnr_list[i])
            interp_eer = (interp_fpr + interp_fnr) / 2.0
            interp_thresh = (
                thresholds[i] + t * (thresholds[i + 1] - thresholds[i])
                if not math.isinf(thresholds[i]) and not math.isinf(thresholds[i + 1])
                else thresholds[i + 1]
            )
            return float(interp_eer), float(interp_thresh)

    return float(best_eer), float(best_thresh)


def calculate_average_precision(
    probabilities: Sequence[float],
    labels: Sequence[int],
) -> float:
    """Calculate Average Precision (Area Under PR Curve)."""
    if len(probabilities) != len(labels) or not probabilities:
        raise ValueError("Average precision requires equally sized, non-empty sequences")
    if any(label not in (0, 1) for label in labels):
        raise ValueError("Average precision labels must be binary: real=0, fake=1")
    if any(not math.isfinite(score) or not 0 <= score <= 1 for score in probabilities):
        raise ValueError("Average precision scores must be finite probabilities")
    positives = sum(labels)
    if positives == 0:
        raise ValueError("Average precision requires at least one fake example")

    previous_recall = 0.0
    average_precision = 0.0
    for threshold in sorted(set(probabilities), reverse=True):
        true_positives = sum(
            score >= threshold and label == 1
            for score, label in zip(probabilities, labels)
        )
        false_positives = sum(
            score >= threshold and label == 0
            for score, label in zip(probabilities, labels)
        )
        recall = true_positives / positives
        precision = true_positives / (true_positives + false_positives)
        average_precision += (recall - previous_recall) * precision
        previous_recall = recall
    return average_precision


def calculate_brier(probabilities: Sequence[float], labels: Sequence[int]) -> float:
    """Compute Brier score (mean squared error of predicted probabilities)."""
    if len(probabilities) != len(labels) or not probabilities:
        return 0.0
    total = sum((float(p) - float(y)) ** 2 for p, y in zip(probabilities, labels))
    return float(round(total / len(probabilities), 4))


def calculate_ece(
    probabilities: Sequence[float],
    labels: Sequence[int],
    n_bins: int = 10,
) -> float:
    """Calculate Expected Calibration Error across equal-width probability bins."""
    if len(probabilities) != len(labels) or not probabilities:
        return 0.0

    total_samples = len(probabilities)
    ece = 0.0
    for bin_idx in range(n_bins):
        lower = bin_idx / n_bins
        upper = (bin_idx + 1) / n_bins
        bin_members = [
            (p, y)
            for p, y in zip(probabilities, labels)
            if (lower <= p < upper) or (bin_idx == n_bins - 1 and p == 1.0)
        ]
        if not bin_members:
            continue
        bin_size = len(bin_members)
        mean_prob = sum(p for p, _ in bin_members) / bin_size
        acc = sum(y for _, y in bin_members) / bin_size
        ece += (bin_size / total_samples) * abs(mean_prob - acc)
    return float(round(ece, 4))


def bootstrap_auc_ci(
    probabilities: Sequence[float],
    labels: Sequence[int],
    *,
    video_ids: Sequence[str] | None = None,
    aggregate: str = "video",
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute point AUC and stratified bootstrap CI, resampling at the video level when video_ids are given."""
    if len(probabilities) != len(labels) or not probabilities:
        raise ValueError("Bootstrap AUC CI requires equally sized, non-empty sequences")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie strictly in (0, 1)")
    if n_bootstrap < 10:
        raise ValueError("n_bootstrap must be at least 10")
    if aggregate not in {"video", "frame"}:
        raise ValueError(f"aggregate must be 'video' or 'frame', got {aggregate!r}")

    rng = np.random.default_rng(seed)

    if video_ids is not None:
        if len(video_ids) != len(probabilities):
            raise ValueError("video_ids must match probabilities and labels length")
        grouped_scores: dict[str, list[float]] = defaultdict(list)
        grouped_labels: dict[str, int] = {}
        for vid, prob, lbl in zip(video_ids, probabilities, labels):
            vid_key = str(vid)
            lbl_int = int(lbl)
            if vid_key in grouped_labels and grouped_labels[vid_key] != lbl_int:
                raise ValueError(f"Inconsistent labels for video_id={vid_key!r}")
            grouped_labels[vid_key] = lbl_int
            grouped_scores[vid_key].append(float(prob))

        pos_vids = sorted(v for v, lbl in grouped_labels.items() if lbl == 1)
        neg_vids = sorted(v for v, lbl in grouped_labels.items() if lbl == 0)
        if not pos_vids or not neg_vids:
            return 0.5, 0.5, 0.5

        vid_mean_score = {v: sum(grouped_scores[v]) / len(grouped_scores[v]) for v in grouped_scores}
        if aggregate == "video":
            ordered_vids = pos_vids + neg_vids
            point_scores = [vid_mean_score[v] for v in ordered_vids]
            point_labels = [1] * len(pos_vids) + [0] * len(neg_vids)
        else:
            point_scores = [float(p) for p in probabilities]
            point_labels = [int(y) for y in labels]

        point_auc = calculate_auc(point_scores, point_labels)
        n_pos = len(pos_vids)
        n_neg = len(neg_vids)
        boot_aucs: list[float] = []

        for _ in range(n_bootstrap):
            sampled_pos = [pos_vids[i] for i in rng.integers(0, n_pos, size=n_pos)]
            sampled_neg = [neg_vids[i] for i in rng.integers(0, n_neg, size=n_neg)]
            if aggregate == "video":
                boot_scores = [vid_mean_score[v] for v in sampled_pos] + [vid_mean_score[v] for v in sampled_neg]
                boot_labels = [1] * n_pos + [0] * n_neg
            else:
                boot_scores = []
                boot_labels = []
                for v in sampled_pos:
                    scores = grouped_scores[v]
                    boot_scores.extend(scores)
                    boot_labels.extend([1] * len(scores))
                for v in sampled_neg:
                    scores = grouped_scores[v]
                    boot_scores.extend(scores)
                    boot_labels.extend([0] * len(scores))
            boot_aucs.append(calculate_auc(boot_scores, boot_labels))

        alpha = 1.0 - confidence
        ci_low = float(np.percentile(boot_aucs, 100.0 * (alpha / 2.0)))
        ci_high = float(np.percentile(boot_aucs, 100.0 * (1.0 - alpha / 2.0)))
        return float(round(point_auc, 4)), float(round(ci_low, 4)), float(round(ci_high, 4))

    pos_probs = np.asarray(
        [float(p) for p, y in zip(probabilities, labels) if int(y) == 1],
        dtype=np.float64,
    )
    neg_probs = np.asarray(
        [float(p) for p, y in zip(probabilities, labels) if int(y) == 0],
        dtype=np.float64,
    )
    if len(pos_probs) == 0 or len(neg_probs) == 0:
        return 0.5, 0.5, 0.5

    point_auc = calculate_auc(probabilities, labels)
    n_pos = len(pos_probs)
    n_neg = len(neg_probs)
    boot_labels = [1] * n_pos + [0] * n_neg
    boot_aucs = []

    for _ in range(n_bootstrap):
        pos_sample = pos_probs[rng.integers(0, n_pos, size=n_pos)]
        neg_sample = neg_probs[rng.integers(0, n_neg, size=n_neg)]
        boot_scores = pos_sample.tolist() + neg_sample.tolist()
        boot_aucs.append(calculate_auc(boot_scores, boot_labels))

    alpha = 1.0 - confidence
    ci_low = float(np.percentile(boot_aucs, 100.0 * (alpha / 2.0)))
    ci_high = float(np.percentile(boot_aucs, 100.0 * (1.0 - alpha / 2.0)))
    return float(round(point_auc, 4)), float(round(ci_low, 4)), float(round(ci_high, 4))


def bootstrap_video_auc_ci(
    video_ids: Sequence[str],
    probabilities: Sequence[float],
    labels: Sequence[int],
    *,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute video-level point AUC and stratified video-resampled bootstrap confidence interval."""
    return bootstrap_auc_ci(
        probabilities,
        labels,
        video_ids=video_ids,
        aggregate="video",
        n_bootstrap=n_bootstrap,
        confidence=confidence,
        seed=seed,
    )


def paired_bootstrap_auc_diff_ci(
    video_ids: Sequence[str],
    probabilities_a: Sequence[float],
    probabilities_b: Sequence[float],
    labels: Sequence[int],
    *,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute paired video-level bootstrap CI for AUC(b) - AUC(a) using identical resampled videos."""
    if not (len(video_ids) == len(probabilities_a) == len(probabilities_b) == len(labels)) or not video_ids:
        raise ValueError("Paired bootstrap AUC diff requires equally sized, non-empty sequences")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie strictly in (0, 1)")
    if n_bootstrap < 10:
        raise ValueError("n_bootstrap must be at least 10")

    grouped_a: dict[str, list[float]] = defaultdict(list)
    grouped_b: dict[str, list[float]] = defaultdict(list)
    grouped_labels: dict[str, int] = {}

    for vid, pa, pb, lbl in zip(video_ids, probabilities_a, probabilities_b, labels):
        vid_key = str(vid)
        lbl_int = int(lbl)
        if lbl_int not in (0, 1):
            raise ValueError(f"Labels must be binary 0/1, got {lbl_int}")
        if vid_key in grouped_labels and grouped_labels[vid_key] != lbl_int:
            raise ValueError(f"Inconsistent labels for video_id={vid_key!r}")
        grouped_labels[vid_key] = lbl_int
        grouped_a[vid_key].append(float(pa))
        grouped_b[vid_key].append(float(pb))

    pos_vids = sorted(v for v, lbl in grouped_labels.items() if lbl == 1)
    neg_vids = sorted(v for v, lbl in grouped_labels.items() if lbl == 0)
    if not pos_vids or not neg_vids:
        raise ValueError("Paired bootstrap AUC diff requires both real (0) and fake (1) videos")

    mean_a = {v: sum(grouped_a[v]) / len(grouped_a[v]) for v in grouped_labels}
    mean_b = {v: sum(grouped_b[v]) / len(grouped_b[v]) for v in grouped_labels}

    ordered_vids = pos_vids + neg_vids
    point_labels = [1] * len(pos_vids) + [0] * len(neg_vids)
    auc_a = calculate_auc([mean_a[v] for v in ordered_vids], point_labels)
    auc_b = calculate_auc([mean_b[v] for v in ordered_vids], point_labels)
    auc_diff = auc_b - auc_a

    rng = np.random.default_rng(seed)
    n_pos = len(pos_vids)
    n_neg = len(neg_vids)
    boot_labels = [1] * n_pos + [0] * n_neg
    boot_diffs: list[float] = []

    for _ in range(n_bootstrap):
        sampled_pos = [pos_vids[i] for i in rng.integers(0, n_pos, size=n_pos)]
        sampled_neg = [neg_vids[i] for i in rng.integers(0, n_neg, size=n_neg)]
        boot_vids = sampled_pos + sampled_neg
        boot_auc_a = calculate_auc([mean_a[v] for v in boot_vids], boot_labels)
        boot_auc_b = calculate_auc([mean_b[v] for v in boot_vids], boot_labels)
        boot_diffs.append(boot_auc_b - boot_auc_a)

    boot_arr = np.asarray(boot_diffs, dtype=np.float64)
    alpha = 1.0 - confidence
    ci_low = float(np.percentile(boot_arr, 100.0 * (alpha / 2.0)))
    ci_high = float(np.percentile(boot_arr, 100.0 * (1.0 - alpha / 2.0)))
    p_le = float(np.mean(boot_arr <= 0.0))
    p_ge = float(np.mean(boot_arr >= 0.0))
    p_value = min(1.0, 2.0 * min(p_le, p_ge))

    return {
        "auc_a": round(float(auc_a), 4),
        "auc_b": round(float(auc_b), 4),
        "auc_diff": round(float(auc_diff), 4),
        "auc_diff_ci_95": [round(ci_low, 4), round(ci_high, 4)],
        "auc_diff_bootstrap_std": round(float(np.std(boot_arr, ddof=1)), 4),
        "p_value_two_sided": round(p_value, 4),
        "n_videos": len(ordered_vids),
        "n_real": n_neg,
        "n_fake": n_pos,
        "n_bootstrap": int(n_bootstrap),
        "confidence": float(confidence),
        "seed": int(seed),
        "resampling_unit": "video",
        "paired": True,
    }


def compute_all_metrics(
    probabilities: Sequence[float],
    labels: Sequence[int],
    manipulations: Sequence[str] | None = None,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute accuracy, precision, recall, F1, AUC, EER, ECE, confusion matrix, and per-manipulation recall."""
    if len(probabilities) != len(labels) or not probabilities:
        raise ValueError("Metrics require non-empty sequences of equal length")

    predictions = [int(p >= threshold) for p in probabilities]
    tp = sum(p == 1 and y == 1 for p, y in zip(predictions, labels))
    tn = sum(p == 0 and y == 0 for p, y in zip(predictions, labels))
    fp = sum(p == 1 and y == 0 for p, y in zip(predictions, labels))
    fn = sum(p == 0 and y == 1 for p, y in zip(predictions, labels))

    total = len(labels)
    acc = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    has_both_classes = any(y == 0 for y in labels) and any(y == 1 for y in labels)
    balanced_accuracy = (recall + specificity) / 2.0 if has_both_classes else 0.5
    if has_both_classes:
        auc_score = calculate_auc(probabilities, labels)
        eer_score, eer_threshold = calculate_eer(probabilities, labels)
    else:
        auc_score = 0.5
        eer_score = 0.5
        eer_threshold = 0.5

    ece_score = calculate_ece(probabilities, labels, n_bins=10)
    brier_score = calculate_brier(probabilities, labels)

    per_manipulation_recall: dict[str, float] = {}
    if manipulations is not None and len(manipulations) == len(labels):
        manip_totals: dict[str, int] = defaultdict(int)
        manip_correct: dict[str, int] = defaultdict(int)
        for p, y, manip in zip(predictions, labels, manipulations):
            if y == 1:
                manip_totals[manip] += 1
                if p == 1:
                    manip_correct[manip] += 1
        for manip, count in manip_totals.items():
            per_manipulation_recall[manip] = (
                round(manip_correct[manip] / count, 4) if count > 0 else 0.0
            )

    return {
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(balanced_accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "auc": round(auc_score, 4),
        "eer": round(eer_score, 4),
        "eer_threshold": round(eer_threshold, 4),
        "ece": ece_score,
        "brier": brier_score,
        "per_manipulation_recall": per_manipulation_recall,
        "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "sample_counts": {
            "total": total,
            "real": sum(1 for y in labels if y == 0),
            "fake": sum(1 for y in labels if y == 1),
        },
    }


def aggregate_frame_predictions_by_video(
    video_ids: Sequence[str],
    frame_ids: Sequence[str],
    probabilities: Sequence[float],
    labels: Sequence[int],
    manipulations: Sequence[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Aggregate frame-level scores by mean per video_id and compute video-level metrics."""
    if not (len(video_ids) == len(frame_ids) == len(probabilities) == len(labels)):
        raise ValueError("Video aggregation inputs must have equal length")
    if not probabilities:
        return [], {}

    grouped_scores: dict[str, list[float]] = defaultdict(list)
    grouped_frames: dict[str, list[str]] = defaultdict(list)
    grouped_labels: dict[str, int] = {}
    grouped_manips: dict[str, str] = {}

    for idx, (vid, fid, prob, lbl) in enumerate(zip(video_ids, frame_ids, probabilities, labels)):
        if vid in grouped_labels and grouped_labels[vid] != int(lbl):
            raise ValueError(f"Inconsistent ground-truth labels within video_id={vid!r}")
        grouped_labels[vid] = int(lbl)
        grouped_scores[vid].append(float(prob))
        grouped_frames[vid].append(str(fid))
        if manipulations is not None and idx < len(manipulations):
            grouped_manips[vid] = str(manipulations[idx])

    prediction_rows: list[dict[str, Any]] = []
    video_scores: list[float] = []
    video_labels: list[int] = []
    video_manips: list[str] = []

    for vid in sorted(grouped_scores):
        scores = grouped_scores[vid]
        mean_score = sum(scores) / len(scores)
        lbl = grouped_labels[vid]
        prediction_rows.append({
            "video_id": vid,
            "frame_ids": ";".join(grouped_frames[vid]),
            "label": lbl,
            "score": round(mean_score, 6),
        })
        video_scores.append(mean_score)
        video_labels.append(lbl)
        if grouped_manips:
            video_manips.append(grouped_manips.get(vid, "unknown"))

    video_metrics = compute_all_metrics(
        video_scores,
        video_labels,
        manipulations=video_manips if video_manips else None,
    )
    return prediction_rows, video_metrics


def save_raw_predictions_csv(
    prediction_rows: Sequence[Mapping[str, Any]],
    output_csv_path: str | Path,
) -> Path:
    """Save raw per-video prediction rows (video_id, frame_ids, label, score) to CSV."""
    csv_path = Path(output_csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["video_id", "frame_ids", "label", "score"]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in prediction_rows:
            writer.writerow({
                "video_id": row["video_id"],
                "frame_ids": row["frame_ids"],
                "label": row["label"],
                "score": row["score"],
            })
    return csv_path


def save_frame_predictions_csv(
    prediction_rows: Sequence[Mapping[str, Any]],
    output_csv_path: str | Path,
    *,
    include_fold: bool = False,
) -> Path:
    """Save per-frame raw prediction rows to CSV."""
    csv_path = Path(output_csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = (
        ["video_id", "fold", "frame_id", "label", "score"]
        if include_fold
        else ["video_id", "frame_id", "label", "score"]
    )
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in prediction_rows:
            out_row = {
                "video_id": row["video_id"],
                "frame_id": row["frame_id"],
                "label": row["label"],
                "score": row["score"],
            }
            if include_fold:
                out_row["fold"] = row.get("fold", "")
            writer.writerow(out_row)
    return csv_path


def sha256_file(path: str | Path) -> str:
    """Compute hex SHA-256 digest for a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def plot_roc_curve(
    fpr_list: Sequence[float],
    tpr_list: Sequence[float],
    auc_score: float,
    eer_score: float,
    output_path: str | Path,
) -> Path:
    """Plot ROC curve and save as PNG, using matplotlib if available or high-res PIL fallback."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 6), dpi=150)
        ax.plot(fpr_list, tpr_list, color="#1f77b4", lw=2.5, label=f"ROC curve (AUC = {auc_score:.4f})")
        ax.plot([0, 1], [0, 1], color="#7f7f7f", lw=1.5, linestyle="--", label="Random Chance (AUC = 0.50)")
        ax.scatter([eer_score], [1.0 - eer_score], color="#d62728", s=60, zorder=5, label=f"EER = {eer_score:.4f}")
        ax.set_xlim([-0.02, 1.02])
        ax.set_ylim([-0.02, 1.02])
        ax.set_xlabel("False Positive Rate (FPR)", fontsize=11)
        ax.set_ylabel("True Positive Rate (TPR)", fontsize=11)
        ax.set_title("Deepfake Spatial Baseline — ROC Curve", fontsize=13, fontweight="bold")
        ax.legend(loc="lower right", framealpha=0.9, fontsize=10)
        ax.grid(True, alpha=0.3, linestyle=":")
        fig.tight_layout()
        fig.savefig(out_file)
        plt.close(fig)
        return out_file
    except ImportError:
        pass

    # High-quality PIL fallback renderer
    width, height = 700, 600
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    margin_left = 90
    margin_right = 50
    margin_top = 60
    margin_bottom = 80
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom

    # Grid lines and axes
    for step in range(5):
        val = step * 0.25
        gx = int(margin_left + val * plot_w)
        gy = int(margin_top + (1.0 - val) * plot_h)
        draw.line([(gx, margin_top), (gx, margin_top + plot_h)], fill=(230, 230, 230), width=1)
        draw.line([(margin_left, gy), (margin_left + plot_w, gy)], fill=(230, 230, 230), width=1)
        draw.text((gx - 10, margin_top + plot_h + 8), f"{val:.2f}", fill=(80, 80, 80))
        draw.text((margin_left - 40, gy - 7), f"{val:.2f}", fill=(80, 80, 80))

    # Border
    draw.rectangle([margin_left, margin_top, margin_left + plot_w, margin_top + plot_h], outline=(100, 100, 100), width=2)

    # Diagonal random guess line
    draw.line(
        [(margin_left, margin_top + plot_h), (margin_left + plot_w, margin_top)],
        fill=(160, 160, 160),
        width=2,
    )

    # ROC curve
    points = [
        (int(margin_left + f * plot_w), int(margin_top + (1.0 - t) * plot_h))
        for f, t in zip(fpr_list, tpr_list)
    ]
    if len(points) >= 2:
        draw.line(points, fill=(31, 119, 180), width=3)

    # EER marker
    eer_pt = (int(margin_left + eer_score * plot_w), int(margin_top + eer_score * plot_h))
    r = 6
    draw.ellipse([eer_pt[0] - r, eer_pt[1] - r, eer_pt[0] + r, eer_pt[1] + r], fill=(214, 39, 40), outline=(0, 0, 0))

    # Titles and legend text
    draw.text((margin_left + 40, 20), "Deepfake Spatial Baseline — ROC Curve", fill=(30, 30, 30))
    legend_y = margin_top + plot_h - 110
    draw.rectangle([margin_left + plot_w - 260, legend_y, margin_left + plot_w - 15, legend_y + 95], fill=(245, 245, 245), outline=(200, 200, 200))
    draw.text((margin_left + plot_w - 245, legend_y + 10), f"ROC AUC = {auc_score:.4f}", fill=(31, 119, 180))
    draw.text((margin_left + plot_w - 245, legend_y + 35), f"EER = {eer_score:.4f}", fill=(214, 39, 40))
    draw.text((margin_left + plot_w - 245, legend_y + 60), "Random Guess (0.50)", fill=(120, 120, 120))

    # Axis labels
    draw.text((margin_left + plot_w // 2 - 80, margin_top + plot_h + 35), "False Positive Rate (FPR)", fill=(50, 50, 50))
    draw.text((15, margin_top + plot_h // 2), "TPR", fill=(50, 50, 50))

    img.save(out_file, format="PNG")
    return out_file


def save_baseline_results(
    metrics: dict[str, Any],
    output_json_path: str | Path,
    roc_png_path: str | Path | None = None,
    fpr_list: Sequence[float] | None = None,
    tpr_list: Sequence[float] | None = None,
) -> Path:
    """Save metrics to results/baseline.json and generate ROC curve PNG if coordinates provided."""
    json_path = Path(output_json_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)

    if roc_png_path and fpr_list and tpr_list:
        plot_roc_curve(
            fpr_list,
            tpr_list,
            metrics.get("auc", 0.5),
            metrics.get("eer", 0.5),
            roc_png_path,
        )
        metrics["roc_png"] = str(roc_png_path)

    json_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return json_path


# Re-exports for backward compatibility with existing tests
def _classification_metrics(
    probabilities: Sequence[float],
    labels: Sequence[int],
    bin_count: int = 10,
) -> dict[str, Any]:
    if len(probabilities) != len(labels) or not probabilities:
        raise ValueError("Classification metrics require equally sized, non-empty sequences")
    if any(label not in (0, 1) for label in labels):
        raise ValueError("Classification metric labels must be binary: real=0, fake=1")
    if any(not math.isfinite(score) or not 0 <= score <= 1 for score in probabilities):
        raise ValueError("Classification metric scores must be finite probabilities")

    predictions = [int(p >= 0.5) for p in probabilities]
    tp = sum(p == 1 and y == 1 for p, y in zip(predictions, labels))
    tn = sum(p == 0 and y == 0 for p, y in zip(predictions, labels))
    fp = sum(p == 1 and y == 0 for p, y in zip(predictions, labels))
    fn = sum(p == 0 and y == 1 for p, y in zip(predictions, labels))
    positive_count = tp + fn
    negative_count = tn + fp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / positive_count if positive_count else 0.0
    specificity = tn / negative_count if negative_count else 0.0
    f1_score = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    balanced_accuracy = (recall + specificity) / 2 if positive_count and negative_count else 0.0
    brier_score = sum((p - y) ** 2 for p, y in zip(probabilities, labels)) / len(labels)

    calibration_bins = []
    expected_calibration_error = 0.0
    for bin_index in range(bin_count):
        lower = bin_index / bin_count
        upper = (bin_index + 1) / bin_count
        members = [
            (p, y)
            for p, y in zip(probabilities, labels)
            if lower <= p < upper or (bin_index == bin_count - 1 and p == 1.0)
        ]
        if not members:
            continue
        mean_prob = sum(p for p, _ in members) / len(members)
        observed = sum(y for _, y in members) / len(members)
        expected_calibration_error += (len(members) / len(labels)) * abs(mean_prob - observed)
        calibration_bins.append({
            "lower_bound": lower,
            "upper_bound": upper,
            "samples": len(members),
            "mean_predicted_fake_rate": mean_prob,
            "observed_fake_rate": observed,
        })

    return {
        "samples": len(labels),
        "samples_per_class": {"real": negative_count, "fake": positive_count},
        "accuracy_at_0_5": (tp + tn) / len(labels),
        "balanced_accuracy_at_0_5": balanced_accuracy,
        "precision_at_0_5": precision,
        "recall_at_0_5": recall,
        "specificity_at_0_5": specificity,
        "f1_at_0_5": f1_score,
        "brier_score": brier_score,
        "expected_calibration_error": expected_calibration_error,
        "confusion_matrix_real_fake": [[tn, fp], [fn, tp]],
        "calibration_bins": calibration_bins,
    }


def _operating_point_metrics(
    probabilities: Sequence[float],
    labels: Sequence[int],
    real_max_probability: float,
    fake_min_probability: float,
) -> dict[str, Any]:
    decided = [
        (p, y) for p, y in zip(probabilities, labels)
        if p <= real_max_probability or p >= fake_min_probability
    ]
    abstained_count = len(labels) - len(decided)
    coverage = len(decided) / len(labels) if labels else 0.0
    correct = sum(
        (p <= real_max_probability and y == 0) or (p >= fake_min_probability and y == 1)
        for p, y in decided
    )
    accuracy_on_decided = correct / len(decided) if decided else 0.0
    return {
        "coverage": coverage,
        "abstained_samples": abstained_count,
        "accuracy_on_decided_samples": accuracy_on_decided,
        "operating_thresholds": {
            "real_max_probability": real_max_probability,
            "fake_min_probability": fake_min_probability,
        },
    }


def calculate_class_conditional_conformal_thresholds(
    probabilities: Sequence[float],
    labels: Sequence[int],
    alpha: float = CONFORMAL_ALPHA,
) -> dict[str, Any]:
    if len(probabilities) != len(labels) or not probabilities:
        raise ValueError("Conformal calibration requires equally sized, non-empty sequences")
    if not math.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("Conformal alpha must be finite and strictly between zero and one")
    if any(label not in (0, 1) for label in labels):
        raise ValueError("Conformal labels must be binary: real=0, fake=1")
    if any(not math.isfinite(score) or not 0 <= score <= 1 for score in probabilities):
        raise ValueError("Conformal scores must be finite probabilities")

    quantiles: dict[str, float] = {}
    counts: dict[str, int] = {}
    for label, name in ((0, "real"), (1, "fake")):
        nonconformity = sorted(
            p if actual == 0 else 1.0 - p
            for p, actual in zip(probabilities, labels)
            if actual == label
        )
        counts[name] = len(nonconformity)
        if not nonconformity:
            raise ValueError("Conformal calibration requires examples from each class")
        rank = math.ceil((len(nonconformity) + 1) * (1.0 - alpha))
        quantiles[name] = nonconformity[min(rank, len(nonconformity)) - 1]

    return {
        "method": "class_conditional_split_conformal",
        "alpha": alpha,
        "quantile_real_nonconformity": quantiles["real"],
        "quantile_fake_nonconformity": quantiles["fake"],
        "samples_per_class": counts,
        "calibration_scope": (
            "Class-conditional split-conformal calibration-set quantiles; coverage interpretation "
            "assumes exchangeability with future examples and is not guaranteed under domain shift."
        ),
    }


def select_operating_thresholds(
    probabilities: Sequence[float],
    labels: Sequence[int],
    minimum_sensitivity_specificity: float,
) -> dict[str, Any]:
    if len(probabilities) != len(labels) or not probabilities:
        raise ValueError("Threshold selection requires equally sized, non-empty sequences")
    if not 0 < minimum_sensitivity_specificity <= 1:
        raise ValueError("The minimum operating point must be greater than zero and at most one")
    if any(label not in (0, 1) for label in labels):
        raise ValueError("Threshold selection labels must be binary: real=0, fake=1")
    if any(not math.isfinite(score) or not 0 <= score <= 1 for score in probabilities):
        raise ValueError("Threshold selection scores must be finite probabilities")

    positives = sum(label == 1 for label in labels)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        raise ValueError("Threshold selection requires examples from both classes")

    candidates = sorted({0.0, 1.0, *probabilities})
    real_options = []
    fake_options = []
    for threshold in candidates:
        real_decisions = [score > threshold for score in probabilities]
        real_sensitivity = sum(decision and label == 1 for decision, label in zip(real_decisions, labels)) / positives
        real_specificity = sum(not decision and label == 0 for decision, label in zip(real_decisions, labels)) / negatives
        if real_specificity >= minimum_sensitivity_specificity:
            real_options.append((real_sensitivity, threshold, real_specificity))

        fake_decisions = [score >= threshold for score in probabilities]
        fake_sensitivity = sum(decision and label == 1 for decision, label in zip(fake_decisions, labels)) / positives
        fake_specificity = sum(not decision and label == 0 for decision, label in zip(fake_decisions, labels)) / negatives
        if fake_sensitivity >= minimum_sensitivity_specificity:
            fake_options.append((fake_specificity, threshold, fake_sensitivity))

    real_option = max(real_options, default=None, key=lambda item: (item[0], item[1]))
    fake_option = max(fake_options, default=None, key=lambda item: (item[0], item[1]))
    has_gap = real_option is not None and fake_option is not None and real_option[1] < fake_option[1]
    return {
        "real_max_probability": real_option[1] if has_gap else None,
        "fake_min_probability": fake_option[1] if has_gap else None,
        "status": "available" if has_gap else "no_non_overlapping_operating_gap",
        "minimum_sensitivity_specificity": minimum_sensitivity_specificity,
        "real_threshold_observed_sensitivity": real_option[0] if has_gap else None,
        "real_threshold_observed_specificity": real_option[2] if has_gap else None,
        "fake_threshold_observed_sensitivity": fake_option[2] if has_gap else None,
        "fake_threshold_observed_specificity": fake_option[0] if has_gap else None,
    }


__all__ = [
    "aggregate_frame_predictions_by_video",
    "bootstrap_auc_ci",
    "bootstrap_video_auc_ci",
    "calculate_auc",
    "calculate_average_precision",
    "calculate_brier",
    "calculate_class_conditional_conformal_thresholds",
    "calculate_ece",
    "calculate_eer",
    "calculate_roc_curve",
    "compute_all_metrics",
    "paired_bootstrap_auc_diff_ci",
    "plot_roc_curve",
    "save_baseline_results",
    "save_frame_predictions_csv",
    "save_raw_predictions_csv",
    "select_operating_thresholds",
    "sha256_file",
    "_classification_metrics",
    "_operating_point_metrics",
]
