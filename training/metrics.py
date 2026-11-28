"""Evaluation metrics and visualization for deepfake detection models.

Computes accuracy, precision, recall, F1, ROC AUC, Equal Error Rate (EER),
and per-manipulation recall, generating results/baseline.json and ROC curve PNG.
"""

from __future__ import annotations

from collections import defaultdict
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


def compute_all_metrics(
    probabilities: Sequence[float],
    labels: Sequence[int],
    manipulations: Sequence[str] | None = None,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute complete evaluation metrics: acc, precision, recall, F1, AUC, EER, and per-manipulation recall."""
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
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    has_both_classes = any(y == 0 for y in labels) and any(y == 1 for y in labels)
    if has_both_classes:
        auc_score = calculate_auc(probabilities, labels)
        eer_score, eer_threshold = calculate_eer(probabilities, labels)
    else:
        auc_score = 0.5
        eer_score = 0.5
        eer_threshold = 0.5

    # Per-manipulation recall for positive (fake) samples
    per_manipulation_recall: dict[str, float] = {}
    if manipulations is not None and len(manipulations) == len(labels):
        manip_totals: dict[str, int] = defaultdict(int)
        manip_correct: dict[str, int] = defaultdict(int)
        for p, y, manip in zip(predictions, labels, manipulations):
            if y == 1:  # Only for manipulated/fake class
                manip_totals[manip] += 1
                if p == 1:
                    manip_correct[manip] += 1
        for manip, count in manip_totals.items():
            per_manipulation_recall[manip] = (
                round(manip_correct[manip] / count, 4) if count > 0 else 0.0
            )

    return {
        "accuracy": round(acc, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "auc": round(auc_score, 4),
        "eer": round(eer_score, 4),
        "eer_threshold": round(eer_threshold, 4),
        "per_manipulation_recall": per_manipulation_recall,
        "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "sample_counts": {
            "total": total,
            "real": sum(1 for y in labels if y == 0),
            "fake": sum(1 for y in labels if y == 1),
        },
    }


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
    "calculate_auc",
    "calculate_average_precision",
    "calculate_class_conditional_conformal_thresholds",
    "calculate_eer",
    "calculate_roc_curve",
    "compute_all_metrics",
    "plot_roc_curve",
    "save_baseline_results",
    "select_operating_thresholds",
    "_classification_metrics",
    "_operating_point_metrics",
]
