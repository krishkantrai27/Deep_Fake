"""Paired statistical comparison between two 5-fold CV models using video-level bootstrap."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
from typing import Any, Sequence

import config
from training.metrics import calculate_auc, compute_all_metrics, paired_bootstrap_auc_diff_ci


def _load_pooled_frame_csv(csv_path: Path) -> list[dict[str, Any]]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing pooled predictions CSV: {csv_path}")
    rows: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rows.append(
                {
                    "video_id": str(row["video_id"]),
                    "fold": str(row["fold"]),
                    "frame_id": str(row["frame_id"]),
                    "label": int(row["label"]),
                    "score": float(row["score"]),
                }
            )
    if not rows:
        raise ValueError(f"Pooled predictions CSV is empty: {csv_path}")
    return rows


def _load_fold_video_csv(csv_path: Path) -> dict[str, dict[str, Any]]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing fold predictions CSV: {csv_path}")
    by_vid: dict[str, dict[str, Any]] = {}
    with csv_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            vid = str(row["video_id"])
            by_vid[vid] = {
                "video_id": vid,
                "label": int(row["label"]),
                "score": float(row["score"]),
            }
    if not by_vid:
        raise ValueError(f"Fold predictions CSV is empty: {csv_path}")
    return by_vid


def run_paired_comparison(
    *,
    results_dir: Path = config.RESULTS_DIR,
    baseline_model: str = "xception",
    treatment_model: str = "xception_fft",
    output_path: Path | None = None,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare two 5-fold CV models via per-fold paired differences and pooled video-level bootstrap CI."""
    base_json_path = results_dir / f"cv_5fold_{baseline_model}.json"
    treat_json_path = results_dir / f"cv_5fold_{treatment_model}.json"
    if not base_json_path.is_file():
        raise FileNotFoundError(f"Missing baseline 5-fold summary JSON: {base_json_path}")
    if not treat_json_path.is_file():
        raise FileNotFoundError(f"Missing treatment 5-fold summary JSON: {treat_json_path}")

    base_summary = json.loads(base_json_path.read_text(encoding="utf-8"))
    treat_summary = json.loads(treat_json_path.read_text(encoding="utf-8"))

    base_folds = base_summary.get("folds", [])
    treat_folds = treat_summary.get("folds", [])
    if len(base_folds) != len(treat_folds) or not base_folds:
        raise ValueError("Mismatched or empty fold lists between baseline and treatment summaries")

    preds_dir = results_dir / "predictions"
    per_fold_rows: list[dict[str, Any]] = []
    fold_auc_diffs: list[float] = []
    fold_bacc_diffs: list[float] = []

    for f_base, f_treat in zip(base_folds, treat_folds):
        fold_idx = int(f_base["fold"])
        if int(f_treat["fold"]) != fold_idx:
            raise ValueError(f"Fold mismatch: {fold_idx} vs {f_treat['fold']}")

        base_csv = preds_dir / f"cv_{baseline_model}_fold{fold_idx}_test_predictions.csv"
        treat_csv = preds_dir / f"cv_{treatment_model}_fold{fold_idx}_test_predictions.csv"

        if base_csv.is_file() and treat_csv.is_file():
            b_map = _load_fold_video_csv(base_csv)
            t_map = _load_fold_video_csv(treat_csv)
            if set(b_map.keys()) != set(t_map.keys()):
                raise ValueError(f"Fold {fold_idx} video IDs differ between models")
            ordered_vids = sorted(b_map.keys())
            labels = [b_map[v]["label"] for v in ordered_vids]
            if labels != [t_map[v]["label"] for v in ordered_vids]:
                raise ValueError(f"Fold {fold_idx} labels differ between models")
            b_scores = [b_map[v]["score"] for v in ordered_vids]
            t_scores = [t_map[v]["score"] for v in ordered_vids]
            auc_base = float(calculate_auc(b_scores, labels))
            auc_treat = float(calculate_auc(t_scores, labels))
            b_metrics = compute_all_metrics(b_scores, labels)
            t_metrics = compute_all_metrics(t_scores, labels)
            bacc_base = float(b_metrics["balanced_accuracy"])
            bacc_treat = float(t_metrics["balanced_accuracy"])
            n_real = sum(1 for y in labels if y == 0)
            n_fake = sum(1 for y in labels if y == 1)
        else:
            b_vm = f_base["test_video_metrics"]
            t_vm = f_treat["test_video_metrics"]
            auc_base = float(b_vm["auc"])
            auc_treat = float(t_vm["auc"])
            bacc_base = float(b_vm["balanced_accuracy"])
            bacc_treat = float(t_vm["balanced_accuracy"])
            counts = b_vm.get("sample_counts", {})
            n_real = int(counts.get("real", 0))
            n_fake = int(counts.get("fake", 0))

        auc_diff = auc_treat - auc_base
        bacc_diff = bacc_treat - bacc_base
        fold_auc_diffs.append(auc_diff)
        fold_bacc_diffs.append(bacc_diff)

        per_fold_rows.append(
            {
                "fold": fold_idx,
                f"auc_{baseline_model}": round(auc_base, 4),
                f"auc_{treatment_model}": round(auc_treat, 4),
                "auc_diff": round(auc_diff, 4),
                f"balanced_accuracy_{baseline_model}": round(bacc_base, 4),
                f"balanced_accuracy_{treatment_model}": round(bacc_treat, 4),
                "balanced_accuracy_diff": round(bacc_diff, 4),
                "test_videos_real": n_real,
                "test_videos_fake": n_fake,
                "test_videos_total": n_real + n_fake,
            }
        )

    pooled_base_csv = preds_dir / f"cv_5fold_{baseline_model}_predictions.csv"
    pooled_treat_csv = preds_dir / f"cv_5fold_{treatment_model}_predictions.csv"
    base_frame_rows = _load_pooled_frame_csv(pooled_base_csv)
    treat_frame_rows = _load_pooled_frame_csv(pooled_treat_csv)

    base_by_key = {
        (r["fold"], r["video_id"], r["frame_id"]): r for r in base_frame_rows
    }
    treat_by_key = {
        (r["fold"], r["video_id"], r["frame_id"]): r for r in treat_frame_rows
    }
    if set(base_by_key.keys()) != set(treat_by_key.keys()):
        raise ValueError("Pooled frame prediction keys differ between baseline and treatment models")

    aligned_keys = sorted(base_by_key.keys())
    pooled_video_ids: list[str] = []
    pooled_scores_base: list[float] = []
    pooled_scores_treat: list[float] = []
    pooled_labels: list[int] = []

    for key in aligned_keys:
        rb = base_by_key[key]
        rt = treat_by_key[key]
        if rb["label"] != rt["label"]:
            raise ValueError(f"Label mismatch at key {key}")
        pooled_video_ids.append(f"fold{rb['fold']}::{rb['video_id']}")
        pooled_scores_base.append(rb["score"])
        pooled_scores_treat.append(rt["score"])
        pooled_labels.append(rb["label"])

    pooled_boot = paired_bootstrap_auc_diff_ci(
        pooled_video_ids,
        pooled_scores_base,
        pooled_scores_treat,
        pooled_labels,
        n_bootstrap=n_bootstrap,
        confidence=confidence,
        seed=seed,
    )

    auc_diff_mean = statistics.mean(fold_auc_diffs)
    auc_diff_std = statistics.stdev(fold_auc_diffs) if len(fold_auc_diffs) >= 2 else 0.0
    bacc_diff_mean = statistics.mean(fold_bacc_diffs)
    bacc_diff_std = statistics.stdev(fold_bacc_diffs) if len(fold_bacc_diffs) >= 2 else 0.0

    payload: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "baseline_model": baseline_model,
        "treatment_model": treatment_model,
        "difference_definition": f"{treatment_model} - {baseline_model}",
        "n_folds": len(per_fold_rows),
        "seed": int(seed),
        "n_bootstrap": int(n_bootstrap),
        "confidence": float(confidence),
        "per_fold": per_fold_rows,
        "fold_auc_diff": {
            "mean": round(auc_diff_mean, 4),
            "std": round(auc_diff_std, 4),
            "std_ddof": 1,
            "min": round(min(fold_auc_diffs), 4),
            "max": round(max(fold_auc_diffs), 4),
        },
        "fold_balanced_accuracy_diff": {
            "mean": round(bacc_diff_mean, 4),
            "std": round(bacc_diff_std, 4),
            "std_ddof": 1,
        },
        "pooled_video_comparison": {
            "pooled_test_videos": pooled_boot["n_videos"],
            "real_videos": pooled_boot["n_real"],
            "fake_videos": pooled_boot["n_fake"],
            f"auc_{baseline_model}": pooled_boot["auc_a"],
            f"auc_{treatment_model}": pooled_boot["auc_b"],
            "auc_diff": pooled_boot["auc_diff"],
            "auc_diff_ci_95": pooled_boot["auc_diff_ci_95"],
            "auc_diff_bootstrap_std": pooled_boot["auc_diff_bootstrap_std"],
            "p_value_two_sided": pooled_boot["p_value_two_sided"],
            "resampling_unit": pooled_boot["resampling_unit"],
            "paired": pooled_boot["paired"],
        },
        "sources": {
            "baseline_summary": base_json_path.name,
            "treatment_summary": treat_json_path.name,
            "baseline_pooled_predictions": f"predictions/{pooled_base_csv.name}",
            "treatment_pooled_predictions": f"predictions/{pooled_treat_csv.name}",
        },
    }

    dest = output_path or (results_dir / "paired_comparison.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Paired 5-fold and video-bootstrap comparison between two models.")
    parser.add_argument("--results-dir", type=Path, default=config.RESULTS_DIR)
    parser.add_argument("--baseline-model", type=str, default="xception")
    parser.add_argument("--treatment-model", type=str, default="xception_fft")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    result = run_paired_comparison(
        results_dir=args.results_dir,
        baseline_model=args.baseline_model,
        treatment_model=args.treatment_model,
        output_path=args.output,
        n_bootstrap=args.n_bootstrap,
        confidence=args.confidence,
        seed=args.seed,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
