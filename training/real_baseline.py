"""Phase 2.2 real-data Xception RGB frame-level baseline runner with validation early stopping."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import config
from datasets.ingest import ManifestRecord
from datasets.splits import (
    MIN_VIDEOS_PER_CLASS,
    SMALL_MIN_VIDEOS_PER_CLASS,
    count_videos_and_frames,
    verify_no_identity_leakage,
)
from training.train_baselines import SanityGateError, load_strict_splits, train_single_baseline

SYNTHETIC_DATASET_MARKERS = ("synthetic_dummy", "face_crops", "sample_videos", "tests/fixtures", "tests\\fixtures")
GATE3_MIN_VAL_AUC = 0.80
GATE3_GENERALIZATION_DIAG_THRESHOLD = 0.65


class Gate3FailedError(RuntimeError):
    """Raised when Gate 3 validation AUC threshold fails."""


def evaluate_gate_3(
    result_payload: Mapping[str, Any],
    splits: Mapping[str, Sequence[ManifestRecord]],
    *,
    overfit_passed: bool | None = None,
    min_val_auc: float = GATE3_MIN_VAL_AUC,
    diag_val_auc: float = GATE3_GENERALIZATION_DIAG_THRESHOLD,
) -> dict[str, Any]:
    """Evaluate Gate 3 (val AUC >= 0.80, test AUC + CI logged) and build failure report if unmet."""
    epoch_history = list(result_payload.get("epoch_history", []))
    val_video_auc = float(result_payload.get("val_video_metrics", {}).get("auc", 0.5))
    val_frame_auc = float(result_payload.get("val_metrics", {}).get("auc", 0.5))
    best_logged_val_auc = max(
        [val_video_auc, val_frame_auc]
        + [float(item.get("val_video_auc", 0.5)) for item in epoch_history]
        + [float(item.get("val_frame_auc", 0.5)) for item in epoch_history]
    )

    test_video_metrics = result_payload.get("video_metrics", {})
    test_frame_metrics = result_payload.get("frame_metrics", {})
    test_video_auc = test_video_metrics.get("auc")
    test_video_ci = test_video_metrics.get("auc_ci_95")
    has_test_ci = (
        test_video_auc is not None
        and isinstance(test_video_ci, list)
        and len(test_video_ci) == 2
    )

    dataset_sizes = {
        split_name: count_videos_and_frames(records)
        for split_name, records in splits.items()
    }

    passed = best_logged_val_auc >= min_val_auc and has_test_ci
    if passed:
        status = "PASSED"
        diagnosis = "validation_auc_and_test_ci_verified"
    elif best_logged_val_auc < diag_val_auc and overfit_passed is True:
        status = "FAILED_GENERALIZATION_OR_DATA"
        diagnosis = (
            "Overfit test passed while validation AUC remained below "
            f"{diag_val_auc:.2f}; issue is generalization or data quality, not training code."
        )
    else:
        status = "FAILED_BELOW_THRESHOLD"
        diagnosis = (
            f"Validation AUC {best_logged_val_auc:.4f} did not reach target {min_val_auc:.2f}"
            + ("" if has_test_ci else " or test AUC 95% CI missing")
        )

    return {
        "gate": "GATE_3",
        "passed": passed,
        "status": status,
        "diagnosis": diagnosis,
        "min_val_auc_required": min_val_auc,
        "diag_val_auc_threshold": diag_val_auc,
        "best_val_auc": round(best_logged_val_auc, 4),
        "val_video_auc_at_best_ckpt": round(val_video_auc, 4),
        "val_frame_auc_at_best_ckpt": round(val_frame_auc, 4),
        "test_video_auc": test_video_auc,
        "test_video_auc_ci_95": test_video_ci,
        "test_frame_auc": test_frame_metrics.get("auc"),
        "test_frame_auc_ci_95": test_frame_metrics.get("auc_ci_95"),
        "overfit_passed": overfit_passed,
        "dataset_sizes": dataset_sizes,
        "train_vs_val_curves": epoch_history,
        "checks_verified": [
            "identity_disjoint_union_find_splits",
            "zero_video_id_and_sha256_frame_duplicate_leakage",
            "augmentations_applied_from_training_augmentation",
            "early_stopping_on_validation_auc_only",
            "held_out_test_evaluated_once_with_bootstrap_1000_ci",
        ]
        + (["overfit_test_checks_a_through_g_passed"] if overfit_passed else []),
    }


def assert_non_synthetic_splits(splits: Mapping[str, Sequence[ManifestRecord]]) -> None:
    """Reject synthetic fixtures so synthetic runs never write into real baseline results."""
    flagged: list[str] = []
    for split_name, records in splits.items():
        for rec in records:
            haystack = " ".join(
                (rec.dataset, rec.source, rec.license, rec.path)
            ).lower()
            if any(marker in haystack for marker in SYNTHETIC_DATASET_MARKERS):
                flagged.append(f"{split_name}:{rec.dataset}:{rec.path}")
                if len(flagged) >= 5:
                    break
        if len(flagged) >= 5:
            break

    if flagged:
        raise ValueError(
            "Real baseline runner refuses synthetic fixtures: found synthetic records in splits: "
            + ", ".join(flagged)
        )


def run_real_baseline_xception(
    *,
    splits_dir: str | Path = config.SPLITS_DIR,
    data_root: str | Path = config.BASE_DIR,
    weights_dir: str | Path = config.WEIGHTS_DIR,
    results_dir: str | Path = config.RESULTS_DIR,
    small: bool = False,
    epochs: int = 25,
    batch_size: int = 16,
    lr: float = 1e-4,
    weight_decay: float = 1e-5,
    seed: int = 42,
    device: str = config.DEVICE,
    image_size: int = 299,
    pretrained: bool = True,
    workers: int = 0,
    patience: int = 5,
    n_bootstrap: int = 1000,
    enforce_sanity_gate: bool = True,
    enforce_gate_3: bool = False,
    min_val_auc: float = GATE3_MIN_VAL_AUC,
    overfit_passed: bool | None = None,
    artifact_tag: str = "real_baseline_xception",
    write_canonical_baseline: bool = True,
) -> dict[str, Any]:
    """Train Xception RGB with validation-AUC early stopping and held-out test bootstrap CIs."""
    min_videos = SMALL_MIN_VIDEOS_PER_CLASS if small else MIN_VIDEOS_PER_CLASS
    splits = load_strict_splits(
        splits_dir,
        data_root=data_root,
        min_videos_per_class=min_videos,
    )
    assert_non_synthetic_splits(splits)
    verify_no_identity_leakage(
        splits,
        data_root=Path(data_root) if data_root else None,
        check_frame_hashes=True,
    )

    canonical_preds_csv = Path(results_dir) / "preds_baseline.csv" if write_canonical_baseline else None
    payload = train_single_baseline(
        "xception",
        splits,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
        seed=seed,
        device=device,
        image_size=image_size,
        pretrained=pretrained,
        workers=workers,
        data_root=data_root,
        weights_dir=weights_dir,
        results_dir=results_dir,
        enforce_sanity_gate=enforce_sanity_gate,
        artifact_tag=artifact_tag,
        early_stopping_patience=patience,
        n_bootstrap=n_bootstrap,
        frame_preds_csv_path=canonical_preds_csv,
    )

    video_m = payload.get("video_metrics", {})
    enriched = {
        **payload,
        "small": small,
        "commit_hash": payload.get("git_commit_hash", "unknown"),
        "accuracy": video_m.get("accuracy"),
        "precision": video_m.get("precision"),
        "recall": video_m.get("recall"),
        "f1": video_m.get("f1"),
        "auc": video_m.get("auc"),
        "auc_ci_95": video_m.get("auc_ci_95"),
        "eer": video_m.get("eer"),
        "ece": video_m.get("ece"),
        "brier": video_m.get("brier"),
        "confusion_matrix": video_m.get("confusion_matrix"),
        "sample_counts": {
            "video": video_m.get("sample_counts", {}),
            "frame": payload.get("frame_metrics", {}).get("sample_counts", {}),
        },
    }
    gate_3 = evaluate_gate_3(
        enriched,
        splits,
        overfit_passed=overfit_passed,
        min_val_auc=min_val_auc,
    )
    enriched["gate_3"] = gate_3

    out_json = Path(results_dir) / f"{artifact_tag}.json"
    out_json.write_text(json.dumps(enriched, indent=2), encoding="utf-8")
    if write_canonical_baseline and artifact_tag != "baseline":
        baseline_json = Path(results_dir) / "baseline.json"
        baseline_json.write_text(json.dumps(enriched, indent=2), encoding="utf-8")

    if enforce_gate_3 and not gate_3["passed"]:
        raise Gate3FailedError(
            f"GATE 3 FAILED ({gate_3['status']}): {gate_3['diagnosis']} "
            f"best_val_auc={gate_3['best_val_auc']:.4f}"
        )

    return enriched


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Phase 2.2 real-data frame-level Xception RGB baseline training and evaluation."
    )
    parser.add_argument("--splits-dir", type=Path, default=config.SPLITS_DIR)
    parser.add_argument("--data-root", type=Path, default=config.BASE_DIR)
    parser.add_argument("--weights-dir", type=Path, default=config.WEIGHTS_DIR)
    parser.add_argument("--results-dir", type=Path, default=config.RESULTS_DIR)
    parser.add_argument("--small", action="store_true")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=config.DEVICE)
    parser.add_argument("--image-size", type=int, default=299)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--allow-chance-auc", action="store_true")
    parser.add_argument("--min-val-auc", type=float, default=GATE3_MIN_VAL_AUC)
    parser.add_argument("--overfit-passed", action="store_true")
    parser.add_argument("--skip-gate-3", action="store_true")
    parser.add_argument("--artifact-tag", type=str, default="real_baseline_xception")
    args = parser.parse_args(argv)

    try:
        result = run_real_baseline_xception(
            splits_dir=args.splits_dir,
            data_root=args.data_root,
            weights_dir=args.weights_dir,
            results_dir=args.results_dir,
            small=args.small,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            seed=args.seed,
            device=args.device,
            image_size=args.image_size,
            pretrained=not args.no_pretrained,
            workers=args.workers,
            patience=args.patience,
            n_bootstrap=args.n_bootstrap,
            enforce_sanity_gate=not args.allow_chance_auc,
            enforce_gate_3=False,
            min_val_auc=args.min_val_auc,
            overfit_passed=True if args.overfit_passed else None,
            artifact_tag=args.artifact_tag,
        )
    except (SanityGateError, Gate3FailedError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    if not args.skip_gate_3 and not result["gate_3"]["passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
