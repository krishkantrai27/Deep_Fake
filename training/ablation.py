"""Controlled single-change ablations across three fixed seeds with mean and std reporting."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
from typing import Any, Sequence

import config
from datasets.ingest import ManifestRecord
from models import get_model_spec
from training.train_baselines import (
    _infer_source_kinds_from_splits,
    load_strict_splits,
    train_single_baseline,
)

DEFAULT_ABLATION_SEEDS: tuple[int, ...] = (42, 101, 202)
METRIC_KEYS: tuple[str, ...] = (
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "f1",
    "auc",
    "eer",
    "ece",
    "brier",
    "loss",
)


@dataclass(frozen=True)
class AblationSpec:
    """Single-variable ablation comparing baseline_model against treatment_model."""

    name: str
    description: str
    baseline_model: str
    treatment_model: str


ABLATION_SPECS: dict[str, AblationSpec] = {
    "fft": AblationSpec(
        name="fft",
        description="Same Xception backbone: RGB (3ch) vs RGB+FFT (4ch)",
        baseline_model="xception",
        treatment_model="xception_fft",
    ),
    "bilstm": AblationSpec(
        name="bilstm",
        description="Same 4ch Xception + AttentionPool: without BiLSTM vs with 2-layer BiLSTM",
        baseline_model="hybrid_no_bilstm",
        treatment_model="hybrid",
    ),
    "attention": AblationSpec(
        name="attention",
        description="Same 4ch Xception + BiLSTM: uniform mean pool vs learned attention pooling",
        baseline_model="hybrid_mean_pool",
        treatment_model="hybrid",
    ),
    "late_fusion": AblationSpec(
        name="late_fusion",
        description="Same Xception backbone + FFT: 4th-channel early fusion vs separate spectral branch late fusion",
        baseline_model="xception_fft",
        treatment_model="xception_late_fusion",
    ),
}


def summarize_scalar_runs(
    per_seed_metrics: Sequence[dict[str, Any]],
    keys: Sequence[str] = METRIC_KEYS,
) -> dict[str, dict[str, float]]:
    """Compute mean and sample standard deviation (ddof=1) across seed runs."""
    summary: dict[str, dict[str, float]] = {}
    for key in keys:
        vals = [float(m[key]) for m in per_seed_metrics if key in m and m[key] is not None]
        if not vals:
            continue
        mean_val = statistics.mean(vals)
        std_val = statistics.stdev(vals) if len(vals) >= 2 else 0.0
        summary[key] = {
            "mean": round(mean_val, 4),
            "std": round(std_val, 4),
        }
    return summary


def summarize_paired_deltas(
    baseline_runs: Sequence[dict[str, Any]],
    treatment_runs: Sequence[dict[str, Any]],
    keys: Sequence[str] = METRIC_KEYS,
) -> dict[str, dict[str, float]]:
    """Compute mean and std of per-seed paired differences (treatment - baseline)."""
    deltas: dict[str, dict[str, float]] = {}
    for key in keys:
        diffs = [
            float(t[key]) - float(b[key])
            for b, t in zip(baseline_runs, treatment_runs)
            if key in b and key in t and b[key] is not None and t[key] is not None
        ]
        if not diffs:
            continue
        mean_diff = statistics.mean(diffs)
        std_diff = statistics.stdev(diffs) if len(diffs) >= 2 else 0.0
        deltas[key] = {
            "mean": round(mean_diff, 4),
            "std": round(std_diff, 4),
        }
    return deltas


def run_single_ablation(
    ablation_name: str,
    splits: dict[str, list[ManifestRecord]],
    *,
    seeds: Sequence[int] = DEFAULT_ABLATION_SEEDS,
    epochs: int = 25,
    batch_size: int = 16,
    lr: float = 1e-4,
    weight_decay: float = 1e-5,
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
    resume: bool = False,
    checkpoint_every_epoch: bool = True,
) -> dict[str, Any]:
    """Run a controlled 3-seed ablation and write results/ablation_<name>.json."""
    if ablation_name not in ABLATION_SPECS:
        raise ValueError(
            f"Unknown ablation {ablation_name!r}; expected one of {sorted(ABLATION_SPECS)}"
        )

    spec = ABLATION_SPECS[ablation_name]
    resolved_kinds = list(source_kinds) if source_kinds is not None else _infer_source_kinds_from_splits(splits)
    involves_temporal = get_model_spec(spec.baseline_model).is_temporal or get_model_spec(spec.treatment_model).is_temporal
    if involves_temporal and not any(str(k).strip().lower() == "video" for k in resolved_kinds):
        skipped_payload = {
            "ablation": spec.name,
            "description": spec.description,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "status": "not_applicable",
            "applicable": False,
            "skipped": True,
            "reason": "Source is image-only; temporal ablations are not applicable.",
            "seeds": [int(s) for s in seeds],
        }
        r_dir = Path(results_dir)
        r_dir.mkdir(parents=True, exist_ok=True)
        (r_dir / f"ablation_{spec.name}.json").write_text(json.dumps(skipped_payload, indent=2), encoding="utf-8")
        return skipped_payload

    seed_list = [int(s) for s in seeds]
    variant_runs: dict[str, list[dict[str, Any]]] = {
        spec.baseline_model: [],
        spec.treatment_model: [],
    }

    for model_name in (spec.baseline_model, spec.treatment_model):
        for seed in seed_list:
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
                artifact_tag=f"ablation_{spec.name}_{model_name}_seed{seed}",
                source_kinds=resolved_kinds,
                use_amp=use_amp,
                grad_accum_steps=grad_accum_steps,
                resume=resume,
                checkpoint_every_epoch=checkpoint_every_epoch,
            )
            variant_runs[model_name].append(payload)

    base_video_runs = [r["test_video_metrics"] for r in variant_runs[spec.baseline_model]]
    treat_video_runs = [r["test_video_metrics"] for r in variant_runs[spec.treatment_model]]
    base_frame_runs = [r["test_metrics"] for r in variant_runs[spec.baseline_model]]
    treat_frame_runs = [r["test_metrics"] for r in variant_runs[spec.treatment_model]]

    ablation_payload = {
        "ablation": spec.name,
        "description": spec.description,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "seeds": seed_list,
        "std_ddof": 1,
        "config": {
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "weight_decay": weight_decay,
            "image_size": image_size,
            "seq_len": seq_len,
            "pretrained": pretrained,
            "device": device,
        },
        "variants": {
            spec.baseline_model: {
                "role": "baseline",
                "video_summary": summarize_scalar_runs(base_video_runs),
                "frame_summary": summarize_scalar_runs(base_frame_runs),
                "runs": [
                    {
                        "seed": r["config"]["seed"],
                        "checkpoint": r["checkpoint"],
                        "checkpoint_sha256": r["checkpoint_sha256"],
                        "predictions_csv": r["predictions_csv"],
                        "test_video_metrics": r["test_video_metrics"],
                        "test_frame_metrics": r["test_metrics"],
                        "val_video_metrics": r["val_video_metrics"],
                        "sanity_gate": r["sanity_gate"],
                    }
                    for r in variant_runs[spec.baseline_model]
                ],
            },
            spec.treatment_model: {
                "role": "treatment",
                "video_summary": summarize_scalar_runs(treat_video_runs),
                "frame_summary": summarize_scalar_runs(treat_frame_runs),
                "runs": [
                    {
                        "seed": r["config"]["seed"],
                        "checkpoint": r["checkpoint"],
                        "checkpoint_sha256": r["checkpoint_sha256"],
                        "predictions_csv": r["predictions_csv"],
                        "test_video_metrics": r["test_video_metrics"],
                        "test_frame_metrics": r["test_metrics"],
                        "val_video_metrics": r["val_video_metrics"],
                        "sanity_gate": r["sanity_gate"],
                    }
                    for r in variant_runs[spec.treatment_model]
                ],
            },
        },
        "delta_treatment_minus_baseline": {
            "video": summarize_paired_deltas(base_video_runs, treat_video_runs),
            "frame": summarize_paired_deltas(base_frame_runs, treat_frame_runs),
        },
    }

    r_dir = Path(results_dir)
    r_dir.mkdir(parents=True, exist_ok=True)
    out_path = r_dir / f"ablation_{spec.name}.json"
    out_path.write_text(json.dumps(ablation_payload, indent=2), encoding="utf-8")
    return ablation_payload


def run_all_ablations(
    splits: dict[str, list[ManifestRecord]],
    *,
    ablations: Sequence[str] = tuple(ABLATION_SPECS.keys()),
    seeds: Sequence[int] = DEFAULT_ABLATION_SEEDS,
    epochs: int = 25,
    batch_size: int = 16,
    lr: float = 1e-4,
    weight_decay: float = 1e-5,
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
    resume: bool = False,
    checkpoint_every_epoch: bool = True,
) -> dict[str, Any]:
    """Execute all controlled ablations and save per-ablation and summary JSON files."""
    results: dict[str, Any] = {}
    for name in ablations:
        results[name] = run_single_ablation(
            name,
            splits,
            seeds=seeds,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            device=device,
            image_size=image_size,
            seq_len=seq_len,
            pretrained=pretrained,
            workers=workers,
            data_root=data_root,
            weights_dir=weights_dir,
            results_dir=results_dir,
            enforce_sanity_gate=enforce_sanity_gate,
            source_kinds=source_kinds,
            use_amp=use_amp,
            grad_accum_steps=grad_accum_steps,
            resume=resume,
            checkpoint_every_epoch=checkpoint_every_epoch,
        )

    summary = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "seeds": [int(s) for s in seeds],
        "std_ddof": 1,
        "ablations": {
            name: (
                {
                    "description": payload["description"],
                    "status": "not_applicable",
                    "applicable": False,
                    "skipped": True,
                    "reason": payload["reason"],
                }
                if payload.get("skipped")
                else {
                    "description": payload["description"],
                    "variants": {
                        v_name: v_data["video_summary"]
                        for v_name, v_data in payload["variants"].items()
                    },
                    "delta_video": payload["delta_treatment_minus_baseline"]["video"],
                }
            )
            for name, payload in results.items()
        },
    }
    summary_path = Path(results_dir) / "ablation_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run controlled 3-seed ablations.")
    parser.add_argument("--splits-dir", type=Path, default=config.SPLITS_DIR)
    parser.add_argument("--data-root", type=Path, default=config.BASE_DIR)
    parser.add_argument("--weights-dir", type=Path, default=config.WEIGHTS_DIR)
    parser.add_argument("--results-dir", type=Path, default=config.RESULTS_DIR)
    parser.add_argument("--ablations", nargs="+", default=list(ABLATION_SPECS.keys()))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_ABLATION_SEEDS))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--image-size", type=int, default=config.IMAGE_SIZE)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="cpu")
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
    summary = run_all_ablations(
        splits,
        ablations=args.ablations,
        seeds=args.seeds,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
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
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
