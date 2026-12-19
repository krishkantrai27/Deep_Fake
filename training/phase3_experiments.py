"""Phase 3 multi-seed experiment orchestrator for Kaggle T4 free-tier execution.

Runs the 6-model suite across seeds (42, 101, 202) with epoch-level checkpoint
resume, single-change ablations with mean/std reporting, dataset-agnostic
cross-source evaluation (>=200 test samples per class main-table rule, bootstrap
95% AUC CI), calibration (ECE, Brier), and JPEG/blur robustness curves.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

import config
from datasets.data_layer import filter_models_for_sources
from datasets.ingest import ManifestRecord, load_manifest
from models import select_efficientnet_fft_model
from training.ablation import (
    DEFAULT_ABLATION_SEEDS,
    METRIC_KEYS,
    run_all_ablations,
    summarize_scalar_runs,
)
from training.generalization import (
    MIN_CROSS_SOURCE_SAMPLES_PER_CLASS,
    load_checkpoint_model,
    run_cross_source_evaluation,
)
from training.robustness import (
    DEFAULT_BLUR_SIGMAS,
    DEFAULT_JPEG_QUALITIES,
    run_robustness_curves,
)
from training.train_baselines import (
    _infer_source_kinds_from_splits,
    load_strict_splits,
    train_single_baseline,
)

DEFAULT_PHASE3_SEEDS: tuple[int, ...] = (42, 101, 202)
DEFAULT_PHASE3_ABLATIONS: tuple[str, ...] = ("fft", "bilstm", "attention")


def build_phase3_model_suite(
    device: str = "cpu",
    *,
    vram_gb: float | None = None,
) -> list[str]:
    """Build the Phase 3 model list, selecting EfficientNet-B0/B4+FFT by available VRAM."""
    eff_model = select_efficientnet_fft_model(device=device, vram_gb=vram_gb)
    return [
        "resnet50",
        "xception",
        "xception_fft",
        eff_model,
        "xception_late_fusion",
        "hybrid",
    ]


def _try_load_completed_run(
    results_dir: Path,
    weights_dir: Path,
    artifact_tag: str,
    *,
    model_name: str,
    seed: int,
    epochs: int,
) -> dict[str, Any] | None:
    result_path = results_dir / f"{artifact_tag}.json"
    ckpt_path = weights_dir / f"{artifact_tag}.pth"
    if not result_path.is_file() or not ckpt_path.is_file():
        return None
    try:
        payload = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    cfg = payload.get("config", {})
    if payload.get("model_name") != model_name or int(cfg.get("seed", -1)) != int(seed):
        return None
    ran_epochs = len(payload.get("epoch_history", []))
    early_stopped = payload.get("early_stopped_epoch") is not None
    if not early_stopped and ran_epochs < epochs:
        return None
    return payload


def run_phase3_experiments(
    splits: dict[str, list[ManifestRecord]],
    *,
    train_source_name: str = "in_domain",
    target_sources: Mapping[str, Sequence[ManifestRecord]] | None = None,
    source_kinds: Sequence[str] | Mapping[str, str] | None = None,
    models: Sequence[str] | None = None,
    ablations: Sequence[str] = DEFAULT_PHASE3_ABLATIONS,
    seeds: Sequence[int] = DEFAULT_PHASE3_SEEDS,
    epochs: int = 15,
    batch_size: int = 16,
    grad_accum_steps: int = 2,
    lr: float = 1e-4,
    weight_decay: float = 1e-5,
    patience: int = 4,
    device: str = config.DEVICE,
    vram_gb: float | None = None,
    image_size: int = config.IMAGE_SIZE,
    seq_len: int | None = None,
    pretrained: bool = True,
    workers: int = 0,
    data_root: str | Path | None = None,
    weights_dir: str | Path = config.WEIGHTS_DIR,
    results_dir: str | Path = config.RESULTS_DIR,
    use_amp: bool | None = None,
    resume: bool = True,
    enforce_sanity_gate: bool = True,
    n_bootstrap: int = 1000,
    min_cross_source_samples: int = MIN_CROSS_SOURCE_SAMPLES_PER_CLASS,
    jpeg_qualities: Sequence[int] = DEFAULT_JPEG_QUALITIES,
    blur_sigmas: Sequence[float] = DEFAULT_BLUR_SIGMAS,
    run_robustness: bool = True,
) -> dict[str, Any]:
    """Run Phase 3 multi-seed models, ablations, cross-source eval, calibration, and robustness."""
    r_dir = Path(results_dir)
    w_dir = Path(weights_dir)
    r_dir.mkdir(parents=True, exist_ok=True)
    w_dir.mkdir(parents=True, exist_ok=True)

    if isinstance(source_kinds, Mapping):
        train_kinds = [source_kinds.get(train_source_name, "video")]
        target_kinds_map = {k: str(v) for k, v in source_kinds.items()}
    elif source_kinds is not None:
        train_kinds = list(source_kinds)
        target_kinds_map = None
    else:
        train_kinds = _infer_source_kinds_from_splits(splits)
        target_kinds_map = None

    requested_models = list(models) if models is not None else build_phase3_model_suite(device=device, vram_gb=vram_gb)
    applicable_models, skipped_models = filter_models_for_sources(requested_models, train_kinds)
    seed_list = [int(s) for s in seeds]

    per_model_runs: dict[str, list[dict[str, Any]]] = {}
    for model_name in applicable_models:
        runs_for_model: list[dict[str, Any]] = []
        for seed in seed_list:
            artifact_tag = f"phase3_{model_name}_seed{seed}"
            cached_payload = (
                _try_load_completed_run(
                    r_dir,
                    w_dir,
                    artifact_tag,
                    model_name=model_name,
                    seed=seed,
                    epochs=epochs,
                )
                if resume
                else None
            )
            if cached_payload is not None:
                payload = cached_payload
            else:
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
                    weights_dir=w_dir,
                    results_dir=r_dir,
                    enforce_sanity_gate=enforce_sanity_gate,
                    artifact_tag=artifact_tag,
                    early_stopping_patience=patience,
                    n_bootstrap=n_bootstrap,
                    source_kinds=train_kinds,
                    use_amp=use_amp,
                    grad_accum_steps=grad_accum_steps,
                    resume=resume,
                    checkpoint_every_epoch=True,
                )
            runs_for_model.append(payload)
        per_model_runs[model_name] = runs_for_model

    model_summaries: dict[str, Any] = {}
    comparison_rows: list[dict[str, Any]] = []
    calibration_rows: list[dict[str, Any]] = []

    for model_name, runs in per_model_runs.items():
        video_metrics_list = [r["test_video_metrics"] for r in runs]
        frame_metrics_list = [r["test_metrics"] for r in runs]
        video_summary = summarize_scalar_runs(video_metrics_list, keys=METRIC_KEYS)
        frame_summary = summarize_scalar_runs(frame_metrics_list, keys=METRIC_KEYS)
        model_summaries[model_name] = {
            "seeds": seed_list,
            "std_ddof": 1,
            "video_summary": video_summary,
            "frame_summary": frame_summary,
            "runs": [
                {
                    "seed": r["config"]["seed"],
                    "checkpoint": r["checkpoint"],
                    "checkpoint_sha256": r["checkpoint_sha256"],
                    "predictions_csv": r["predictions_csv"],
                    "test_video_metrics": r["test_video_metrics"],
                    "test_frame_metrics": r["test_metrics"],
                }
                for r in runs
            ],
        }
        comparison_rows.append(
            {
                "model": model_name,
                "status": "evaluated",
                "auc_mean": video_summary.get("auc", {}).get("mean"),
                "auc_std": video_summary.get("auc", {}).get("std"),
                "f1_mean": video_summary.get("f1", {}).get("mean"),
                "f1_std": video_summary.get("f1", {}).get("std"),
                "eer_mean": video_summary.get("eer", {}).get("mean"),
                "eer_std": video_summary.get("eer", {}).get("std"),
                "ece_mean": video_summary.get("ece", {}).get("mean"),
                "ece_std": video_summary.get("ece", {}).get("std"),
                "brier_mean": video_summary.get("brier", {}).get("mean"),
                "brier_std": video_summary.get("brier", {}).get("std"),
                "accuracy_mean": video_summary.get("accuracy", {}).get("mean"),
                "accuracy_std": video_summary.get("accuracy", {}).get("std"),
            }
        )
        calibration_rows.append(
            {
                "model": model_name,
                "ece_mean": video_summary.get("ece", {}).get("mean"),
                "ece_std": video_summary.get("ece", {}).get("std"),
                "brier_mean": video_summary.get("brier", {}).get("mean"),
                "brier_std": video_summary.get("brier", {}).get("std"),
            }
        )

    for model_name, skip_info in skipped_models.items():
        comparison_rows.append(
            {
                "model": model_name,
                "status": skip_info["status"],
                "auc_mean": None,
                "auc_std": None,
                "f1_mean": None,
                "f1_std": None,
                "eer_mean": None,
                "eer_std": None,
                "ece_mean": None,
                "ece_std": None,
                "brier_mean": None,
                "brier_std": None,
                "accuracy_mean": None,
                "accuracy_std": None,
            }
        )

    comp_csv_path = r_dir / "phase3_model_comparison.csv"
    comp_fields = [
        "model",
        "status",
        "auc_mean",
        "auc_std",
        "f1_mean",
        "f1_std",
        "eer_mean",
        "eer_std",
        "ece_mean",
        "ece_std",
        "brier_mean",
        "brier_std",
        "accuracy_mean",
        "accuracy_std",
    ]
    with comp_csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=comp_fields)
        writer.writeheader()
        for row in comparison_rows:
            writer.writerow(row)

    ablation_summary = run_all_ablations(
        splits,
        ablations=ablations,
        seeds=seed_list,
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
        weights_dir=w_dir,
        results_dir=r_dir,
        enforce_sanity_gate=enforce_sanity_gate,
        source_kinds=train_kinds,
        use_amp=use_amp,
        grad_accum_steps=grad_accum_steps,
        resume=resume,
        checkpoint_every_epoch=True,
    )

    primary_seed = seed_list[0]
    loaded_primary_models = {
        model_name: load_checkpoint_model(
            model_name,
            per_model_runs[model_name][0]["checkpoint"],
            device=device,
        )
        for model_name in applicable_models
    }

    cross_source_payload: dict[str, Any] | None = None
    if target_sources:
        cross_source_payload = run_cross_source_evaluation(
            train_source_name,
            target_sources,
            loaded_primary_models,
            train_records=splits.get("train", []),
            source_kinds=target_kinds_map,
            results_dir=r_dir,
            device=device,
            batch_size=batch_size,
            seq_len=seq_len,
            image_size=image_size,
            data_root=data_root,
            min_samples_per_class=min_cross_source_samples,
            n_bootstrap=n_bootstrap,
            seed=primary_seed,
            use_amp=use_amp,
        )

    robustness_payload: dict[str, Any] | None = None
    if run_robustness and splits.get("test"):
        robustness_payload = run_robustness_curves(
            splits["test"],
            loaded_primary_models,
            jpeg_qualities=jpeg_qualities,
            blur_sigmas=blur_sigmas,
            results_dir=r_dir,
            device=device,
            batch_size=batch_size,
            seq_len=seq_len,
            image_size=image_size,
            data_root=data_root,
            n_bootstrap=n_bootstrap,
            seed=primary_seed,
            source_kinds=train_kinds,
            use_amp=use_amp,
        )

    master_payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "seeds": seed_list,
        "std_ddof": 1,
        "train_source": train_source_name,
        "train_source_kinds": train_kinds,
        "requested_models": requested_models,
        "applicable_models": applicable_models,
        "skipped_models": skipped_models,
        "model_comparison_csv": str(comp_csv_path),
        "models": model_summaries,
        "calibration": calibration_rows,
        "ablations": ablation_summary,
        "cross_source": cross_source_payload,
        "robustness": robustness_payload,
    }
    master_path = r_dir / "phase3_experiments_summary.json"
    master_path.write_text(json.dumps(master_payload, indent=2), encoding="utf-8")
    return master_payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Phase 3 3-seed experiments, ablations, cross-source evaluation, calibration, and robustness."
    )
    parser.add_argument("--splits-dir", type=Path, default=config.SPLITS_DIR)
    parser.add_argument("--data-root", type=Path, default=config.BASE_DIR)
    parser.add_argument("--weights-dir", type=Path, default=config.WEIGHTS_DIR)
    parser.add_argument("--results-dir", type=Path, default=config.RESULTS_DIR)
    parser.add_argument("--train-source-name", type=str, default="in_domain")
    parser.add_argument("--target-manifest", action="append", default=[], help="Target source as name=path/to/manifest.csv")
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--ablations", nargs="+", default=list(DEFAULT_PHASE3_ABLATIONS))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_PHASE3_SEEDS))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum-steps", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=config.IMAGE_SIZE)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", type=str, default=config.DEVICE)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--skip-robustness", action="store_true")
    parser.add_argument("--min-videos-per-class", type=int, default=100)
    parser.add_argument("--min-cross-source-samples", type=int, default=MIN_CROSS_SOURCE_SAMPLES_PER_CLASS)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--allow-chance-auc", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    splits = load_strict_splits(
        args.splits_dir,
        data_root=args.data_root,
        min_videos_per_class=args.min_videos_per_class,
    )
    target_sources: dict[str, list[ManifestRecord]] = {}
    for spec_str in args.target_manifest:
        if "=" not in spec_str:
            raise ValueError(f"Expected --target-manifest in name=path format, got {spec_str!r}")
        name, raw_path = spec_str.split("=", 1)
        target_sources[name.strip()] = load_manifest(Path(raw_path.strip()), data_root=args.data_root)

    payload = run_phase3_experiments(
        splits,
        train_source_name=args.train_source_name,
        target_sources=target_sources or None,
        models=args.models,
        ablations=args.ablations,
        seeds=args.seeds,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        lr=args.lr,
        weight_decay=args.weight_decay,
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
        n_bootstrap=args.n_bootstrap,
        min_cross_source_samples=args.min_cross_source_samples,
        run_robustness=not args.skip_robustness,
    )
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
