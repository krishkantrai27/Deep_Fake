"""Phase 4 cross-dataset generalization benchmark: FF++ c23 training guard, 500+ video validation, and bootstrap 95% AUC CIs."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import config
from core.constants import FAKE_LABEL, REAL_LABEL
from datasets.ingest import ManifestRecord, load_manifest
from datasets.pipelines import (
    FFPP_MANIPULATIONS,
    VIDEO_EXTENSIONS,
    _list_videos,
    _parse_ffpp_identities,
    _resolve_existing_dir,
    build_celeb_df_v2_manifest,
)
from datasets.sequence import SequenceDataset
from datasets.splits import count_videos_and_frames, verify_no_identity_leakage
from models import create_detector_model, default_sequence_length, get_model_spec
from training.dataset_loader import DeepfakeDataset
from training.evaluation import evaluate_baseline
from training.metrics import bootstrap_auc_ci, save_raw_predictions_csv

MIN_CROSS_DATASET_VIDEOS_PER_CLASS = 500
MIN_CROSS_SOURCE_SAMPLES_PER_CLASS = 200


def assert_ffpp_c23_only_train_split(train_records: Sequence[ManifestRecord]) -> None:
    """Fail loudly if training records contain any dataset other than FF++ c23."""
    if not train_records:
        raise ValueError("Training split is empty; FF++ c23 training records are required.")

    bad_records: list[str] = []
    for rec in train_records:
        ds_lower = rec.dataset.lower()
        comp_lower = rec.compression.lower()
        is_ffpp = "ff++" in ds_lower or "faceforensics" in ds_lower
        is_c23 = comp_lower == "c23"
        if not is_ffpp or not is_c23:
            bad_records.append(f"{rec.dataset}:{rec.compression}:{rec.effective_video_id()}")

    if bad_records:
        raise ValueError(
            "Cross-dataset generalization requires training strictly on FF++ c23 only; "
            f"found non-FF++-c23 records: {bad_records[:5]}"
        )


def build_ffpp_c40_manifest(
    ffpp_root: str | Path,
    *,
    require_all_manipulations: bool = True,
) -> list[ManifestRecord]:
    """Discover FF++ c40 originals and all four manipulations."""
    root = Path(ffpp_root)
    if not root.is_dir():
        raise FileNotFoundError(f"FF++ c40 root directory not found: {root}")

    records: list[ManifestRecord] = []
    orig_dir = _resolve_existing_dir(
        root,
        [
            root / "original_sequences" / "youtube" / "c40" / "videos",
            root / "original_sequences" / "youtube" / "c40",
            root / "original" / "c40" / "videos",
            root / "original_c40",
        ],
    )
    orig_videos = _list_videos(orig_dir) if orig_dir is not None else []
    if not orig_videos:
        raise ValueError(f"FF++ c40 original videos not found under {root}")

    for video_path in orig_videos:
        stem = video_path.stem
        src_id, tgt_id, grp_id = _parse_ffpp_identities(stem, is_fake=False)
        records.append(
            ManifestRecord(
                path=str(video_path.resolve()),
                label=REAL_LABEL,
                label_name="real",
                identity_id=src_id,
                target_identity_id=tgt_id,
                dataset="FF++_c40",
                manipulation="original_c40",
                compression="c40",
                source="FaceForensics++",
                license="FF++_research",
                video_id=f"ffpp_c40_original_{stem}",
                group_id=grp_id,
            )
        )

    missing_manipulations: list[str] = []
    for manip in FFPP_MANIPULATIONS:
        manip_dir = _resolve_existing_dir(
            root,
            [
                root / "manipulated_sequences" / manip / "c40" / "videos",
                root / "manipulated_sequences" / manip / "c40",
                root / manip / "c40" / "videos",
                root / f"{manip}_c40",
            ],
        )
        manip_videos = _list_videos(manip_dir) if manip_dir is not None else []
        if not manip_videos:
            missing_manipulations.append(manip)
            continue
        for video_path in manip_videos:
            stem = video_path.stem
            src_id, tgt_id, grp_id = _parse_ffpp_identities(stem, is_fake=True)
            records.append(
                ManifestRecord(
                    path=str(video_path.resolve()),
                    label=FAKE_LABEL,
                    label_name="fake",
                    identity_id=src_id,
                    target_identity_id=tgt_id,
                    dataset="FF++_c40",
                    manipulation=f"{manip}_c40",
                    compression="c40",
                    source="FaceForensics++",
                    license="FF++_research",
                    video_id=f"ffpp_c40_{manip}_{stem}",
                    group_id=grp_id,
                )
            )

    if require_all_manipulations and missing_manipulations:
        raise ValueError(
            "FF++ c40 target evaluation requires all four manipulations; "
            f"missing or empty: {', '.join(missing_manipulations)}"
        )
    return records


def build_dfdc_manifest(dfdc_root: str | Path) -> list[ManifestRecord]:
    """Discover DFDC videos from metadata.json or real/fake subdirectories."""
    root = Path(dfdc_root)
    if not root.is_dir():
        raise FileNotFoundError(f"DFDC root directory not found: {root}")

    records: list[ManifestRecord] = []
    metadata_files = sorted(root.rglob("metadata.json"))
    if metadata_files:
        for meta_file in metadata_files:
            meta_dir = meta_file.parent
            meta_data = json.loads(meta_file.read_text(encoding="utf-8"))
            for filename, info in sorted(meta_data.items()):
                video_path = meta_dir / filename
                if not video_path.is_file():
                    continue
                raw_label = str(info.get("label", "")).upper()
                is_fake = raw_label == "FAKE"
                orig_ref = str(info.get("original") or filename)
                ident = f"dfdc_{Path(orig_ref).stem}"
                records.append(
                    ManifestRecord(
                        path=str(video_path.resolve()),
                        label=FAKE_LABEL if is_fake else REAL_LABEL,
                        label_name="fake" if is_fake else "real",
                        identity_id=ident,
                        target_identity_id="",
                        dataset="DFDC",
                        manipulation="DFDC_synthesis" if is_fake else "DFDC_real",
                        compression="variable",
                        source="DFDC",
                        license="DFDC_research",
                        video_id=f"dfdc_{video_path.stem}",
                        group_id=ident,
                    )
                )
    else:
        for subdir, label, label_name, manip in (
            ("real", REAL_LABEL, "real", "DFDC_real"),
            ("fake", FAKE_LABEL, "fake", "DFDC_synthesis"),
        ):
            for video_path in _list_videos(root / subdir):
                ident = f"dfdc_{video_path.stem}"
                records.append(
                    ManifestRecord(
                        path=str(video_path.resolve()),
                        label=label,
                        label_name=label_name,
                        identity_id=ident,
                        target_identity_id="",
                        dataset="DFDC",
                        manipulation=manip,
                        compression="variable",
                        source="DFDC",
                        license="DFDC_research",
                        video_id=f"dfdc_{subdir}_{video_path.stem}",
                        group_id=ident,
                    )
                )

    if not records:
        raise ValueError(f"No DFDC videos or metadata.json found under {root}")
    return records


def validate_target_dataset_counts(
    target_datasets: Mapping[str, Sequence[ManifestRecord]],
    train_records: Sequence[ManifestRecord],
    *,
    min_videos_per_class: int = MIN_CROSS_DATASET_VIDEOS_PER_CLASS,
) -> dict[str, dict[str, Any]]:
    """Verify zero identity overlap with train split and enforce >= min_videos_per_class per target."""
    if not target_datasets:
        raise ValueError("At least one target dataset is required for cross-dataset evaluation.")

    sample_counts: dict[str, dict[str, Any]] = {}
    failures: list[str] = []

    for ds_name, records in target_datasets.items():
        if not records:
            failures.append(f"{ds_name}: empty record list")
            continue
        verify_no_identity_leakage({"train": train_records, ds_name: records})
        counts = count_videos_and_frames(records)
        sample_counts[ds_name] = counts
        if counts["videos_real"] < min_videos_per_class:
            failures.append(f"{ds_name}.real={counts['videos_real']} < {min_videos_per_class}")
        if counts["videos_fake"] < min_videos_per_class:
            failures.append(f"{ds_name}.fake={counts['videos_fake']} < {min_videos_per_class}")

    if failures:
        raise ValueError(
            "Target dataset validation failed (minimum "
            f"{min_videos_per_class} videos per class): "
            + "; ".join(failures)
        )
    return sample_counts


def evaluate_model_with_ci(
    model: nn.Module,
    model_name: str,
    records: Sequence[ManifestRecord],
    *,
    device: torch.device | str = "cpu",
    batch_size: int = 16,
    seq_len: int | None = None,
    image_size: int = config.IMAGE_SIZE,
    data_root: str | Path | None = None,
    n_bootstrap: int = 1000,
    seed: int = config.SEED,
    use_amp: bool | None = None,
) -> dict[str, Any]:
    """Evaluate a model on records returning video-level metrics, sample counts, and 95% AUC CI."""
    spec = get_model_spec(model_name)
    torch_device = torch.device(device)
    model.eval()
    model.to(torch_device)
    resolved_seq_len = seq_len if seq_len is not None else default_sequence_length(torch_device)

    if spec.is_temporal:
        ds = SequenceDataset(
            records,
            seq_len=resolved_seq_len,
            data_root=data_root,
            transform=None,
            is_train=False,
            image_size=image_size,
        )
    else:
        ds = DeepfakeDataset(
            records,
            data_root=data_root,
            transform=None,
            use_fft=(spec.input_channels == 4),
            is_train=False,
            image_size=image_size,
        )

    loader = DataLoader(ds, batch_size=min(batch_size, max(len(ds), 1)), shuffle=False)
    eval_out = evaluate_baseline(
        model,
        loader,
        device=torch_device,
        compute_roc=False,
        use_amp=use_amp,
    )
    video_preds = eval_out.get("video_predictions", [])
    video_metrics = eval_out.get("video_metrics", {})
    counts = count_videos_and_frames(records)

    video_scores = [float(r["score"]) for r in video_preds]
    video_labels = [int(r["label"]) for r in video_preds]
    auc_point, ci_low, ci_high = bootstrap_auc_ci(
        video_scores,
        video_labels,
        n_bootstrap=n_bootstrap,
        confidence=0.95,
        seed=seed,
    )

    return {
        "model": model_name,
        "accuracy": video_metrics.get("accuracy", 0.0),
        "precision": video_metrics.get("precision", 0.0),
        "recall": video_metrics.get("recall", 0.0),
        "f1": video_metrics.get("f1", 0.0),
        "auc": auc_point,
        "auc_ci_low": ci_low,
        "auc_ci_high": ci_high,
        "eer": video_metrics.get("eer", 0.5),
        "ece": video_metrics.get("ece", 0.0),
        "brier": video_metrics.get("brier", 0.0),
        "confusion_matrix": video_metrics.get("confusion_matrix", {}),
        "videos_total": counts["videos_total"],
        "videos_real": counts["videos_real"],
        "videos_fake": counts["videos_fake"],
        "frames_total": counts["frames_total"],
        "frames_real": counts["frames_real"],
        "frames_fake": counts["frames_fake"],
        "video_predictions": video_preds,
    }


def load_checkpoint_model(
    model_name: str,
    checkpoint_path: str | Path,
    *,
    device: torch.device | str = "cpu",
) -> nn.Module:
    """Load trained weights for a registered model from a checkpoint file."""
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.is_file():
        raise FileNotFoundError(f"Checkpoint not found for {model_name}: {ckpt_file}")
    model = create_detector_model(model_name, pretrained=False)
    payload = torch.load(ckpt_file, map_location="cpu")
    state_dict = (
        payload.get("model_state_dict")
        or payload.get("state_dict")
        or payload
    )
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    model.to(device)
    return model


def run_generalization_benchmark(
    train_records: Sequence[ManifestRecord],
    target_datasets: Mapping[str, Sequence[ManifestRecord]],
    models_by_name: Mapping[str, nn.Module],
    *,
    results_dir: str | Path = config.RESULTS_DIR,
    device: str = "cpu",
    batch_size: int = 16,
    seq_len: int | None = None,
    image_size: int = config.IMAGE_SIZE,
    data_root: str | Path | None = None,
    min_videos_per_class: int = MIN_CROSS_DATASET_VIDEOS_PER_CLASS,
    n_bootstrap: int = 1000,
    seed: int = config.SEED,
) -> dict[str, Any]:
    """Run strict FF++ c23 -> out-of-domain generalization evaluation with 95% bootstrap AUC CIs."""
    assert_ffpp_c23_only_train_split(train_records)
    sample_counts = validate_target_dataset_counts(
        target_datasets,
        train_records,
        min_videos_per_class=min_videos_per_class,
    )

    r_dir = Path(results_dir)
    pred_dir = r_dir / "predictions"
    rows: list[dict[str, Any]] = []

    for model_name, model in models_by_name.items():
        for ds_name, records in target_datasets.items():
            res = evaluate_model_with_ci(
                model,
                model_name,
                records,
                device=device,
                batch_size=batch_size,
                seq_len=seq_len,
                image_size=image_size,
                data_root=data_root,
                n_bootstrap=n_bootstrap,
                seed=seed,
            )
            slug = ds_name.lower().replace(" ", "_").replace("+", "p")
            pred_csv = save_raw_predictions_csv(
                res["video_predictions"],
                pred_dir / f"gen_{model_name}_{slug}_predictions.csv",
            )
            rows.append({
                "model": model_name,
                "eval_dataset": ds_name,
                "accuracy": res["accuracy"],
                "precision": res["precision"],
                "recall": res["recall"],
                "f1": res["f1"],
                "auc": res["auc"],
                "auc_ci_low": res["auc_ci_low"],
                "auc_ci_high": res["auc_ci_high"],
                "eer": res["eer"],
                "ece": res["ece"],
                "brier": res["brier"],
                "videos_total": res["videos_total"],
                "videos_real": res["videos_real"],
                "videos_fake": res["videos_fake"],
                "frames_total": res["frames_total"],
                "frames_real": res["frames_real"],
                "frames_fake": res["frames_fake"],
                "confusion_matrix": res["confusion_matrix"],
                "predictions_csv": str(pred_csv),
            })

    r_dir.mkdir(parents=True, exist_ok=True)
    csv_path = r_dir / "generalization.csv"
    csv_fields = [
        "model",
        "eval_dataset",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "auc",
        "auc_ci_low",
        "auc_ci_high",
        "eer",
        "ece",
        "brier",
        "videos_total",
        "videos_real",
        "videos_fake",
        "frames_total",
        "frames_real",
        "frames_fake",
        "predictions_csv",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=csv_fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in csv_fields})

    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "train_dataset": "FF++_c23",
        "min_videos_per_class": min_videos_per_class,
        "n_bootstrap": n_bootstrap,
        "seed": seed,
        "sample_counts": sample_counts,
        "results": rows,
        "csv_path": str(csv_path),
    }
    json_path = r_dir / "generalization.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_cross_source_evaluation(
    train_source_name: str,
    target_sources: Mapping[str, Sequence[ManifestRecord]],
    models_by_name: Mapping[str, nn.Module],
    *,
    train_records: Sequence[ManifestRecord] | None = None,
    source_kinds: Mapping[str, str] | None = None,
    results_dir: str | Path = config.RESULTS_DIR,
    device: str = "cpu",
    batch_size: int = 16,
    seq_len: int | None = None,
    image_size: int = config.IMAGE_SIZE,
    data_root: str | Path | None = None,
    min_samples_per_class: int = MIN_CROSS_SOURCE_SAMPLES_PER_CLASS,
    n_bootstrap: int = 1000,
    seed: int = config.SEED,
    use_amp: bool | None = None,
) -> dict[str, Any]:
    """Evaluate source-A trained models on target source(s) B with >=200/class main-table filter."""
    if not target_sources:
        raise ValueError("At least one target source is required for cross-source evaluation.")

    sample_counts: dict[str, dict[str, Any]] = {}
    resolved_kinds: dict[str, str] = {}
    for ds_name, records in target_sources.items():
        if not records:
            raise ValueError(f"Target source {ds_name!r} has no records.")
        if train_records:
            verify_no_identity_leakage({"train": train_records, ds_name: records})
        counts = count_videos_and_frames(records)
        sample_counts[ds_name] = counts
        if source_kinds and ds_name in source_kinds:
            resolved_kinds[ds_name] = str(source_kinds[ds_name]).strip().lower()
        elif all(str(r.compression).strip().lower() == "image" for r in records):
            resolved_kinds[ds_name] = "image"
        else:
            resolved_kinds[ds_name] = "video"
        print(
            f"[cross_source:{ds_name}] kind={resolved_kinds[ds_name]} | "
            f"samples(total={counts['videos_total']}, real={counts['videos_real']}, fake={counts['videos_fake']}) | "
            f"frames(total={counts['frames_total']}, real={counts['frames_real']}, fake={counts['frames_fake']})"
        )

    r_dir = Path(results_dir)
    pred_dir = r_dir / "predictions"
    main_table: list[dict[str, Any]] = []
    dropped_below_min_samples: list[dict[str, Any]] = []
    skipped_temporal: list[dict[str, Any]] = []

    for model_name, model in models_by_name.items():
        spec = get_model_spec(model_name)
        for ds_name, records in target_sources.items():
            target_kind = resolved_kinds[ds_name]
            counts = sample_counts[ds_name]
            if spec.is_temporal and target_kind != "video":
                skipped_temporal.append(
                    {
                        "model": model_name,
                        "train_source": train_source_name,
                        "eval_source": ds_name,
                        "target_kind": target_kind,
                        "status": "not_applicable",
                        "skipped": True,
                        "reason": "Target source is image-only; temporal models are not applicable.",
                    }
                )
                continue

            res = evaluate_model_with_ci(
                model,
                model_name,
                records,
                device=device,
                batch_size=batch_size,
                seq_len=seq_len,
                image_size=image_size,
                data_root=data_root,
                n_bootstrap=n_bootstrap,
                seed=seed,
                use_amp=use_amp,
            )
            slug = ds_name.lower().replace(" ", "_").replace("+", "p")
            pred_csv = save_raw_predictions_csv(
                res["video_predictions"],
                pred_dir / f"cross_{model_name}_{slug}_predictions.csv",
            )
            row = {
                "model": model_name,
                "train_source": train_source_name,
                "eval_source": ds_name,
                "target_kind": target_kind,
                "accuracy": res["accuracy"],
                "precision": res["precision"],
                "recall": res["recall"],
                "f1": res["f1"],
                "auc": res["auc"],
                "auc_ci_low": res["auc_ci_low"],
                "auc_ci_high": res["auc_ci_high"],
                "eer": res["eer"],
                "ece": res["ece"],
                "brier": res["brier"],
                "samples_total": res["videos_total"],
                "samples_real": res["videos_real"],
                "samples_fake": res["videos_fake"],
                "frames_total": res["frames_total"],
                "predictions_csv": str(pred_csv),
            }
            if min(counts["videos_real"], counts["videos_fake"]) < min_samples_per_class:
                row["dropped_reason"] = (
                    f"fewer than {min_samples_per_class} test samples per class "
                    f"(real={counts['videos_real']}, fake={counts['videos_fake']})"
                )
                dropped_below_min_samples.append(row)
            else:
                main_table.append(row)

    r_dir.mkdir(parents=True, exist_ok=True)
    csv_path = r_dir / "cross_source_main_table.csv"
    csv_fields = [
        "model",
        "train_source",
        "eval_source",
        "target_kind",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "auc",
        "auc_ci_low",
        "auc_ci_high",
        "eer",
        "ece",
        "brier",
        "samples_total",
        "samples_real",
        "samples_fake",
        "frames_total",
        "predictions_csv",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=csv_fields)
        writer.writeheader()
        for row in main_table:
            writer.writerow({k: row[k] for k in csv_fields})

    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "train_source": train_source_name,
        "min_samples_per_class_for_main_table": min_samples_per_class,
        "n_bootstrap": n_bootstrap,
        "seed": seed,
        "sample_counts": sample_counts,
        "main_table": main_table,
        "dropped_below_min_samples": dropped_below_min_samples,
        "skipped_temporal": skipped_temporal,
        "main_table_csv": str(csv_path),
    }
    json_path = r_dir / "cross_source_evaluation.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate FF++ c23 trained models on FF++ c40, Celeb-DF v2, and DFDC (>=500 videos/class)."
    )
    parser.add_argument("--train-csv", type=Path, default=config.SPLITS_DIR / "train.csv")
    parser.add_argument("--ffpp-c40-manifest", type=Path, default=None)
    parser.add_argument("--celeb-df-manifest", type=Path, default=None)
    parser.add_argument("--dfdc-manifest", type=Path, default=None)
    parser.add_argument("--weights-dir", type=Path, default=config.WEIGHTS_DIR)
    parser.add_argument("--results-dir", type=Path, default=config.RESULTS_DIR)
    parser.add_argument("--models", nargs="+", default=["xception", "xception_fft", "hybrid"])
    parser.add_argument("--min-videos-per-class", type=int, default=MIN_CROSS_DATASET_VIDEOS_PER_CLASS)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--image-size", type=int, default=config.IMAGE_SIZE)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=config.SEED)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    train_records = load_manifest(args.train_csv)
    target_datasets: dict[str, list[ManifestRecord]] = {}
    for name, manifest_path in (
        ("FF++ c40", args.ffpp_c40_manifest),
        ("Celeb-DF-v2", args.celeb_df_manifest),
        ("DFDC", args.dfdc_manifest),
    ):
        if manifest_path is None:
            raise ValueError(f"Missing target manifest for {name}; provide all three target manifests.")
        target_datasets[name] = load_manifest(manifest_path)

    loaded_models = {
        m_name: load_checkpoint_model(
            m_name,
            args.weights_dir / f"{m_name}.pth",
            device=args.device,
        )
        for m_name in args.models
    }
    payload = run_generalization_benchmark(
        train_records,
        target_datasets,
        loaded_models,
        results_dir=args.results_dir,
        device=args.device,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        image_size=args.image_size,
        min_videos_per_class=args.min_videos_per_class,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
    )
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
