"""JPEG-quality and Gaussian blur robustness curve evaluation with bootstrap 95% AUC CIs."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import io
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from PIL import Image, ImageDraw, ImageFilter
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import config
from datasets.ingest import ManifestRecord, load_manifest
from datasets.sequence import SequenceDataset
from datasets.splits import count_videos_and_frames
from models import default_sequence_length, get_model_spec
from training.dataset_loader import DeepfakeDataset
from training.evaluation import evaluate_baseline
from training.generalization import load_checkpoint_model
from training.metrics import bootstrap_auc_ci

DEFAULT_JPEG_QUALITIES: tuple[int, ...] = (95, 85, 75, 60, 45, 30)
DEFAULT_BLUR_SIGMAS: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)


class FixedJpegCompression:
    """Apply deterministic lossy JPEG re-encoding at a fixed quality factor."""

    def __init__(self, quality: int) -> None:
        self.quality = int(quality)

    def __call__(self, img: Image.Image) -> Image.Image:
        buffer = io.BytesIO()
        img.convert("RGB").save(buffer, format="JPEG", quality=self.quality)
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            return decoded.convert("RGB")


class FixedGaussianBlur:
    """Apply deterministic Gaussian blur at a fixed sigma radius."""

    def __init__(self, sigma: float) -> None:
        self.sigma = float(sigma)

    def __call__(self, img: Image.Image) -> Image.Image:
        if self.sigma <= 0.0:
            return img
        return img.filter(ImageFilter.GaussianBlur(radius=self.sigma))


def _evaluate_perturbed(
    model: nn.Module,
    model_name: str,
    records: Sequence[ManifestRecord],
    perturbation: Callable[[Image.Image], Image.Image] | None,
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
            pil_perturbation=perturbation,
        )
    else:
        ds = DeepfakeDataset(
            records,
            data_root=data_root,
            transform=None,
            use_fft=(spec.input_channels == 4),
            is_train=False,
            image_size=image_size,
            pil_perturbation=perturbation,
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
        "videos_total": counts["videos_total"],
        "videos_real": counts["videos_real"],
        "videos_fake": counts["videos_fake"],
        "frames_total": counts["frames_total"],
    }


def render_robustness_plot(
    rows: Sequence[Mapping[str, Any]],
    *,
    perturbation_type: str,
    output_path: str | Path,
) -> Path:
    """Render AUC vs. perturbation level curve PNG."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    subset = [r for r in rows if r["perturbation"] == perturbation_type]

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
        models_seen: list[str] = []
        for row in subset:
            if row["model"] not in models_seen:
                models_seen.append(str(row["model"]))
        for model_name in models_seen:
            pts = [r for r in subset if r["model"] == model_name]
            xs = [float(r["level"]) for r in pts]
            ys = [float(r["auc"]) for r in pts]
            y_low = [float(r["auc_ci_low"]) for r in pts]
            y_high = [float(r["auc_ci_high"]) for r in pts]
            ax.plot(xs, ys, marker="o", linewidth=2.0, label=model_name)
            ax.fill_between(xs, y_low, y_high, alpha=0.15)
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel("JPEG Quality Factor" if perturbation_type == "jpeg_quality" else "Gaussian Blur Sigma")
        ax.set_ylabel("Video-Level ROC AUC")
        ax.set_title(f"Robustness Curve ({perturbation_type})")
        ax.grid(True, alpha=0.3, linestyle=":")
        ax.legend(loc="best")
        fig.tight_layout()
        fig.savefig(out_file)
        plt.close(fig)
        return out_file
    except ImportError:
        pass

    w, h = 800, 500
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((40, 20), f"Robustness Curve ({perturbation_type})", fill=(20, 20, 20))
    draw.rectangle([70, 60, w - 40, h - 60], outline=(80, 80, 80), width=2)
    img.save(out_file, format="PNG")
    return out_file


def run_robustness_curves(
    records: Sequence[ManifestRecord],
    models_by_name: Mapping[str, nn.Module],
    *,
    jpeg_qualities: Sequence[int] = DEFAULT_JPEG_QUALITIES,
    blur_sigmas: Sequence[float] = DEFAULT_BLUR_SIGMAS,
    results_dir: str | Path = config.RESULTS_DIR,
    device: str = "cpu",
    batch_size: int = 16,
    seq_len: int | None = None,
    image_size: int = config.IMAGE_SIZE,
    data_root: str | Path | None = None,
    n_bootstrap: int = 1000,
    seed: int = config.SEED,
    source_kinds: Sequence[str] | None = None,
    use_amp: bool | None = None,
) -> dict[str, Any]:
    """Evaluate all models across JPEG-quality and Gaussian blur degradation sweeps."""
    if not records:
        raise ValueError("Robustness evaluation requires non-empty records.")

    is_image_only = (
        not any(str(k).strip().lower() == "video" for k in source_kinds)
        if source_kinds is not None
        else all(str(rec.compression).strip().lower() == "image" for rec in records)
    )

    rows: list[dict[str, Any]] = []
    skipped_models: dict[str, dict[str, Any]] = {}
    for model_name, model in models_by_name.items():
        if get_model_spec(model_name).is_temporal and is_image_only:
            skipped_models[model_name] = {
                "model_name": model_name,
                "status": "not_applicable",
                "skipped": True,
                "reason": "Source is image-only; temporal models are not applicable.",
            }
            continue
        for q in jpeg_qualities:
            metrics = _evaluate_perturbed(
                model,
                model_name,
                records,
                FixedJpegCompression(int(q)),
                device=device,
                batch_size=batch_size,
                seq_len=seq_len,
                image_size=image_size,
                data_root=data_root,
                n_bootstrap=n_bootstrap,
                seed=seed,
                use_amp=use_amp,
            )
            rows.append({
                "model": model_name,
                "perturbation": "jpeg_quality",
                "level": int(q),
                **metrics,
            })

        for sigma in blur_sigmas:
            metrics = _evaluate_perturbed(
                model,
                model_name,
                records,
                FixedGaussianBlur(float(sigma)),
                device=device,
                batch_size=batch_size,
                seq_len=seq_len,
                image_size=image_size,
                data_root=data_root,
                n_bootstrap=n_bootstrap,
                seed=seed,
                use_amp=use_amp,
            )
            rows.append({
                "model": model_name,
                "perturbation": "gaussian_blur",
                "level": float(sigma),
                **metrics,
            })

    r_dir = Path(results_dir)
    r_dir.mkdir(parents=True, exist_ok=True)
    csv_path = r_dir / "robustness_curves.csv"
    fieldnames = [
        "model",
        "perturbation",
        "level",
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
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    jpeg_png = render_robustness_plot(
        rows,
        perturbation_type="jpeg_quality",
        output_path=r_dir / "robustness_jpeg.png",
    )
    blur_png = render_robustness_plot(
        rows,
        perturbation_type="gaussian_blur",
        output_path=r_dir / "robustness_blur.png",
    )

    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "jpeg_qualities": [int(q) for q in jpeg_qualities],
        "blur_sigmas": [float(s) for s in blur_sigmas],
        "n_bootstrap": n_bootstrap,
        "seed": seed,
        "results": rows,
        "skipped_models": skipped_models,
        "csv_path": str(csv_path),
        "jpeg_plot": str(jpeg_png),
        "blur_plot": str(blur_png),
    }
    json_path = r_dir / "robustness_curves.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate JPEG-quality and Gaussian blur robustness curves.")
    parser.add_argument("--test-csv", type=Path, default=config.SPLITS_DIR / "test.csv")
    parser.add_argument("--weights-dir", type=Path, default=config.WEIGHTS_DIR)
    parser.add_argument("--results-dir", type=Path, default=config.RESULTS_DIR)
    parser.add_argument("--models", nargs="+", default=["xception", "xception_fft", "hybrid"])
    parser.add_argument("--jpeg-qualities", type=int, nargs="+", default=list(DEFAULT_JPEG_QUALITIES))
    parser.add_argument("--blur-sigmas", type=float, nargs="+", default=list(DEFAULT_BLUR_SIGMAS))
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--image-size", type=int, default=config.IMAGE_SIZE)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=config.SEED)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    records = load_manifest(args.test_csv)
    models_by_name = {
        m_name: load_checkpoint_model(
            m_name,
            args.weights_dir / f"{m_name}.pth",
            device=args.device,
        )
        for m_name in args.models
    }
    payload = run_robustness_curves(
        records,
        models_by_name,
        jpeg_qualities=args.jpeg_qualities,
        blur_sigmas=args.blur_sigmas,
        results_dir=args.results_dir,
        device=args.device,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        image_size=args.image_size,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
    )
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
