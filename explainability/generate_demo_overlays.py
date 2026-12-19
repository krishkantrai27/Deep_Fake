"""Generate Grad-CAM overlays on real and fake test samples with true labels, P(Fake), and failure-case reporting."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch

from app.services.xception_detector import (
    IMAGE_SIZE,
    NORMALIZATION_MEAN,
    NORMALIZATION_STD,
)
from explainability.attention_maps import render_attention_bar_chart
from explainability.gradcam import GradCAM
from explainability.heatmap_generator import (
    create_composite_visualization,
    heatmap_to_jet_image,
)
from frequency.fft import fft_channel
from models import ModelSpec, create_detector_model, get_model_spec


def load_and_preprocess_image(
    image_path: str | Path,
    target_size: tuple[int, int] = (IMAGE_SIZE, IMAGE_SIZE),
    *,
    use_fft: bool = True,
) -> Tuple[Image.Image, torch.Tensor]:
    """Load an image and return both the PIL Image and a normalized 3ch or 4ch tensor."""
    with Image.open(image_path) as src:
        pil_img = ImageOps.exif_transpose(src).convert("RGB").resize(target_size, Image.Resampling.LANCZOS)
    rgb_arr = np.asarray(pil_img, dtype=np.float32) / 255.0

    rgb_tensor = torch.from_numpy(rgb_arr).permute(2, 0, 1).contiguous()
    for c in range(3):
        rgb_tensor[c] = (rgb_tensor[c] - NORMALIZATION_MEAN[c]) / NORMALIZATION_STD[c]

    if not use_fft:
        return pil_img, rgb_tensor

    gray = cv2.cvtColor(np.asarray(pil_img, dtype=np.uint8), cv2.COLOR_RGB2GRAY)
    fft_map = fft_channel(gray)
    fft_tensor = torch.from_numpy(fft_map).unsqueeze(0)
    tensor_4ch = torch.cat([rgb_tensor, fft_tensor], dim=0)
    return pil_img, tensor_4ch


def _resolve_media_path(raw_path: str, data_root: Path | None) -> Path | None:
    p = Path(raw_path)
    if p.is_file():
        return p
    if data_root is not None:
        candidate = data_root / p
        if candidate.is_file():
            return candidate
    return None


def _prepare_model_input(tensor: torch.Tensor, spec: ModelSpec, device: torch.device) -> torch.Tensor:
    if spec.is_temporal:
        return tensor.unsqueeze(0).unsqueeze(0).to(device)
    return tensor.unsqueeze(0).to(device)


def _predict_single_prob(
    model: torch.nn.Module,
    spec: ModelSpec,
    image_path: Path,
    device: torch.device,
) -> float:
    _, tensor = load_and_preprocess_image(image_path, use_fft=(spec.input_channels == 4))
    model_input = _prepare_model_input(tensor, spec, device)
    with torch.inference_mode():
        out = model(model_input)
        logits = out[0] if isinstance(out, tuple) else out
        return float(torch.sigmoid(logits.reshape(-1)[0]).item())


def _save_sample_gradcam(
    *,
    gradcam: GradCAM,
    spec: ModelSpec,
    image_path: Path,
    true_label_int: int,
    base_name: str,
    out_path: Path,
    device: torch.device,
    alpha: float,
    title_prefix: str = "",
) -> dict[str, Any]:
    true_label = "fake" if true_label_int == 1 else "real"
    pil_img, tensor = load_and_preprocess_image(image_path, use_fft=(spec.input_channels == 4))
    model_input = _prepare_model_input(tensor, spec, device)
    res = gradcam.generate(model_input, source_images=pil_img, alpha=alpha)

    heatmap = res.heatmaps[0] if res.heatmaps.ndim == 3 else res.heatmaps
    overlay = res.overlays[0] if res.overlays is not None and res.overlays.ndim == 4 else res.overlays
    logit_val = float(np.asarray(res.logits).reshape(-1)[0])
    prob_fake = float(np.asarray(res.probabilities).reshape(-1)[0])
    predicted_label = "fake" if prob_fake >= 0.5 else "real"
    is_correct = predicted_label == true_label

    overlay_file = out_path / f"{base_name}.png"
    Image.fromarray(overlay).save(overlay_file)

    prefix = f"{title_prefix} | " if title_prefix else ""
    comp_title = (
        f"{prefix}True: {true_label.upper()} | Pred: {predicted_label.upper()} | P(Fake)={prob_fake:.3f}"
    )
    composite_file = out_path / f"{base_name}_composite.png"
    comp_img = create_composite_visualization(
        pil_img,
        heatmap,
        overlay,
        title=comp_title,
    )
    Image.fromarray(comp_img).save(composite_file)

    heatmap_file = out_path / f"{base_name}_heatmap.png"
    Image.fromarray(heatmap_to_jet_image(heatmap)).save(heatmap_file)

    return {
        "id": base_name,
        "true_label": true_label,
        "true_label_int": int(true_label_int),
        "label": true_label,
        "predicted_label": predicted_label,
        "prob_fake": round(prob_fake, 4),
        "logit": round(logit_val, 4),
        "is_correct": is_correct,
        "verdict": predicted_label,
        "source_path": str(image_path),
        "overlay_file": str(overlay_file.name),
        "composite_file": str(composite_file.name),
        "heatmap_file": str(heatmap_file.name),
        "target_layer": res.target_layer_name,
        "heatmap_shape": list(heatmap.shape),
        "heatmap_min": round(float(heatmap.min()), 6),
        "heatmap_max": round(float(heatmap.max()), 6),
    }


def generate_demo_gradcam_overlays(
    output_dir: str = "demo/gradcam",
    test_csv: str = "splits/test.csv",
    weights_path: str = "weights/hybrid.pth",
    device: str = "cpu",
    alpha: float = 0.58,
    *,
    model_name: str | None = None,
    num_per_class: int = 5,
    max_failure_scan: int = 200,
    data_root: str | Path | None = None,
) -> dict[str, Any]:
    """Generate Grad-CAM overlays on real and fake test samples and report a failure case."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    root_dir = Path(data_root) if data_root is not None else None

    df = pd.read_csv(test_csv)
    if "label_name" in df.columns:
        real_mask = df["label_name"].astype(str).str.lower() == "real"
        fake_mask = df["label_name"].astype(str).str.lower() == "fake"
    else:
        real_mask = df["label"].astype(int) == 0
        fake_mask = df["label"].astype(int) == 1

    real_paths: list[Path] = []
    for raw_p in df[real_mask]["path"].tolist():
        resolved = _resolve_media_path(str(raw_p), root_dir)
        if resolved is not None:
            real_paths.append(resolved)

    fake_paths: list[Path] = []
    for raw_p in df[fake_mask]["path"].tolist():
        resolved = _resolve_media_path(str(raw_p), root_dir)
        if resolved is not None:
            fake_paths.append(resolved)

    if len(real_paths) < num_per_class or len(fake_paths) < num_per_class:
        raise RuntimeError(
            f"Insufficient samples in {test_csv}: found {len(real_paths)} real, {len(fake_paths)} fake."
        )

    dev = torch.device(device)
    ckpt_file = Path(weights_path)
    resolved_model_name = model_name
    sd: Mapping[str, Any] | None = None
    if ckpt_file.is_file():
        ckpt = torch.load(ckpt_file, map_location=dev)
        if isinstance(ckpt, Mapping):
            resolved_model_name = resolved_model_name or ckpt.get("model_name")
            if "model_state_dict" in ckpt:
                sd = ckpt["model_state_dict"]
            else:
                sd = ckpt
    resolved_model_name = resolved_model_name or "hybrid"
    spec = get_model_spec(resolved_model_name)
    model = create_detector_model(resolved_model_name, pretrained=False)
    if sd is not None:
        model.load_state_dict(sd, strict=True)
    model.to(dev)
    model.eval()

    gradcam = GradCAM(model=model, device=dev)
    summary_records: list[dict[str, Any]] = []

    selected_real = real_paths[:num_per_class]
    selected_fake = fake_paths[:num_per_class]

    for label_name, label_int, paths in (
        ("real", 0, selected_real),
        ("fake", 1, selected_fake),
    ):
        if spec.is_temporal and len(paths) >= 4:
            seq_tensors = []
            seq_pils = []
            for p in paths[:4]:
                pil_im, t4 = load_and_preprocess_image(p, use_fft=True)
                seq_pils.append(pil_im)
                seq_tensors.append(t4)
            seq_tensor = torch.stack(seq_tensors, dim=0).unsqueeze(0)
            seq_result = gradcam.generate(seq_tensor, source_images=seq_pils, alpha=alpha)
            if seq_result.attention_weights is not None:
                chart = render_attention_bar_chart(
                    seq_result.attention_weights,
                    title=f"{label_name.capitalize()} Sequence - Temporal Attention",
                )
                Image.fromarray(chart).save(out_path / f"temporal_attention_{label_name}.png")

        for idx, img_path in enumerate(paths, start=1):
            rec = _save_sample_gradcam(
                gradcam=gradcam,
                spec=spec,
                image_path=img_path,
                true_label_int=label_int,
                base_name=f"{label_name}_{idx:02d}",
                out_path=out_path,
                device=dev,
                alpha=alpha,
            )
            summary_records.append(rec)

    misclassified_candidates: list[tuple[float, Path, int, float]] = []
    for rec in summary_records:
        if not rec["is_correct"]:
            conf_err = abs(float(rec["prob_fake"]) - 0.5)
            misclassified_candidates.append(
                (conf_err, Path(rec["source_path"]), int(rec["true_label_int"]), float(rec["prob_fake"]))
            )

    scanned_count = len(summary_records)
    if not misclassified_candidates and max_failure_scan > 0:
        extra_real = real_paths[num_per_class:]
        extra_fake = fake_paths[num_per_class:]
        interleaved: list[tuple[Path, int]] = []
        for idx in range(max(len(extra_real), len(extra_fake))):
            if idx < len(extra_real):
                interleaved.append((extra_real[idx], 0))
            if idx < len(extra_fake):
                interleaved.append((extra_fake[idx], 1))
        for cand_path, cand_label in interleaved[:max_failure_scan]:
            scanned_count += 1
            prob_fake = _predict_single_prob(model, spec, cand_path, dev)
            pred_label = 1 if prob_fake >= 0.5 else 0
            if pred_label != cand_label:
                misclassified_candidates.append((abs(prob_fake - 0.5), cand_path, cand_label, prob_fake))

    failure_case: dict[str, Any]
    if misclassified_candidates:
        misclassified_candidates.sort(key=lambda item: item[0], reverse=True)
        _, fail_path, fail_true_int, _ = misclassified_candidates[0]
        fail_rec = _save_sample_gradcam(
            gradcam=gradcam,
            spec=spec,
            image_path=fail_path,
            true_label_int=fail_true_int,
            base_name="failure_case",
            out_path=out_path,
            device=dev,
            alpha=alpha,
            title_prefix="FAILURE CASE",
        )
        error_type = "false_positive" if fail_true_int == 0 else "false_negative"
        failure_case = {
            **fail_rec,
            "status": "found",
            "error_type": error_type,
            "scanned_count": scanned_count,
            "note": (
                f"Misclassified ({error_type}): true={fail_rec['true_label']}, "
                f"predicted={fail_rec['predicted_label']} with P(Fake)={fail_rec['prob_fake']:.4f}."
            ),
        }
    else:
        failure_case = {
            "status": "none_found_in_scanned_samples",
            "scanned_count": scanned_count,
            "note": f"No misclassified test samples found across {scanned_count} scanned samples.",
        }

    manifest = {
        "output_dir": str(out_path),
        "test_csv": test_csv,
        "weights_path": weights_path,
        "model_name": resolved_model_name,
        "total_samples": len(summary_records),
        "real_count": sum(1 for r in summary_records if r["true_label"] == "real"),
        "fake_count": sum(1 for r in summary_records if r["true_label"] == "fake"),
        "samples": summary_records,
        "failure_case": failure_case,
    }
    manifest_file = out_path / "summary.json"
    manifest_file.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Grad-CAM overlays and failure-case report on test samples.")
    parser.add_argument("--output-dir", type=str, default="demo/gradcam")
    parser.add_argument("--test-csv", type=str, default="splits/test.csv")
    parser.add_argument("--weights", type=str, default="weights/hybrid.pth")
    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--alpha", type=float, default=0.58)
    parser.add_argument("--num-per-class", type=int, default=5)
    parser.add_argument("--max-failure-scan", type=int, default=200)
    parser.add_argument("--data-root", type=str, default=None)
    args = parser.parse_args(argv)

    manifest = generate_demo_gradcam_overlays(
        output_dir=args.output_dir,
        test_csv=args.test_csv,
        weights_path=args.weights,
        device=args.device,
        alpha=args.alpha,
        model_name=args.model_name,
        num_per_class=args.num_per_class,
        max_failure_scan=args.max_failure_scan,
        data_root=args.data_root,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
