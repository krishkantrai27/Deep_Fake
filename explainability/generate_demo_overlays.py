"""Generate Grad-CAM overlays for 5 real and 5 fake face crops into demo/gradcam/."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import torch

from app.services.xception_detector import (
    IMAGE_SIZE,
    NORMALIZATION_MEAN,
    NORMALIZATION_STD,
)
from explainability.attention_maps import render_attention_bar_chart
from explainability.gradcam import GradCAM, TemporalGradCAM
from explainability.heatmap_generator import (
    apply_colormap_on_image,
    create_composite_visualization,
    heatmap_to_jet_image,
)
from frequency.fft import fft_channel
from models.hybrid import create_hybrid_model
from models.xception_model import FourChannelSpatialCNN


def load_and_preprocess_image(
    image_path: str,
    target_size: tuple[int, int] = (299, 299),
) -> Tuple[Image.Image, torch.Tensor]:
    """Load an image and return both the PIL Image and a 4-channel tensor (4, H, W)."""
    pil_img = Image.open(image_path).convert("RGB").resize(target_size, Image.Resampling.LANCZOS)
    rgb_arr = np.asarray(pil_img, dtype=np.float32) / 255.0

    # Normalize RGB with ImageNet stats
    rgb_tensor = torch.from_numpy(rgb_arr).permute(2, 0, 1)  # (3, H, W)
    for c in range(3):
        rgb_tensor[c] = (rgb_tensor[c] - NORMALIZATION_MEAN[c]) / NORMALIZATION_STD[c]

    # Compute high-pass FFT frequency channel
    gray = cv2.cvtColor(np.asarray(pil_img, dtype=np.uint8), cv2.COLOR_RGB2GRAY)
    fft_map = fft_channel(gray)
    fft_tensor = torch.from_numpy(fft_map).unsqueeze(0)  # (1, H, W)

    tensor_4ch = torch.cat([rgb_tensor, fft_tensor], dim=0)  # (4, H, W)
    return pil_img, tensor_4ch


def generate_demo_gradcam_overlays(
    output_dir: str = "demo/gradcam",
    test_csv: str = "splits/test.csv",
    weights_path: str = "weights/hybrid.pth",
    device: str = "cpu",
    alpha: float = 0.58,
) -> dict:
    """Generate Grad-CAM overlays for 5 real and 5 fake face crops."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(test_csv)
    real_rows = df[df["label_name"] == "real"]
    fake_rows = df[df["label_name"] == "fake"]

    real_paths = [p for p in real_rows["path"].tolist() if os.path.exists(p)][:5]
    fake_paths = [p for p in fake_rows["path"].tolist() if os.path.exists(p)][:5]

    if len(real_paths) < 5 or len(fake_paths) < 5:
        raise RuntimeError(
            f"Insufficient samples in {test_csv}: found {len(real_paths)} real, {len(fake_paths)} fake."
        )

    # Initialize model and GradCAM engine
    dev = torch.device(device)
    model = create_hybrid_model(pretrained=False)
    if os.path.exists(weights_path):
        ckpt = torch.load(weights_path, map_location=dev)
        sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        model.load_state_dict(sd, strict=True)
        print(f"Loaded weights from {weights_path}")
    else:
        print(f"Warning: {weights_path} not found. Running with uninitialized weights.")

    model.to(dev)
    model.eval()

    gradcam = GradCAM(model=model, device=dev)
    summary_records = []

    # Process samples
    samples_to_process = [("real", real_paths), ("fake", fake_paths)]

    for label_name, paths in samples_to_process:
        print(f"\nProcessing {label_name.upper()} samples...")
        
        # Also build a sequence of 4 frames for temporal attention demonstration
        seq_tensors = []
        seq_pils = []
        for p in paths[:4]:
            pil_im, t4 = load_and_preprocess_image(p)
            seq_pils.append(pil_im)
            seq_tensors.append(t4)
        
        seq_tensor = torch.stack(seq_tensors, dim=0).unsqueeze(0)  # (1, 4, 4, 299, 299)
        seq_result = gradcam.generate(
            seq_tensor,
            source_images=seq_pils,
            alpha=alpha,
        )

        # Save temporal attention chart for sequence
        if seq_result.attention_weights is not None:
            chart = render_attention_bar_chart(
                seq_result.attention_weights,
                title=f"{label_name.capitalize()} Sequence - Temporal Attention",
            )
            chart_file = out_path / f"temporal_attention_{label_name}.png"
            Image.fromarray(chart).save(chart_file)
            print(f"Saved temporal attention chart: {chart_file}")

        # Now generate individual overlays for each of the 5 samples
        for idx, img_path in enumerate(paths, start=1):
            pil_img, tensor_4ch = load_and_preprocess_image(img_path)
            
            # Form single-sample sequence (1, 1, 4, H, W) for HybridModel
            input_seq = tensor_4ch.unsqueeze(0).unsqueeze(0)  # (1, 1, 4, 299, 299)
            res = gradcam.generate(
                input_seq,
                source_images=pil_img,
                alpha=alpha,
            )

            # Extract results
            heatmap = res.heatmaps[0]  # (H, W)
            overlay = res.overlays[0]  # (H, W, 3)
            logit_val = float(res.logits[0, 0])
            prob_fake = float(res.probabilities[0, 0])
            verdict = "fake" if prob_fake >= 0.5 else "real"

            # Primary acceptance files: real_01.png .. real_05.png, fake_01.png .. fake_05.png
            base_name = f"{label_name}_{idx:02d}"
            overlay_file = out_path / f"{base_name}.png"
            Image.fromarray(overlay).save(overlay_file)

            # Secondary files: composite visualization and raw heatmap image
            composite_file = out_path / f"{base_name}_composite.png"
            comp_img = create_composite_visualization(
                pil_img,
                heatmap,
                overlay,
                title=f"{label_name.upper()} #{idx:02d} | Pred: {verdict} ({prob_fake*100:.1f}%)",
            )
            Image.fromarray(comp_img).save(composite_file)

            heatmap_file = out_path / f"{base_name}_heatmap.png"
            jet_heat = heatmap_to_jet_image(heatmap)
            Image.fromarray(jet_heat).save(heatmap_file)

            rec = {
                "id": base_name,
                "label": label_name,
                "source_path": img_path,
                "overlay_file": str(overlay_file.name),
                "composite_file": str(composite_file.name),
                "heatmap_file": str(heatmap_file.name),
                "target_layer": res.target_layer_name,
                "logit": round(logit_val, 4),
                "prob_fake": round(prob_fake, 4),
                "verdict": verdict,
                "heatmap_shape": list(heatmap.shape),
                "heatmap_min": round(float(heatmap.min()), 6),
                "heatmap_max": round(float(heatmap.max()), 6),
            }
            summary_records.append(rec)
            print(f"Generated {base_name}: overlay saved to {overlay_file}")

    # Write summary manifest
    manifest_path = out_path / "summary.json"
    manifest = {
        "phase": 7,
        "feature": "bounded_gradcam",
        "method": "Grad-CAM",
        "total_samples": len(summary_records),
        "real_count": sum(1 for r in summary_records if r["label"] == "real"),
        "fake_count": sum(1 for r in summary_records if r["label"] == "fake"),
        "samples": summary_records,
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nManifest saved to {manifest_path}")

    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Grad-CAM demo overlays.")
    parser.add_argument("--output-dir", default="demo/gradcam", help="Output directory")
    parser.add_argument("--test-csv", default="splits/test.csv", help="Test CSV split")
    parser.add_argument("--weights", default="weights/hybrid.pth", help="Checkpoint weights")
    parser.add_argument("--device", default="cpu", help="Device (cpu or cuda)")
    args = parser.parse_args()

    generate_demo_gradcam_overlays(
        output_dir=args.output_dir,
        test_csv=args.test_csv,
        weights_path=args.weights,
        device=args.device,
    )
