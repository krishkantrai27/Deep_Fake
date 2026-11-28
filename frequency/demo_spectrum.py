"""Generate demonstration artifacts comparing real vs fake frequency spectra.

Produces demo/spectrum/real_vs_fake_spectrum.png and individual component images.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

import config
from frequency.fft import fft_channel


def _apply_colormap(normalized: np.ndarray, colormap: str = "magma") -> Image.Image:
    """Convert float32 [0, 1] 2D array into a false-color PIL Image without external dependencies."""
    scaled = np.clip(normalized * 255.0, 0, 255).astype(np.uint8)
    
    # Generate 256-entry RGB palette for colormap
    palette: list[int] = []
    for i in range(256):
        t = i / 255.0
        if colormap == "magma":
            # Dark purple -> magenta -> orange -> bright yellow
            r = int(min(255, max(0, 255 * (1.5 * t ** 0.8))))
            g = int(min(255, max(0, 255 * (t ** 1.8 * 0.9 + 0.1 * t))))
            b = int(min(255, max(0, 255 * (np.sin(t * np.pi) * 0.8 + 0.2 * t))))
        elif colormap == "jet":
            # Blue -> Cyan -> Green -> Yellow -> Red
            r = int(min(255, max(0, 255 * (1.5 - abs(4 * t - 3)))))
            g = int(min(255, max(0, 255 * (1.5 - abs(4 * t - 2)))))
            b = int(min(255, max(0, 255 * (1.5 - abs(4 * t - 1)))))
        else:  # Grayscale
            r, g, b = i, i, i
        palette.extend([r, g, b])
        
    img = Image.fromarray(scaled, mode="L")
    img.putpalette(palette)
    return img.convert("RGB")


def _find_real_and_fake_samples() -> Tuple[Path | Image.Image, Path | Image.Image]:
    """Find real and fake face images from datasets/faces/demo, or generate synthetic fallbacks."""
    # 1. Check test.csv / splits
    test_csv = config.SPLITS_DIR / "test.csv"
    real_path: Path | None = None
    fake_path: Path | None = None
    
    if test_csv.is_file():
        import csv
        with open(test_csv, mode="r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                p = Path(row["path"])
                if not p.is_file():
                    p = config.BASE_DIR / row["path"]
                if p.is_file():
                    if str(row.get("label", "0")) == "0" and real_path is None:
                        real_path = p
                    elif str(row.get("label", "0")) == "1" and fake_path is None:
                        fake_path = p
                if real_path and fake_path:
                    break

    # 2. Check demo/crops
    if real_path is None or fake_path is None:
        crops = sorted(list((config.DEMO_DIR / "crops").glob("*.png")))
        if len(crops) >= 2:
            if real_path is None:
                real_path = crops[0]
            if fake_path is None:
                fake_path = crops[1]

    # 3. Synthetic fallback if no images exist on disk
    if real_path is None or not real_path.is_file():
        # Clean smooth synthetic face
        arr_real = np.zeros((299, 299, 3), dtype=np.uint8)
        y, x = np.ogrid[:299, :299]
        dist = np.sqrt((x - 149) ** 2 + (y - 149) ** 2)
        arr_real[dist < 100] = [210, 170, 140]  # Skin tone
        arr_real[dist < 90] = [225, 185, 155]
        real_img = Image.fromarray(arr_real, mode="RGB")
    else:
        real_img = Image.open(real_path).convert("RGB")

    if fake_path is None or not fake_path.is_file():
        # Synthetic face with high-frequency GAN checkerboard artifact
        arr_fake = np.zeros((299, 299, 3), dtype=np.uint8)
        y, x = np.ogrid[:299, :299]
        dist = np.sqrt((x - 149) ** 2 + (y - 149) ** 2)
        arr_fake[dist < 100] = [210, 170, 140]
        # Periodic checkerboard grid artifact typical of transposed convolutions
        checker = ((x % 8 < 4) ^ (y % 8 < 4)).astype(np.uint8) * 35
        arr_fake = np.clip(arr_fake + checker[..., None], 0, 255).astype(np.uint8)
        fake_img = Image.fromarray(arr_fake, mode="RGB")
    else:
        fake_img = Image.open(fake_path).convert("RGB")

    return real_img, fake_img


def generate_spectrum_demo(
    output_dir: str | Path | None = None,
    image_size: int = 299,
) -> dict[str, str]:
    """Generate and save real vs fake frequency spectrum demonstration images."""
    out_dir = Path(output_dir) if output_dir else config.DEMO_DIR / "spectrum"
    out_dir.mkdir(parents=True, exist_ok=True)

    real_img_src, fake_img_src = _find_real_and_fake_samples()
    
    real_img = real_img_src.resize((image_size, image_size), Image.Resampling.BILINEAR)
    fake_img = fake_img_src.resize((image_size, image_size), Image.Resampling.BILINEAR)

    # Compute FFT high-pass channel
    real_fft = fft_channel(real_img)
    fake_fft = fft_channel(fake_img)

    # Convert FFT channels to colored maps
    real_fft_vis = _apply_colormap(real_fft, colormap="magma")
    fake_fft_vis = _apply_colormap(fake_fft, colormap="magma")

    # Save individual components
    paths = {
        "real_face": str(out_dir / "real_face.png"),
        "fake_face": str(out_dir / "fake_face.png"),
        "real_spectrum": str(out_dir / "real_spectrum.png"),
        "fake_spectrum": str(out_dir / "fake_spectrum.png"),
        "comparison": str(out_dir / "real_vs_fake_spectrum.png"),
    }
    
    real_img.save(paths["real_face"])
    fake_img.save(paths["fake_face"])
    real_fft_vis.save(paths["real_spectrum"])
    fake_fft_vis.save(paths["fake_spectrum"])

    # Composite 2x2 comparison card
    header_h = 50
    pad = 20
    card_w = image_size * 2 + pad * 3
    card_h = image_size * 2 + pad * 4 + header_h * 2
    
    canvas = Image.new("RGB", (card_w, card_h), color=(24, 26, 32))
    draw = ImageDraw.Draw(canvas)
    
    # Try default font
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None

    # Row 1: Real
    draw.text((pad, pad), "REAL FACE (Pristine)", fill=(100, 220, 140), font=font)
    draw.text((pad * 2 + image_size, pad), "REAL FFT SPECTRUM (High-Pass Radial)", fill=(100, 220, 140), font=font)
    canvas.paste(real_img, (pad, pad + 25))
    canvas.paste(real_fft_vis, (pad * 2 + image_size, pad + 25))

    # Row 2: Fake
    row2_y = pad * 2 + 25 + image_size + pad
    draw.text((pad, row2_y), "DEEPFAKE FACE (Manipulated)", fill=(240, 90, 90), font=font)
    draw.text((pad * 2 + image_size, row2_y), "DEEPFAKE FFT SPECTRUM (High-Frequency Artifacts)", fill=(240, 90, 90), font=font)
    canvas.paste(fake_img, (pad, row2_y + 25))
    canvas.paste(fake_fft_vis, (pad * 2 + image_size, row2_y + 25))

    canvas.save(paths["comparison"])
    print(f"[Phase 5 Demo] Saved spectrum comparison to {paths['comparison']}")
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate real vs fake frequency spectrum demo")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory to save spectrum demo images")
    args = parser.parse_args()
    generate_spectrum_demo(output_dir=args.output_dir)
