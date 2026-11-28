"""Descriptive and model-input two-dimensional FFT frequency processing."""

from __future__ import annotations

from typing import Any
import numpy as np
from numpy.typing import NDArray


def create_highpass_radial_mask(
    height: int,
    width: int,
    cutoff_ratio: float = 0.15,
) -> NDArray[np.float32]:
    """Create a 2D high-pass radial mask with zero at the center (DC) and ones outside cutoff.
    
    Args:
        height: Height of the spatial grid.
        width: Width of the spatial grid.
        cutoff_ratio: Radius fraction in [0, 1] relative to the diagonal corner (sqrt(2)).
        
    Returns:
        float32 2D array of shape (height, width) with 0.0 in low frequencies and 1.0 in high frequencies.
    """
    y = np.linspace(-1.0, 1.0, height, endpoint=False, dtype=np.float32)
    x = np.linspace(-1.0, 1.0, width, endpoint=False, dtype=np.float32)
    radius = np.sqrt(y[:, None] ** 2 + x[None, :] ** 2) / np.sqrt(2.0, dtype=np.float32)
    mask = (radius >= cutoff_ratio).astype(np.float32)
    return mask


def fft_channel(
    image: Any,
    cutoff_ratio: float = 0.15,
) -> NDArray[np.float32]:
    """Compute high-pass FFT frequency channel for deepfake spatial-frequency fusion.
    
    Pipeline:
        gray -> fft2 -> fftshift -> log1p|F| -> high-pass radial mask -> min-max (float32, HxW)
        
    Args:
        image: PIL Image, numpy array (H, W), (H, W, 3), or (3, H, W), or torch Tensor.
        cutoff_ratio: Radius fraction [0, 1] for suppressing low frequencies. Default 0.15.
        
    Returns:
        2D float32 numpy array of shape (H, W) normalized to [0.0, 1.0] with no NaNs.
    """
    # 1. Convert to 2D grayscale float32
    if hasattr(image, "convert") and callable(image.convert):  # PIL Image
        gray_pil = image.convert("L")
        gray = np.asarray(gray_pil, dtype=np.float32)
    elif hasattr(image, "cpu") and hasattr(image, "numpy"):  # PyTorch Tensor
        tensor = image.detach().cpu()
        if tensor.dim() == 3 and tensor.size(0) in (1, 3):
            if tensor.size(0) == 3:
                gray = (0.2989 * tensor[0] + 0.5870 * tensor[1] + 0.1140 * tensor[2]).numpy()
            else:
                gray = tensor[0].numpy()
        elif tensor.dim() == 2:
            gray = tensor.numpy()
        else:
            raise ValueError(f"Unsupported tensor shape for FFT: {tensor.shape}")
        gray = gray.astype(np.float32)
    elif isinstance(image, np.ndarray):
        arr = image
        if arr.ndim == 3:
            if arr.shape[2] in (3, 4):  # (H, W, C)
                gray = (0.2989 * arr[..., 0] + 0.5870 * arr[..., 1] + 0.1140 * arr[..., 2]).astype(np.float32)
            elif arr.shape[0] in (1, 3):  # (C, H, W)
                if arr.shape[0] == 3:
                    gray = (0.2989 * arr[0] + 0.5870 * arr[1] + 0.1140 * arr[2]).astype(np.float32)
                else:
                    gray = arr[0].astype(np.float32)
            else:
                raise ValueError(f"Unsupported numpy array shape for FFT: {arr.shape}")
        elif arr.ndim == 2:
            gray = arr.astype(np.float32)
        else:
            raise ValueError(f"Unsupported numpy array dimensions: {arr.ndim}")
    else:
        raise TypeError(f"Unsupported image type for fft_channel: {type(image)}")

    height, width = gray.shape
    if height == 0 or width == 0:
        raise ValueError("Cannot compute FFT on empty image")

    # 2. fft2
    f_complex = np.fft.fft2(gray)

    # 3. fftshift
    f_shift = np.fft.fftshift(f_complex)

    # 4. log1p|F|
    magnitude = np.abs(f_shift)
    log_magnitude = np.log1p(magnitude)

    # 5. high-pass radial mask
    mask = create_highpass_radial_mask(height, width, cutoff_ratio=cutoff_ratio)
    filtered = log_magnitude * mask

    # 6. min-max (float32, HxW)
    min_val = float(filtered.min())
    max_val = float(filtered.max())
    diff = max_val - min_val

    if diff > 1e-8:
        normalized = (filtered - min_val) / diff
    else:
        normalized = np.zeros_like(filtered, dtype=np.float32)

    # Guarantee range, finite, float32
    normalized = np.nan_to_num(normalized, nan=0.0, posinf=1.0, neginf=0.0)
    normalized = np.clip(normalized, 0.0, 1.0).astype(np.float32)
    return normalized


def measure_frequency_spectrum(grayscale: NDArray[np.uint8]) -> dict[str, float | int | str]:
    if grayscale.ndim != 2 or grayscale.size == 0:
        raise ValueError("Frequency analysis requires a non-empty grayscale image")

    height, width = grayscale.shape
    signal = grayscale.astype(np.float64)
    centered = np.fft.fftshift(np.fft.fft2(signal))
    power = np.abs(centered) ** 2
    total_power = float(power.sum())
    if not np.isfinite(total_power):
        raise ValueError("Frequency spectrum contains non-finite signal power")

    y = np.linspace(-1.0, 1.0, height, endpoint=False)
    x = np.linspace(-1.0, 1.0, width, endpoint=False)
    radius = np.sqrt(y[:, None] ** 2 + x[None, :] ** 2) / np.sqrt(2.0)
    bands = {
        "low_frequency_power_fraction": radius < 0.15,
        "mid_frequency_power_fraction": (radius >= 0.15) & (radius < 0.5),
        "high_frequency_power_fraction": radius >= 0.5,
    }
    result: dict[str, float | int | str] = {
        "method": "2D FFT power-spectrum summary",
        "width": int(width),
        "height": int(height),
        "log_magnitude_mean": float(np.log1p(np.abs(centered)).mean()),
    }
    result.update(
        {
            name: float(power[band].sum() / total_power) if total_power else 0.0
            for name, band in bands.items()
        }
    )
    result["total_power"] = total_power
    result["has_signal_power"] = total_power > 0
    return result

