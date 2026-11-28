"""Phase 6: Sequence Dataset for temporal BiLSTM training.

SequenceDataset returns (T, 4, H, W) tensors — T frames per sample,
each frame is 4 channels (RGB + FFT high-pass map).

Builds T-frame sequences from existing ManifestRecord lists by grouping
records into windows; falls back to repeating single frames for dummy/small sets.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image, ImageOps

import config
from datasets.ingest import ManifestRecord, load_manifest
from frequency.fft import fft_channel
from training.augmentation import get_train_transforms, get_val_transforms
from models.hybrid import T_CPU, T_GPU


class SequenceDataset(Dataset):
    """Dataset returning sequences of T 4-channel frames per sample.

    Each item is:
        frames:  Tensor (T, 4, H, W)  — T frames, 4 channels each
        label:   Tensor scalar float  — 0.0 (real) or 1.0 (fake)
        meta:    dict                  — path, label, manipulation, ...

    Strategy:
        Records are grouped into non-overlapping windows of size T
        (by identity / sequential order).  When a window is short, the last
        frame is tile-repeated to fill T.  This keeps the dataset size close
        to N // T samples (at minimum 1 per unique label for tiny dummy sets).
    """

    def __init__(
        self,
        records: Sequence[ManifestRecord | Mapping[str, Any]],
        seq_len: int,
        data_root: str | Path | None = None,
        transform: Any = None,
    ) -> None:
        self.seq_len = seq_len
        self.data_root = Path(data_root) if data_root else config.BASE_DIR
        self.transform = transform if transform is not None else get_val_transforms()

        records = list(records)
        # Build windows of seq_len
        self.windows: list[list[ManifestRecord | Mapping[str, Any]]] = []
        # Group by label to keep label-consistent windows
        reals = [r for r in records if self._get_label(r) == 0]
        fakes = [r for r in records if self._get_label(r) == 1]
        for group in (reals, fakes):
            if not group:
                continue
            # Slide window; last incomplete window uses tile-repeat
            for start in range(0, max(1, len(group)), seq_len):
                window = group[start : start + seq_len]
                # Pad if short by repeating last element
                while len(window) < seq_len:
                    window = window + [window[-1]]
                self.windows.append(window[:seq_len])

    # ------------------------------------------------------------------
    @staticmethod
    def _get_label(record: ManifestRecord | Mapping[str, Any]) -> int:
        if isinstance(record, ManifestRecord):
            return int(record.label)
        return int(record.get("label", 0))

    @staticmethod
    def _get_path(record: ManifestRecord | Mapping[str, Any]) -> str:
        if isinstance(record, ManifestRecord):
            return record.path
        return str(record.get("path", ""))

    @staticmethod
    def _get_meta(record: ManifestRecord | Mapping[str, Any]) -> dict[str, Any]:
        if isinstance(record, ManifestRecord):
            return {
                "manipulation": record.manipulation or "unknown",
                "identity_id": record.identity_id,
                "dataset": record.dataset,
            }
        return {
            "manipulation": record.get("manipulation", "unknown"),
            "identity_id": record.get("identity_id", ""),
            "dataset": record.get("dataset", ""),
        }

    # ------------------------------------------------------------------
    def _load_frame(self, record: ManifestRecord | Mapping[str, Any]) -> torch.Tensor:
        """Load single frame -> 4-channel tensor (4, H, W)."""
        path_str = self._get_path(record)
        path = Path(path_str)
        if not path.is_absolute():
            candidates = [
                self.data_root / path,
                config.BASE_DIR / path,
                config.DATA_DIR / path,
                path,
            ]
            for candidate in candidates:
                if candidate.is_file():
                    path = candidate
                    break

        try:
            with Image.open(path) as src:
                image = ImageOps.exif_transpose(src).convert("RGB")
                image.load()
        except (OSError, ValueError) as err:
            raise ValueError(f"Cannot load frame at {path}: {err}") from err

        rgb_tensor = self.transform(image)  # (3, H, W)
        # Build FFT channel
        h, w = rgb_tensor.shape[1], rgb_tensor.shape[2]
        if image.size != (w, h):
            img_fft = image.resize((w, h), Image.Resampling.BILINEAR)
        else:
            img_fft = image
        fft_map = fft_channel(img_fft)
        fft_t = torch.from_numpy(fft_map).unsqueeze(0).to(dtype=rgb_tensor.dtype)
        frame = torch.cat([rgb_tensor, fft_t], dim=0)  # (4, H, W)
        return frame

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        window = self.windows[index]
        # Load each frame; collect into (T, 4, H, W)
        frames = torch.stack([self._load_frame(r) for r in window], dim=0)  # (T, 4, H, W)
        label_val = float(self._get_label(window[0]))
        label_tensor = torch.tensor(label_val, dtype=torch.float32)
        meta = self._get_meta(window[0])
        meta["path"] = self._get_path(window[0])
        meta["label"] = int(label_val)
        return frames, label_tensor, meta


# ---------------------------------------------------------------------------
# Convenience DataLoader builders
# ---------------------------------------------------------------------------
def get_sequence_dataloaders(
    splits: dict[str, list[ManifestRecord]],
    seq_len: int,
    batch_size: int = 4,
    num_workers: int = 0,
    image_size: int = config.IMAGE_SIZE,
    data_root: str | Path | None = None,
) -> dict[str, DataLoader]:
    """Create train/val/test sequence DataLoaders."""
    train_transform = get_train_transforms(image_size=image_size)
    val_transform = get_val_transforms(image_size=image_size)

    loaders: dict[str, DataLoader] = {}

    if "train" in splits and splits["train"]:
        ds = SequenceDataset(
            splits["train"],
            seq_len=seq_len,
            data_root=data_root,
            transform=train_transform,
        )
        if len(ds) > 0:
            loaders["train"] = DataLoader(
                ds,
                batch_size=min(batch_size, len(ds)),
                shuffle=True,
                num_workers=num_workers,
                pin_memory=torch.cuda.is_available(),
            )

    for split_name in ("val", "test"):
        if split_name in splits and splits[split_name]:
            ds = SequenceDataset(
                splits[split_name],
                seq_len=seq_len,
                data_root=data_root,
                transform=val_transform,
            )
            if len(ds) > 0:
                loaders[split_name] = DataLoader(
                    ds,
                    batch_size=min(batch_size, len(ds)),
                    shuffle=False,
                    num_workers=num_workers,
                    pin_memory=torch.cuda.is_available(),
                )

    return loaders


__all__ = [
    "SequenceDataset",
    "get_sequence_dataloaders",
]
