"""Sequence Dataset for temporal BiLSTM training and evaluation."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.utils.data import DataLoader, Dataset

import config
from datasets.ingest import ManifestRecord
from frequency.fft import fft_channel
from training.augmentation import (
    get_tensor_transforms,
    get_train_pil_transforms,
    get_val_pil_transforms,
)


def _resolve_frame_path(path_str: str, data_root: Path) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    candidates = [
        data_root / path,
        config.BASE_DIR / path,
        config.DATA_DIR / path,
        path,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return data_root / path


def select_deterministic_frame_indices(n_items: int, seq_len: int) -> list[int]:
    """Select seq_len monotonically ordered indices, repeating frames deterministically when n_items < seq_len."""
    if n_items <= 0:
        raise ValueError(f"n_items must be positive, got {n_items}")
    if seq_len <= 1:
        return [0]
    if n_items == 1:
        return [0] * seq_len
    if n_items == seq_len:
        return list(range(seq_len))
    return [int(round(i * (n_items - 1) / (seq_len - 1))) for i in range(seq_len)]


class SequenceDataset(Dataset):
    """Dataset returning sequences of T 4-channel frames grouped strictly by video."""

    def __init__(
        self,
        records: Sequence[ManifestRecord | Mapping[str, Any]],
        seq_len: int,
        data_root: str | Path | None = None,
        transform: Any = None,
        *,
        is_train: bool = False,
        image_size: int = config.IMAGE_SIZE,
        pil_perturbation: Any = None,
        sample_mode: str = "chunked",
    ) -> None:
        if sample_mode not in {"chunked", "uniform_video"}:
            raise ValueError(f"Unsupported sample_mode={sample_mode!r}; expected 'chunked' or 'uniform_video'")
        self.seq_len = seq_len
        self.data_root = Path(data_root) if data_root else config.BASE_DIR
        self.custom_transform = transform
        self.is_train = is_train
        self.image_size = image_size
        self.pil_perturbation = pil_perturbation
        self.sample_mode = sample_mode
        if transform is None:
            self.pil_transform = (
                get_train_pil_transforms(image_size=image_size)
                if is_train
                else get_val_pil_transforms(image_size=image_size)
            )
            self.tensor_transform = get_tensor_transforms()
        else:
            self.pil_transform = None
            self.tensor_transform = None

        grouped: dict[tuple[str, int], list[ManifestRecord | Mapping[str, Any]]] = defaultdict(list)
        for rec in records:
            label_int = self._get_label(rec)
            video_key = self._get_group_key(rec, label_int)
            grouped[(video_key, label_int)].append(rec)

        self.windows: list[list[ManifestRecord | Mapping[str, Any]]] = []
        for group_key in sorted(grouped):
            items = sorted(
                grouped[group_key],
                key=lambda r: (self._get_frame_index(r), self._get_path(r)),
            )
            if sample_mode == "uniform_video":
                idxs = select_deterministic_frame_indices(len(items), seq_len)
                self.windows.append([items[i] for i in idxs])
            else:
                for start in range(0, max(1, len(items)), seq_len):
                    window = items[start : start + seq_len]
                    if len(window) < seq_len:
                        idxs = select_deterministic_frame_indices(len(window), seq_len)
                        window = [window[i] for i in idxs]
                    self.windows.append(window[:seq_len])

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
    def _get_frame_index(record: ManifestRecord | Mapping[str, Any]) -> int:
        if isinstance(record, ManifestRecord):
            return int(record.frame_index)
        raw = record.get("frame_index", -1)
        return int(raw) if isinstance(raw, int) else -1

    @staticmethod
    def _get_group_key(record: ManifestRecord | Mapping[str, Any], label_int: int) -> str:
        if isinstance(record, ManifestRecord):
            if record.video_id:
                return record.video_id
            parent = Path(record.path).parent.name
            if parent and parent not in {"", "."}:
                return f"{parent}_lbl{label_int}"
            return f"dataset_{record.dataset}_lbl{label_int}"
        vid = str(record.get("video_id", "")).strip()
        if vid:
            return vid
        return f"lbl{label_int}"

    @staticmethod
    def _get_meta(record: ManifestRecord | Mapping[str, Any]) -> dict[str, Any]:
        if isinstance(record, ManifestRecord):
            return {
                "manipulation": record.manipulation or "unknown",
                "identity_id": record.identity_id,
                "dataset": record.dataset,
                "video_id": record.video_id or Path(record.path).parent.name,
            }
        return {
            "manipulation": record.get("manipulation", "unknown"),
            "identity_id": record.get("identity_id", ""),
            "dataset": record.get("dataset", ""),
            "video_id": record.get("video_id", "") or Path(str(record.get("path", ""))).parent.name,
        }

    def _load_frame(self, record: ManifestRecord | Mapping[str, Any]) -> torch.Tensor:
        path_str = self._get_path(record)
        path = _resolve_frame_path(path_str, self.data_root)

        try:
            with Image.open(path) as src:
                image = ImageOps.exif_transpose(src).convert("RGB")
                image.load()
        except (OSError, ValueError) as err:
            raise ValueError(f"Cannot load frame at {path}: {err}") from err

        if self.pil_perturbation is not None:
            image = self.pil_perturbation(image)

        if self.custom_transform is not None:
            rgb_tensor = self.custom_transform(image)
            fft_source = image
        else:
            aug_image = self.pil_transform(image)
            rgb_tensor = self.tensor_transform(aug_image)
            fft_source = aug_image

        h, w = rgb_tensor.shape[1], rgb_tensor.shape[2]
        spectral_path_str = (
            record.spectral_path
            if isinstance(record, ManifestRecord)
            else str(record.get("spectral_path", ""))
        )
        fft_map: np.ndarray | None = None
        if (
            not self.is_train
            and self.custom_transform is None
            and self.pil_perturbation is None
            and spectral_path_str
        ):
            spec_file = _resolve_frame_path(spectral_path_str, self.data_root)
            if spec_file.is_file():
                loaded = np.load(spec_file)
                if loaded.shape == (h, w):
                    fft_map = np.asarray(loaded, dtype=np.float32)

        if fft_map is None:
            if fft_source.size != (w, h):
                img_fft = fft_source.resize((w, h), Image.Resampling.BILINEAR)
            else:
                img_fft = fft_source
            fft_map = fft_channel(img_fft)

        fft_t = torch.from_numpy(fft_map).unsqueeze(0).to(dtype=rgb_tensor.dtype)
        return torch.cat([rgb_tensor, fft_t], dim=0)

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        window = self.windows[index]
        frames = torch.stack([self._load_frame(r) for r in window], dim=0)
        label_val = float(self._get_label(window[0]))
        label_tensor = torch.tensor(label_val, dtype=torch.float32)
        meta = self._get_meta(window[0])
        meta["path"] = self._get_path(window[0])
        meta["label"] = int(label_val)
        frame_ids = [
            str(self._get_frame_index(r))
            if self._get_frame_index(r) >= 0
            else Path(self._get_path(r)).stem
            for r in window
        ]
        meta["frame_ids"] = ";".join(frame_ids)
        return frames, label_tensor, meta


def get_sequence_dataloaders(
    splits: dict[str, list[ManifestRecord]],
    seq_len: int,
    batch_size: int = 4,
    num_workers: int = 0,
    image_size: int = config.IMAGE_SIZE,
    data_root: str | Path | None = None,
    sample_mode: str = "chunked",
) -> dict[str, DataLoader]:
    """Create train/val/test sequence DataLoaders."""
    loaders: dict[str, DataLoader] = {}

    if "train" in splits and splits["train"]:
        ds = SequenceDataset(
            splits["train"],
            seq_len=seq_len,
            data_root=data_root,
            transform=None,
            is_train=True,
            image_size=image_size,
            sample_mode=sample_mode,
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
                transform=None,
                is_train=False,
                image_size=image_size,
                sample_mode=sample_mode,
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
    "select_deterministic_frame_indices",
]
