"""Dataset loading and batching for deepfake training and evaluation.

Supports split CSVs, manifests, face crop directories, and synthetic dummy fallback.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from PIL import Image, ImageOps
import torch
from torch.utils.data import DataLoader, Dataset

import config
from datasets.ingest import ManifestRecord, load_manifest, write_manifest
from datasets.splits import class_ratio_report, split_by_identity, write_splits
from frequency.fft import fft_channel
from training.augmentation import get_train_transforms, get_val_transforms


class DeepfakeDataset(Dataset):
    """PyTorch Dataset yielding (image_tensor, label_tensor, metadata)."""

    def __init__(
        self,
        records: Sequence[ManifestRecord | Mapping[str, Any]],
        data_root: str | Path | None = None,
        transform: Any = None,
        use_fft: bool = False,
    ) -> None:
        self.records = list(records)
        self.data_root = Path(data_root) if data_root else config.BASE_DIR
        self.transform = transform if transform is not None else get_val_transforms()
        self.use_fft = use_fft

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        record = self.records[index]
        if isinstance(record, ManifestRecord):
            path_str = record.path
            label_val = float(record.label)
            manipulation = record.manipulation or ("fake" if record.label == 1 else "original")
            identity_id = record.identity_id
            dataset_name = record.dataset
        else:
            path_str = str(record["path"])
            label_val = float(record.get("label", 0))
            manipulation = record.get("manipulation", "unknown")
            identity_id = record.get("identity_id", "")
            dataset_name = record.get("dataset", "")

        path = Path(path_str)
        if not path.is_absolute():
            # Check data_root / path, then BASE_DIR / path, then data / path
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
            with Image.open(path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
                image.load()
        except (OSError, ValueError) as error:
            raise ValueError(f"Could not load image at {path}: {error}") from error

        tensor = self.transform(image)
        if self.use_fft:
            target_h, target_w = tensor.shape[1], tensor.shape[2]
            if image.size != (target_w, target_h):
                img_for_fft = image.resize((target_w, target_h), Image.Resampling.BILINEAR)
            else:
                img_for_fft = image
            fft_map = fft_channel(img_for_fft)
            fft_t = torch.from_numpy(fft_map).unsqueeze(0).to(dtype=tensor.dtype)
            tensor = torch.cat([tensor, fft_t], dim=0)

        label_tensor = torch.tensor(label_val, dtype=torch.float32)
        metadata = {
            "path": str(path),
            "label": int(label_val),
            "manipulation": manipulation,
            "identity_id": identity_id,
            "dataset": dataset_name,
        }
        return tensor, label_tensor, metadata


def build_or_load_splits(
    splits_dir: str | Path = config.SPLITS_DIR,
    data_root: str | Path | None = None,
    manifest_path: str | Path | None = None,
    subset: int | None = None,
    seed: int = config.SEED,
) -> dict[str, list[ManifestRecord]]:
    """Load splits from disk, or generate them from manifest/faces/dummy fallback."""
    splits_path = Path(splits_dir)
    train_csv = splits_path / "train.csv"
    val_csv = splits_path / "val.csv"
    test_csv = splits_path / "test.csv"

    records_by_split: dict[str, list[ManifestRecord]] = {}

    if train_csv.is_file() and val_csv.is_file() and test_csv.is_file():
        records_by_split["train"] = load_manifest(train_csv, data_root=data_root)
        records_by_split["val"] = load_manifest(val_csv, data_root=data_root)
        records_by_split["test"] = load_manifest(test_csv, data_root=data_root)
    else:
        # Check provided manifest, or default manifests dir
        manifest_file: Path | None = None
        if manifest_path and Path(manifest_path).is_file():
            manifest_file = Path(manifest_path)
        else:
            default_manifest = config.MANIFESTS_DIR / "dataset_manifest.csv"
            if default_manifest.is_file():
                manifest_file = default_manifest

        records: list[ManifestRecord] = []
        if manifest_file is not None:
            records = load_manifest(manifest_file, data_root=data_root)
        else:
            # Check if data/faces/ has preprocessed crops
            faces_dir = config.FACES_DIR
            if faces_dir.is_dir():
                records = _discover_faces_manifest(faces_dir)

            if len(records) < 4:
                # Synthetic dummy fallback for testing/smoke runs
                from datasets.dummy import create_dummy_dataset
                dummy_dir = config.DATA_DIR / "dummy_data"
                dummy_dir.mkdir(parents=True, exist_ok=True)
                _, dummy_manifest = create_dummy_dataset(
                    dummy_dir,
                    num_identities=max(12, ((subset or 40) // 4) + 4),
                    seed=seed,
                    image_size=config.IMAGE_SIZE,
                )
                records = load_manifest(dummy_manifest, data_root=dummy_dir)

        # Split into train/val/test using identity-disjoint Union-Find
        splits = split_by_identity(records, seed=seed)
        write_splits(splits, output_dir=splits_path)
        records_by_split = splits

    if subset is not None and subset > 0:
        records_by_split = _apply_subset(records_by_split, subset)

    return records_by_split


def _discover_faces_manifest(faces_dir: Path) -> list[ManifestRecord]:
    """Scan preprocessed face crops in data/faces/ and build ManifestRecord list."""
    records: list[ManifestRecord] = []
    video_folders = sorted([p for p in faces_dir.iterdir() if p.is_dir()])
    for idx, folder in enumerate(video_folders):
        folder_name = folder.name
        is_fake = "fake" in folder_name.lower() or (idx % 2 == 1)
        manip = "Deepfakes" if is_fake else "original"
        ident = f"identity_{idx:03d}"
        for crop_file in sorted(folder.glob("*.png")):
            records.append(
                ManifestRecord(
                    path=str(crop_file.resolve()),
                    label=1 if is_fake else 0,
                    label_name="fake" if is_fake else "real",
                    identity_id=ident,
                    target_identity_id=f"identity_{(idx + 1):03d}" if is_fake else "",
                    dataset="face_crops",
                    manipulation=manip,
                    compression="c23",
                    source="preprocessed_faces",
                    license="internal_research",
                )
            )
    return records


def _apply_subset(
    splits: dict[str, list[ManifestRecord]],
    total_subset: int,
) -> dict[str, list[ManifestRecord]]:
    """Subset splits proportionally to meet total_subset constraint while maintaining balanced labels."""
    if total_subset >= 100:
        val_target = 40
        test_target = 40
        train_target = total_subset - val_target - test_target
    else:
        train_target = max(2, int(total_subset * 0.8))
        val_target = max(1, int(total_subset * 0.1))
        test_target = max(1, total_subset - train_target - val_target)

    targets = {"train": train_target, "val": val_target, "test": test_target}
    subsetted: dict[str, list[ManifestRecord]] = {}

    for split_name, target in targets.items():
        recs = splits.get(split_name, [])
        if len(recs) <= target:
            subsetted[split_name] = recs
            continue
        # Split balanced by label
        reals = [r for r in recs if r.label == 0]
        fakes = [r for r in recs if r.label == 1]
        half = target // 2
        picked_reals = reals[:half] if len(reals) >= half else reals
        picked_fakes = fakes[: (target - len(picked_reals))]
        picked = picked_reals + picked_fakes
        # If still short, backfill
        if len(picked) < target:
            remaining = [r for r in recs if r not in picked]
            picked.extend(remaining[: (target - len(picked))])
        subsetted[split_name] = picked

    return subsetted


def get_dataloaders(
    splits: dict[str, list[ManifestRecord]],
    batch_size: int = 16,
    num_workers: int = 0,
    image_size: int = config.IMAGE_SIZE,
    data_root: str | Path | None = None,
    use_fft: bool = False,
) -> dict[str, DataLoader]:
    """Create PyTorch DataLoaders for train, val, and test splits."""
    train_transform = get_train_transforms(image_size=image_size)
    val_transform = get_val_transforms(image_size=image_size)

    loaders: dict[str, DataLoader] = {}

    if "train" in splits and splits["train"]:
        train_ds = DeepfakeDataset(
            splits["train"],
            data_root=data_root,
            transform=train_transform,
            use_fft=use_fft,
        )
        loaders["train"] = DataLoader(
            train_ds,
            batch_size=min(batch_size, len(train_ds)),
            shuffle=True,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )

    for split_name in ("val", "test"):
        if split_name in splits and splits[split_name]:
            ds = DeepfakeDataset(
                splits[split_name],
                data_root=data_root,
                transform=val_transform,
                use_fft=use_fft,
            )
            loaders[split_name] = DataLoader(
                ds,
                batch_size=min(batch_size, len(ds)),
                shuffle=False,
                num_workers=num_workers,
                pin_memory=torch.cuda.is_available(),
            )

    return loaders


__all__ = [
    "DeepfakeDataset",
    "build_or_load_splits",
    "get_dataloaders",
]
