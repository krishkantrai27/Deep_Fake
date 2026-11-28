"""Synthetic dummy dataset generator for CPU tests ONLY (explicitly labelled as dummy)."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image

from core.constants import FAKE_LABEL, REAL_LABEL
from datasets.ingest import ManifestRecord, write_manifest


def create_dummy_dataset(
    root_dir: str | Path,
    *,
    num_identities: int = 10,
    seed: int = 42,
    image_size: int = 64,
) -> tuple[Path, Path]:
    """Create a tiny synthetic dummy image dataset + manifest CSV for tests only.

    Generates real samples per identity and FF++-style swapped fake samples that
    reference both a source ``identity_id`` and a ``target_identity_id``.
    """
    if num_identities < 4:
        raise ValueError("num_identities must be at least 4 to form coupled pairs and 3 splits")

    root = Path(root_dir)
    images_dir = root / "dummy_images"
    images_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    records: list[ManifestRecord] = []

    # Create 2 real images per identity
    for idx in range(num_identities):
        ident = f"dummy_id_{idx:03d}"
        for sample_idx in range(2):
            rel = f"dummy_images/{ident}_real_{sample_idx}.png"
            arr = rng.integers(0, 255, size=(image_size, image_size, 3), dtype=np.uint8)
            Image.fromarray(arr, mode="RGB").save(root / rel)
            records.append(
                ManifestRecord(
                    path=rel,
                    label=REAL_LABEL,
                    label_name="real",
                    identity_id=ident,
                    target_identity_id="",
                    dataset="synthetic_dummy",
                    manipulation="original",
                    compression="c23",
                    source="synthetic_dummy",
                    license="synthetic_test_only",
                )
            )

    # Create paired FF++-style fake images between disjoint pairs (0<->1, 2<->3, ...)
    # so multiple independent connected clusters exist for 80/10/10 splitting.
    for idx in range(0, num_identities - 1, 2):
        src = f"dummy_id_{idx:03d}"
        tgt = f"dummy_id_{idx + 1:03d}"
        for sample_idx in range(2):
            rel = f"dummy_images/{src}_to_{tgt}_fake_{sample_idx}.png"
            arr = rng.integers(0, 255, size=(image_size, image_size, 3), dtype=np.uint8)
            Image.fromarray(arr, mode="RGB").save(root / rel)
            records.append(
                ManifestRecord(
                    path=rel,
                    label=FAKE_LABEL,
                    label_name="fake",
                    identity_id=src,
                    target_identity_id=tgt,
                    dataset="synthetic_dummy",
                    manipulation="Deepfakes",
                    compression="c23",
                    source="synthetic_dummy",
                    license="synthetic_test_only",
                )
            )

    manifest_path = root / "dummy_manifest.csv"
    write_manifest(records, manifest_path)
    return root, manifest_path
