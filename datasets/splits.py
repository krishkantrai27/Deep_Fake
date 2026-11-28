"""Identity-disjoint 80/10/10 dataset splitting with FF++ pair coupling."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import random
from typing import Mapping, Sequence

import config
from datasets.ingest import ManifestRecord, load_manifest, write_manifest


class _DisjointSet:
    """Union-Find structure to couple source and target identities into one cluster."""

    def __init__(self, items: Sequence[str]) -> None:
        self.parent: dict[str, str] = {item: item for item in items}

    def find(self, item: str) -> str:
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[item] != root:
            nxt = self.parent[item]
            self.parent[item] = root
            item = nxt
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def build_identity_clusters(records: Sequence[ManifestRecord]) -> list[list[ManifestRecord]]:
    """Group records into connected identity clusters so coupled fakes stay together."""
    all_identities = sorted(
        {ident for rec in records for ident in rec.involved_identities()}
    )
    dsu = _DisjointSet(all_identities)
    for rec in records:
        if rec.target_identity_id and rec.target_identity_id != rec.identity_id:
            dsu.union(rec.identity_id, rec.target_identity_id)

    clusters_by_root: dict[str, list[ManifestRecord]] = defaultdict(list)
    for rec in records:
        root = dsu.find(rec.identity_id)
        clusters_by_root[root].append(rec)

    return [clusters_by_root[root] for root in sorted(clusters_by_root)]


def split_by_identity(
    records: Sequence[ManifestRecord],
    *,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = config.SEED,
) -> dict[str, list[ManifestRecord]]:
    """Split records into train/val/test with zero identity overlap across splits.

    For FF++ paired fakes, both ``identity_id`` (source) and ``target_identity_id``
    are unioned into the same cluster so a fake always lands in the same split as
    both its source and target identities.
    """
    if not records:
        raise ValueError("Cannot split an empty record list")
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6 or min(train_ratio, val_ratio, test_ratio) <= 0:
        raise ValueError("Split ratios must be positive and sum to 1.0")

    clusters = build_identity_clusters(records)
    if len(clusters) < 3:
        raise ValueError(
            f"Need at least 3 disjoint identity clusters for train/val/test, found {len(clusters)}"
        )

    rng = random.Random(seed)
    rng.shuffle(clusters)

    total_samples = len(records)
    targets = {
        "train": total_samples * train_ratio,
        "val": total_samples * val_ratio,
        "test": total_samples * test_ratio,
    }
    splits: dict[str, list[ManifestRecord]] = {"train": [], "val": [], "test": []}

    # Seed each split with one cluster first so no split is empty when >=3 clusters exist.
    ordered_names = ("train", "val", "test")
    for split_name, cluster in zip(ordered_names, clusters[:3]):
        splits[split_name].extend(cluster)

    for cluster in clusters[3:]:
        # Assign to the split most below its target sample count (deterministic tie-break).
        best_split = max(
            ordered_names,
            key=lambda name: (targets[name] - len(splits[name]), -len(splits[name])),
        )
        splits[best_split].extend(cluster)

    return splits


def verify_no_identity_leakage(splits: Mapping[str, Sequence[ManifestRecord]]) -> None:
    """Raise AssertionError if any identity_id or target_identity_id appears in >1 split."""
    identities_by_split: dict[str, set[str]] = {}
    for split_name, records in splits.items():
        identities_by_split[split_name] = {
            ident for rec in records for ident in rec.involved_identities()
        }

    split_names = list(identities_by_split)
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            a, b = split_names[i], split_names[j]
            overlap = identities_by_split[a].intersection(identities_by_split[b])
            if overlap:
                raise AssertionError(
                    f"Identity leakage between {a!r} and {b!r}: {sorted(overlap)[:5]}"
                )


def class_ratio_report(splits: Mapping[str, Sequence[ManifestRecord]]) -> dict[str, dict[str, float | int]]:
    """Compute per-split sample counts, real/fake counts, and fake ratio."""
    report: dict[str, dict[str, float | int]] = {}
    for split_name, records in splits.items():
        total = len(records)
        fake_count = sum(1 for rec in records if rec.label == 1)
        real_count = total - fake_count
        identities = {ident for rec in records for ident in rec.involved_identities()}
        report[split_name] = {
            "total": total,
            "real": real_count,
            "fake": fake_count,
            "fake_ratio": round(fake_count / total, 4) if total else 0.0,
            "unique_identities": len(identities),
        }
    return report


def write_splits(
    splits: Mapping[str, Sequence[ManifestRecord]],
    output_dir: str | Path = config.SPLITS_DIR,
) -> dict[str, Path]:
    """Write train.csv, val.csv, test.csv, and split_summary.json to output_dir."""
    verify_no_identity_leakage(splits)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for split_name, records in splits.items():
        written[split_name] = write_manifest(records, out / f"{split_name}.csv")
    summary_path = out / "split_summary.json"
    summary_path.write_text(json.dumps(class_ratio_report(splits), indent=2), encoding="utf-8")
    written["summary"] = summary_path
    return written


def read_split_csv(split_csv: str | Path) -> list[ManifestRecord]:
    """Load a generated split CSV back into ManifestRecord objects."""
    return load_manifest(split_csv)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate identity-disjoint 80/10/10 splits.")
    parser.add_argument("--manifest", type=Path, required=True, help="Path to dataset manifest CSV")
    parser.add_argument("--data-root", type=Path, default=None, help="Optional root to verify files")
    parser.add_argument("--verify-files", action="store_true", help="Verify media files exist on disk")
    parser.add_argument("--out-dir", type=Path, default=config.SPLITS_DIR, help="Output splits directory")
    parser.add_argument("--seed", type=int, default=config.SEED, help="Random seed")
    args = parser.parse_args(argv)

    records = load_manifest(
        args.manifest,
        data_root=args.data_root,
        verify_files_exist=args.verify_files,
    )
    splits = split_by_identity(records, seed=args.seed)
    written = write_splits(splits, output_dir=args.out_dir)
    report = class_ratio_report(splits)
    print(json.dumps({"written": {k: str(v) for k, v in written.items()}, "report": report}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
