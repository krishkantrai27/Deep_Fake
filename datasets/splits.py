"""Identity-disjoint 80/10/10 dataset splitting with group coupling and strict validation."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import logging
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

import config
from datasets.ingest import ManifestRecord, load_manifest, write_manifest

logger = logging.getLogger(__name__)

MIN_VIDEOS_PER_CLASS = 100


class _DisjointSet:
    """Union-Find structure to couple source, target, and group identities."""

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
    """Group records into connected identity and group clusters."""
    nodes: set[str] = set()
    for rec in records:
        for ident in rec.involved_identities():
            nodes.add(f"id:{ident}")
        if rec.group_id:
            nodes.add(f"grp:{rec.group_id}")

    dsu = _DisjointSet(sorted(nodes))
    for rec in records:
        anchor = f"id:{rec.identity_id}"
        if rec.target_identity_id and rec.target_identity_id != rec.identity_id:
            dsu.union(anchor, f"id:{rec.target_identity_id}")
        if rec.group_id:
            dsu.union(anchor, f"grp:{rec.group_id}")

    clusters_by_root: dict[str, list[ManifestRecord]] = defaultdict(list)
    for rec in records:
        root = dsu.find(f"id:{rec.identity_id}")
        clusters_by_root[root].append(rec)

    return [clusters_by_root[root] for root in sorted(clusters_by_root)]


def split_by_identity(
    records: Sequence[ManifestRecord],
    *,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = config.SEED,
    min_videos_per_class: int | None = None,
) -> dict[str, list[ManifestRecord]]:
    """Split records into train/val/test with zero identity or group overlap across splits."""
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
    total_real = sum(1 for rec in records if rec.label == 0)
    total_fake = total_samples - total_real
    ratios = {"train": train_ratio, "val": val_ratio, "test": test_ratio}
    targets = {name: total_samples * r for name, r in ratios.items()}
    target_real = {name: total_real * r for name, r in ratios.items()}
    target_fake = {name: total_fake * r for name, r in ratios.items()}

    splits: dict[str, list[ManifestRecord]] = {"train": [], "val": [], "test": []}
    split_real = {"train": 0, "val": 0, "test": 0}
    split_fake = {"train": 0, "val": 0, "test": 0}

    ordered_names = ("train", "val", "test")
    for split_name, cluster in zip(ordered_names, clusters[:3]):
        splits[split_name].extend(cluster)
        c_real = sum(1 for rec in cluster if rec.label == 0)
        split_real[split_name] += c_real
        split_fake[split_name] += len(cluster) - c_real

    for cluster in clusters[3:]:
        c_real = sum(1 for rec in cluster if rec.label == 0)
        c_fake = len(cluster) - c_real
        best_split = max(
            ordered_names,
            key=lambda name: (
                (target_real[name] - split_real[name]) * (1 if c_real > 0 else 0)
                + (target_fake[name] - split_fake[name]) * (1 if c_fake > 0 else 0)
                + (targets[name] - len(splits[name])),
                -len(splits[name]),
            ),
        )
        splits[best_split].extend(cluster)
        split_real[best_split] += c_real
        split_fake[best_split] += c_fake

    verify_no_identity_leakage(splits)
    if min_videos_per_class is not None:
        validate_min_videos_per_class(splits, min_videos_per_class=min_videos_per_class)

    return splits


def verify_no_identity_leakage(splits: Mapping[str, Sequence[ManifestRecord]]) -> None:
    """Assert zero overlap of identities, group IDs, or video IDs across splits."""
    identities_by_split: dict[str, set[str]] = {}
    groups_by_split: dict[str, set[str]] = {}
    videos_by_split: dict[str, set[str]] = {}
    for split_name, records in splits.items():
        identities_by_split[split_name] = {
            ident for rec in records for ident in rec.involved_identities()
        }
        groups_by_split[split_name] = {
            rec.group_id for rec in records if rec.group_id
        }
        videos_by_split[split_name] = {
            rec.video_id for rec in records if rec.video_id
        }

    split_names = list(identities_by_split)
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            a, b = split_names[i], split_names[j]
            id_overlap = identities_by_split[a].intersection(identities_by_split[b])
            if id_overlap:
                raise AssertionError(
                    f"Identity leakage between {a!r} and {b!r}: {sorted(id_overlap)[:5]}"
                )
            grp_overlap = groups_by_split[a].intersection(groups_by_split[b])
            if grp_overlap:
                raise AssertionError(
                    f"Group leakage between {a!r} and {b!r}: {sorted(grp_overlap)[:5]}"
                )
            vid_overlap = videos_by_split[a].intersection(videos_by_split[b])
            if vid_overlap:
                raise AssertionError(
                    f"Video leakage between {a!r} and {b!r}: {sorted(vid_overlap)[:5]}"
                )


def count_videos_and_frames(records: Sequence[ManifestRecord]) -> dict[str, Any]:
    """Compute real/fake video counts, frame counts, and per-manipulation breakdown."""
    video_labels: dict[str, int] = {}
    video_manips: dict[str, str] = {}
    frames_real = 0
    frames_fake = 0
    per_manip_frames: dict[str, int] = defaultdict(int)
    per_manip_videos: dict[str, int] = defaultdict(int)

    for rec in records:
        vid = rec.effective_video_id()
        if vid not in video_labels:
            video_labels[vid] = rec.label
            manip = rec.manipulation or ("fake" if rec.label == 1 else "original")
            video_manips[vid] = manip
            per_manip_videos[manip] += 1
        if rec.label == 1:
            frames_fake += 1
        else:
            frames_real += 1
        per_manip_frames[rec.manipulation or ("fake" if rec.label == 1 else "original")] += 1

    videos_fake = sum(1 for lbl in video_labels.values() if lbl == 1)
    videos_real = len(video_labels) - videos_fake
    identities = {ident for rec in records for ident in rec.involved_identities()}
    groups = {rec.effective_group_id() for rec in records}

    return {
        "videos_total": len(video_labels),
        "videos_real": videos_real,
        "videos_fake": videos_fake,
        "frames_total": len(records),
        "frames_real": frames_real,
        "frames_fake": frames_fake,
        "unique_identities": len(identities),
        "unique_groups": len(groups),
        "per_manipulation_videos": dict(sorted(per_manip_videos.items())),
        "per_manipulation_frames": dict(sorted(per_manip_frames.items())),
    }


def validate_min_videos_per_class(
    splits: Mapping[str, Sequence[ManifestRecord]],
    min_videos_per_class: int = MIN_VIDEOS_PER_CLASS,
) -> dict[str, dict[str, Any]]:
    """Fail loudly if any required split has fewer than min_videos_per_class videos per class."""
    report: dict[str, dict[str, Any]] = {}
    failures: list[str] = []

    for split_name in ("train", "val", "test"):
        if split_name not in splits:
            failures.append(f"missing split {split_name!r}")
            continue
        counts = count_videos_and_frames(splits[split_name])
        report[split_name] = counts
        if counts["videos_real"] < min_videos_per_class:
            failures.append(
                f"{split_name}.real={counts['videos_real']} < {min_videos_per_class}"
            )
        if counts["videos_fake"] < min_videos_per_class:
            failures.append(
                f"{split_name}.fake={counts['videos_fake']} < {min_videos_per_class}"
            )

    if failures:
        raise ValueError(
            "Dataset split validation failed (minimum "
            f"{min_videos_per_class} videos per class per split): "
            + "; ".join(failures)
        )
    return report


def class_ratio_report(splits: Mapping[str, Sequence[ManifestRecord]]) -> dict[str, dict[str, Any]]:
    """Compute per-split video counts, frame counts, real/fake counts, and fake ratio."""
    report: dict[str, dict[str, Any]] = {}
    for split_name, records in splits.items():
        total = len(records)
        fake_count = sum(1 for rec in records if rec.label == 1)
        real_count = total - fake_count
        vf = count_videos_and_frames(records)
        report[split_name] = {
            "total": total,
            "real": real_count,
            "fake": fake_count,
            "fake_ratio": round(fake_count / total, 4) if total else 0.0,
            "unique_identities": vf["unique_identities"],
            "unique_groups": vf["unique_groups"],
            "videos_total": vf["videos_total"],
            "videos_real": vf["videos_real"],
            "videos_fake": vf["videos_fake"],
            "frames_total": vf["frames_total"],
            "frames_real": vf["frames_real"],
            "frames_fake": vf["frames_fake"],
            "per_manipulation_videos": vf["per_manipulation_videos"],
            "per_manipulation_frames": vf["per_manipulation_frames"],
        }
    return report


def log_split_counts(report: Mapping[str, Mapping[str, Any]]) -> None:
    """Log per-split real/fake video and frame counts."""
    for split_name, stats in report.items():
        logger.info(
            "Split %-5s | videos: total=%d real=%d fake=%d | frames: total=%d real=%d fake=%d | identities=%d",
            split_name,
            stats.get("videos_total", 0),
            stats.get("videos_real", 0),
            stats.get("videos_fake", 0),
            stats.get("frames_total", 0),
            stats.get("frames_real", 0),
            stats.get("frames_fake", 0),
            stats.get("unique_identities", 0),
        )


def write_splits(
    splits: Mapping[str, Sequence[ManifestRecord]],
    output_dir: str | Path = config.SPLITS_DIR,
    min_videos_per_class: int | None = None,
) -> dict[str, Path]:
    """Write train.csv, val.csv, test.csv, and split_summary.json to output_dir."""
    verify_no_identity_leakage(splits)
    if min_videos_per_class is not None:
        validate_min_videos_per_class(splits, min_videos_per_class=min_videos_per_class)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for split_name, records in splits.items():
        written[split_name] = write_manifest(records, out / f"{split_name}.csv")
    report = class_ratio_report(splits)
    log_split_counts(report)
    summary_path = out / "split_summary.json"
    summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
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
    parser.add_argument(
        "--min-videos-per-class",
        type=int,
        default=MIN_VIDEOS_PER_CLASS,
        help="Minimum videos per class required in every split",
    )
    args = parser.parse_args(argv)

    records = load_manifest(
        args.manifest,
        data_root=args.data_root,
        verify_files_exist=args.verify_files,
    )
    splits = split_by_identity(
        records,
        seed=args.seed,
        min_videos_per_class=args.min_videos_per_class,
    )
    written = write_splits(
        splits,
        output_dir=args.out_dir,
        min_videos_per_class=args.min_videos_per_class,
    )
    report = class_ratio_report(splits)
    print(json.dumps({"written": {k: str(v) for k, v in written.items()}, "report": report}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
