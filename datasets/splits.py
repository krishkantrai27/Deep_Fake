"""Identity-disjoint 80/10/10 dataset splitting with group coupling and strict validation."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
import hashlib
import json
import logging
from pathlib import Path
import random
import re
from typing import Any, Mapping, Sequence

import config
from datasets.ingest import ManifestRecord, load_manifest, write_manifest

logger = logging.getLogger(__name__)

MIN_VIDEOS_PER_CLASS = 100
SMALL_MIN_VIDEOS_PER_CLASS = 20
DEFAULT_CV_FOLDS = 5
MIN_TEST_REAL_VIDEOS_PER_FOLD = 10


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
    check_frame_hashes: bool = False,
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

    verify_no_identity_leakage(splits, check_frame_hashes=check_frame_hashes)
    if min_videos_per_class is not None:
        validate_min_videos_per_class(splits, min_videos_per_class=min_videos_per_class)

    return splits


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _dataset_slug(raw_name: str) -> str:
    cleaned = raw_name.strip().lower().replace("+", "p")
    slug = re.sub(r"[^a-z0-9]+", "_", cleaned).strip("_")
    return slug or "dataset"


def _infer_dataset_slug(splits: Mapping[str, Sequence[ManifestRecord]], dataset_name: str | None) -> str:
    if dataset_name:
        return _dataset_slug(dataset_name)
    for records in splits.values():
        if records:
            ds = records[0].dataset or records[0].source
            if ds:
                return _dataset_slug(ds)
    return "dataset"


def verify_no_frame_hash_duplicates(
    splits: Mapping[str, Sequence[ManifestRecord]],
    *,
    data_root: Path | None = None,
) -> dict[str, set[str]]:
    """Assert zero SHA-256 duplicate frame files across splits."""
    hashes_by_split: dict[str, set[str]] = {}
    file_cache: dict[Path, str] = {}

    for split_name, records in splits.items():
        split_hashes: set[str] = set()
        for rec in records:
            raw_path = Path(rec.path)
            resolved = raw_path if raw_path.is_file() else (data_root / raw_path if data_root is not None else raw_path)
            if not resolved.is_file():
                continue
            resolved = resolved.resolve()
            if resolved not in file_cache:
                file_cache[resolved] = _sha256_file(resolved)
            split_hashes.add(file_cache[resolved])
        hashes_by_split[split_name] = split_hashes

    split_names = list(hashes_by_split)
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            a, b = split_names[i], split_names[j]
            overlap = hashes_by_split[a].intersection(hashes_by_split[b])
            if overlap:
                raise AssertionError(
                    f"Frame SHA-256 duplicate leakage between {a!r} and {b!r}: {sorted(overlap)[:5]}"
                )
    return hashes_by_split


def verify_no_identity_leakage(
    splits: Mapping[str, Sequence[ManifestRecord]],
    *,
    data_root: Path | None = None,
    check_frame_hashes: bool = False,
) -> None:
    """Assert zero overlap of identities, group IDs, video IDs, or frame SHA-256 hashes across splits."""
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
            rec.effective_video_id() for rec in records if rec.video_id or rec.path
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

    if check_frame_hashes:
        verify_no_frame_hash_duplicates(splits, data_root=data_root)


def count_videos_and_frames(records: Sequence[ManifestRecord]) -> dict[str, Any]:
    """Compute real/fake video counts, frame counts, per-manipulation, and per-source breakdown."""
    video_labels: dict[str, int] = {}
    video_manips: dict[str, str] = {}
    frames_real = 0
    frames_fake = 0
    per_manip_frames: dict[str, int] = defaultdict(int)
    per_manip_videos: dict[str, int] = defaultdict(int)
    per_source_videos: dict[str, dict[str, int]] = {}
    per_source_frames: dict[str, dict[str, int]] = {}

    for rec in records:
        vid = rec.effective_video_id()
        src = (rec.source or rec.dataset or "unknown").strip() or "unknown"
        cls_key = "fake" if rec.label == 1 else "real"

        if src not in per_source_videos:
            per_source_videos[src] = {"real": 0, "fake": 0, "total": 0}
        if src not in per_source_frames:
            per_source_frames[src] = {"real": 0, "fake": 0, "total": 0}

        if vid not in video_labels:
            video_labels[vid] = rec.label
            manip = rec.manipulation or ("fake" if rec.label == 1 else "original")
            video_manips[vid] = manip
            per_manip_videos[manip] += 1
            per_source_videos[src][cls_key] += 1
            per_source_videos[src]["total"] += 1

        if rec.label == 1:
            frames_fake += 1
        else:
            frames_real += 1
        per_manip_frames[rec.manipulation or ("fake" if rec.label == 1 else "original")] += 1
        per_source_frames[src][cls_key] += 1
        per_source_frames[src]["total"] += 1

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
        "per_source_videos": {k: per_source_videos[k] for k in sorted(per_source_videos)},
        "per_source_frames": {k: per_source_frames[k] for k in sorted(per_source_frames)},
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
            "per_source_videos": vf["per_source_videos"],
            "per_source_frames": vf["per_source_frames"],
        }
    return report


def format_split_counts_summary(report: Mapping[str, Mapping[str, Any]]) -> str:
    """Format per-split counts of videos and frames by class and by source."""
    lines: list[str] = []
    for split_name in ("train", "val", "test"):
        if split_name not in report:
            continue
        stats = report[split_name]
        lines.append(
            f"[{split_name}] videos: total={stats.get('videos_total', 0)} "
            f"(real={stats.get('videos_real', 0)}, fake={stats.get('videos_fake', 0)}) | "
            f"frames: total={stats.get('frames_total', 0)} "
            f"(real={stats.get('frames_real', 0)}, fake={stats.get('frames_fake', 0)}) | "
            f"groups={stats.get('unique_groups', 0)} identities={stats.get('unique_identities', 0)}"
        )
        src_vids = stats.get("per_source_videos", {})
        src_frms = stats.get("per_source_frames", {})
        for src_name in sorted(set(src_vids) | set(src_frms)):
            sv = src_vids.get(src_name, {"real": 0, "fake": 0, "total": 0})
            sf = src_frms.get(src_name, {"real": 0, "fake": 0, "total": 0})
            lines.append(
                f"  source={src_name}: videos(total={sv.get('total', 0)}, real={sv.get('real', 0)}, fake={sv.get('fake', 0)}) | "
                f"frames(total={sf.get('total', 0)}, real={sf.get('real', 0)}, fake={sf.get('fake', 0)})"
            )
    return "\n".join(lines)


def log_split_counts(report: Mapping[str, Mapping[str, Any]]) -> None:
    """Log per-split real/fake video and frame counts by class and source."""
    for line in format_split_counts_summary(report).splitlines():
        logger.info("%s", line)


def write_splits(
    splits: Mapping[str, Sequence[ManifestRecord]],
    output_dir: str | Path = config.SPLITS_DIR,
    min_videos_per_class: int | None = None,
    *,
    dataset_name: str | None = None,
    small: bool = False,
    seed: int = config.SEED,
    data_root: Path | None = None,
    check_frame_hashes: bool = False,
    extra_summary_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Path]:
    """Write split CSVs, <dataset>_split.json, <dataset>_summary.json, and split_summary.json."""
    verify_no_identity_leakage(splits, data_root=data_root, check_frame_hashes=check_frame_hashes)
    if min_videos_per_class is not None:
        validate_min_videos_per_class(splits, min_videos_per_class=min_videos_per_class)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for split_name, records in splits.items():
        written[split_name] = write_manifest(records, out / f"{split_name}.csv")

    report = class_ratio_report(splits)
    log_split_counts(report)

    ds_slug = _infer_dataset_slug(splits, dataset_name)
    dataset_split_payload = {
        "dataset": ds_slug,
        "small": small,
        "seed": seed,
        "splits": {
            split_name: [asdict(rec) for rec in records]
            for split_name, records in splits.items()
        },
    }
    dataset_split_path = out / f"{ds_slug}_split.json"
    dataset_split_path.write_text(json.dumps(dataset_split_payload, indent=2), encoding="utf-8")
    written["dataset_split"] = dataset_split_path

    dataset_summary_payload: dict[str, Any] = {
        "dataset": ds_slug,
        "small": small,
        "seed": seed,
        "splits": {},
    }
    for split_name, stats in report.items():
        dataset_summary_payload["splits"][split_name] = {
            "videos": stats["videos_total"],
            "frames": stats["frames_total"],
            "real": stats["videos_real"],
            "fake": stats["videos_fake"],
            "frames_real": stats["frames_real"],
            "frames_fake": stats["frames_fake"],
            "identities": stats["unique_identities"],
            "groups": stats["unique_groups"],
            "per_source_videos": stats["per_source_videos"],
            "per_source_frames": stats["per_source_frames"],
        }
    if extra_summary_metadata:
        dataset_summary_payload["metadata"] = dict(extra_summary_metadata)
        report_payload: dict[str, Any] = dict(report)
        report_payload["metadata"] = dict(extra_summary_metadata)
    else:
        report_payload = dict(report)

    dataset_summary_path = out / f"{ds_slug}_summary.json"
    dataset_summary_path.write_text(json.dumps(dataset_summary_payload, indent=2), encoding="utf-8")
    written["dataset_summary"] = dataset_summary_path

    summary_path = out / "split_summary.json"
    summary_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
    written["summary"] = summary_path
    return written


def read_split_csv(split_csv: str | Path) -> list[ManifestRecord]:
    """Load a generated split CSV back into ManifestRecord objects."""
    return load_manifest(split_csv)


def _fallback_stratified_group_kfold_indices(
    labels: Sequence[int],
    groups: Sequence[str],
    n_splits: int,
    seed: int,
) -> list[tuple[list[int], list[int]]]:
    indices_by_group: dict[str, list[int]] = defaultdict(list)
    for idx, grp in enumerate(groups):
        indices_by_group[str(grp)].append(idx)

    unique_groups = sorted(indices_by_group.keys())
    if len(unique_groups) < n_splits:
        raise ValueError(
            f"Need at least {n_splits} distinct groups for {n_splits}-fold StratifiedGroupKFold, found {len(unique_groups)}"
        )

    rng = random.Random(seed)
    rng.shuffle(unique_groups)

    total_real = sum(1 for lbl in labels if int(lbl) == 0)
    total_fake = len(labels) - total_real
    target_real = total_real / float(n_splits)
    target_fake = total_fake / float(n_splits)

    group_stats: list[tuple[str, int, int, int]] = []
    for grp in unique_groups:
        idxs = indices_by_group[grp]
        g_real = sum(1 for i in idxs if int(labels[i]) == 0)
        g_fake = len(idxs) - g_real
        group_stats.append((grp, g_real, g_fake, len(idxs)))

    group_stats.sort(key=lambda item: (item[1], item[3]), reverse=True)

    fold_indices: list[list[int]] = [[] for _ in range(n_splits)]
    fold_real = [0] * n_splits
    fold_fake = [0] * n_splits

    for grp, g_real, g_fake, _ in group_stats:
        best_fold = min(
            range(n_splits),
            key=lambda f_idx: (
                (((fold_real[f_idx] + g_real) - target_real) ** 2 - (fold_real[f_idx] - target_real) ** 2)
                / max(target_real, 1.0)
                + (((fold_fake[f_idx] + g_fake) - target_fake) ** 2 - (fold_fake[f_idx] - target_fake) ** 2)
                / max(target_fake, 1.0),
                fold_real[f_idx] + fold_fake[f_idx],
                f_idx,
            ),
        )
        fold_indices[best_fold].extend(indices_by_group[grp])
        fold_real[best_fold] += g_real
        fold_fake[best_fold] += g_fake

    all_idx = set(range(len(labels)))
    folds: list[tuple[list[int], list[int]]] = []
    for f_idx in range(n_splits):
        test_idx = sorted(fold_indices[f_idx])
        train_idx = sorted(all_idx.difference(test_idx))
        folds.append((train_idx, test_idx))
    return folds


def _compute_stratified_group_kfold_indices(
    labels: Sequence[int],
    groups: Sequence[str],
    n_splits: int,
    seed: int,
) -> list[tuple[list[int], list[int]]]:
    try:
        from sklearn.model_selection import StratifiedGroupKFold

        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        dummy_x = list(range(len(labels)))
        return [
            (list(map(int, train_idx)), list(map(int, test_idx)))
            for train_idx, test_idx in sgkf.split(dummy_x, list(labels), list(groups))
        ]
    except ImportError:
        return _fallback_stratified_group_kfold_indices(labels, groups, n_splits=n_splits, seed=seed)


def verify_fold_zero_group_overlap(
    folds: Sequence[Mapping[str, Sequence[ManifestRecord]]],
    *,
    check_frame_hashes: bool = False,
    data_root: Path | None = None,
) -> None:
    """Assert zero group_id, identity_id, video_id, and optional hash overlap between train, val, and test in every fold."""
    for fold_idx, fold_splits in enumerate(folds):
        verify_no_identity_leakage(
            fold_splits,
            data_root=data_root,
            check_frame_hashes=check_frame_hashes,
        )
        groups_by_split = {
            split_name: {rec.effective_group_id() for rec in recs}
            for split_name, recs in fold_splits.items()
        }
        names = list(groups_by_split.keys())
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = names[i], names[j]
                overlap = groups_by_split[a].intersection(groups_by_split[b])
                if overlap:
                    raise AssertionError(
                        f"Fold {fold_idx} group_id overlap between {a!r} and {b!r}: {sorted(overlap)[:5]}"
                    )


def validate_min_test_real_videos(
    folds: Sequence[Mapping[str, Sequence[ManifestRecord]]],
    *,
    min_test_real_videos: int = MIN_TEST_REAL_VIDEOS_PER_FOLD,
) -> None:
    """Fail loudly if any test fold has fewer than min_test_real_videos REAL videos."""
    if min_test_real_videos < 1:
        raise ValueError(f"min_test_real_videos must be >= 1, got {min_test_real_videos}")
    failures: list[str] = []
    for fold_idx, fold_splits in enumerate(folds):
        test_records = fold_splits.get("test", [])
        counts = count_videos_and_frames(test_records)
        if counts["videos_real"] < min_test_real_videos:
            failures.append(
                f"fold_{fold_idx}.test.videos_real={counts['videos_real']} < {min_test_real_videos}"
            )
    if failures:
        raise ValueError(
            "5-fold CV minimum test REAL video gate failed "
            f"(required >= {min_test_real_videos} REAL videos per test fold): "
            + "; ".join(failures)
        )


def stratified_group_kfold_split(
    records: Sequence[ManifestRecord],
    *,
    n_splits: int = DEFAULT_CV_FOLDS,
    seed: int = config.SEED,
    min_test_real_videos: int = MIN_TEST_REAL_VIDEOS_PER_FOLD,
    check_frame_hashes: bool = False,
    data_root: Path | None = None,
) -> list[dict[str, list[ManifestRecord]]]:
    """Build StratifiedGroupKFold splits with an inner group-disjoint val fold from training groups."""
    if not records:
        raise ValueError("Cannot split an empty record list.")
    if n_splits < 3:
        raise ValueError(f"n_splits must be >= 3 to hold out test and inner val folds, got {n_splits}")

    records_by_video: dict[str, list[ManifestRecord]] = defaultdict(list)
    for rec in records:
        records_by_video[rec.effective_video_id()].append(rec)

    video_ids = sorted(records_by_video.keys())
    video_labels = [int(records_by_video[vid][0].label) for vid in video_ids]
    video_groups = [records_by_video[vid][0].effective_group_id() for vid in video_ids]

    outer_indices = _compute_stratified_group_kfold_indices(
        video_labels,
        video_groups,
        n_splits=n_splits,
        seed=seed,
    )

    folds: list[dict[str, list[ManifestRecord]]] = []
    for fold_idx, (train_pool_pos, test_pos) in enumerate(outer_indices):
        pool_labels = [video_labels[pos] for pos in train_pool_pos]
        pool_groups = [video_groups[pos] for pos in train_pool_pos]
        inner_n_splits = min(n_splits - 1, len(set(pool_groups)))
        if inner_n_splits < 2:
            raise ValueError(
                f"Fold {fold_idx} training pool needs >= 2 distinct groups for inner validation fold."
            )
        inner_splits = _compute_stratified_group_kfold_indices(
            pool_labels,
            pool_groups,
            n_splits=inner_n_splits,
            seed=seed + fold_idx + 1,
        )
        inner_train_local, inner_val_local = inner_splits[0]
        train_pos = [train_pool_pos[i] for i in inner_train_local]
        val_pos = [train_pool_pos[i] for i in inner_val_local]

        fold_dict = {
            "train": [rec for pos in train_pos for rec in records_by_video[video_ids[pos]]],
            "val": [rec for pos in val_pos for rec in records_by_video[video_ids[pos]]],
            "test": [rec for pos in test_pos for rec in records_by_video[video_ids[pos]]],
        }
        folds.append(fold_dict)

    verify_fold_zero_group_overlap(
        folds,
        check_frame_hashes=check_frame_hashes,
        data_root=data_root,
    )
    validate_min_test_real_videos(folds, min_test_real_videos=min_test_real_videos)
    return folds


def summarize_5fold_splits(
    folds: Sequence[Mapping[str, Sequence[ManifestRecord]]],
) -> list[dict[str, Any]]:
    """Compute per-fold video/frame counts by class and split."""
    fold_reports: list[dict[str, Any]] = []
    for fold_idx, fold_splits in enumerate(folds):
        fold_entry: dict[str, Any] = {"fold": fold_idx, "splits": {}}
        for split_name in ("train", "val", "test"):
            recs = fold_splits.get(split_name, [])
            counts = count_videos_and_frames(recs)
            fold_entry["splits"][split_name] = {
                "videos_total": counts["videos_total"],
                "videos_real": counts["videos_real"],
                "videos_fake": counts["videos_fake"],
                "frames_total": counts["frames_total"],
                "frames_real": counts["frames_real"],
                "frames_fake": counts["frames_fake"],
                "unique_groups": counts["unique_groups"],
            }
        fold_reports.append(fold_entry)
    return fold_reports


def format_5fold_counts_summary(fold_reports: Sequence[Mapping[str, Any]]) -> str:
    """Format per-fold real/fake video and frame counts for console reporting."""
    lines: list[str] = []
    for fold_entry in fold_reports:
        fold_idx = fold_entry["fold"]
        sp = fold_entry["splits"]
        parts = []
        for split_name in ("train", "val", "test"):
            st = sp[split_name]
            parts.append(
                f"{split_name}: videos={st['videos_total']} (real={st['videos_real']}, fake={st['videos_fake']}) "
                f"frames={st['frames_total']} groups={st['unique_groups']}"
            )
        lines.append(f"[fold_{fold_idx}] " + " | ".join(parts))
    return "\n".join(lines)


def write_5fold_splits(
    folds: Sequence[Mapping[str, Sequence[ManifestRecord]]],
    *,
    output_dir: str | Path = config.SPLITS_DIR,
    seed: int = config.SEED,
    min_test_real_videos: int = MIN_TEST_REAL_VIDEOS_PER_FOLD,
    check_frame_hashes: bool = False,
    data_root: Path | None = None,
    extra_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify zero overlap and min test real gate across all folds and write fold CSVs + summary JSON."""
    verify_fold_zero_group_overlap(
        folds,
        check_frame_hashes=check_frame_hashes,
        data_root=data_root,
    )
    validate_min_test_real_videos(folds, min_test_real_videos=min_test_real_videos)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    fold_reports = summarize_5fold_splits(folds)
    fold_paths: list[dict[str, str]] = []

    for fold_idx, fold_splits in enumerate(folds):
        fold_dir = out / f"fold_{fold_idx}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        written_fold: dict[str, str] = {}
        for split_name in ("train", "val", "test"):
            csv_path = write_manifest(fold_splits[split_name], fold_dir / f"{split_name}.csv")
            written_fold[split_name] = str(csv_path)
        fold_paths.append(written_fold)

    summary_payload: dict[str, Any] = {
        "strategy": "StratifiedGroupKFold",
        "n_folds": len(folds),
        "seed": seed,
        "min_test_real_videos": min_test_real_videos,
        "folds": fold_reports,
        "fold_files": fold_paths,
    }
    if extra_metadata:
        summary_payload["metadata"] = dict(extra_metadata)

    summary_path = out / "cv_5fold_summary.json"
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    return {
        "summary_path": str(summary_path),
        "fold_files": fold_paths,
        "folds": fold_reports,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate identity-disjoint 80/10/10 splits.")
    parser.add_argument("--manifest", type=Path, required=True, help="Path to dataset manifest CSV")
    parser.add_argument("--dataset", type=str, default=None, help="Dataset name prefix for JSON outputs")
    parser.add_argument("--data-root", type=Path, default=None, help="Optional root to verify files")
    parser.add_argument("--verify-files", action="store_true", help="Verify media files exist on disk")
    parser.add_argument("--out-dir", type=Path, default=config.SPLITS_DIR, help="Output splits directory")
    parser.add_argument("--seed", type=int, default=config.SEED, help="Random seed")
    parser.add_argument(
        "--small",
        action="store_true",
        help="Lower minimum videos per class per split from 100 to 20 for debugging runs",
    )
    parser.add_argument(
        "--min-videos-per-class",
        type=int,
        default=None,
        help="Minimum videos per class required in every split (default 100, or 20 with --small)",
    )
    args = parser.parse_args(argv)

    min_videos = (
        SMALL_MIN_VIDEOS_PER_CLASS
        if args.small
        else (args.min_videos_per_class if args.min_videos_per_class is not None else MIN_VIDEOS_PER_CLASS)
    )

    records = load_manifest(
        args.manifest,
        data_root=args.data_root,
        verify_files_exist=args.verify_files,
    )
    splits = split_by_identity(
        records,
        seed=args.seed,
        min_videos_per_class=min_videos,
        check_frame_hashes=True,
    )
    written = write_splits(
        splits,
        output_dir=args.out_dir,
        min_videos_per_class=min_videos,
        dataset_name=args.dataset,
        small=args.small,
        seed=args.seed,
        data_root=args.data_root,
        check_frame_hashes=True,
    )
    report = class_ratio_report(splits)
    print(format_split_counts_summary(report))
    print(json.dumps({"written": {k: str(v) for k, v in written.items()}, "report": report, "small": args.small}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
