"""CLI and library manifest builder for FF++ c23, Celeb-DF v2, and DFDC subsets."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from dataclasses import replace
import json
import os
from pathlib import Path
from typing import Any, Sequence

import config
from core.constants import FAKE_LABEL, REAL_LABEL
from datasets.ingest import ManifestRecord
from datasets.pipelines import (
    _list_videos,
    build_celeb_df_v2_manifest,
    build_ffpp_c23_manifest,
)
from datasets.splits import build_identity_clusters

MANIFEST_FIELDNAMES = [
    "path",
    "video_id",
    "label",
    "manipulation",
    "identity_id",
    "target_identity_id",
    "group_id",
    "source",
    "license",
    "label_name",
    "dataset",
    "compression",
]


def resolve_env_dataset_root(
    env_var: str,
    explicit_root: str | Path | None = None,
) -> Path:
    """Resolve and validate a dataset root path from argument or environment variable."""
    raw = str(explicit_root).strip() if explicit_root is not None else os.environ.get(env_var, "").strip()
    if not raw:
        raise ValueError(
            f"Missing required dataset root: environment variable {env_var} is not set or empty."
        )
    root = Path(raw)
    if not root.is_dir():
        raise FileNotFoundError(
            f"Dataset root for {env_var} does not exist or is not a directory: {root}"
        )
    if not any(root.iterdir()):
        raise ValueError(f"Dataset root directory for {env_var} is empty: {root}")
    return root


def _assign_connected_group_ids(
    records: Sequence[ManifestRecord],
    prefix: str,
) -> list[ManifestRecord]:
    """Assign a shared canonical group_id to every connected identity cluster."""
    if not records:
        return []
    clusters = build_identity_clusters(records)
    updated_by_key: dict[tuple[str, str], ManifestRecord] = {}
    for cluster in clusters:
        all_ids = sorted(
            {ident for rec in cluster for ident in rec.involved_identities() if ident}
        )
        anchor = all_ids[0] if all_ids else cluster[0].effective_group_id()
        canonical_group = f"{prefix}_grp_{anchor}"
        for rec in cluster:
            updated = replace(
                rec,
                video_id=rec.effective_video_id(),
                group_id=canonical_group,
            )
            updated_by_key[(rec.path, rec.effective_video_id())] = updated

    return [updated_by_key[(rec.path, rec.effective_video_id())] for rec in records]


def _apply_max_videos_per_class(
    records: Sequence[ManifestRecord],
    max_videos_per_class: int | None,
) -> list[ManifestRecord]:
    """Cap real and fake video counts deterministically with stratified fake sampling."""
    if max_videos_per_class is None:
        return list(records)
    if max_videos_per_class <= 0:
        raise ValueError(f"max_videos_per_class must be positive, got {max_videos_per_class}")

    reals = sorted(
        (rec for rec in records if rec.label == REAL_LABEL),
        key=lambda rec: rec.effective_video_id(),
    )[:max_videos_per_class]

    by_manip: dict[str, list[ManifestRecord]] = defaultdict(list)
    for rec in records:
        if rec.label == FAKE_LABEL:
            by_manip[rec.manipulation].append(rec)
    for manip in by_manip:
        by_manip[manip].sort(key=lambda rec: rec.effective_video_id())

    fakes: list[ManifestRecord] = []
    manip_keys = sorted(by_manip.keys())
    offsets = {key: 0 for key in manip_keys}
    while len(fakes) < max_videos_per_class and manip_keys:
        progressed = False
        for key in manip_keys:
            idx = offsets[key]
            bucket = by_manip[key]
            if idx < len(bucket) and len(fakes) < max_videos_per_class:
                fakes.append(bucket[idx])
                offsets[key] = idx + 1
                progressed = True
        if not progressed:
            break

    return reals + fakes


def _build_dfdc_records(root: Path) -> list[ManifestRecord]:
    records: list[ManifestRecord] = []
    metadata_files = sorted(root.rglob("metadata.json"))
    if metadata_files:
        for meta_file in metadata_files:
            meta_dir = meta_file.parent
            meta_data = json.loads(meta_file.read_text(encoding="utf-8"))
            for filename, info in sorted(meta_data.items()):
                video_path = meta_dir / filename
                if not video_path.is_file():
                    continue
                raw_label = str(info.get("label", "")).upper()
                is_fake = raw_label == "FAKE"
                orig_ref = str(info.get("original") or filename)
                orig_stem = Path(orig_ref).stem
                vid_stem = video_path.stem
                ident = f"dfdc_{vid_stem}"
                tgt_ident = f"dfdc_{orig_stem}" if is_fake and orig_stem != vid_stem else ""
                group_anchor = f"dfdc_{orig_stem}"
                records.append(
                    ManifestRecord(
                        path=str(video_path.resolve()),
                        label=FAKE_LABEL if is_fake else REAL_LABEL,
                        label_name="fake" if is_fake else "real",
                        identity_id=ident,
                        target_identity_id=tgt_ident,
                        dataset="DFDC",
                        manipulation="DFDC_synthesis" if is_fake else "DFDC_real",
                        compression="variable",
                        source="DFDC",
                        license="DFDC_research",
                        video_id=f"dfdc_{vid_stem}",
                        group_id=group_anchor,
                    )
                )
    else:
        for subdir, label, label_name, manip in (
            ("real", REAL_LABEL, "real", "DFDC_real"),
            ("fake", FAKE_LABEL, "fake", "DFDC_synthesis"),
        ):
            for video_path in _list_videos(root / subdir):
                stem = video_path.stem
                ident = f"dfdc_{stem}"
                records.append(
                    ManifestRecord(
                        path=str(video_path.resolve()),
                        label=label,
                        label_name=label_name,
                        identity_id=ident,
                        target_identity_id="",
                        dataset="DFDC",
                        manipulation=manip,
                        compression="variable",
                        source="DFDC",
                        license="DFDC_research",
                        video_id=f"dfdc_{subdir}_{stem}",
                        group_id=ident,
                    )
                )

    if not records:
        raise ValueError(f"No DFDC videos or metadata.json found under {root}")
    return records


def build_ffpp_manifest(
    ffpp_root: str | Path | None = None,
    *,
    max_videos_per_class: int | None = None,
    require_all_manipulations: bool = True,
) -> list[ManifestRecord]:
    """Build FF++ c23 manifest from FFPP_ROOT coupling source and target identities."""
    root = resolve_env_dataset_root("FFPP_ROOT", ffpp_root)
    records = build_ffpp_c23_manifest(root, require_all_manipulations=require_all_manipulations)
    selected = _apply_max_videos_per_class(records, max_videos_per_class)
    return _assign_connected_group_ids(selected, prefix="ffpp")


def build_celebdf_manifest(
    celeb_root: str | Path | None = None,
    *,
    max_videos_per_class: int | None = None,
) -> list[ManifestRecord]:
    """Build Celeb-DF v2 manifest from CELEBDF_ROOT coupling source and target identities."""
    root = resolve_env_dataset_root("CELEBDF_ROOT", celeb_root)
    records = build_celeb_df_v2_manifest(root)
    selected = _apply_max_videos_per_class(records, max_videos_per_class)
    return _assign_connected_group_ids(selected, prefix="celeb")


def build_dfdc_subset_manifest(
    dfdc_root: str | Path | None = None,
    *,
    max_videos_per_class: int | None = None,
) -> list[ManifestRecord]:
    """Build DFDC subset manifest from DFDC_ROOT preserving original-fake group links."""
    root = resolve_env_dataset_root("DFDC_ROOT", dfdc_root)
    records = _build_dfdc_records(root)
    selected = _apply_max_videos_per_class(records, max_videos_per_class)
    return _assign_connected_group_ids(selected, prefix="dfdc")


def write_manifest_csv(records: Sequence[ManifestRecord], output_path: str | Path) -> Path:
    """Write built manifest records to CSV with required identity and provenance columns."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDNAMES)
        writer.writeheader()
        for rec in records:
            writer.writerow(
                {
                    "path": rec.path,
                    "video_id": rec.effective_video_id(),
                    "label": rec.label,
                    "manipulation": rec.manipulation,
                    "identity_id": rec.identity_id,
                    "target_identity_id": rec.target_identity_id,
                    "group_id": rec.effective_group_id(),
                    "source": rec.source,
                    "license": rec.license,
                    "label_name": rec.label_name,
                    "dataset": rec.dataset,
                    "compression": rec.compression,
                }
            )
    return out


def summarize_manifest(records: Sequence[ManifestRecord]) -> dict[str, Any]:
    """Compute class, manipulation, and group counts for logging."""
    by_manip: dict[str, int] = defaultdict(int)
    for rec in records:
        by_manip[rec.manipulation] += 1
    return {
        "total_videos": len(records),
        "real_videos": sum(1 for rec in records if rec.label == REAL_LABEL),
        "fake_videos": sum(1 for rec in records if rec.label == FAKE_LABEL),
        "unique_groups": len({rec.effective_group_id() for rec in records}),
        "manipulations": dict(sorted(by_manip.items())),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build identity-grouped manifest CSVs for FF++ c23, Celeb-DF v2, and DFDC."
    )
    parser.add_argument(
        "--dataset",
        choices=("ffpp", "celebdf", "dfdc", "all"),
        default="ffpp",
    )
    parser.add_argument("--ffpp-root", type=Path, default=None)
    parser.add_argument("--celebdf-root", type=Path, default=None)
    parser.add_argument("--dfdc-root", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=config.MANIFESTS_DIR)
    parser.add_argument("--max-videos-per-class", type=int, default=None)
    parser.add_argument("--allow-partial-manipulations", action="store_true")
    args = parser.parse_args(argv)

    targets = ["ffpp", "celebdf", "dfdc"] if args.dataset == "all" else [args.dataset]
    if args.output is not None and len(targets) > 1:
        raise ValueError("--output cannot be combined with --dataset all; use --output-dir.")

    results: dict[str, Any] = {}
    for ds_name in targets:
        if ds_name == "ffpp":
            records = build_ffpp_manifest(
                args.ffpp_root,
                max_videos_per_class=args.max_videos_per_class,
                require_all_manipulations=not args.allow_partial_manipulations,
            )
            default_name = "ffpp_c23_manifest.csv"
        elif ds_name == "celebdf":
            records = build_celebdf_manifest(
                args.celebdf_root,
                max_videos_per_class=args.max_videos_per_class,
            )
            default_name = "celebdf_v2_manifest.csv"
        else:
            records = build_dfdc_subset_manifest(
                args.dfdc_root,
                max_videos_per_class=args.max_videos_per_class,
            )
            default_name = "dfdc_manifest.csv"

        out_path = args.output if args.output is not None else (args.output_dir / default_name)
        write_manifest_csv(records, out_path)
        summary = summarize_manifest(records)
        summary["manifest_path"] = str(out_path)
        results[ds_name] = summary

    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
