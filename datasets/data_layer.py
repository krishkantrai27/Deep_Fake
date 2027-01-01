"""Dataset-agnostic, low-resource data layer for Kaggle paths and Hugging Face streaming.

Supports balanced capped subsets (default 500 videos or 5000 images per class per
source), disk caching of aligned face crops and 2D-FFT spectral maps, Union-Find
80:10:10 identity-disjoint splits when group IDs exist, explicit limitation notes
when group IDs are absent, and automatic skipping of temporal models for
image-only sources.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass, field, replace
import hashlib
import io
import json
import logging
import os
from pathlib import Path
import random
import re
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
from PIL import Image, ImageOps
import yaml

import config
from core.constants import FAKE_LABEL, REAL_LABEL
from datasets.dfdc_sample import build_dfdc_train_sample_manifest, resolve_kaggle_cache_dir
from datasets.ingest import ManifestRecord, derive_safe_video_id, load_manifest, write_manifest
from datasets.pipelines import (
    _parse_celeb_df_identities,
    _parse_ffpp_identities,
    build_celeb_df_v2_manifest,
    build_ffpp_c23_manifest,
)
from datasets.splits import (
    DEFAULT_CV_FOLDS,
    MIN_TEST_REAL_VIDEOS_PER_FOLD,
    class_ratio_report,
    format_5fold_counts_summary,
    format_split_counts_summary,
    split_by_identity,
    stratified_group_kfold_split,
    summarize_5fold_splits,
    validate_min_test_real_videos,
    verify_no_identity_leakage,
    write_5fold_splits,
    write_splits,
)
from image.face_aligner import extract_and_align_largest_face
from models import MODEL_REGISTRY, get_model_spec
from video.preprocess import cache_spectral_map, process_single_video, write_phase1_face_stats

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = config.BASE_DIR / "configs" / "data.yaml"
DEFAULT_MAX_VIDEOS_PER_CLASS = 500
DEFAULT_MAX_IMAGES_PER_CLASS = 5000
DEFAULT_MAX_FRAMES_PER_VIDEO = 16
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
REAL_DIR_NAMES = {"real", "original", "originals", "bonafide", "authentic", "0"}
FAKE_DIR_NAMES = {"fake", "fakes", "deepfake", "deepfakes", "manipulated", "synthetic", "synth", "ai", "1"}
KNOWN_MANIPULATION_DIR_NAMES = {
    "deepfakes",
    "face2face",
    "faceswap",
    "neuraltextures",
    "faceshifter",
    "celeb-synthesis",
    "dfdc_synthesis",
    "manipulated",
    "synthetic",
}
SYNTHETIC_MARKERS = ("synthetic_dummy", "face_crops", "sample_videos", "tests/fixtures", "tests\\fixtures")
_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")
NO_GROUP_IDS_LIMITATION = (
    "Source lacks identity or source-media group IDs; 80:10:10 splitting is "
    "disjoint at the media-item level only and cannot guarantee identity or "
    "source-video disjointness across splits."
)
IMAGE_ONLY_TEMPORAL_REASON = (
    "Source is image-only (kind='image'); temporal sequence models are not "
    "applicable and are skipped automatically."
)


@dataclass(frozen=True)
class DataSourceConfig:
    """Configuration for a single local/Kaggle or Hugging Face dataset source."""

    name: str
    kind: str
    path: str | None = None
    hf_dataset_id: str | None = None
    license_note: str = ""
    max_videos_per_class: int = DEFAULT_MAX_VIDEOS_PER_CLASS
    max_frames_per_video: int = DEFAULT_MAX_FRAMES_PER_VIDEO
    split_seed: int = config.SEED
    enabled: bool = True
    max_images_per_class: int | None = None
    hf_split: str = "train"
    hf_config_name: str | None = None
    has_group_ids: bool | None = None
    image_column: str | None = None
    video_column: str | None = None
    label_column: str | None = None
    group_column: str | None = None
    identity_column: str | None = None
    target_identity_column: str | None = None
    manipulation_column: str | None = None
    real_labels: tuple[str, ...] = ()
    fake_labels: tuple[str, ...] = ()
    shuffle_buffer_size: int = 1000
    max_stream_scan: int = 50000
    balance_classes: bool | None = None
    split_strategy: str = "identity_disjoint_80_10_10"
    n_folds: int = DEFAULT_CV_FOLDS
    min_test_real_videos: int = MIN_TEST_REAL_VIDEOS_PER_FOLD

    @property
    def per_class_cap(self) -> int:
        if self.kind == "image":
            return int(self.max_images_per_class or self.max_videos_per_class or DEFAULT_MAX_IMAGES_PER_CLASS)
        return int(self.max_videos_per_class or DEFAULT_MAX_VIDEOS_PER_CLASS)


@dataclass(frozen=True)
class DataLayerConfig:
    """Top-level data configuration parsed from configs/data.yaml."""

    cache_dir: Path
    splits_dir: Path
    manifests_dir: Path
    target_size: int = config.IMAGE_SIZE
    cutoff_ratio: float = 0.15
    min_valid_frames: int = 8
    max_class_drop_rate: float = 0.25
    balance_classes: bool = True
    sources: tuple[DataSourceConfig, ...] = field(default_factory=tuple)


@dataclass
class RawSourceItem:
    """Discovered or streamed media item prior to face alignment and FFT caching."""

    source_name: str
    kind: str
    label: int
    item_id: str
    license_note: str
    dataset: str
    manipulation: str
    identity_id: str
    target_identity_id: str
    group_id: str
    has_group_id: bool
    media_path: Path | None = None
    pil_image: Image.Image | None = None
    compression: str = "raw"


def _expand_env_vars(raw_value: Any) -> Any:
    if isinstance(raw_value, str):
        def _replace(match: re.Match[str]) -> str:
            var_name = match.group(1)
            default = match.group(2) if match.group(2) is not None else ""
            return os.environ.get(var_name, default)

        expanded = _ENV_PATTERN.sub(_replace, raw_value).strip()
        return expanded or None
    if isinstance(raw_value, list):
        return [_expand_env_vars(item) for item in raw_value]
    if isinstance(raw_value, dict):
        return {k: _expand_env_vars(v) for k, v in raw_value.items()}
    return raw_value


def _source_slug(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    return slug or "source"


def is_temporal_model_applicable(source_kinds: Sequence[str] | Mapping[str, str]) -> bool:
    """Return True only when at least one active source provides video sequences."""
    kinds = list(source_kinds.values()) if isinstance(source_kinds, Mapping) else list(source_kinds)
    return any(str(k).strip().lower() == "video" for k in kinds)


def filter_models_for_sources(
    model_names: Sequence[str],
    source_kinds: Sequence[str] | Mapping[str, str],
) -> tuple[list[str], dict[str, dict[str, Any]]]:
    """Separate applicable models from temporal models skipped on image-only sources."""
    temporal_ok = is_temporal_model_applicable(source_kinds)
    applicable: list[str] = []
    skipped: dict[str, dict[str, Any]] = {}
    for name in model_names:
        spec = get_model_spec(name)
        if spec.is_temporal and not temporal_ok:
            skipped[name] = {
                "model_name": name,
                "status": "not_applicable",
                "applicable": False,
                "skipped": True,
                "is_temporal": True,
                "reason": IMAGE_ONLY_TEMPORAL_REASON,
            }
        else:
            applicable.append(name)
    return applicable, skipped


def build_source_applicability_report(
    sources: Sequence[DataSourceConfig],
    model_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Summarize per-source model applicability and temporal-model skipping."""
    names = list(model_names) if model_names is not None else list(MODEL_REGISTRY.keys())
    per_source: dict[str, Any] = {}
    for src in sources:
        applicable, skipped = filter_models_for_sources(names, [src.kind])
        per_source[src.name] = {
            "kind": src.kind,
            "temporal_models_applicable": src.kind == "video",
            "applicable_models": applicable,
            "skipped_models": skipped,
        }
    overall_applicable, overall_skipped = filter_models_for_sources(names, [s.kind for s in sources])
    return {
        "temporal_models_applicable": is_temporal_model_applicable([s.kind for s in sources]),
        "applicable_models": overall_applicable,
        "skipped_models": overall_skipped,
        "per_source": per_source,
    }


def load_data_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> DataLayerConfig:
    """Load and validate dataset sources and defaults from configs/data.yaml."""
    cfg_path = Path(config_path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Data config file not found: {cfg_path}")

    raw_payload = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    payload = _expand_env_vars(raw_payload)
    defaults = payload.get("defaults") or {}
    raw_sources = payload.get("sources") or []
    if not isinstance(raw_sources, list) or not raw_sources:
        raise ValueError(f"Data config {cfg_path} must define a non-empty 'sources' list.")

    seen_names: set[str] = set()
    parsed_sources: list[DataSourceConfig] = []
    for idx, entry in enumerate(raw_sources):
        if not isinstance(entry, dict):
            raise ValueError(f"Source entry #{idx} in {cfg_path} must be a mapping.")
        name = str(entry.get("name") or "").strip()
        if not name:
            raise ValueError(f"Source entry #{idx} in {cfg_path} is missing 'name'.")
        if name in seen_names:
            raise ValueError(f"Duplicate source name {name!r} in {cfg_path}.")
        seen_names.add(name)

        kind = str(entry.get("kind") or "").strip().lower()
        if kind not in {"video", "image"}:
            raise ValueError(f"Source {name!r} has invalid kind {kind!r}; expected 'video' or 'image'.")

        raw_path = entry.get("path")
        path_val = str(raw_path).strip() if raw_path not in (None, "") else None
        raw_hf = entry.get("hf_dataset_id")
        hf_val = str(raw_hf).strip() if raw_hf not in (None, "") else None
        if not path_val and not hf_val:
            raise ValueError(f"Source {name!r} must set either 'path' or 'hf_dataset_id'.")

        license_note = str(entry.get("license_note") or entry.get("license") or "").strip()
        if not license_note:
            raise ValueError(f"Source {name!r} must include a non-empty 'license_note'.")

        default_cap = DEFAULT_MAX_IMAGES_PER_CLASS if kind == "image" else DEFAULT_MAX_VIDEOS_PER_CLASS
        max_vpc = int(entry.get("max_videos_per_class") or defaults.get("max_videos_per_class") or default_cap)
        raw_ipc = entry.get("max_images_per_class")
        max_ipc = int(raw_ipc) if raw_ipc is not None else (max_vpc if kind == "image" else None)
        if max_vpc <= 0 or (max_ipc is not None and max_ipc <= 0):
            raise ValueError(f"Source {name!r} class cap must be positive.")

        default_frames = 1 if kind == "image" else int(defaults.get("max_frames_per_video") or DEFAULT_MAX_FRAMES_PER_VIDEO)
        max_fpv = int(entry.get("max_frames_per_video") or default_frames)
        if kind == "image":
            max_fpv = 1
        elif max_fpv <= 0:
            raise ValueError(f"Source {name!r} max_frames_per_video must be positive.")

        split_seed = int(entry.get("split_seed") if entry.get("split_seed") is not None else defaults.get("split_seed", config.SEED))
        has_group_ids = entry.get("has_group_ids")
        if has_group_ids is not None:
            has_group_ids = bool(has_group_ids)

        parsed_sources.append(
            DataSourceConfig(
                name=name,
                kind=kind,
                path=path_val,
                hf_dataset_id=hf_val,
                license_note=license_note,
                max_videos_per_class=max_vpc,
                max_frames_per_video=max_fpv,
                split_seed=split_seed,
                enabled=bool(entry.get("enabled", True)),
                max_images_per_class=max_ipc,
                hf_split=str(entry.get("hf_split") or "train"),
                hf_config_name=str(entry["hf_config_name"]) if entry.get("hf_config_name") else None,
                has_group_ids=has_group_ids,
                image_column=str(entry["image_column"]) if entry.get("image_column") else None,
                video_column=str(entry["video_column"]) if entry.get("video_column") else None,
                label_column=str(entry["label_column"]) if entry.get("label_column") else None,
                group_column=str(entry["group_column"]) if entry.get("group_column") else None,
                identity_column=str(entry["identity_column"]) if entry.get("identity_column") else None,
                target_identity_column=str(entry["target_identity_column"]) if entry.get("target_identity_column") else None,
                manipulation_column=str(entry["manipulation_column"]) if entry.get("manipulation_column") else None,
                real_labels=tuple(str(v).strip().lower() for v in (entry.get("real_labels") or ())),
                fake_labels=tuple(str(v).strip().lower() for v in (entry.get("fake_labels") or ())),
                shuffle_buffer_size=int(entry.get("shuffle_buffer_size") or 1000),
                max_stream_scan=int(entry.get("max_stream_scan") or 50000),
                balance_classes=(
                    bool(entry["balance_classes"])
                    if entry.get("balance_classes") is not None
                    else None
                ),
                split_strategy=str(
                    entry.get("split_strategy")
                    or defaults.get("split_strategy")
                    or "identity_disjoint_80_10_10"
                ).strip(),
                n_folds=int(entry.get("n_folds") or defaults.get("n_folds") or DEFAULT_CV_FOLDS),
                min_test_real_videos=int(
                    entry.get("min_test_real_videos")
                    if entry.get("min_test_real_videos") is not None
                    else defaults.get("min_test_real_videos", MIN_TEST_REAL_VIDEOS_PER_FOLD)
                ),
            )
        )

    def _resolve_repo_path(val: Any, fallback: Path) -> Path:
        if val in (None, ""):
            return fallback
        p = Path(str(val))
        return p if p.is_absolute() else (config.BASE_DIR / p)

    raw_cache = defaults.get("cache_dir")
    resolved_cache = (
        resolve_kaggle_cache_dir(raw_cache)
        if (raw_cache and str(raw_cache).replace("\\", "/").startswith("/kaggle/working"))
        else _resolve_repo_path(raw_cache, config.DATA_DIR / "cache")
    )

    return DataLayerConfig(
        cache_dir=resolved_cache,
        splits_dir=_resolve_repo_path(defaults.get("splits_dir"), config.SPLITS_DIR),
        manifests_dir=_resolve_repo_path(defaults.get("manifests_dir"), config.MANIFESTS_DIR),
        target_size=int(defaults.get("target_size") or config.IMAGE_SIZE),
        cutoff_ratio=float(defaults.get("cutoff_ratio") or 0.15),
        min_valid_frames=int(defaults.get("min_valid_frames") or 8),
        max_class_drop_rate=float(defaults.get("max_class_drop_rate") or 0.25),
        balance_classes=bool(defaults.get("balance_classes", True)),
        sources=tuple(parsed_sources),
    )


def _assert_not_synthetic_path(path_value: str, source_name: str, *, allow_test_fixtures: bool) -> None:
    if allow_test_fixtures:
        return
    lowered = path_value.replace("\\", "/").lower()
    if any(marker.replace("\\", "/") in lowered for marker in SYNTHETIC_MARKERS):
        raise ValueError(f"Synthetic fixture path rejected for real source {source_name!r}: {path_value}")


def _resolve_local_root(raw_path: str) -> Path:
    candidate = Path(raw_path)
    if candidate.is_dir():
        return candidate
    kaggle_candidate = Path("/kaggle/input") / candidate.name
    if kaggle_candidate.is_dir():
        return kaggle_candidate
    raise FileNotFoundError(f"Local/Kaggle dataset path not found: {raw_path}")


def _parse_generic_label(
    raw_label: Any,
    *,
    real_labels: Sequence[str] = (),
    fake_labels: Sequence[str] = (),
    class_names: Sequence[str] | None = None,
) -> int | None:
    if isinstance(raw_label, bool):
        return int(raw_label)
    if isinstance(raw_label, (int, np.integer)):
        idx = int(raw_label)
        if class_names and 0 <= idx < len(class_names):
            return _parse_generic_label(
                class_names[idx],
                real_labels=real_labels,
                fake_labels=fake_labels,
                class_names=None,
            )
        if idx in (0, 1):
            return idx
        return None

    text = str(raw_label or "").strip().lower()
    if not text:
        return None
    if text in real_labels or text in REAL_DIR_NAMES or "real" in text or "original" in text or "bonafide" in text:
        return REAL_LABEL
    if text in fake_labels or text in FAKE_DIR_NAMES or "fake" in text or "synth" in text or "manip" in text:
        return FAKE_LABEL
    return None


def _balance_and_cap_items(
    reals: list[RawSourceItem],
    fakes: list[RawSourceItem],
    *,
    cap: int,
    seed: int,
    balance_classes: bool,
    source_name: str,
) -> list[RawSourceItem]:
    if not reals or not fakes:
        raise ValueError(
            f"Source {source_name!r} requires both real and fake items; found real={len(reals)}, fake={len(fakes)}."
        )

    rng = random.Random(seed)

    def _stratified_select(items: list[RawSourceItem], limit: int) -> list[RawSourceItem]:
        buckets: dict[str, list[RawSourceItem]] = defaultdict(list)
        for item in items:
            buckets[item.manipulation or "default"].append(item)
        for key in buckets:
            buckets[key].sort(key=lambda it: it.item_id)
            rng.shuffle(buckets[key])

        selected: list[RawSourceItem] = []
        keys = sorted(buckets.keys())
        offsets = {k: 0 for k in keys}
        while len(selected) < limit and keys:
            progressed = False
            for k in keys:
                idx = offsets[k]
                if idx < len(buckets[k]) and len(selected) < limit:
                    selected.append(buckets[k][idx])
                    offsets[k] = idx + 1
                    progressed = True
            if not progressed:
                break
        return selected

    target_real = min(len(reals), cap)
    target_fake = min(len(fakes), cap)
    if balance_classes:
        balanced_n = min(target_real, target_fake)
        target_real = balanced_n
        target_fake = balanced_n

    return _stratified_select(reals, target_real) + _stratified_select(fakes, target_fake)


def _discover_dfdc_items(root: Path, source: DataSourceConfig) -> list[RawSourceItem]:
    if root.name == "test_videos" or "test_videos" in root.parts:
        raise ValueError("DFDC test_videos has no labels and must not be used.")
    raw_records, _ = build_dfdc_train_sample_manifest(
        root,
        source_name=source.name,
        license_note=source.license_note,
    )
    return [
        RawSourceItem(
            source_name=source.name,
            kind="video",
            label=rec.label,
            item_id=rec.effective_video_id(),
            license_note=source.license_note,
            dataset=source.name,
            manipulation=rec.manipulation,
            identity_id=rec.identity_id,
            target_identity_id=rec.target_identity_id,
            group_id=rec.group_id,
            has_group_id=True,
            media_path=Path(rec.path).resolve(),
            compression=rec.compression,
        )
        for rec in raw_records
    ]


def _discover_generic_directory_items(root: Path, source: DataSourceConfig) -> list[RawSourceItem]:
    slug = _source_slug(source.name)
    allowed_exts = VIDEO_EXTENSIONS if source.kind == "video" else IMAGE_EXTENSIONS
    items: list[RawSourceItem] = []

    for media_path in sorted(root.rglob("*")):
        if not media_path.is_file() or media_path.suffix.lower() not in allowed_exts:
            continue
        rel_parts = media_path.relative_to(root).parts
        lowered_parts = [p.lower() for p in rel_parts[:-1]]
        label: int | None = None
        class_pos = -1
        for idx, part in enumerate(lowered_parts):
            parsed = _parse_generic_label(
                part,
                real_labels=source.real_labels,
                fake_labels=source.fake_labels,
            )
            if parsed is not None:
                label = parsed
                class_pos = idx
                break
        if label is None:
            continue

        rel_str = media_path.relative_to(root).as_posix()
        item_id = derive_safe_video_id(rel_str)
        sub_dirs = rel_parts[class_pos + 1 : -1]
        non_manip_dirs = [d for d in sub_dirs if d.lower() not in KNOWN_MANIPULATION_DIR_NAMES]
        if non_manip_dirs:
            raw_group = "_".join(non_manip_dirs)
            group_id = f"{slug}::{raw_group}"
            identity_id = group_id
            has_group_id = True
        elif source.has_group_ids is True:
            raw_group = media_path.stem.split("_")[0]
            group_id = f"{slug}::{raw_group}"
            identity_id = group_id
            has_group_id = True
        else:
            group_id = f"{slug}::nogroup::{item_id}"
            identity_id = group_id
            has_group_id = False

        manipulation = sub_dirs[0] if sub_dirs else ("fake" if label == FAKE_LABEL else "original")
        items.append(
            RawSourceItem(
                source_name=source.name,
                kind=source.kind,
                label=label,
                item_id=item_id,
                license_note=source.license_note,
                dataset=source.name,
                manipulation=manipulation,
                identity_id=identity_id,
                target_identity_id="",
                group_id=group_id,
                has_group_id=has_group_id,
                media_path=media_path.resolve(),
                compression="image" if source.kind == "image" else "raw",
            )
        )

    return items


def discover_local_source_items(
    source: DataSourceConfig,
    *,
    balance_classes: bool = True,
    allow_test_fixtures: bool = False,
) -> list[RawSourceItem]:
    """Discover a balanced capped subset from a Kaggle or local directory without copying the corpus."""
    if not source.path:
        raise ValueError(f"Source {source.name!r} has no local/Kaggle path configured.")
    _assert_not_synthetic_path(source.path, source.name, allow_test_fixtures=allow_test_fixtures)
    root = _resolve_local_root(source.path)
    slug = _source_slug(source.name)

    discovered: list[RawSourceItem] = []
    manifest_file = root / "manifest.csv"
    if manifest_file.is_file():
        records = load_manifest(manifest_file, data_root=root, verify_files_exist=True)
        for rec in records:
            _assert_not_synthetic_path(rec.path, source.name, allow_test_fixtures=allow_test_fixtures)
            resolved = Path(rec.path) if Path(rec.path).is_file() else (root / rec.path)
            raw_grp = rec.group_id or rec.identity_id
            has_grp = bool(raw_grp) if source.has_group_ids is None else bool(source.has_group_ids)
            item_id = rec.video_id or derive_safe_video_id(rec.path)
            grp = f"{slug}::{raw_grp}" if raw_grp else f"{slug}::nogroup::{item_id}"
            ident = f"{slug}::{rec.identity_id}" if rec.identity_id else grp
            tgt = f"{slug}::{rec.target_identity_id}" if rec.target_identity_id else ""
            discovered.append(
                RawSourceItem(
                    source_name=source.name,
                    kind=source.kind,
                    label=int(rec.label),
                    item_id=item_id,
                    license_note=rec.license or source.license_note,
                    dataset=source.name,
                    manipulation=rec.manipulation or ("fake" if rec.label == 1 else "original"),
                    identity_id=ident,
                    target_identity_id=tgt,
                    group_id=grp,
                    has_group_id=has_grp,
                    media_path=resolved.resolve(),
                    compression="image" if source.kind == "image" else (rec.compression or "raw"),
                )
            )
    elif source.kind == "video" and (root / "original_sequences").is_dir() and (root / "manipulated_sequences").is_dir():
        for rec in build_ffpp_c23_manifest(root, require_all_manipulations=False):
            stem = Path(rec.path).stem
            src_id, tgt_id, grp_id = _parse_ffpp_identities(stem, is_fake=(rec.label == FAKE_LABEL))
            discovered.append(
                RawSourceItem(
                    source_name=source.name,
                    kind="video",
                    label=rec.label,
                    item_id=rec.effective_video_id(),
                    license_note=source.license_note,
                    dataset=source.name,
                    manipulation=rec.manipulation,
                    identity_id=f"{slug}::{src_id}",
                    target_identity_id=f"{slug}::{tgt_id}" if tgt_id else "",
                    group_id=f"{slug}::{grp_id}",
                    has_group_id=True,
                    media_path=Path(rec.path).resolve(),
                    compression=rec.compression,
                )
            )
    elif source.kind == "video" and (root / "Celeb-synthesis").is_dir():
        for rec in build_celeb_df_v2_manifest(root):
            subdir = Path(rec.path).parent.name
            src_id, tgt_id, grp_id = _parse_celeb_df_identities(Path(rec.path).stem, subdir)
            discovered.append(
                RawSourceItem(
                    source_name=source.name,
                    kind="video",
                    label=rec.label,
                    item_id=rec.effective_video_id(),
                    license_note=source.license_note,
                    dataset=source.name,
                    manipulation=rec.manipulation,
                    identity_id=f"{slug}::{src_id}",
                    target_identity_id=f"{slug}::{tgt_id}" if tgt_id else "",
                    group_id=f"{slug}::{grp_id}",
                    has_group_id=True,
                    media_path=Path(rec.path).resolve(),
                    compression=rec.compression,
                )
            )
    elif source.kind == "video" and any(root.rglob("metadata.json")):
        discovered = _discover_dfdc_items(root, source)

    if not discovered:
        discovered = _discover_generic_directory_items(root, source)

    if not discovered:
        raise ValueError(f"No {source.kind} files discovered for source {source.name!r} under {root}.")

    reals = [item for item in discovered if item.label == REAL_LABEL]
    fakes = [item for item in discovered if item.label == FAKE_LABEL]
    return _balance_and_cap_items(
        reals,
        fakes,
        cap=source.per_class_cap,
        seed=source.split_seed,
        balance_classes=balance_classes,
        source_name=source.name,
    )


def _extract_pil_image(value: Any) -> Image.Image | None:
    if isinstance(value, Image.Image):
        return ImageOps.exif_transpose(value).convert("RGB")
    if isinstance(value, np.ndarray):
        return Image.fromarray(value).convert("RGB")
    if isinstance(value, Mapping):
        raw_bytes = value.get("bytes")
        if raw_bytes is not None:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                return ImageOps.exif_transpose(img).convert("RGB")
        raw_path = value.get("path")
        if raw_path and Path(str(raw_path)).is_file():
            with Image.open(str(raw_path)) as img:
                return ImageOps.exif_transpose(img).convert("RGB")
    if isinstance(value, (str, Path)) and Path(str(value)).is_file():
        with Image.open(str(value)) as img:
            return ImageOps.exif_transpose(img).convert("RGB")
    return None


def _pick_first_key(row: Mapping[str, Any], preferred: str | None, candidates: Sequence[str]) -> str | None:
    if preferred and preferred in row:
        return preferred
    for cand in candidates:
        if cand in row:
            return cand
    return None


def stream_huggingface_source(
    source: DataSourceConfig,
    *,
    balance_classes: bool = True,
    dataset_loader: Callable[..., Any] | None = None,
) -> list[RawSourceItem]:
    """Stream a balanced capped subset from Hugging Face with streaming=True without full download."""
    if not source.hf_dataset_id:
        raise ValueError(f"Source {source.name!r} has no hf_dataset_id configured.")

    if dataset_loader is None:
        from datasets import load_dataset
        dataset_loader = load_dataset

    load_kwargs: dict[str, Any] = {"split": source.hf_split, "streaming": True}
    if source.hf_config_name:
        stream_ds = dataset_loader(source.hf_dataset_id, source.hf_config_name, **load_kwargs)
    else:
        stream_ds = dataset_loader(source.hf_dataset_id, **load_kwargs)

    class_names: list[str] | None = None
    features = getattr(stream_ds, "features", None)
    if isinstance(features, Mapping):
        lbl_col = source.label_column or next(
            (c for c in ("label", "labels", "target", "class", "is_fake") if c in features),
            None,
        )
        if lbl_col and hasattr(features[lbl_col], "names"):
            class_names = list(features[lbl_col].names)

    if source.shuffle_buffer_size > 0 and hasattr(stream_ds, "shuffle"):
        stream_ds = stream_ds.shuffle(seed=source.split_seed, buffer_size=source.shuffle_buffer_size)

    slug = _source_slug(source.name)
    cap = source.per_class_cap
    reals: list[RawSourceItem] = []
    fakes: list[RawSourceItem] = []

    for row_idx, row in enumerate(stream_ds):
        if row_idx >= source.max_stream_scan:
            break
        if not isinstance(row, Mapping):
            continue

        lbl_key = _pick_first_key(row, source.label_column, ("label", "labels", "target", "class", "is_fake"))
        if lbl_key is None:
            continue
        label = _parse_generic_label(
            row.get(lbl_key),
            real_labels=source.real_labels,
            fake_labels=source.fake_labels,
            class_names=class_names,
        )
        if label is None:
            continue

        if label == REAL_LABEL and len(reals) >= cap:
            if len(fakes) >= cap:
                break
            continue
        if label == FAKE_LABEL and len(fakes) >= cap:
            if len(reals) >= cap:
                break
            continue

        grp_key = _pick_first_key(
            row,
            source.group_column,
            ("group_id", "identity_id", "subject_id", "actor_id", "speaker_id", "video_id", "original"),
        )
        id_key = _pick_first_key(row, source.identity_column, ("identity_id", "subject_id", "actor_id", "speaker_id"))
        tgt_key = _pick_first_key(row, source.target_identity_column, ("target_identity_id", "target_id"))
        manip_key = _pick_first_key(row, source.manipulation_column, ("manipulation", "method", "generator"))

        raw_grp = str(row.get(grp_key) or "").strip() if grp_key else ""
        raw_id = str(row.get(id_key) or "").strip() if id_key else raw_grp
        raw_tgt = str(row.get(tgt_key) or "").strip() if tgt_key else ""
        manip = str(row.get(manip_key) or "").strip() if manip_key else ("fake" if label == FAKE_LABEL else "original")

        item_id = f"{slug}_{row_idx:06d}"
        has_grp = bool(raw_grp or raw_id) if source.has_group_ids is None else bool(source.has_group_ids and (raw_grp or raw_id))
        group_id = f"{slug}::{raw_grp or raw_id}" if has_grp else f"{slug}::nogroup::{item_id}"
        identity_id = f"{slug}::{raw_id}" if has_grp else group_id
        target_identity_id = f"{slug}::{raw_tgt}" if (has_grp and raw_tgt) else ""

        if source.kind == "image":
            img_key = _pick_first_key(row, source.image_column, ("image", "img", "frame", "face", "pixel_values"))
            if img_key is None:
                continue
            pil_image = _extract_pil_image(row.get(img_key))
            if pil_image is None:
                continue
            item = RawSourceItem(
                source_name=source.name,
                kind="image",
                label=label,
                item_id=item_id,
                license_note=source.license_note,
                dataset=source.name,
                manipulation=manip,
                identity_id=identity_id,
                target_identity_id=target_identity_id,
                group_id=group_id,
                has_group_id=has_grp,
                pil_image=pil_image,
                compression="image",
            )
        else:
            vid_key = _pick_first_key(row, source.video_column, ("video", "path", "file", "video_path"))
            if vid_key is None:
                continue
            raw_vid = row.get(vid_key)
            raw_vid_path = raw_vid.get("path") if isinstance(raw_vid, Mapping) else raw_vid
            if not raw_vid_path or not Path(str(raw_vid_path)).is_file():
                continue
            item = RawSourceItem(
                source_name=source.name,
                kind="video",
                label=label,
                item_id=item_id,
                license_note=source.license_note,
                dataset=source.name,
                manipulation=manip,
                identity_id=identity_id,
                target_identity_id=target_identity_id,
                group_id=group_id,
                has_group_id=has_grp,
                media_path=Path(str(raw_vid_path)).resolve(),
                compression="raw",
            )

        if label == REAL_LABEL:
            reals.append(item)
        else:
            fakes.append(item)

        if len(reals) >= cap and len(fakes) >= cap:
            break

    return _balance_and_cap_items(
        reals,
        fakes,
        cap=cap,
        seed=source.split_seed,
        balance_classes=balance_classes,
        source_name=source.name,
    )


def load_source_subset(
    source: DataSourceConfig,
    *,
    balance_classes: bool = True,
    allow_test_fixtures: bool = False,
    dataset_loader: Callable[..., Any] | None = None,
) -> list[RawSourceItem]:
    """Load a balanced capped subset from either a Kaggle/local path or Hugging Face stream."""
    if source.hf_dataset_id:
        return stream_huggingface_source(
            source,
            balance_classes=balance_classes,
            dataset_loader=dataset_loader,
        )
    return discover_local_source_items(
        source,
        balance_classes=balance_classes,
        allow_test_fixtures=allow_test_fixtures,
    )


def process_single_image(
    *,
    output_faces_dir: Path,
    item_id: str,
    image_path: Path | None = None,
    pil_image: Image.Image | None = None,
    device: str = config.DEVICE,
    target_size: int = config.IMAGE_SIZE,
    cutoff_ratio: float = 0.15,
    overwrite: bool = False,
    spectral_dtype: Any = np.float16,
) -> dict[str, Any]:
    """Align a single image face crop to target_size and cache PNG + 2D-FFT map to disk."""
    item_dir = output_faces_dir / item_id
    crop_path = item_dir / "frame_00000_face.png"
    spectral_path = item_dir / "frame_00000_fft.npy"
    marker_path = item_dir / "_cache_complete.json"

    if not overwrite and marker_path.is_file() and crop_path.is_file() and spectral_path.is_file():
        return {
            "status": "cached",
            "cache_hit": True,
            "dropped": False,
            "crop_path": str(crop_path),
            "spectral_path": str(spectral_path),
        }

    loaded_image = pil_image
    if loaded_image is None and image_path is not None:
        with Image.open(image_path) as src:
            loaded_image = ImageOps.exif_transpose(src).convert("RGB")
            loaded_image.load()

    if loaded_image is None:
        return {"status": "failed", "cache_hit": False, "dropped": True, "crop_path": "", "spectral_path": ""}

    aligned_face, _ = extract_and_align_largest_face(
        image=loaded_image,
        device=device,
        target_size=target_size,
        source_info=item_id,
    )
    if aligned_face is None:
        return {"status": "no_face_detected", "cache_hit": False, "dropped": True, "crop_path": "", "spectral_path": ""}

    item_dir.mkdir(parents=True, exist_ok=True)
    aligned_face.save(crop_path, format="PNG")
    cache_spectral_map(
        aligned_face,
        spectral_path,
        cutoff_ratio=cutoff_ratio,
        overwrite=overwrite,
        dtype=spectral_dtype,
    )
    marker_path.write_text(
        json.dumps(
            {
                "item_id": item_id,
                "crop_path": str(crop_path),
                "spectral_path": str(spectral_path),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {
        "status": "success",
        "cache_hit": False,
        "dropped": False,
        "crop_path": str(crop_path),
        "spectral_path": str(spectral_path),
    }


def cache_source_items(
    items: Sequence[RawSourceItem],
    source: DataSourceConfig,
    *,
    cache_dir: Path,
    target_size: int = config.IMAGE_SIZE,
    device: str = config.DEVICE,
    cutoff_ratio: float = 0.15,
    min_valid_frames: int = 8,
    max_class_drop_rate: float = 0.25,
    overwrite: bool = False,
) -> tuple[list[ManifestRecord], dict[str, Any]]:
    """Cache aligned face crops and FFT maps for one source and emit ManifestRecords."""
    slug = _source_slug(source.name)
    src_cache_dir = cache_dir / slug
    src_cache_dir.mkdir(parents=True, exist_ok=True)

    records: list[ManifestRecord] = []
    class_stats: dict[str, dict[str, Any]] = {
        "real": {"total": 0, "kept": 0, "dropped": 0, "drop_rate": 0.0},
        "fake": {"total": 0, "kept": 0, "dropped": 0, "drop_rate": 0.0},
    }
    no_face_video_ids: list[str] = []
    dropped_video_ids: list[str] = []
    per_video_stats: list[dict[str, Any]] = []
    total_frames_skipped = 0
    cache_hits = 0

    for item in items:
        cls_key = "fake" if item.label == FAKE_LABEL else "real"
        class_stats[cls_key]["total"] += 1
        label_name = "fake" if item.label == FAKE_LABEL else "real"

        if item.kind == "image":
            res = process_single_image(
                output_faces_dir=src_cache_dir,
                item_id=item.item_id,
                image_path=item.media_path,
                pil_image=item.pil_image,
                device=device,
                target_size=target_size,
                cutoff_ratio=cutoff_ratio,
                overwrite=overwrite,
                spectral_dtype=np.float16,
            )
            if res["cache_hit"]:
                cache_hits += 1
            if res["dropped"] or not res["crop_path"]:
                class_stats[cls_key]["dropped"] += 1
                no_face_video_ids.append(item.item_id)
                dropped_video_ids.append(item.item_id)
                continue
            class_stats[cls_key]["kept"] += 1
            records.append(
                ManifestRecord(
                    path=res["crop_path"],
                    label=item.label,
                    label_name=label_name,
                    identity_id=item.identity_id,
                    target_identity_id=item.target_identity_id,
                    dataset=source.name,
                    manipulation=item.manipulation,
                    compression="image",
                    source=source.name,
                    license=item.license_note,
                    video_id=f"{slug}::{item.item_id}",
                    group_id=item.group_id,
                    spectral_path=res["spectral_path"],
                    frame_index=0,
                )
            )
        else:
            if item.media_path is None:
                class_stats[cls_key]["dropped"] += 1
                continue
            res = process_single_video(
                video_path=item.media_path,
                output_faces_dir=src_cache_dir,
                num_frames=source.max_frames_per_video,
                device=device,
                target_size=target_size,
                video_id=item.item_id,
                cache_spectral=True,
                cutoff_ratio=cutoff_ratio,
                overwrite=overwrite,
                spectral_dtype=np.float16,
                min_valid_frames=min_valid_frames,
            )
            if res["video_skipped_resumed"]:
                cache_hits += 1
            total_frames_skipped += int(res.get("frames_skipped", 0))
            valid_detected = int(res.get("valid_frames_detected", res["faces_aligned"]))
            if valid_detected == 0:
                no_face_video_ids.append(item.item_id)
            is_dropped = bool(res["dropped"] or not res["crop_paths"])
            per_video_stats.append(
                {
                    "video_id": item.item_id,
                    "source_filename": item.media_path.name if item.media_path else item.item_id,
                    "label": cls_key,
                    "group_id": item.group_id,
                    "frames_sampled": int(res.get("frames_sampled", 0)),
                    "valid_frames": valid_detected,
                    "frames_skipped_no_face": int(res.get("frames_skipped", 0)),
                    "multi_face_frames": res.get("multi_face_frames"),
                    "multi_face_frame_indices": list(res.get("multi_face_frame_indices", [])),
                    "dropped": is_dropped,
                    "status": str(res.get("status", "unknown")),
                }
            )
            if is_dropped:
                class_stats[cls_key]["dropped"] += 1
                dropped_video_ids.append(item.item_id)
                continue
            class_stats[cls_key]["kept"] += 1
            for frame_idx, crop_p, spec_p in zip(
                res["frame_indices"],
                res["crop_paths"],
                res["spectral_paths"],
            ):
                records.append(
                    ManifestRecord(
                        path=crop_p,
                        label=item.label,
                        label_name=label_name,
                        identity_id=item.identity_id,
                        target_identity_id=item.target_identity_id,
                        dataset=source.name,
                        manipulation=item.manipulation,
                        compression=item.compression,
                        source=source.name,
                        license=item.license_note,
                        video_id=f"{slug}::{item.item_id}",
                        group_id=item.group_id,
                        spectral_path=spec_p,
                        frame_index=int(frame_idx),
                    )
                )

    for cls_key in ("real", "fake"):
        st = class_stats[cls_key]
        if st["total"] > 0:
            st["drop_rate"] = round(st["dropped"] / st["total"], 4)
        if st["total"] > 0 and st["drop_rate"] > max_class_drop_rate:
            raise RuntimeError(
                f"Drop rate exceeded {max_class_drop_rate:.0%} for {source.name} [{cls_key}]: "
                f"{st['dropped']}/{st['total']} ({st['drop_rate']:.1%})"
            )

    if no_face_video_ids:
        logger.warning(
            "MTCNN found no face in %d items for %s: %s",
            len(no_face_video_ids),
            source.name,
            ", ".join(no_face_video_ids),
        )
    has_group_ids = any(item.has_group_id for item in items)
    multi_counts = [entry["multi_face_frames"] for entry in per_video_stats]
    all_multi_measured = bool(per_video_stats) and all(val is not None for val in multi_counts)
    return records, {
        "source": source.name,
        "kind": source.kind,
        "has_group_ids": has_group_ids,
        "group_id_policy": (
            "identity_and_group_disjoint_union_find"
            if has_group_ids
            else "no_group_ids_item_level_split_only"
        ),
        "limitations_note": None if has_group_ids else NO_GROUP_IDS_LIMITATION,
        "temporal_models_applicable": source.kind == "video",
        "cache_hits": cache_hits,
        "total_frames_skipped_no_face": total_frames_skipped,
        "no_face_video_count": len(no_face_video_ids),
        "no_face_video_ids": no_face_video_ids,
        "dropped_video_count": len(dropped_video_ids),
        "dropped_video_ids": dropped_video_ids,
        "surviving_real_videos": class_stats["real"]["kept"],
        "surviving_fake_videos": class_stats["fake"]["kept"],
        "total_multi_face_frames": (
            sum(int(val) for val in multi_counts if val is not None) if all_multi_measured else None
        ),
        "videos_with_multi_face_frames": (
            sum(1 for val in multi_counts if val is not None and int(val) > 0) if all_multi_measured else None
        ),
        "cached_frames": len(records),
        "per_class": class_stats,
        "per_video_stats": per_video_stats,
    }


def run_data_layer_pipeline(
    *,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    source_names: Sequence[str] | None = None,
    skip_missing_local: bool = False,
    device: str = config.DEVICE,
    overwrite: bool = False,
    allow_test_fixtures: bool = False,
    dataset_loader: Callable[..., Any] | None = None,
    model_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Execute Phase 1 config-driven subset loading, caching, splitting, and validation."""
    cfg = load_data_config(config_path)
    selected_sources = [
        src
        for src in cfg.sources
        if (src.name in source_names if source_names is not None else src.enabled)
    ]
    if not selected_sources:
        raise ValueError("No enabled or matching sources selected from data configuration.")

    combined_splits: dict[str, list[ManifestRecord]] = {"train": [], "val": [], "test": []}
    all_cached_records: list[ManifestRecord] = []
    source_reports: dict[str, Any] = {}
    active_sources: list[DataSourceConfig] = []

    for src in selected_sources:
        if src.path and not src.hf_dataset_id and skip_missing_local:
            try:
                _resolve_local_root(src.path)
            except FileNotFoundError:
                logger.warning("Skipping missing local source %s (%s)", src.name, src.path)
                continue

        src_balance = cfg.balance_classes if src.balance_classes is None else src.balance_classes
        items = load_source_subset(
            src,
            balance_classes=src_balance,
            allow_test_fixtures=allow_test_fixtures,
            dataset_loader=dataset_loader,
        )
        cached_records, cache_report = cache_source_items(
            items,
            src,
            cache_dir=cfg.cache_dir,
            target_size=cfg.target_size,
            device=device,
            cutoff_ratio=cfg.cutoff_ratio,
            min_valid_frames=cfg.min_valid_frames,
            max_class_drop_rate=cfg.max_class_drop_rate,
            overwrite=overwrite,
        )
        if not cached_records:
            raise ValueError(f"Source {src.name!r} produced zero valid aligned samples after caching.")

        if len(selected_sources) == 1 and src.split_strategy == "stratified_group_5fold":
            folds = stratified_group_kfold_split(
                cached_records,
                n_splits=src.n_folds,
                seed=src.split_seed,
                min_test_real_videos=src.min_test_real_videos,
                check_frame_hashes=True,
            )
            validate_min_test_real_videos(folds, min_test_real_videos=src.min_test_real_videos)
            cfg.manifests_dir.mkdir(parents=True, exist_ok=True)
            cached_manifest_path = cfg.manifests_dir / f"{_source_slug(src.name)}_cached.csv"
            write_manifest(cached_records, cached_manifest_path)

            if Path("/kaggle/working").is_dir():
                results_target = Path("/kaggle/working/results/phase1_face_stats.json")
            elif cfg.splits_dir.resolve() != config.SPLITS_DIR.resolve():
                results_target = cfg.splits_dir.parent / "results" / "phase1_face_stats.json"
            else:
                results_target = config.RESULTS_DIR / "phase1_face_stats.json"

            face_stats_path = write_phase1_face_stats(
                cache_report,
                output_path=results_target,
                extra_metadata={
                    "source": src.name,
                    "license": src.license_note,
                },
            )
            compact_report = {k: v for k, v in cache_report.items() if k != "per_video_stats"}

            applicability = build_source_applicability_report([src], model_names=model_names)
            written_cv = write_5fold_splits(
                folds,
                output_dir=cfg.splits_dir,
                seed=src.split_seed,
                min_test_real_videos=src.min_test_real_videos,
                check_frame_hashes=True,
                extra_metadata={
                    "source": src.name,
                    "source_report": compact_report,
                    "no_face_video_count": int(cache_report["no_face_video_count"]),
                    "no_face_video_ids": list(cache_report["no_face_video_ids"]),
                    "surviving_real_videos": int(cache_report["surviving_real_videos"]),
                    "surviving_fake_videos": int(cache_report["surviving_fake_videos"]),
                    "min_test_real_videos_revalidated": True,
                    "phase1_face_stats_path": str(face_stats_path),
                    "applicability": applicability,
                },
            )
            fold_reports = summarize_5fold_splits(folds)
            print(format_5fold_counts_summary(fold_reports))
            return {
                "config_path": str(config_path),
                "split_strategy": "stratified_group_5fold",
                "cached_manifest": str(cached_manifest_path),
                "cv_summary_path": written_cv["summary_path"],
                "fold_files": written_cv["fold_files"],
                "folds": fold_reports,
                "source_reports": {src.name: cache_report},
                "applicability": applicability,
                "limitations": [],
            }

        src_splits = split_by_identity(
            cached_records,
            train_ratio=0.8,
            val_ratio=0.1,
            test_ratio=0.1,
            seed=src.split_seed,
            check_frame_hashes=True,
        )
        verify_no_identity_leakage(src_splits, check_frame_hashes=True)

        for split_name in ("train", "val", "test"):
            combined_splits[split_name].extend(src_splits[split_name])
        all_cached_records.extend(cached_records)
        source_reports[src.name] = cache_report
        active_sources.append(src)

    if not active_sources:
        raise RuntimeError("No active sources were available to process.")

    verify_no_identity_leakage(combined_splits, check_frame_hashes=True)

    cfg.manifests_dir.mkdir(parents=True, exist_ok=True)
    cached_manifest_path = cfg.manifests_dir / "data_layer_cached.csv"
    write_manifest(all_cached_records, cached_manifest_path)

    applicability = build_source_applicability_report(active_sources, model_names=model_names)
    limitations = [
        f"{src_name}: {rep['limitations_note']}"
        for src_name, rep in source_reports.items()
        if rep.get("limitations_note")
    ]
    source_metadata = {
        "sources": source_reports,
        "applicability": applicability,
        "limitations": limitations,
    }

    written = write_splits(
        combined_splits,
        output_dir=cfg.splits_dir,
        dataset_name="data_layer",
        seed=active_sources[0].split_seed,
        check_frame_hashes=True,
        extra_summary_metadata=source_metadata,
    )
    report = class_ratio_report(combined_splits)
    summary_text = format_split_counts_summary(report)
    print(summary_text)
    if applicability["skipped_models"]:
        print(
            "Temporal models marked not applicable and skipped: "
            + ", ".join(sorted(applicability["skipped_models"]))
        )
    for note in limitations:
        print(f"LIMITATION: {note}")

    return {
        "config_path": str(config_path),
        "cached_manifest": str(cached_manifest_path),
        "splits_written": {k: str(v) for k, v in written.items()},
        "split_report": report,
        "source_reports": source_reports,
        "applicability": applicability,
        "limitations": limitations,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run config-driven dataset-agnostic Phase 1 data ingestion, caching, and 80:10:10 splitting."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--sources", nargs="*", default=None)
    parser.add_argument("--skip-missing-local", action="store_true")
    parser.add_argument("--device", type=str, default=config.DEVICE)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    result = run_data_layer_pipeline(
        config_path=args.config,
        source_names=args.sources,
        skip_missing_local=args.skip_missing_local,
        device=args.device,
        overwrite=args.overwrite,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
