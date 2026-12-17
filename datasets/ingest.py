"""Dataset manifest ingestion and group-manifest utilities."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
from typing import Iterable, List

RAW_MANIFEST_COLUMNS = {
    "path",
    "label",
    "group_id",
    "source",
    "license",
}

REQUIRED_COLUMNS = {
    "path",
    "label",
    "label_name",
    "identity_id",
    "target_identity_id",
    "dataset",
    "manipulation",
    "compression",
    "source",
    "license",
}

OPTIONAL_COLUMNS = {
    "video_id",
    "group_id",
    "spectral_path",
    "frame_index",
}

GROUP_MANIFEST_COLUMNS = REQUIRED_COLUMNS | {"video_id", "group_id"}

_BASE_COLUMN_ORDER = sorted(REQUIRED_COLUMNS)
_EXTENDED_COLUMN_ORDER = sorted(REQUIRED_COLUMNS | OPTIONAL_COLUMNS)


@dataclass(frozen=True)
class ManifestRecord:
    """Single row of a dataset or group manifest."""

    path: str
    label: int
    label_name: str
    identity_id: str
    target_identity_id: str
    dataset: str
    manipulation: str
    compression: str
    source: str
    license: str
    video_id: str = ""
    group_id: str = ""
    spectral_path: str = ""
    frame_index: int = -1

    def involved_identities(self) -> set[str]:
        ids = {self.identity_id}
        if self.target_identity_id:
            ids.add(self.target_identity_id)
        return ids

    def effective_video_id(self) -> str:
        if self.video_id:
            return self.video_id
        return self.path

    def effective_group_id(self) -> str:
        if self.group_id:
            return self.group_id
        return self.identity_id


def _parse_label_value(raw_value: str | None, line_num: int) -> int:
    text = (raw_value or "").strip().lower()
    if text in {"0", "real", "original", "bonafide"}:
        return 0
    if text in {"1", "fake", "manipulated", "deepfake", "synth", "synthetic"}:
        return 1
    if not text:
        return 0
    try:
        parsed = int(text)
    except ValueError as exc:
        raise ValueError(f"Invalid label {raw_value!r} on line {line_num}") from exc
    if parsed not in (0, 1):
        raise ValueError(f"Label must be 0 or 1 on line {line_num}, got {parsed}")
    return parsed


def derive_safe_video_id(raw_path: str) -> str:
    """Derive a collision-free filesystem-safe video_id from a media path."""
    normalized = raw_path.replace("\\", "/").strip()
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(normalized).stem).strip("_") or "video"
    digest = hashlib.sha1(normalized.encode("utf-8")).hexdigest()[:8]
    return f"{stem}_{digest}"


def load_manifest(
    manifest_path: str | Path,
    *,
    data_root: str | Path | None = None,
    verify_files_exist: bool = False,
    require_group_columns: bool = False,
) -> List[ManifestRecord]:
    """Load a full or 5-column raw CSV manifest into ManifestRecord objects."""
    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

    with manifest_path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        header = set(reader.fieldnames or [])
        is_raw_schema = not (RAW_MANIFEST_COLUMNS - header) and bool(REQUIRED_COLUMNS - header)
        if not is_raw_schema:
            required = GROUP_MANIFEST_COLUMNS if require_group_columns else REQUIRED_COLUMNS
            missing = required - header
            if missing:
                raise ValueError(f"Manifest missing required columns: {missing}")

        records: List[ManifestRecord] = []
        for line_num, row in enumerate(reader, start=2):
            label_int = _parse_label_value(row.get("label"), line_num)

            raw_frame_idx = (row.get("frame_index") or "").strip()
            try:
                frame_idx = int(raw_frame_idx) if raw_frame_idx else -1
            except ValueError as exc:
                raise ValueError(f"Invalid frame_index on line {line_num}: {exc}") from exc

            raw_path = (row.get("path") or "").strip()
            group_id = (row.get("group_id") or "").strip()
            source = (row.get("source") or "").strip()
            license_str = (row.get("license") or "").strip()

            if is_raw_schema and (not raw_path or not group_id or not source or not license_str):
                raise ValueError(
                    f"Raw manifest line {line_num} requires non-empty path, group_id, source, and license"
                )

            label_name = (row.get("label_name") or "").strip() or ("fake" if label_int == 1 else "real")
            identity_id = (row.get("identity_id") or "").strip() or group_id
            target_identity_id = (row.get("target_identity_id") or "").strip()
            dataset = (row.get("dataset") or "").strip() or source
            manipulation = (row.get("manipulation") or "").strip() or (source if label_int == 1 else "original")
            compression = (row.get("compression") or "").strip() or "raw"
            video_id = (row.get("video_id") or "").strip() or (
                derive_safe_video_id(raw_path) if is_raw_schema else ""
            )

            record = ManifestRecord(
                path=raw_path,
                label=label_int,
                label_name=label_name,
                identity_id=identity_id,
                target_identity_id=target_identity_id,
                dataset=dataset,
                manipulation=manipulation,
                compression=compression,
                source=source,
                license=license_str,
                video_id=video_id,
                group_id=group_id,
                spectral_path=(row.get("spectral_path") or "").strip(),
                frame_index=frame_idx,
            )

            if require_group_columns and (not record.video_id or not record.group_id):
                raise ValueError(
                    f"Group manifest line {line_num} requires non-empty video_id and group_id"
                )

            if verify_files_exist:
                raw_p = Path(record.path)
                if raw_p.is_file():
                    file_path = raw_p.resolve()
                elif data_root is not None:
                    file_path = (Path(data_root) / raw_p).resolve()
                else:
                    file_path = raw_p.resolve()
                if not file_path.is_file():
                    raise FileNotFoundError(
                        f"Manifest references missing file {record.path} "
                        f"(resolved {file_path})"
                    )

            records.append(record)

    return records


def load_raw_manifest(
    manifest_path: str | Path,
    *,
    data_root: str | Path | None = None,
    verify_files_exist: bool = False,
) -> List[ManifestRecord]:
    """Load data/raw/manifest.csv strictly validating columns path, label, group_id, source, license."""
    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Raw manifest file not found: {manifest_path}")
    with manifest_path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        header = set(reader.fieldnames or [])
        missing = RAW_MANIFEST_COLUMNS - header
        if missing:
            raise ValueError(f"Raw manifest missing required columns: {missing}")
    return load_manifest(
        manifest_path,
        data_root=data_root,
        verify_files_exist=verify_files_exist,
    )


def write_manifest(records: Iterable[ManifestRecord], output_path: str | Path) -> Path:
    """Write ManifestRecord objects to a CSV file in deterministic column order."""
    record_list = list(records)
    has_extended = any(
        rec.video_id or rec.group_id or rec.spectral_path or rec.frame_index >= 0
        for rec in record_list
    )
    fieldnames = _EXTENDED_COLUMN_ORDER if has_extended else _BASE_COLUMN_ORDER

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for rec in record_list:
            row = {
                "path": rec.path,
                "label": rec.label,
                "label_name": rec.label_name,
                "identity_id": rec.identity_id,
                "target_identity_id": rec.target_identity_id,
                "dataset": rec.dataset,
                "manipulation": rec.manipulation,
                "compression": rec.compression,
                "source": rec.source,
                "license": rec.license,
            }
            if has_extended:
                row["video_id"] = rec.video_id
                row["group_id"] = rec.group_id
                row["spectral_path"] = rec.spectral_path
                row["frame_index"] = rec.frame_index if rec.frame_index >= 0 else ""
            writer.writerow(row)
    return output_path


def load_group_manifest(
    manifest_path: str | Path,
    *,
    data_root: str | Path | None = None,
    verify_files_exist: bool = False,
) -> List[ManifestRecord]:
    """Load a group manifest CSV enforcing video_id and group_id columns."""
    return load_manifest(
        manifest_path,
        data_root=data_root,
        verify_files_exist=verify_files_exist,
        require_group_columns=True,
    )


def write_group_manifest(records: Iterable[ManifestRecord], output_path: str | Path) -> Path:
    """Write a group manifest CSV ensuring video_id and group_id are populated."""
    normalized: list[ManifestRecord] = []
    for rec in records:
        video_id = rec.effective_video_id()
        group_id = rec.effective_group_id()
        normalized.append(
            ManifestRecord(
                path=rec.path,
                label=rec.label,
                label_name=rec.label_name,
                identity_id=rec.identity_id,
                target_identity_id=rec.target_identity_id,
                dataset=rec.dataset,
                manipulation=rec.manipulation,
                compression=rec.compression,
                source=rec.source,
                license=rec.license,
                video_id=video_id,
                group_id=group_id,
                spectral_path=rec.spectral_path,
                frame_index=rec.frame_index,
            )
        )
    return write_manifest(normalized, output_path)
