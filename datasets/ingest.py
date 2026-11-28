"""Dataset manifest ingestion utilities.

Provides a CSV loader/writer that validates required columns and returns a list
of ``ManifestRecord`` objects.  The expected columns are:

* ``path`` – relative path to the media file
* ``label`` – integer class label (``0`` for real, ``1`` for fake)
* ``label_name`` – human-readable label name
* ``identity_id`` – source identity identifier
* ``target_identity_id`` – optional target identity identifier (empty for real)
* ``dataset`` – dataset name
* ``manipulation`` – manipulation type (e.g. ``original`` or ``Deepfakes``)
* ``compression`` – compression level string
* ``source`` – provenance source string
* ``license`` – license string

The loader is lightweight and performs no network I/O.  It can optionally
verify that the referenced files exist on disk.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List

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

# Stable column order used for CSV writing (sorted for reproducibility).
_COLUMN_ORDER = sorted(REQUIRED_COLUMNS)


@dataclass(frozen=True)
class ManifestRecord:
    """A single row of the dataset manifest.

    ``involved_identities`` returns the set of identity identifiers that this
    record should be treated as belonging to -- the source ``identity_id`` and,
    if present, the ``target_identity_id`` (used for FF++ paired fakes).
    """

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

    def involved_identities(self) -> set[str]:
        ids = {self.identity_id}
        if self.target_identity_id:
            ids.add(self.target_identity_id)
        return ids


def load_manifest(
    manifest_path: str | Path,
    *,
    data_root: str | Path | None = None,
    verify_files_exist: bool = False,
) -> List[ManifestRecord]:
    """Load a CSV manifest and return a list of ``ManifestRecord`` objects.

    Parameters
    ----------
    manifest_path
        Path to the CSV manifest file.
    data_root
        If provided and *verify_files_exist* is true, each ``path`` entry is
        resolved relative to *data_root* and existence is checked.
    verify_files_exist
        When true, ensure each referenced file exists on disk.

    Returns
    -------
    List[ManifestRecord]

    Raises
    ------
    FileNotFoundError
        If *manifest_path* does not exist or a referenced file is missing.
    ValueError
        If required columns are missing or a label cannot be parsed.
    """
    manifest_path = Path(manifest_path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

    with manifest_path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        header = set(reader.fieldnames or [])
        missing = REQUIRED_COLUMNS - header
        if missing:
            raise ValueError(f"Manifest missing required columns: {missing}")

        records: List[ManifestRecord] = []
        for line_num, row in enumerate(reader, start=2):
            try:
                label_int = int(row["label"]) if row["label"] else 0
            except ValueError as exc:
                raise ValueError(f"Invalid label on line {line_num}: {exc}") from exc

            record = ManifestRecord(
                path=row["path"].strip(),
                label=label_int,
                label_name=row["label_name"].strip(),
                identity_id=row["identity_id"].strip(),
                target_identity_id=row["target_identity_id"].strip(),
                dataset=row["dataset"].strip(),
                manipulation=row["manipulation"].strip(),
                compression=row["compression"].strip(),
                source=row["source"].strip(),
                license=row["license"].strip(),
            )

            if verify_files_exist and data_root is not None:
                file_path = (Path(data_root) / record.path).resolve()
                if not file_path.is_file():
                    raise FileNotFoundError(
                        f"Manifest references missing file {record.path} "
                        f"(resolved {file_path})"
                    )

            records.append(record)

    return records


def write_manifest(records: Iterable[ManifestRecord], output_path: str | Path) -> Path:
    """Write an iterable of ``ManifestRecord`` objects to a CSV file.

    The output columns match ``REQUIRED_COLUMNS`` and are written in a stable
    sorted order for reproducibility.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=_COLUMN_ORDER)
        writer.writeheader()
        for rec in records:
            writer.writerow(
                {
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
            )
    return output_path
