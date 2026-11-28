"""Phase 2 identity-disjoint split and data-leakage tests."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest

import config
from datasets.dummy import create_dummy_dataset
from datasets.ingest import load_manifest
from datasets.splits import (
    class_ratio_report,
    read_split_csv,
    split_by_identity,
    verify_no_identity_leakage,
    write_splits,
)


class IdentityLeakageTests(unittest.TestCase):
    def test_dummy_dataset_zero_identity_overlap_and_ffpp_coupling(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root, manifest_path = create_dummy_dataset(tmp, num_identities=10, seed=42)
            records = load_manifest(manifest_path, data_root=root, verify_files_exist=True)
            splits = split_by_identity(records, seed=42)

            verify_no_identity_leakage(splits)
            for name in ("train", "val", "test"):
                self.assertGreater(len(splits[name]), 0, f"Split {name} should not be empty")

            # Verify every fake lands in the same split as BOTH its source and target identity.
            id_to_split: dict[str, str] = {}
            for split_name, recs in splits.items():
                for rec in recs:
                    for ident in rec.involved_identities():
                        if ident in id_to_split:
                            self.assertEqual(id_to_split[ident], split_name)
                        id_to_split[ident] = split_name

    def test_class_ratio_report_and_determinism_with_seed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            root, manifest_path = create_dummy_dataset(tmp_path / "data", num_identities=12, seed=7)
            records = load_manifest(manifest_path, data_root=root, verify_files_exist=True)

            splits_a = split_by_identity(records, seed=42)
            splits_b = split_by_identity(records, seed=42)
            self.assertEqual(
                {k: [r.path for r in v] for k, v in splits_a.items()},
                {k: [r.path for r in v] for k, v in splits_b.items()},
            )

            written = write_splits(splits_a, output_dir=tmp_path / "splits")
            self.assertTrue(written["train"].is_file())
            self.assertTrue(written["val"].is_file())
            self.assertTrue(written["test"].is_file())
            self.assertTrue(written["summary"].is_file())

            reloaded = {k: read_split_csv(written[k]) for k in ("train", "val", "test")}
            verify_no_identity_leakage(reloaded)

            report = class_ratio_report(reloaded)
            total = sum(item["total"] for item in report.values())
            self.assertEqual(total, len(records))
            for split_stats in report.values():
                self.assertEqual(split_stats["total"], split_stats["real"] + split_stats["fake"])
                self.assertGreaterEqual(split_stats["fake_ratio"], 0.0)
                self.assertLessEqual(split_stats["fake_ratio"], 1.0)

    def test_real_manifest_zero_leakage_if_present(self) -> None:
        env_manifest = os.getenv("DEEPTRACE_MANIFEST_PATH")
        candidates = [Path(env_manifest)] if env_manifest else []
        if config.MANIFESTS_DIR.is_dir():
            candidates.extend(sorted(config.MANIFESTS_DIR.glob("*.csv")))

        existing = [p for p in candidates if p.is_file()]
        if not existing:
            self.skipTest("No user-placed real manifest in data/manifests/ or DEEPTRACE_MANIFEST_PATH")

        for manifest_path in existing:
            records = load_manifest(manifest_path)
            splits = split_by_identity(records, seed=config.SEED)
            verify_no_identity_leakage(splits)


if __name__ == "__main__":
    unittest.main()
