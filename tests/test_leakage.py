"""Phase 2 identity-disjoint split and data-leakage tests."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest

import config
from tests.fixtures.dummy import create_dummy_dataset
from datasets.ingest import ManifestRecord, load_group_manifest, load_manifest, write_group_manifest
from datasets.pipelines import FFPP_MANIPULATIONS, build_celeb_df_v2_manifest, build_ffpp_c23_manifest
from datasets.splits import (
    MIN_VIDEOS_PER_CLASS,
    SMALL_MIN_VIDEOS_PER_CLASS,
    class_ratio_report,
    main as splits_main,
    read_split_csv,
    split_by_identity,
    validate_min_videos_per_class,
    verify_no_frame_hash_duplicates,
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

    def test_ffpp_c23_manifest_requires_all_four_manipulations_and_originals(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            orig_dir = root / "original_sequences" / "youtube" / "c23" / "videos"
            orig_dir.mkdir(parents=True)
            (orig_dir / "000.mp4").write_bytes(b"v")
            (orig_dir / "001.mp4").write_bytes(b"v")

            for manip in FFPP_MANIPULATIONS:
                m_dir = root / "manipulated_sequences" / manip / "c23" / "videos"
                m_dir.mkdir(parents=True)
                (m_dir / "000_001.mp4").write_bytes(b"v")

            records = build_ffpp_c23_manifest(root, require_all_manipulations=True)
            self.assertEqual(len(records), 6)
            manips_found = {rec.manipulation for rec in records}
            self.assertEqual(manips_found, {"original", *FFPP_MANIPULATIONS})

            nt_file = root / "manipulated_sequences" / "NeuralTextures" / "c23" / "videos" / "000_001.mp4"
            nt_file.unlink()
            with self.assertRaises(ValueError):
                build_ffpp_c23_manifest(root, require_all_manipulations=True)

    def test_celeb_df_v2_manifest_identity_coupling(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for sub, fname in (
                ("Celeb-real", "id0_0000.mp4"),
                ("YouTube-real", "00000.mp4"),
                ("Celeb-synthesis", "id0_id1_0000.mp4"),
            ):
                d = root / sub
                d.mkdir(parents=True)
                (d / fname).write_bytes(b"v")

            records = build_celeb_df_v2_manifest(root)
            self.assertEqual(len(records), 3)
            synth = [r for r in records if r.label == 1][0]
            self.assertEqual(synth.identity_id, "celeb_id0")
            self.assertEqual(synth.target_identity_id, "celeb_id1")
            self.assertEqual(synth.group_id, "celeb_pair_id0_id1")

    def test_group_manifest_zero_overlap_and_minimum_100_videos_per_class(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            records: list[ManifestRecord] = []
            for pair_idx in range(1100):
                src = f"id_{pair_idx * 2:04d}"
                tgt = f"id_{pair_idx * 2 + 1:04d}"
                grp = f"grp_{pair_idx:04d}"
                records.append(
                    ManifestRecord(
                        path=f"real_{pair_idx:04d}.mp4",
                        label=0,
                        label_name="real",
                        identity_id=src,
                        target_identity_id="",
                        dataset="FF++_c23",
                        manipulation="original",
                        compression="c23",
                        source="test",
                        license="research",
                        video_id=f"vid_real_{pair_idx:04d}",
                        group_id=grp,
                    )
                )
                records.append(
                    ManifestRecord(
                        path=f"fake_{pair_idx:04d}.mp4",
                        label=1,
                        label_name="fake",
                        identity_id=src,
                        target_identity_id=tgt,
                        dataset="FF++_c23",
                        manipulation="Deepfakes",
                        compression="c23",
                        source="test",
                        license="research",
                        video_id=f"vid_fake_{pair_idx:04d}",
                        group_id=grp,
                    )
                )

            manifest_path = tmp_path / "group_manifest.csv"
            write_group_manifest(records, manifest_path)
            loaded = load_group_manifest(manifest_path)
            splits = split_by_identity(
                loaded,
                seed=42,
                min_videos_per_class=MIN_VIDEOS_PER_CLASS,
            )
            verify_no_identity_leakage(splits)
            report = validate_min_videos_per_class(splits, min_videos_per_class=MIN_VIDEOS_PER_CLASS)
            for split_name in ("train", "val", "test"):
                self.assertGreaterEqual(report[split_name]["videos_real"], 100)
                self.assertGreaterEqual(report[split_name]["videos_fake"], 100)

    def test_fails_loudly_when_any_split_has_fewer_than_100_videos_per_class(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root, manifest_path = create_dummy_dataset(tmp, num_identities=12, seed=42)
            records = load_manifest(manifest_path, data_root=root)
            with self.assertRaises(ValueError):
                split_by_identity(records, seed=42, min_videos_per_class=100)

    def test_verify_no_identity_leakage_detects_group_and_identity_overlap(self) -> None:
        rec_a = ManifestRecord(
            path="a.png",
            label=0,
            label_name="real",
            identity_id="id_1",
            target_identity_id="",
            dataset="FF++_c23",
            manipulation="original",
            compression="c23",
            source="test",
            license="research",
            video_id="vid_1",
            group_id="grp_shared",
        )
        rec_b = ManifestRecord(
            path="b.png",
            label=1,
            label_name="fake",
            identity_id="id_2",
            target_identity_id="",
            dataset="FF++_c23",
            manipulation="Deepfakes",
            compression="c23",
            source="test",
            license="research",
            video_id="vid_2",
            group_id="grp_shared",
        )
        with self.assertRaises(AssertionError):
            verify_no_identity_leakage({"train": [rec_a], "val": [rec_b], "test": []})

    def test_video_id_and_sha256_frame_duplicate_leakage_assertions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            frame_a = tmp_path / "frame_a.png"
            frame_b = tmp_path / "frame_b.png"
            identical_bytes = b"identical-frame-payload"
            frame_a.write_bytes(identical_bytes)
            frame_b.write_bytes(identical_bytes)

            rec_a = ManifestRecord(
                path=str(frame_a),
                label=0,
                label_name="real",
                identity_id="id_10",
                target_identity_id="",
                dataset="FF++_c23",
                manipulation="original",
                compression="c23",
                source="FaceForensics++",
                license="FF++_research",
                video_id="vid_10",
                group_id="grp_10",
            )
            rec_b = ManifestRecord(
                path=str(frame_b),
                label=1,
                label_name="fake",
                identity_id="id_20",
                target_identity_id="",
                dataset="FF++_c23",
                manipulation="Deepfakes",
                compression="c23",
                source="FaceForensics++",
                license="FF++_research",
                video_id="vid_20",
                group_id="grp_20",
            )
            with self.assertRaises(AssertionError):
                verify_no_frame_hash_duplicates({"train": [rec_a], "val": [rec_b], "test": []})
            with self.assertRaises(AssertionError):
                verify_no_identity_leakage(
                    {"train": [rec_a], "val": [rec_b], "test": []},
                    check_frame_hashes=True,
                )

            rec_dup_vid = ManifestRecord(
                path=str(tmp_path / "missing_other.png"),
                label=1,
                label_name="fake",
                identity_id="id_30",
                target_identity_id="",
                dataset="FF++_c23",
                manipulation="Deepfakes",
                compression="c23",
                source="FaceForensics++",
                license="FF++_research",
                video_id="vid_10",
                group_id="grp_30",
            )
            with self.assertRaises(AssertionError):
                verify_no_identity_leakage({"train": [rec_a], "val": [rec_dup_vid], "test": []})

    def test_small_flag_and_dataset_json_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            records: list[ManifestRecord] = []
            for pair_idx in range(250):
                src = f"s_id_{pair_idx * 2:04d}"
                tgt = f"s_id_{pair_idx * 2 + 1:04d}"
                grp = f"s_grp_{pair_idx:04d}"
                for frame_idx in range(2):
                    records.append(
                        ManifestRecord(
                            path=f"real_{pair_idx:04d}_f{frame_idx}.png",
                            label=0,
                            label_name="real",
                            identity_id=src,
                            target_identity_id="",
                            dataset="FF++_c23",
                            manipulation="original",
                            compression="c23",
                            source="FaceForensics++",
                            license="FF++_research",
                            video_id=f"s_real_{pair_idx:04d}",
                            group_id=grp,
                            frame_index=frame_idx,
                        )
                    )
                    records.append(
                        ManifestRecord(
                            path=f"fake_{pair_idx:04d}_f{frame_idx}.png",
                            label=1,
                            label_name="fake",
                            identity_id=src,
                            target_identity_id=tgt,
                            dataset="FF++_c23",
                            manipulation="Deepfakes",
                            compression="c23",
                            source="FaceForensics++",
                            license="FF++_research",
                            video_id=f"s_fake_{pair_idx:04d}",
                            group_id=grp,
                            frame_index=frame_idx,
                        )
                    )

            manifest_path = tmp_path / "small_manifest.csv"
            write_group_manifest(records, manifest_path)
            out_dir = tmp_path / "splits"

            with self.assertRaises(ValueError):
                splits_main(["--manifest", str(manifest_path), "--out-dir", str(out_dir)])

            rc = splits_main(["--manifest", str(manifest_path), "--out-dir", str(out_dir), "--small"])
            self.assertEqual(rc, 0)

            ds_split_json = out_dir / "ffpp_c23_split.json"
            ds_summary_json = out_dir / "ffpp_c23_summary.json"
            self.assertTrue(ds_split_json.is_file())
            self.assertTrue(ds_summary_json.is_file())

            summary_data = json.loads(ds_summary_json.read_text(encoding="utf-8"))
            self.assertTrue(summary_data["small"])
            self.assertEqual(summary_data["dataset"], "ffpp_c23")
            for split_name in ("train", "val", "test"):
                st = summary_data["splits"][split_name]
                self.assertGreaterEqual(st["real"], SMALL_MIN_VIDEOS_PER_CLASS)
                self.assertGreaterEqual(st["fake"], SMALL_MIN_VIDEOS_PER_CLASS)
                self.assertEqual(st["frames"], st["videos"] * 2)
                self.assertGreater(st["identities"], 0)


if __name__ == "__main__":
    unittest.main()
