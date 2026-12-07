"""Gate 1 data sanity report: 6x8 split/class grids, channel stats, FFT energy check, and DataLoader audit."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import logging
from pathlib import Path
import random
import sys
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageOps
import torch
from torch.utils.data import DataLoader

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import config
from datasets.ingest import ManifestRecord, load_manifest
from datasets.splits import verify_no_identity_leakage
from frequency.fft import fft_channel
from training.dataset_loader import DeepfakeDataset, _resolve_media_path

logger = logging.getLogger("scripts.data_sanity")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


def _save_grid_image(
    records: Sequence[ManifestRecord],
    out_path: Path,
    *,
    data_root: Path,
    seed: int,
    rows: int = 6,
    cols: int = 8,
    tile_size: int = 96,
) -> Path:
    max_tiles = rows * cols
    rng = random.Random(seed)
    pool = list(records)
    if len(pool) > max_tiles:
        sampled = rng.sample(pool, max_tiles)
    else:
        sampled = pool

    header_h = 26
    canvas_w = cols * tile_size
    canvas_h = header_h + rows * tile_size
    canvas = Image.new("RGB", (canvas_w, canvas_h), (245, 246, 248))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (8, 6),
        f"{out_path.stem} (showing {len(sampled)} of {len(pool)} frames)",
        fill=(20, 24, 32),
    )

    for idx, rec in enumerate(sampled):
        r = idx // cols
        c = idx % cols
        x0 = c * tile_size
        y0 = header_h + r * tile_size
        img_path = _resolve_media_path(rec.path, data_root)
        with Image.open(img_path) as src:
            tile = ImageOps.exif_transpose(src).convert("RGB").resize(
                (tile_size - 2, tile_size - 2),
                Image.Resampling.BILINEAR,
            )
            canvas.paste(tile, (x0 + 1, y0 + 1))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")
    return out_path


def _compute_channel_and_fft_stats(
    records_by_split: Mapping[str, Sequence[ManifestRecord]],
    *,
    data_root: Path,
    fft_min_frames_for_flag: int = 200,
) -> dict[str, Any]:
    sum_rgb = {0: np.zeros(3, dtype=np.float64), 1: np.zeros(3, dtype=np.float64)}
    sq_rgb = {0: np.zeros(3, dtype=np.float64), 1: np.zeros(3, dtype=np.float64)}
    pixel_counts = {0: 0, 1: 0}
    fft_energy_sum = {0: 0.0, 1: 0.0}
    fft_mean_sum = {0: 0.0, 1: 0.0}
    frame_counts = {0: 0, 1: 0}

    for records in records_by_split.values():
        for rec in records:
            lbl = int(rec.label)
            img_path = _resolve_media_path(rec.path, data_root)
            with Image.open(img_path) as src:
                rgb_pil = ImageOps.exif_transpose(src).convert("RGB")
                arr = np.asarray(rgb_pil, dtype=np.float64) / 255.0

            h, w, _ = arr.shape
            sum_rgb[lbl] += arr.sum(axis=(0, 1))
            sq_rgb[lbl] += (arr ** 2).sum(axis=(0, 1))
            pixel_counts[lbl] += h * w
            frame_counts[lbl] += 1

            spec_arr: np.ndarray | None = None
            if rec.spectral_path:
                sp = _resolve_media_path(rec.spectral_path, data_root)
                if sp.is_file():
                    spec_arr = np.asarray(np.load(sp), dtype=np.float64)
            if spec_arr is None:
                spec_arr = np.asarray(fft_channel(rgb_pil), dtype=np.float64)

            fft_mean_sum[lbl] += float(spec_arr.mean())
            fft_energy_sum[lbl] += float((spec_arr ** 2).mean())

    class_stats: dict[str, Any] = {}
    for lbl, name in ((0, "real"), (1, "fake")):
        px = pixel_counts[lbl]
        fc = frame_counts[lbl]
        if px > 0 and fc > 0:
            mean = sum_rgb[lbl] / px
            var = np.maximum(0.0, (sq_rgb[lbl] / px) - (mean ** 2))
            std = np.sqrt(var)
            mean_list = [round(float(x), 6) for x in mean]
            std_list = [round(float(x), 6) for x in std]
            mean_fft = round(fft_mean_sum[lbl] / fc, 6)
            energy_fft = round(fft_energy_sum[lbl] / fc, 6)
        else:
            mean_list = [0.0, 0.0, 0.0]
            std_list = [0.0, 0.0, 0.0]
            mean_fft = 0.0
            energy_fft = 0.0
        class_stats[name] = {
            "frames": fc,
            "pixel_mean_rgb": mean_list,
            "pixel_std_rgb": std_list,
            "fft_mean": mean_fft,
            "fft_mean_energy": energy_fft,
        }

    total_frames = frame_counts[0] + frame_counts[1]
    real_e4 = f"{class_stats['real']['fft_mean_energy']:.4f}"
    fake_e4 = f"{class_stats['fake']['fft_mean_energy']:.4f}"
    fft_identical_flag = (
        frame_counts[0] > 0
        and frame_counts[1] > 0
        and total_frames >= fft_min_frames_for_flag
        and real_e4 == fake_e4
    )

    return {
        "per_class": class_stats,
        "total_frames_inspected": total_frames,
        "real_fft_energy_4dec": real_e4,
        "fake_fft_energy_4dec": fake_e4,
        "fft_energy_identical_flag": fft_identical_flag,
    }


def _audit_train_dataloader_labels(
    train_records: Sequence[ManifestRecord],
    *,
    data_root: Path,
    batch_size: int = 16,
    use_fft: bool = True,
) -> dict[str, Any]:
    manifest_counts = Counter(int(rec.label) for rec in train_records)
    dataset = DeepfakeDataset(
        train_records,
        data_root=data_root,
        use_fft=use_fft,
        is_train=False,
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    seen_counts: Counter[int] = Counter()
    for _, labels, _ in loader:
        for lbl in labels.view(-1).tolist():
            seen_counts[int(lbl)] += 1

    manifest_real = int(manifest_counts.get(0, 0))
    manifest_fake = int(manifest_counts.get(1, 0))
    loader_real = int(seen_counts.get(0, 0))
    loader_fake = int(seen_counts.get(1, 0))
    matches = (manifest_real == loader_real) and (manifest_fake == loader_fake)

    return {
        "manifest_real": manifest_real,
        "manifest_fake": manifest_fake,
        "dataloader_real": loader_real,
        "dataloader_fake": loader_fake,
        "labels_match_manifest": matches,
    }


def run_data_sanity(
    *,
    splits_dir: Path = config.SPLITS_DIR,
    output_dir: Path = config.RESULTS_DIR / "data_sanity",
    data_root: Path = config.BASE_DIR,
    seed: int = config.SEED,
    batch_size: int = 16,
    fft_min_frames_for_flag: int = 200,
    allow_identical_fft: bool = False,
) -> dict[str, Any]:
    """Execute Gate 1 checks: leakage, 6x8 grids, channel/FFT stats, and DataLoader label verification."""
    splits: dict[str, list[ManifestRecord]] = {}
    for name in ("train", "val", "test"):
        csv_path = splits_dir / f"{name}.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(f"Missing split CSV for sanity audit: {csv_path}")
        splits[name] = load_manifest(csv_path, data_root=data_root, verify_files_exist=True)

    leakage_ok = True
    leakage_error = ""
    try:
        verify_no_identity_leakage(splits, data_root=data_root, check_frame_hashes=True)
    except AssertionError as exc:
        leakage_ok = False
        leakage_error = str(exc)

    grid_paths: dict[str, str] = {}
    label_distribution: dict[str, dict[str, Any]] = {}
    for idx, split_name in enumerate(("train", "val", "test")):
        recs = splits[split_name]
        real_recs = [r for r in recs if int(r.label) == 0]
        fake_recs = [r for r in recs if int(r.label) == 1]
        label_distribution[split_name] = {
            "total_frames": len(recs),
            "real_frames": len(real_recs),
            "fake_frames": len(fake_recs),
            "unique_videos": len({r.effective_video_id() for r in recs}),
            "unique_identities": len({ident for r in recs for ident in r.involved_identities()}),
        }
        if real_recs:
            g_real = _save_grid_image(
                real_recs,
                output_dir / f"{split_name}_real_grid.png",
                data_root=data_root,
                seed=seed + idx * 10 + 1,
            )
            grid_paths[f"{split_name}_real"] = str(g_real)
        if fake_recs:
            g_fake = _save_grid_image(
                fake_recs,
                output_dir / f"{split_name}_fake_grid.png",
                data_root=data_root,
                seed=seed + idx * 10 + 2,
            )
            grid_paths[f"{split_name}_fake"] = str(g_fake)

    channel_fft_stats = _compute_channel_and_fft_stats(
        splits,
        data_root=data_root,
        fft_min_frames_for_flag=fft_min_frames_for_flag,
    )
    dataloader_audit = _audit_train_dataloader_labels(
        splits["train"],
        data_root=data_root,
        batch_size=batch_size,
        use_fft=True,
    )

    gate_failures: list[str] = []
    if not leakage_ok:
        gate_failures.append(f"leakage_check_failed: {leakage_error}")
    if len(grid_paths) < 6:
        gate_failures.append(f"expected_6_grids_found_{len(grid_paths)}")
    if not dataloader_audit["labels_match_manifest"]:
        gate_failures.append("dataloader_labels_mismatch_manifest")
    if channel_fft_stats["fft_energy_identical_flag"] and not allow_identical_fft:
        gate_failures.append(
            "real_vs_fake_fft_energy_identical_to_4_decimals_"
            f"({channel_fft_stats['real_fft_energy_4dec']})"
        )

    gate_passed = len(gate_failures) == 0
    summary = {
        "gate": "GATE_1",
        "passed": gate_passed,
        "failures": gate_failures,
        "leakage_verified": leakage_ok,
        "label_distribution": label_distribution,
        "channel_and_fft_stats": channel_fft_stats,
        "dataloader_audit": dataloader_audit,
        "grids": grid_paths,
        "output_dir": str(output_dir),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "data_sanity_report.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    compact_summary = {
        "gate_passed": gate_passed,
        "class_counts_after_dataloader": {
            "real": dataloader_audit["dataloader_real"],
            "fake": dataloader_audit["dataloader_fake"],
            "labels_match_manifest": dataloader_audit["labels_match_manifest"],
        },
        "fft_energy_per_class": {
            "real": channel_fft_stats["per_class"]["real"]["fft_mean_energy"],
            "fake": channel_fft_stats["per_class"]["fake"]["fft_mean_energy"],
            "identical_4dec_flag": channel_fft_stats["fft_energy_identical_flag"],
        },
        "split_counts": label_distribution,
    }
    print("COMPACT_SANITY_JSON=" + json.dumps(compact_summary, separators=(",", ":")))
    if channel_fft_stats["fft_energy_identical_flag"]:
        logger.error(
            "FLAG: Real vs Fake mean FFT energy is identical to 4 decimals (%s == %s) across %d frames!",
            channel_fft_stats["real_fft_energy_4dec"],
            channel_fft_stats["fake_fft_energy_4dec"],
            channel_fft_stats["total_frames_inspected"],
        )

    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Gate 1 data sanity report and 6x8 grids.")
    parser.add_argument("--splits-dir", type=Path, default=config.SPLITS_DIR)
    parser.add_argument("--output-dir", type=Path, default=config.RESULTS_DIR / "data_sanity")
    parser.add_argument("--data-root", type=Path, default=config.BASE_DIR)
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--fft-min-frames", type=int, default=200)
    parser.add_argument("--allow-identical-fft", action="store_true")
    args = parser.parse_args(argv)

    summary = run_data_sanity(
        splits_dir=args.splits_dir,
        output_dir=args.output_dir,
        data_root=args.data_root,
        seed=args.seed,
        batch_size=args.batch_size,
        fft_min_frames_for_flag=args.fft_min_frames,
        allow_identical_fft=args.allow_identical_fft,
    )
    return 0 if summary["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
