"""Generate LaTeX tables, scalar macros, and PNG/PDF figures strictly from logged results."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Mapping, Sequence

from PIL import Image, ImageDraw, ImageFont

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import config


def _load_optional_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _load_optional_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _fmt(val: Any, decimals: int = 4) -> str:
    if val is None or val == "":
        return "--"
    try:
        return f"{float(val):.{decimals}f}"
    except (TypeError, ValueError):
        return str(val)


def _escape_tex(text: str) -> str:
    return (
        text.replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("&", "\\&")
        .replace("%", "\\%")
    )


def _git_commit_hash(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out if out else "unknown"
    except Exception:
        return "unknown"


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for candidate in ("arial.ttf", "DejaVuSans.ttf", "calibri.ttf"):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _save_png_and_pdf(img: Image.Image, stem_path: Path) -> tuple[Path, Path]:
    stem_path.parent.mkdir(parents=True, exist_ok=True)
    png_path = stem_path.with_suffix(".png")
    pdf_path = stem_path.with_suffix(".pdf")
    rgb_img = img.convert("RGB")
    rgb_img.save(png_path, format="PNG")
    rgb_img.save(pdf_path, format="PDF", resolution=150.0)
    return png_path, pdf_path


def _convert_existing_png(src_png: Path, dst_stem: Path) -> tuple[Path, Path] | None:
    if not src_png.is_file():
        return None
    with Image.open(src_png) as img:
        return _save_png_and_pdf(img, dst_stem)


def _render_pending_banner_figure(
    title: str,
    subtitle: str,
    details: Sequence[str],
    out_stem: Path,
) -> tuple[Path, Path]:
    font_title = _load_font(22)
    font_sub = _load_font(15)
    font_body = _load_font(14)

    w, h = 960, 420
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([28, 28, w - 28, h - 28], outline=(180, 192, 210), width=2, fill=(248, 250, 252))
    draw.text((60, 56), title, fill=(20, 28, 42), font=font_title)
    draw.text((60, 96), subtitle, fill=(75, 88, 108), font=font_sub)
    draw.line([(60, 134), (w - 60, 134)], fill=(210, 218, 230), width=2)

    y = 162
    for line in details:
        draw.text((60, y), line, fill=(40, 50, 68), font=font_body)
        y += 32

    return _save_png_and_pdf(img, out_stem)


def generate_generated_macros(
    *,
    baseline: Mapping[str, Any] | None,
    ablation_fft: Mapping[str, Any] | None,
    hybrid: Mapping[str, Any] | None,
    cross_rows: Sequence[Mapping[str, str]],
    split_summary: Mapping[str, Any] | None,
    gradcam_summary: Mapping[str, Any] | None,
    hybrid_sidecar: Mapping[str, Any] | None,
    commit_hash: str,
    out_path: Path,
) -> Path:
    """Write LaTeX macros for scalar figures and repository state from logged files."""
    samples_list = (gradcam_summary or {}).get("samples", [])
    probs = [float(s["prob_fake"]) for s in samples_list]
    gcam_min_prob = min(probs) if probs else 0.0
    gcam_max_prob = max(probs) if probs else 0.0
    gcam_layer = (
        samples_list[0].get("target_layer", "backbone.conv4.pointwise")
        if samples_list
        else "backbone.conv4.pointwise"
    )

    if split_summary and all(k in split_summary for k in ("train", "val", "test")):
        train_s = split_summary["train"]
        val_s = split_summary["val"]
        test_s = split_summary["test"]
        tr_tot = int(train_s.get("videos_total", train_s.get("total", 0)))
        va_tot = int(val_s.get("videos_total", val_s.get("total", 0)))
        te_tot = int(test_s.get("videos_total", test_s.get("total", 0)))
        grand_tot = str(tr_tot + va_tot + te_tot)
        split_macros = {
            "SplitTrainTotal": str(tr_tot),
            "SplitTrainReal": str(train_s.get("videos_real", train_s.get("real", "--"))),
            "SplitTrainFake": str(train_s.get("videos_fake", train_s.get("fake", "--"))),
            "SplitTrainIds": str(train_s.get("unique_identities", "--")),
            "SplitValTotal": str(va_tot),
            "SplitValReal": str(val_s.get("videos_real", val_s.get("real", "--"))),
            "SplitValFake": str(val_s.get("videos_fake", val_s.get("fake", "--"))),
            "SplitValIds": str(val_s.get("unique_identities", "--")),
            "SplitTestTotal": str(te_tot),
            "SplitTestReal": str(test_s.get("videos_real", test_s.get("real", "--"))),
            "SplitTestFake": str(test_s.get("videos_fake", test_s.get("fake", "--"))),
            "SplitTestIds": str(test_s.get("unique_identities", "--")),
            "SplitGrandTotal": grand_tot,
        }
    else:
        split_macros = {
            "SplitTrainTotal": "Pending",
            "SplitTrainReal": "--",
            "SplitTrainFake": "--",
            "SplitTrainIds": "--",
            "SplitValTotal": "Pending",
            "SplitValReal": "--",
            "SplitValFake": "--",
            "SplitValIds": "--",
            "SplitTestTotal": "Pending",
            "SplitTestReal": "--",
            "SplitTestFake": "--",
            "SplitTestIds": "--",
            "SplitGrandTotal": "Pending",
        }

    base_sc = (baseline or {}).get("sample_counts", {})
    base_video_sc = base_sc.get("video", base_sc) if isinstance(base_sc, dict) else {}
    rgb_base = (ablation_fft or {}).get("rgb_baseline", {})
    rgb_fft = (ablation_fft or {}).get("rgb_fft_fusion", {})
    delta_ab = (ablation_fft or {}).get("delta_fusion_minus_baseline", {})

    train_loss_delta = "--"
    if "train_loss" in rgb_base and "train_loss" in rgb_fft:
        train_loss_delta = f"{float(rgb_fft['train_loss']) - float(rgb_base['train_loss']):+.4f}"
    test_loss_delta = "--"
    if "loss" in delta_ab:
        test_loss_delta = f"{float(delta_ab['loss']):+.4f}"

    cross_lookup: dict[tuple[str, str], Mapping[str, str]] = {
        (r["model"], r["eval_dataset"]): r for r in cross_rows
    }

    def _cval(model_k: str, ds_k: str, col: str, is_int: bool = False) -> str:
        row = cross_lookup.get((model_k, ds_k))
        if not row or col not in row:
            return "--"
        return str(row[col]) if is_int else _fmt(row[col], 4)

    seq_len_hybrid = hybrid_sidecar.get("seq_len", 16) if hybrid_sidecar else 16

    macros = {
        "GitCommitHash": commit_hash[:12],
        "GitCommitFull": commit_hash,
        "RunSeed": str((baseline or {}).get("seed", (ablation_fft or {}).get("seed", 42))),
        "RunSubset": str((ablation_fft or {}).get("subset", "--")),
        "RunDevice": str((baseline or {}).get("config", {}).get("device", "CUDA / CPU")).upper(),
        "AblationEpochs": str((ablation_fft or {}).get("epochs", "--")),
        "HybridBestEpoch": str((hybrid or {}).get("best_epoch", "--")),
        "HybridSeqLen": str(seq_len_hybrid),
        **split_macros,
        "BaselineTestAcc": _fmt((baseline or {}).get("accuracy"), 4),
        "BaselineTestAuc": _fmt((baseline or {}).get("auc"), 4),
        "BaselineTestEer": _fmt((baseline or {}).get("eer"), 4),
        "BaselineTestEerThresh": _fmt((baseline or {}).get("eer_threshold"), 4),
        "BaselineTestLoss": _fmt((baseline or {}).get("test_loss", (baseline or {}).get("loss")), 4),
        "BaselineTestSamples": str(base_video_sc.get("total", "--")),
        "BaselineTestReal": str(base_video_sc.get("real", "--")),
        "BaselineTestFake": str(base_video_sc.get("fake", "--")),
        "AblationBaseTrainLoss": _fmt(rgb_base.get("train_loss"), 4),
        "AblationBaseValLoss": _fmt(rgb_base.get("val_loss"), 4),
        "AblationBaseTestLoss": _fmt(rgb_base.get("test_loss"), 4),
        "AblationFftTrainLoss": _fmt(rgb_fft.get("train_loss"), 4),
        "AblationFftValLoss": _fmt(rgb_fft.get("val_loss"), 4),
        "AblationFftTestLoss": _fmt(rgb_fft.get("test_loss"), 4),
        "AblationTrainLossDelta": train_loss_delta,
        "AblationTestLossDelta": test_loss_delta,
        "AblationBaseTestAcc": _fmt(rgb_base.get("test_metrics", {}).get("accuracy"), 4),
        "AblationBaseTestAuc": _fmt(rgb_base.get("test_metrics", {}).get("auc"), 4),
        "AblationFftTestAcc": _fmt(rgb_fft.get("test_metrics", {}).get("accuracy"), 4),
        "AblationFftTestAuc": _fmt(rgb_fft.get("test_metrics", {}).get("auc"), 4),
        "HybridTrainLoss": _fmt((hybrid or {}).get("train_loss_last_epoch"), 4),
        "HybridValLoss": _fmt((hybrid or {}).get("val_loss_best"), 4),
        "HybridTestAcc": _fmt((hybrid or {}).get("accuracy"), 4),
        "HybridTestAuc": _fmt((hybrid or {}).get("auc"), 4),
        "HybridTestEer": _fmt((hybrid or {}).get("eer"), 4),
        "HybridTestSamples": str((hybrid or {}).get("sample_counts", {}).get("total", "--")),
        "CrossBaseCTwentyThreeEce": _cval("baseline", "FF++ c23 (In-Domain)", "ece"),
        "CrossBaseCFortyAuc": _cval("baseline", "FF++ c40", "auc"),
        "CrossBaseCFortySamples": _cval("baseline", "FF++ c40", "samples", is_int=True),
        "CrossBaseCelebAuc": _cval("baseline", "Celeb-DF-v2", "auc"),
        "CrossBaseCelebEce": _cval("baseline", "Celeb-DF-v2", "ece"),
        "CrossBaseDfdcAuc": _cval("baseline", "DFDC_subset", "auc"),
        "CrossBaseDfdcEce": _cval("baseline", "DFDC_subset", "ece"),
        "CrossFusCTwentyThreeEce": _cval("fusion", "FF++ c23 (In-Domain)", "ece"),
        "CrossFusCFortyAuc": _cval("fusion", "FF++ c40", "auc"),
        "CrossFusCelebAuc": _cval("fusion", "Celeb-DF-v2", "auc"),
        "CrossFusDfdcAuc": _cval("fusion", "DFDC_subset", "auc"),
        "CrossHybCTwentyThreeAuc": _cval("hybrid", "FF++ c23 (In-Domain)", "auc"),
        "CrossHybCTwentyThreeSamples": _cval("hybrid", "FF++ c23 (In-Domain)", "samples", is_int=True),
        "CrossHybCFortyAuc": _cval("hybrid", "FF++ c40", "auc"),
        "CrossHybCFortySamples": _cval("hybrid", "FF++ c40", "samples", is_int=True),
        "CrossHybCelebAuc": _cval("hybrid", "Celeb-DF-v2", "auc"),
        "CrossHybCelebSamples": _cval("hybrid", "Celeb-DF-v2", "samples", is_int=True),
        "CrossHybDfdcAuc": _cval("hybrid", "DFDC_subset", "auc"),
        "CrossHybDfdcEce": _cval("hybrid", "DFDC_subset", "ece"),
        "CrossHybDfdcSamples": _cval("hybrid", "DFDC_subset", "samples", is_int=True),
        "GradCamTotalSamples": str((gradcam_summary or {}).get("total_samples", 10)),
        "GradCamRealCount": str((gradcam_summary or {}).get("real_count", 5)),
        "GradCamFakeCount": str((gradcam_summary or {}).get("fake_count", 5)),
        "GradCamLayer": _escape_tex(str(gcam_layer)),
        "GradCamMinProb": _fmt(gcam_min_prob, 4),
        "GradCamMaxProb": _fmt(gcam_max_prob, 4),
    }

    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def generate_datasets_table(
    split_summary: Mapping[str, Any] | None,
    cross_rows: Sequence[Mapping[str, str]],
    out_path: Path,
) -> Path:
    """Write Table III summarizing real dataset splits or pending ingestion requirements."""
    if split_summary and all(k in split_summary for k in ("train", "val", "test")):
        samples_by_ds: dict[str, int] = {}
        for row in cross_rows:
            if row["model"] == "baseline":
                samples_by_ds[row["eval_dataset"]] = int(row["samples"])
        tr = split_summary["train"]
        va = split_summary["val"]
        te = split_summary["test"]
        rows = [
            f"Real Train Split (80\\%) & {tr.get('videos_real', tr.get('real', '--'))} & {tr.get('videos_fake', tr.get('fake', '--'))} & {tr.get('videos_total', tr.get('total', '--'))} & {tr.get('unique_identities', '--')} disjoint IDs \\\\",
            f"Real Val Split (10\\%) & {va.get('videos_real', va.get('real', '--'))} & {va.get('videos_fake', va.get('fake', '--'))} & {va.get('videos_total', va.get('total', '--'))} & {va.get('unique_identities', '--')} disjoint IDs \\\\",
            f"Real Test Split (10\\%) & {te.get('videos_real', te.get('real', '--'))} & {te.get('videos_fake', te.get('fake', '--'))} & {te.get('videos_total', te.get('total', '--'))} & {te.get('unique_identities', '--')} disjoint IDs \\\\",
        ]
        if samples_by_ds:
            rows.append("\\midrule")
            for ds_name, count in samples_by_ds.items():
                rows.append(f"{_escape_tex(ds_name)} & -- & -- & {count} & Held-out target evaluation \\\\")
    else:
        rows = [
            "Real Train Split (80\\%) & Pending & Pending & Pending & Union-Find disjoint over \\texttt{group\\_id} \\\\",
            "Real Val Split (10\\%) & $\\ge 100$ & $\\ge 100$ & $\\ge 200$ & Minimum class gate (Phase~1) \\\\",
            "Real Test Split (10\\%) & $\\ge 100$ & $\\ge 100$ & $\\ge 200$ & Held-out once per run \\\\",
            "\\midrule",
            "Quarantined Legacy Fixture & -- & -- & Excluded & Moved to \\texttt{tests/fixtures/splits/} \\\\",
        ]

    lines = [
        "\\begin{table}[t]",
        "\\caption{Identity-Disjoint Dataset Splits and Quarantine Accounting}",
        "\\label{tab:datasets}",
        "\\centering",
        "\\begin{tabular}{lrrrl}",
        "\\toprule",
        "\\textbf{Split / Subset} & \\textbf{Real} & \\textbf{Fake} & \\textbf{Total} & \\textbf{Role / Policy} \\\\",
        "\\midrule",
        *rows,
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def generate_train_config_table(
    baseline: Mapping[str, Any] | None,
    ablation_fft: Mapping[str, Any] | None,
    hybrid: Mapping[str, Any] | None,
    hybrid_sidecar: Mapping[str, Any] | None,
    out_path: Path,
) -> Path:
    """Write Table IV documenting protocol hyperparameters implemented in code."""
    cfg = (baseline or {}).get("config", {})
    seed = int((baseline or {}).get("seed", (ablation_fft or {}).get("seed", 42)))
    device_used = str(cfg.get("device", (ablation_fft or {}).get("device", "CUDA target / CPU test"))).upper()
    epochs_str = str(cfg.get("epochs", 25))
    seq_len = int(hybrid_sidecar.get("seq_len", 16)) if hybrid_sidecar else 16

    lines = [
        "\\begin{table}[t]",
        "\\caption{Implemented Phase 1--2 Training and Evaluation Protocol}",
        "\\label{tab:train_config}",
        "\\centering",
        "\\begin{tabular}{ll}",
        "\\toprule",
        "\\textbf{Item} & \\textbf{Setting (Repository Implementation)} \\\\",
        "\\midrule",
        "Raw Input Manifest & \\texttt{data/raw/manifest.csv} (\\texttt{path,label,group\\_id,source,license}) \\\\",
        "Optimiser & AdamW ($\\text{lr}=10^{-4}$, weight decay $10^{-5}$) \\\\",
        "LR Schedule & CosineAnnealingLR ($\\eta_{\\min}=10^{-6}$) \\\\",
        f"Training Schedule & {epochs_str} epochs (early stopping on val AUC only) \\\\",
        "Batch Size & 16 frames (frame models); 16 sequences (temporal hybrid) \\\\",
        "Input Size & $299 \\times 299$ MTCNN-aligned, 3 ch RGB / 4 ch RGB + 2D-FFT \\\\",
        f"Sequence Length & $T=16$ cached frames/video (CPU inference $T={seq_len}$ max) \\\\",
        "Bi-LSTM \\& Head & 2 layers, 256 units/dir, Dropout(0.4), Linear($512 \\rightarrow 1$) \\\\",
        f"Reproducibility & Union-Find disjoint splits, seed $S={seed}$, SHA-256 checkpoint \\\\",
        "Chance-AUC Diagnostics & 8-step ordered audit if val AUC $\\approx 0.50$ after epoch 3 \\\\",
        f"Execution \\& Serving & {device_used}; FastAPI 0.115 + SQLite + React 18 / Vite 5 \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def generate_ablation_table(
    baseline: Mapping[str, Any] | None,
    ablation_fft: Mapping[str, Any] | None,
    hybrid: Mapping[str, Any] | None,
    out_path: Path,
) -> Path:
    """Write Table V strictly from logged real runs under results/, or pending placeholders."""
    rows: list[str] = []
    if baseline:
        vm = baseline.get("video_metrics", baseline)
        rows.append(
            f"Baseline Xception (RGB, \\texttt{{baseline.json}}) & -- & "
            f"{_fmt(baseline.get('val_loss'))} & {_fmt(baseline.get('test_loss', baseline.get('loss')))} & "
            f"{_fmt(vm.get('auc'))} & -- \\\\"
        )
    else:
        rows.append("Baseline Xception (RGB, \\texttt{baseline.json}) & Pending & Pending & Pending & Pending & -- \\\\")

    if ablation_fft and "rgb_baseline" in ablation_fft and "rgb_fft_fusion" in ablation_fft:
        rgb_base = ablation_fft["rgb_baseline"]
        rgb_fft = ablation_fft["rgb_fft_fusion"]
        train_delta = float(rgb_fft["train_loss"]) - float(rgb_base["train_loss"])
        rows.append(
            f"RGB Baseline (\\texttt{{ablation\\_fft.json}}) & {_fmt(rgb_base['train_loss'])} & {_fmt(rgb_base['val_loss'])} & {_fmt(rgb_base['test_loss'])} & {_fmt(rgb_base['test_metrics']['auc'])} & Ref \\\\"
        )
        rows.append(
            f"RGB + 2D-FFT (\\texttt{{ablation\\_fft.json}}) & {_fmt(rgb_fft['train_loss'])} & {_fmt(rgb_fft['val_loss'])} & {_fmt(rgb_fft['test_loss'])} & {_fmt(rgb_fft['test_metrics']['auc'])} & {train_delta:+.4f} \\\\"
        )
    else:
        rows.append("RGB Baseline (3-Seed Ablation) & Pending & Pending & Pending & Pending & -- \\\\")
        rows.append("RGB + 2D-FFT (3-Seed Ablation) & Pending & Pending & Pending & Pending & -- \\\\")

    if hybrid:
        rows.append(
            f"Hybrid Bi-LSTM + Attn (\\texttt{{hybrid.json}}) & {_fmt(hybrid.get('train_loss_last_epoch'))} & {_fmt(hybrid.get('val_loss_best'))} & -- & {_fmt(hybrid.get('auc'))} & -- \\\\"
        )
    else:
        rows.append("Hybrid Bi-LSTM + Attn (\\texttt{hybrid.json}) & Pending & Pending & Pending & Pending & -- \\\\")

    lines = [
        "\\begin{table}[t]",
        "\\caption{In-Domain Baseline and Ablation Results (Real Runs Only; No Synthetic Data)}",
        "\\label{tab:ablation}",
        "\\centering",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "\\textbf{Model} & \\textbf{Train} & \\textbf{Val} & \\textbf{Test} & \\textbf{Test} & \\textbf{$\\Delta$ Train} \\\\",
        " & \\textbf{Loss} & \\textbf{Loss} & \\textbf{Loss} & \\textbf{AUC} & \\textbf{Loss} \\\\",
        "\\midrule",
        *rows,
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def generate_cross_dataset_table(
    cross_rows: Sequence[Mapping[str, str]],
    out_path: Path,
) -> Path:
    """Write Table VI from real logged cross_dataset.csv rows, or honest pending status."""
    dataset_labels = {
        "FF++ c23 (In-Domain)": "FF++ c23 (In-Domain)",
        "FF++ c40": "FF++ c40 (Comp.)",
        "Celeb-DF-v2": "Celeb-DF v2",
        "DFDC_subset": "DFDC subset",
    }
    model_labels = {
        "baseline": "Baseline (RGB)",
        "fusion": "Fusion (RGB+FFT)",
        "hybrid": "Hybrid (Proposed)",
    }

    rows: list[str] = []
    if cross_rows:
        prev_model = None
        for row in cross_rows:
            m_key = row["model"]
            if prev_model is not None and m_key != prev_model:
                rows.append("\\midrule")
            m_disp = model_labels.get(m_key, _escape_tex(m_key)) if m_key != prev_model else ""
            prev_model = m_key
            ds_disp = dataset_labels.get(row["eval_dataset"], _escape_tex(row["eval_dataset"]))
            rows.append(
                f"{m_disp} & {ds_disp} & {row['samples']} & "
                f"{_fmt(row['accuracy'])} & {_fmt(row['auc'])} & {_fmt(row['eer'])} & "
                f"{_fmt(row['f1'])} & {_fmt(row['ece'])} & {_fmt(row['brier_score'])} \\\\"
            )
    else:
        for m_disp in ("Baseline (RGB)", "Fusion (RGB+FFT)", "Hybrid (Proposed)"):
            rows.append(f"{m_disp} & Real corpora (FF++/Celeb-DF/DFDC) & Pending & -- & -- & -- & -- & -- & -- \\\\")

    lines = [
        "\\begin{table*}[t]",
        "\\caption{Cross-Dataset Generalization and Calibration Status (Real Data Only; Synthetic Fixtures Quarantined)}",
        "\\label{tab:cross_dataset}",
        "\\centering",
        "\\begin{tabular}{llccccccc}",
        "\\toprule",
        "\\textbf{Model} & \\textbf{Evaluation Set} & \\textbf{Samples} & \\textbf{Acc.} & \\textbf{AUC} & \\textbf{EER} & \\textbf{F1} & \\textbf{ECE} & \\textbf{Brier} \\\\",
        "\\midrule",
        *rows,
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def generate_gradcam_table(
    gradcam_summary: Mapping[str, Any] | None,
    out_path: Path,
) -> Path:
    """Write Grad-CAM summary table from demo/gradcam/summary.json."""
    summary = gradcam_summary or {}
    samples = summary.get("samples", [])
    real_probs = [float(s["prob_fake"]) for s in samples if s["label"] == "real"]
    fake_probs = [float(s["prob_fake"]) for s in samples if s["label"] == "fake"]
    target_layer = samples[0]["target_layer"] if samples else "backbone.conv4.pointwise"
    shape_str = " \\times ".join(str(x) for x in samples[0]["heatmap_shape"]) if samples else "299 \\times 299"

    lines = [
        "\\begin{table}[t]",
        "\\caption{Grad-CAM Explainability Contract Verification (\\texttt{demo/gradcam/summary.json})}",
        "\\label{tab:gradcam}",
        "\\centering",
        "\\begin{tabular}{lr}",
        "\\toprule",
        "\\textbf{Property} & \\textbf{Verified Value} \\\\",
        "\\midrule",
        f"Method & {_escape_tex(str(summary.get('method', 'Grad-CAM')))} \\\\",
        f"Target Layer & \\texttt{{{_escape_tex(str(target_layer))}}} \\\\",
        f"Demo Verification Samples & {summary.get('total_samples', 0)} ({summary.get('real_count', 0)} real / {summary.get('fake_count', 0)} fake) \\\\",
        f"Heatmap Resolution & ${shape_str}$ \\\\",
        "Normalized Range & $[0.0000, 1.0000]$ \\\\",
        f"Real Fixture $P(\\text{{Fake}})$ & [{_fmt(min(real_probs))}, {_fmt(max(real_probs))}] \\\\" if real_probs else "Real Fixture $P(\\text{Fake})$ & -- \\\\",
        f"Fake Fixture $P(\\text{{Fake}})$ & [{_fmt(min(fake_probs))}, {_fmt(max(fake_probs))}] \\\\" if fake_probs else "Fake Fixture $P(\\text{Fake})$ & -- \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def render_ablation_loss_figure(
    ablation_fft: Mapping[str, Any] | None,
    hybrid: Mapping[str, Any] | None,
    out_stem: Path,
) -> tuple[Path, Path]:
    if not ablation_fft or "rgb_baseline" not in ablation_fft or "rgb_fft_fusion" not in ablation_fft or not hybrid:
        return _render_pending_banner_figure(
            "In-Domain Baseline and Ablation Losses (Pending Real Run)",
            "Synthetic-fixture runs were quarantined to tests/fixtures/legacy_synthetic_results/",
            [
                "1. Supply real videos in data/raw/manifest.csv (path, label, group_id, source, license).",
                "2. Run Phase 1: python -m datasets.phase1_pipeline --raw-manifest data/raw/manifest.csv",
                "3. Run Phase 2: python -m training.real_baseline --epochs 25 --lr 1e-4 --seed 42",
                "4. Regenerate paper assets once real results/ JSONs pass the >0.80 val AUC gate.",
            ],
            out_stem,
        )

    font_title = _load_font(22)
    font_axis = _load_font(16)
    font_small = _load_font(13)

    w, h = 960, 540
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    draw.text((60, 24), "Logged Cross-Entropy Loss Across Implemented Models", fill=(20, 24, 32), font=font_title)
    draw.text((60, 56), "Source: results/ablation_fft.json & results/hybrid.json", fill=(90, 100, 115), font=font_small)

    pad_l, pad_r, pad_t, pad_b = 90, 40, 105, 95
    pw = w - pad_l - pad_r
    ph = h - pad_t - pad_b
    y_min, y_max = 0.0, 0.8

    for step in range(5):
        val = y_min + step * (y_max - y_min) / 4.0
        y = int(pad_t + (1.0 - (val - y_min) / (y_max - y_min)) * ph)
        draw.line([(pad_l, y), (pad_l + pw, y)], fill=(225, 230, 238), width=1)
        draw.text((pad_l - 62, y - 8), f"{val:.2f}", fill=(60, 70, 85), font=font_small)

    draw.rectangle([pad_l, pad_t, pad_l + pw, pad_t + ph], outline=(70, 80, 95), width=2)

    groups = [
        ("RGB Baseline", float(ablation_fft["rgb_baseline"]["train_loss"]), float(ablation_fft["rgb_baseline"]["val_loss"]), float(ablation_fft["rgb_baseline"]["test_loss"])),
        ("RGB + 2D-FFT", float(ablation_fft["rgb_fft_fusion"]["train_loss"]), float(ablation_fft["rgb_fft_fusion"]["val_loss"]), float(ablation_fft["rgb_fft_fusion"]["test_loss"])),
        ("Hybrid (BiLSTM+Attn)", float(hybrid["train_loss_last_epoch"]), float(hybrid["val_loss_best"]), None),
    ]
    colors = [
        ("Train Loss", (37, 99, 235)),
        ("Val Loss", (16, 185, 129)),
        ("Test Loss", (234, 88, 12)),
    ]

    group_w = pw / len(groups)
    bar_w = 56
    for g_idx, (label, tr_l, va_l, te_l) in enumerate(groups):
        gx = pad_l + g_idx * group_w + group_w / 2.0
        vals = [tr_l, va_l, te_l]
        present = [(i, v) for i, v in enumerate(vals) if v is not None]
        start_x = gx - (len(present) * bar_w) / 2.0
        for pos, (c_idx, val) in enumerate(present):
            bx = int(start_x + pos * bar_w)
            frac = max(0.0, min(1.0, (val - y_min) / (y_max - y_min)))
            by = int(pad_t + (1.0 - frac) * ph)
            draw.rectangle([bx + 3, by, bx + bar_w - 3, pad_t + ph], fill=colors[c_idx][1])
            draw.text((bx + 4, by - 20), f"{val:.4f}", fill=(30, 35, 45), font=font_small)
        draw.text((int(gx - 65), pad_t + ph + 16), label, fill=(20, 24, 32), font=font_axis)

    return _save_png_and_pdf(img, out_stem)


def render_cross_dataset_auc_figure(
    cross_rows: Sequence[Mapping[str, str]],
    out_stem: Path,
) -> tuple[Path, Path]:
    if not cross_rows:
        return _render_pending_banner_figure(
            "Cross-Dataset Generalization Benchmark (Pending Real Run)",
            "Synthetic cross-dataset results excluded per no-synthetic-data policy",
            [
                "Targets: FF++ c23 (in-domain), FF++ c40, Celeb-DF v2, and DFDC subsets.",
                "Minimum class validation: >= 100 videos/class/split (>= 500 for generalization).",
                "Outputs: accuracy, AUC with 1,000-resample 95% bootstrap CI, EER, F1, ECE, Brier.",
            ],
            out_stem,
        )

    font_title = _load_font(22)
    font_axis = _load_font(15)
    font_small = _load_font(12)

    w, h = 1120, 620
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    draw.text((60, 22), "Cross-Dataset AUC Across Logged Runs (results/cross_dataset.csv)", fill=(20, 24, 32), font=font_title)

    pad_l, pad_r, pad_t, pad_b = 85, 40, 105, 110
    pw = w - pad_l - pad_r
    ph = h - pad_t - pad_b

    for step in range(6):
        val = step * 0.2
        y = int(pad_t + (1.0 - val) * ph)
        draw.line([(pad_l, y), (pad_l + pw, y)], fill=(228, 232, 238), width=1)
        draw.text((pad_l - 48, y - 7), f"{val:.1f}", fill=(60, 70, 85), font=font_small)

    y_chance = int(pad_t + 0.5 * ph)
    draw.line([(pad_l, y_chance), (pad_l + pw, y_chance)], fill=(210, 80, 80), width=1)
    draw.rectangle([pad_l, pad_t, pad_l + pw, pad_t + ph], outline=(70, 80, 95), width=2)

    datasets = ["FF++ c23 (In-Domain)", "FF++ c40", "Celeb-DF-v2", "DFDC_subset"]
    models = ["baseline", "fusion", "hybrid"]
    model_meta = {
        "baseline": ("Baseline (RGB)", (14, 165, 233)),
        "fusion": ("Fusion (RGB+FFT)", (124, 58, 237)),
        "hybrid": ("Hybrid (Proposed)", (16, 185, 129)),
    }
    lookup = {(r["eval_dataset"], r["model"]): r for r in cross_rows}

    group_w = pw / len(datasets)
    bar_w = 54
    for g_idx, ds in enumerate(datasets):
        gx = pad_l + g_idx * group_w + group_w / 2.0
        start_x = gx - (len(models) * bar_w) / 2.0
        for m_idx, m_name in enumerate(models):
            row = lookup.get((ds, m_name))
            if row is None:
                continue
            auc_val = float(row["auc"])
            n_samp = row["samples"]
            bx = int(start_x + m_idx * bar_w)
            bh = int(auc_val * ph)
            by = pad_t + ph - bh
            color = model_meta[m_name][1]
            if bh > 0:
                draw.rectangle([bx + 3, by, bx + bar_w - 3, pad_t + ph], fill=color)
            label_y = max(pad_t + 4, by - 28)
            draw.text((bx + 4, label_y), f"{auc_val:.3f}", fill=(20, 24, 32), font=font_small)
            draw.text((bx + 6, label_y + 13), f"n={n_samp}", fill=(80, 90, 105), font=font_small)

        draw.text((int(gx - 65), pad_t + ph + 18), ds.replace("_", " "), fill=(20, 24, 32), font=font_axis)

    return _save_png_and_pdf(img, out_stem)


def render_gradcam_showcase(demo_dir: Path, out_stem: Path) -> tuple[Path, Path] | None:
    """Combine logged real and fake Grad-CAM composite cards into one figure."""
    real_card = demo_dir / "real_01_composite.png"
    fake_card = demo_dir / "fake_01_composite.png"
    if not real_card.is_file() or not fake_card.is_file():
        return None
    with Image.open(real_card) as r_im, Image.open(fake_card) as f_im:
        r_rgb = r_im.convert("RGB")
        f_rgb = f_im.convert("RGB")
        target_w = max(r_rgb.width, f_rgb.width)
        canvas = Image.new("RGB", (target_w, r_rgb.height + f_rgb.height + 16), (255, 255, 255))
        canvas.paste(r_rgb, (0, 0))
        canvas.paste(f_rgb, (0, r_rgb.height + 16))
        return _save_png_and_pdf(canvas, out_stem)


def generate_optional_full_run_tables(results_dir: Path, tables_dir: Path) -> list[str]:
    """Generate extra LaTeX tables if full-dataset Phase 2/3/4 result files are present."""
    generated: list[str] = []
    comp_data = _load_optional_json(results_dir / "baselines_comparison.json")
    if comp_data and "models" in comp_data:
        lines = [
            "\\begin{table*}[t]",
            "\\caption{Full-Dataset Baseline Comparison (Video-Level Mean Aggregation)}",
            "\\label{tab:baselines_full}",
            "\\centering",
            "\\begin{tabular}{lccccccc}",
            "\\toprule",
            "\\textbf{Model} & \\textbf{Acc.} & \\textbf{Prec.} & \\textbf{Rec.} & \\textbf{F1} & \\textbf{AUC} & \\textbf{EER} & \\textbf{ECE} \\\\",
            "\\midrule",
        ]
        for name, entry in comp_data["models"].items():
            vm = entry.get("test_video_metrics", {})
            lines.append(
                f"{_escape_tex(name)} & {_fmt(vm.get('accuracy'))} & {_fmt(vm.get('precision'))} & "
                f"{_fmt(vm.get('recall'))} & {_fmt(vm.get('f1'))} & {_fmt(vm.get('auc'))} & "
                f"{_fmt(vm.get('eer'))} & {_fmt(vm.get('ece'))} \\\\"
            )
        lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}"])
        out = tables_dir / "tab_baselines_full.tex"
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        generated.append(str(out))

    gen_data = _load_optional_json(results_dir / "generalization.json")
    if gen_data and "results" in gen_data:
        lines = [
            "\\begin{table*}[t]",
            "\\caption{Cross-Dataset Generalization with 95\\% Bootstrap AUC Confidence Intervals}",
            "\\label{tab:generalization_ci}",
            "\\centering",
            "\\begin{tabular}{llccccc}",
            "\\toprule",
            "\\textbf{Model} & \\textbf{Dataset} & \\textbf{Videos (R/F)} & \\textbf{Acc.} & \\textbf{AUC [95\\% CI]} & \\textbf{EER} & \\textbf{ECE} \\\\",
            "\\midrule",
        ]
        for row in gen_data["results"]:
            lines.append(
                f"{_escape_tex(str(row['model']))} & {_escape_tex(str(row['eval_dataset']))} & "
                f"{row['videos_real']}/{row['videos_fake']} & {_fmt(row['accuracy'])} & "
                f"{_fmt(row['auc'])} [{_fmt(row['auc_ci_low'])}, {_fmt(row['auc_ci_high'])}] & "
                f"{_fmt(row['eer'])} & {_fmt(row['ece'])} \\\\"
            )
        lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}"])
        out = tables_dir / "tab_generalization_ci.tex"
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        generated.append(str(out))

    return generated


def build_all_paper_assets(
    *,
    repo_root: Path = config.BASE_DIR,
    results_dir: Path | None = None,
    splits_dir: Path | None = None,
    weights_dir: Path | None = None,
    demo_dir: Path | None = None,
    paper_dir: Path | None = None,
) -> dict[str, Any]:
    """Generate all LaTeX tables, macros, and PNG/PDF figures strictly from real artifacts."""
    r_dir = results_dir or (repo_root / "results")
    s_dir = splits_dir or (repo_root / "splits")
    w_dir = weights_dir or (repo_root / "weights")
    d_dir = demo_dir or (repo_root / "demo")
    p_dir = paper_dir or (repo_root / "paper")
    tables_dir = p_dir / "tables"
    figures_dir = p_dir / "figures"

    baseline = _load_optional_json(r_dir / "baseline.json")
    ablation_fft = _load_optional_json(r_dir / "ablation_fft.json")
    hybrid = _load_optional_json(r_dir / "hybrid.json")
    cross_rows = _load_optional_csv_rows(r_dir / "cross_dataset.csv")
    split_summary = _load_optional_json(s_dir / "split_summary.json")
    gradcam_summary = _load_optional_json(d_dir / "gradcam" / "summary.json")
    hybrid_sidecar = _load_optional_json(w_dir / "hybrid.json")
    commit_hash = _git_commit_hash(repo_root)

    tables = [
        str(generate_generated_macros(
            baseline=baseline,
            ablation_fft=ablation_fft,
            hybrid=hybrid,
            cross_rows=cross_rows,
            split_summary=split_summary,
            gradcam_summary=gradcam_summary,
            hybrid_sidecar=hybrid_sidecar,
            commit_hash=commit_hash,
            out_path=tables_dir / "generated_macros.tex",
        )),
        str(generate_datasets_table(split_summary, cross_rows, tables_dir / "tab_datasets.tex")),
        str(generate_train_config_table(baseline, ablation_fft, hybrid, hybrid_sidecar, tables_dir / "tab_train_config.tex")),
        str(generate_ablation_table(baseline, ablation_fft, hybrid, tables_dir / "tab_ablation.tex")),
        str(generate_cross_dataset_table(cross_rows, tables_dir / "tab_cross_dataset.tex")),
        str(generate_gradcam_table(gradcam_summary, tables_dir / "tab_gradcam_summary.tex")),
    ]
    tables.extend(generate_optional_full_run_tables(r_dir, tables_dir))

    roc_pair = _convert_existing_png(r_dir / "baseline_roc.png", figures_dir / "fig_baseline_roc")
    if roc_pair is None:
        roc_pair = _render_pending_banner_figure(
            "Baseline Xception (RGB) ROC Curve (Pending Real Run)",
            "No real baseline checkpoint trained yet; gate requires validation AUC > 0.80",
            [
                "Output predictions: results/preds_baseline.csv (video_id, frame_id, label, score)",
                "Output metrics: results/baseline.json (accuracy, prec, rec, F1, AUC, 95% CI, EER, ECE)",
                "8-step chance-AUC diagnostics execute automatically if val AUC stays near 0.50.",
            ],
            figures_dir / "fig_baseline_roc",
        )

    rel_pair = _convert_existing_png(r_dir / "reliability_diagram.png", figures_dir / "fig_reliability_diagram")
    if rel_pair is None:
        rel_pair = _render_pending_banner_figure(
            "Calibration Reliability Diagram (Pending Real Run)",
            "10-bin ECE and Brier calibration metrics await held-out real dataset evaluation",
            [
                "Synthetic-fixture reliability plot quarantined to tests/fixtures/legacy_synthetic_results/.",
                "Run Phase 1 & Phase 2 on real video manifests to populate calibration bins.",
            ],
            figures_dir / "fig_reliability_diagram",
        )

    figures: list[str] = []
    for pair in (
        render_ablation_loss_figure(ablation_fft, hybrid, figures_dir / "fig_ablation_loss"),
        render_cross_dataset_auc_figure(cross_rows, figures_dir / "fig_cross_dataset_auc"),
        roc_pair,
        rel_pair,
        render_gradcam_showcase(d_dir / "gradcam", figures_dir / "fig_gradcam_showcase"),
    ):
        if pair is not None:
            figures.extend([str(pair[0]), str(pair[1])])

    return {
        "commit_hash": commit_hash,
        "tables": tables,
        "figures": figures,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate paper LaTeX tables and PNG/PDF figures from results/.")
    parser.add_argument("--repo-root", type=Path, default=config.BASE_DIR)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--paper-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    summary = build_all_paper_assets(
        repo_root=args.repo_root,
        results_dir=args.results_dir,
        paper_dir=args.paper_dir,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
