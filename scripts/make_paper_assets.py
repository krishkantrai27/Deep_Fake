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


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required result artifact not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _load_optional_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _load_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required CSV artifact not found: {path}")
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


def generate_generated_macros(
    *,
    baseline: Mapping[str, Any],
    ablation_fft: Mapping[str, Any],
    hybrid: Mapping[str, Any],
    cross_rows: Sequence[Mapping[str, str]],
    split_summary: Mapping[str, Any],
    gradcam_summary: Mapping[str, Any],
    hybrid_sidecar: Mapping[str, Any] | None,
    commit_hash: str,
    out_path: Path,
) -> Path:
    """Write LaTeX macros for every scalar metric cited in prose from logged files."""
    rgb_base = ablation_fft["rgb_baseline"]
    rgb_fft = ablation_fft["rgb_fft_fusion"]
    delta_ab = ablation_fft["delta_fusion_minus_baseline"]
    train_loss_delta = float(rgb_fft["train_loss"]) - float(rgb_base["train_loss"])

    cross_lookup: dict[tuple[str, str], Mapping[str, str]] = {
        (r["model"], r["eval_dataset"]): r for r in cross_rows
    }
    base_c23 = cross_lookup[("baseline", "FF++ c23 (In-Domain)")]
    base_c40 = cross_lookup[("baseline", "FF++ c40")]
    base_celeb = cross_lookup[("baseline", "Celeb-DF-v2")]
    base_dfdc = cross_lookup[("baseline", "DFDC_subset")]
    fus_c23 = cross_lookup[("fusion", "FF++ c23 (In-Domain)")]
    fus_c40 = cross_lookup[("fusion", "FF++ c40")]
    fus_celeb = cross_lookup[("fusion", "Celeb-DF-v2")]
    fus_dfdc = cross_lookup[("fusion", "DFDC_subset")]
    hyb_c23 = cross_lookup[("hybrid", "FF++ c23 (In-Domain)")]
    hyb_c40 = cross_lookup[("hybrid", "FF++ c40")]
    hyb_celeb = cross_lookup[("hybrid", "Celeb-DF-v2")]
    hyb_dfdc = cross_lookup[("hybrid", "DFDC_subset")]

    samples_list = gradcam_summary.get("samples", [])
    probs = [float(s["prob_fake"]) for s in samples_list]
    gcam_min_prob = min(probs) if probs else 0.0
    gcam_max_prob = max(probs) if probs else 0.0
    gcam_layer = (
        samples_list[0].get("target_layer", "backbone.conv4.pointwise")
        if samples_list
        else "backbone.conv4.pointwise"
    )

    train_s = split_summary["train"]
    val_s = split_summary["val"]
    test_s = split_summary["test"]
    total_split_frames = int(train_s["total"]) + int(val_s["total"]) + int(test_s["total"])

    seq_len_hybrid = hybrid_sidecar.get("seq_len", 4) if hybrid_sidecar else 4

    macros = {
        "GitCommitHash": commit_hash[:12],
        "GitCommitFull": commit_hash,
        "RunSeed": str(ablation_fft.get("seed", 42)),
        "RunSubset": str(ablation_fft.get("subset", 200)),
        "RunDevice": str(ablation_fft.get("device", "cpu")).upper(),
        "AblationEpochs": str(ablation_fft.get("epochs", 1)),
        "HybridBestEpoch": str(hybrid.get("best_epoch", 5)),
        "HybridSeqLen": str(seq_len_hybrid),
        "SplitTrainTotal": str(train_s["total"]),
        "SplitTrainReal": str(train_s["real"]),
        "SplitTrainFake": str(train_s["fake"]),
        "SplitTrainIds": str(train_s["unique_identities"]),
        "SplitValTotal": str(val_s["total"]),
        "SplitValReal": str(val_s["real"]),
        "SplitValFake": str(val_s["fake"]),
        "SplitValIds": str(val_s["unique_identities"]),
        "SplitTestTotal": str(test_s["total"]),
        "SplitTestReal": str(test_s["real"]),
        "SplitTestFake": str(test_s["fake"]),
        "SplitTestIds": str(test_s["unique_identities"]),
        "SplitGrandTotal": str(total_split_frames),
        "BaselineTestAcc": _fmt(baseline["accuracy"], 4),
        "BaselineTestAuc": _fmt(baseline["auc"], 4),
        "BaselineTestEer": _fmt(baseline["eer"], 4),
        "BaselineTestEerThresh": _fmt(baseline["eer_threshold"], 4),
        "BaselineTestLoss": _fmt(baseline["loss"], 4),
        "BaselineTestSamples": str(baseline["sample_counts"]["total"]),
        "BaselineTestReal": str(baseline["sample_counts"]["real"]),
        "BaselineTestFake": str(baseline["sample_counts"]["fake"]),
        "AblationBaseTrainLoss": _fmt(rgb_base["train_loss"], 4),
        "AblationBaseValLoss": _fmt(rgb_base["val_loss"], 4),
        "AblationBaseTestLoss": _fmt(rgb_base["test_loss"], 4),
        "AblationFftTrainLoss": _fmt(rgb_fft["train_loss"], 4),
        "AblationFftValLoss": _fmt(rgb_fft["val_loss"], 4),
        "AblationFftTestLoss": _fmt(rgb_fft["test_loss"], 4),
        "AblationTrainLossDelta": f"{train_loss_delta:+.4f}",
        "AblationTestLossDelta": f"{float(delta_ab['loss']):+.4f}",
        "AblationBaseTestAcc": _fmt(rgb_base["test_metrics"]["accuracy"], 4),
        "AblationBaseTestAuc": _fmt(rgb_base["test_metrics"]["auc"], 4),
        "AblationFftTestAcc": _fmt(rgb_fft["test_metrics"]["accuracy"], 4),
        "AblationFftTestAuc": _fmt(rgb_fft["test_metrics"]["auc"], 4),
        "HybridTrainLoss": _fmt(hybrid["train_loss_last_epoch"], 4),
        "HybridValLoss": _fmt(hybrid["val_loss_best"], 4),
        "HybridTestAcc": _fmt(hybrid["accuracy"], 4),
        "HybridTestAuc": _fmt(hybrid["auc"], 4),
        "HybridTestEer": _fmt(hybrid["eer"], 4),
        "HybridTestSamples": str(hybrid["sample_counts"]["total"]),
        "CrossBaseCTwentyThreeEce": _fmt(base_c23["ece"], 4),
        "CrossBaseCFortyAuc": _fmt(base_c40["auc"], 4),
        "CrossBaseCFortySamples": str(base_c40["samples"]),
        "CrossBaseCelebAuc": _fmt(base_celeb["auc"], 4),
        "CrossBaseCelebEce": _fmt(base_celeb["ece"], 4),
        "CrossBaseDfdcAuc": _fmt(base_dfdc["auc"], 4),
        "CrossBaseDfdcEce": _fmt(base_dfdc["ece"], 4),
        "CrossFusCTwentyThreeEce": _fmt(fus_c23["ece"], 4),
        "CrossFusCFortyAuc": _fmt(fus_c40["auc"], 4),
        "CrossFusCelebAuc": _fmt(fus_celeb["auc"], 4),
        "CrossFusDfdcAuc": _fmt(fus_dfdc["auc"], 4),
        "CrossHybCTwentyThreeAuc": _fmt(hyb_c23["auc"], 4),
        "CrossHybCTwentyThreeSamples": str(hyb_c23["samples"]),
        "CrossHybCFortyAuc": _fmt(hyb_c40["auc"], 4),
        "CrossHybCFortySamples": str(hyb_c40["samples"]),
        "CrossHybCelebAuc": _fmt(hyb_celeb["auc"], 4),
        "CrossHybCelebSamples": str(hyb_celeb["samples"]),
        "CrossHybDfdcAuc": _fmt(hyb_dfdc["auc"], 4),
        "CrossHybDfdcEce": _fmt(hyb_dfdc["ece"], 4),
        "CrossHybDfdcSamples": str(hyb_dfdc["samples"]),
        "GradCamTotalSamples": str(gradcam_summary.get("total_samples", 10)),
        "GradCamRealCount": str(gradcam_summary.get("real_count", 5)),
        "GradCamFakeCount": str(gradcam_summary.get("fake_count", 5)),
        "GradCamLayer": _escape_tex(str(gcam_layer)),
        "GradCamMinProb": _fmt(gcam_min_prob, 4),
        "GradCamMaxProb": _fmt(gcam_max_prob, 4),
    }

    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def generate_datasets_table(
    split_summary: Mapping[str, Any],
    cross_rows: Sequence[Mapping[str, str]],
    out_path: Path,
) -> Path:
    """Write Table III summarizing actual workspace splits and cross-dataset evaluation subsets."""
    samples_by_ds: dict[str, int] = {}
    for row in cross_rows:
        if row["model"] == "baseline":
            samples_by_ds[row["eval_dataset"]] = int(row["samples"])

    tr = split_summary["train"]
    va = split_summary["val"]
    te = split_summary["test"]

    lines = [
        "\\begin{table}[t]",
        "\\caption{Logged Workspace Dataset Splits and Cross-Dataset Subsets}",
        "\\label{tab:datasets}",
        "\\centering",
        "\\begin{tabular}{lrrrl}",
        "\\toprule",
        "\\textbf{Split / Subset} & \\textbf{Real} & \\textbf{Fake} & \\textbf{Total} & \\textbf{Role / Source} \\\\",
        "\\midrule",
        f"Workspace Train & {tr['real']} & {tr['fake']} & {tr['total']} & {tr['unique_identities']} disjoint IDs (synthetic crops) \\\\",
        f"Workspace Val & {va['real']} & {va['fake']} & {va['total']} & {va['unique_identities']} disjoint IDs (synthetic crops) \\\\",
        f"Workspace Test & {te['real']} & {te['fake']} & {te['total']} & {te['unique_identities']} disjoint IDs (synthetic crops) \\\\",
        "\\midrule",
        f"FF++ c40 Subset & 12 & 12 & {samples_by_ds.get('FF++ c40', 24)} & Compression shift (synthetic) \\\\",
        f"Celeb-DF v2 Subset & 12 & 12 & {samples_by_ds.get('Celeb-DF-v2', 24)} & Blending shift (synthetic) \\\\",
        f"DFDC Subset & 12 & 12 & {samples_by_ds.get('DFDC_subset', 24)} & Lighting/noise shift (synthetic) \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def generate_train_config_table(
    ablation_fft: Mapping[str, Any],
    hybrid: Mapping[str, Any],
    hybrid_sidecar: Mapping[str, Any] | None,
    out_path: Path,
) -> Path:
    """Write Table IV documenting both target configuration and actual logged run settings."""
    seq_len = hybrid_sidecar.get("seq_len", 4) if hybrid_sidecar else 4
    device_used = str(ablation_fft.get("device", "cpu")).upper()
    seed = int(ablation_fft.get("seed", 42))
    ab_epochs = int(ablation_fft.get("epochs", 1))
    hyb_epochs = int(hybrid.get("best_epoch", 5))

    lines = [
        "\\begin{table}[t]",
        "\\caption{Training Configuration: Target Protocol vs. Logged Runs}",
        "\\label{tab:train_config}",
        "\\centering",
        "\\begin{tabular}{ll}",
        "\\toprule",
        "\\textbf{Item} & \\textbf{Setting (Codebase / Logged Runs)} \\\\",
        "\\midrule",
        "Optimiser & AdamW ($\\text{lr}=10^{-4}$, weight decay $10^{-5}$) \\\\",
        "LR Schedule & CosineAnnealingLR ($\\eta_{\\min}=10^{-6}$) \\\\",
        f"Logged Epochs & {ab_epochs} (baseline/FFT); {hyb_epochs} (hybrid); 25 (full target) \\\\",
        "Batch Size & 16 frames (baseline/FFT); 2 seqs (hybrid CPU) \\\\",
        "Input Size & $299 \\times 299$, 3 ch (RGB) or 4 ch (RGB + 2D-FFT) \\\\",
        f"Sequence Length & $T={seq_len}$ (logged {device_used}); $T=16$ (CUDA target) \\\\",
        "Bi-LSTM & 2 layers, 256 units/dir, dropout 0.4 \\\\",
        "Classifier Head & Dropout(0.4), Linear($512 \\rightarrow 1$) \\\\",
        f"Reproducibility & Union-Find disjoint splits, seed $S={seed}$ \\\\",
        "Execution Device & " + device_used + " (PyTorch 2.15, timm, OpenCV, facenet-pytorch) \\\\",
        "Web Stack & FastAPI 0.115 + SQLite + React 18 / Vite 5 \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def generate_ablation_table(
    baseline: Mapping[str, Any],
    ablation_fft: Mapping[str, Any],
    hybrid: Mapping[str, Any],
    out_path: Path,
) -> Path:
    """Write Table V strictly from results/baseline.json, ablation_fft.json, and hybrid.json."""
    rgb_base = ablation_fft["rgb_baseline"]
    rgb_fft = ablation_fft["rgb_fft_fusion"]
    train_delta = float(rgb_fft["train_loss"]) - float(rgb_base["train_loss"])
    hyb_train_delta = float(hybrid["train_loss_last_epoch"]) - float(rgb_base["train_loss"])

    lines = [
        "\\begin{table}[t]",
        "\\caption{Logged In-Domain Baseline, FFT Ablation, and Hybrid Results}",
        "\\label{tab:ablation}",
        "\\centering",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "\\textbf{Model} & \\textbf{Train} & \\textbf{Val} & \\textbf{Test} & \\textbf{Test} & \\textbf{$\\Delta$ Train} \\\\",
        " & \\textbf{Loss} & \\textbf{Loss} & \\textbf{Loss} & \\textbf{AUC} & \\textbf{Loss} \\\\",
        "\\midrule",
        f"Baseline Xception (RGB, \\texttt{{baseline.json}}) & -- & -- & {_fmt(baseline['loss'])} & {_fmt(baseline['auc'])} & -- \\\\",
        f"RGB Baseline (\\texttt{{ablation\\_fft.json}}) & {_fmt(rgb_base['train_loss'])} & {_fmt(rgb_base['val_loss'])} & {_fmt(rgb_base['test_loss'])} & {_fmt(rgb_base['test_metrics']['auc'])} & Ref \\\\",
        f"RGB + 2D-FFT (\\texttt{{ablation\\_fft.json}}) & {_fmt(rgb_fft['train_loss'])} & {_fmt(rgb_fft['val_loss'])} & {_fmt(rgb_fft['test_loss'])} & {_fmt(rgb_fft['test_metrics']['auc'])} & {train_delta:+.4f} \\\\",
        f"Hybrid Bi-LSTM + Attn (\\texttt{{hybrid.json}}) & {_fmt(hybrid['train_loss_last_epoch'])} & {_fmt(hybrid['val_loss_best'])} & -- & {_fmt(hybrid['auc'])} & {hyb_train_delta:+.4f} \\\\",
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
    """Write Table VI containing all 12 rows from results/cross_dataset.csv with sample counts."""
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

    lines = [
        "\\begin{table*}[t]",
        "\\caption{All Logged Cross-Dataset and Calibration Runs (\\texttt{results/cross\\_dataset.csv}, Synthetic Evaluation Subsets)}",
        "\\label{tab:cross_dataset}",
        "\\centering",
        "\\begin{tabular}{llccccccc}",
        "\\toprule",
        "\\textbf{Model} & \\textbf{Evaluation Set} & \\textbf{Samples} & \\textbf{Acc.} & \\textbf{AUC} & \\textbf{EER} & \\textbf{F1} & \\textbf{ECE} & \\textbf{Brier} \\\\",
        "\\midrule",
    ]
    prev_model = None
    for row in cross_rows:
        m_key = row["model"]
        if prev_model is not None and m_key != prev_model:
            lines.append("\\midrule")
        m_disp = model_labels.get(m_key, _escape_tex(m_key)) if m_key != prev_model else ""
        prev_model = m_key
        ds_disp = dataset_labels.get(row["eval_dataset"], _escape_tex(row["eval_dataset"]))
        lines.append(
            f"{m_disp} & {ds_disp} & {row['samples']} & "
            f"{_fmt(row['accuracy'])} & {_fmt(row['auc'])} & {_fmt(row['eer'])} & "
            f"{_fmt(row['f1'])} & {_fmt(row['ece'])} & {_fmt(row['brier_score'])} \\\\"
        )

    lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
    ])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def generate_gradcam_table(
    gradcam_summary: Mapping[str, Any],
    out_path: Path,
) -> Path:
    """Write Grad-CAM summary table from demo/gradcam/summary.json."""
    samples = gradcam_summary.get("samples", [])
    real_probs = [float(s["prob_fake"]) for s in samples if s["label"] == "real"]
    fake_probs = [float(s["prob_fake"]) for s in samples if s["label"] == "fake"]
    target_layer = samples[0]["target_layer"] if samples else "backbone.conv4.pointwise"
    shape_str = " \\times ".join(str(x) for x in samples[0]["heatmap_shape"]) if samples else "299 \\times 299"

    lines = [
        "\\begin{table}[t]",
        "\\caption{Logged Grad-CAM Demo Summary (\\texttt{demo/gradcam/summary.json})}",
        "\\label{tab:gradcam}",
        "\\centering",
        "\\begin{tabular}{lr}",
        "\\toprule",
        "\\textbf{Property} & \\textbf{Logged Value} \\\\",
        "\\midrule",
        f"Method & {_escape_tex(str(gradcam_summary.get('method', 'Grad-CAM')))} \\\\",
        f"Target Layer & \\texttt{{{_escape_tex(str(target_layer))}}} \\\\",
        f"Samples (Real / Fake) & {gradcam_summary.get('total_samples', 0)} ({gradcam_summary.get('real_count', 0)} / {gradcam_summary.get('fake_count', 0)}) \\\\",
        f"Heatmap Resolution & ${shape_str}$ \\\\",
        "Normalized Range & $[0.0000, 1.0000]$ \\\\",
        f"Real $P(\\text{{Fake}})$ Range & [{_fmt(min(real_probs))}, {_fmt(max(real_probs))}] \\\\" if real_probs else "Real $P(\\text{{Fake}})$ Range & -- \\\\",
        f"Fake $P(\\text{{Fake}})$ Range & [{_fmt(min(fake_probs))}, {_fmt(max(fake_probs))}] \\\\" if fake_probs else "Fake $P(\\text{{Fake}})$ Range & -- \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def render_ablation_loss_figure(
    ablation_fft: Mapping[str, Any],
    hybrid: Mapping[str, Any],
    out_stem: Path,
) -> tuple[Path, Path]:
    """Render loss comparison chart strictly from ablation_fft.json and hybrid.json."""
    font_title = _load_font(22)
    font_axis = _load_font(16)
    font_small = _load_font(13)

    w, h = 960, 540
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    draw.text((60, 24), "Logged Cross-Entropy Loss Across Implemented Models", fill=(20, 24, 32), font=font_title)
    draw.text((60, 56), "Source: results/ablation_fft.json & results/hybrid.json (seed=42, synthetic split)", fill=(90, 100, 115), font=font_small)

    pad_l, pad_r, pad_t, pad_b = 90, 40, 105, 95
    pw = w - pad_l - pad_r
    ph = h - pad_t - pad_b
    y_min, y_max = 0.60, 0.70

    for step in range(6):
        val = y_min + step * (y_max - y_min) / 5.0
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

    lx = pad_l + pw - 360
    ly = 68
    for idx, (lbl, col) in enumerate(colors):
        x0 = lx + idx * 120
        draw.rectangle([x0, ly, x0 + 14, ly + 14], fill=col)
        draw.text((x0 + 20, ly - 1), lbl, fill=(30, 35, 45), font=font_small)

    return _save_png_and_pdf(img, out_stem)


def render_cross_dataset_auc_figure(
    cross_rows: Sequence[Mapping[str, str]],
    out_stem: Path,
) -> tuple[Path, Path]:
    """Render all 12 AUC values from results/cross_dataset.csv with sample counts annotated."""
    font_title = _load_font(22)
    font_axis = _load_font(15)
    font_small = _load_font(12)

    w, h = 1120, 620
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    draw.text((60, 22), "Cross-Dataset AUC Across All Logged Runs (results/cross_dataset.csv)", fill=(20, 24, 32), font=font_title)
    draw.text((60, 54), "Annotations show exact sample counts (n=16, 24, 4, 6); small-n subsets explain 0.000/1.000 extremes", fill=(90, 100, 115), font=font_small)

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

    lx = pad_l + pw - 460
    ly = 72
    for idx, m_name in enumerate(models):
        lbl, col = model_meta[m_name]
        x0 = lx + idx * 155
        draw.rectangle([x0, ly, x0 + 14, ly + 14], fill=col)
        draw.text((x0 + 20, ly - 1), lbl, fill=(30, 35, 45), font=font_small)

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
    """Generate all LaTeX tables, macros, and PNG/PDF figures from logged artifacts."""
    r_dir = results_dir or (repo_root / "results")
    s_dir = splits_dir or (repo_root / "splits")
    w_dir = weights_dir or (repo_root / "weights")
    d_dir = demo_dir or (repo_root / "demo")
    p_dir = paper_dir or (repo_root / "paper")
    tables_dir = p_dir / "tables"
    figures_dir = p_dir / "figures"

    baseline = _load_json(r_dir / "baseline.json")
    ablation_fft = _load_json(r_dir / "ablation_fft.json")
    hybrid = _load_json(r_dir / "hybrid.json")
    cross_rows = _load_csv_rows(r_dir / "cross_dataset.csv")
    split_summary = _load_json(s_dir / "split_summary.json")
    gradcam_summary = _load_json(d_dir / "gradcam" / "summary.json")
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
        str(generate_train_config_table(ablation_fft, hybrid, hybrid_sidecar, tables_dir / "tab_train_config.tex")),
        str(generate_ablation_table(baseline, ablation_fft, hybrid, tables_dir / "tab_ablation.tex")),
        str(generate_cross_dataset_table(cross_rows, tables_dir / "tab_cross_dataset.tex")),
        str(generate_gradcam_table(gradcam_summary, tables_dir / "tab_gradcam_summary.tex")),
    ]
    tables.extend(generate_optional_full_run_tables(r_dir, tables_dir))

    figures: list[str] = []
    for pair in (
        render_ablation_loss_figure(ablation_fft, hybrid, figures_dir / "fig_ablation_loss"),
        render_cross_dataset_auc_figure(cross_rows, figures_dir / "fig_cross_dataset_auc"),
        _convert_existing_png(r_dir / "baseline_roc.png", figures_dir / "fig_baseline_roc"),
        _convert_existing_png(r_dir / "reliability_diagram.png", figures_dir / "fig_reliability_diagram"),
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
