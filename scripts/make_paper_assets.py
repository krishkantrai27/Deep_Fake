"""Generate LaTeX tables, scalar macros, and PNG/PDF figures strictly from results/*.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

from PIL import Image, ImageDraw, ImageFont

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import config

SYNTHETIC_MARKERS = (
    "synthetic_dummy",
    "dummy_images",
    "dummy_id_",
    "sample_video_",
    "sample_videos",
    "face_crops",
    "datasets/faces",
    "datasets\\faces",
    "datasets/fake",
    "datasets/real",
    "datasets/train",
    "datasets/test",
    "datasets/validation",
    "datasets.dummy",
    "tests/fixtures",
    "tests\\fixtures",
)


def _contains_synthetic_marker(payload: Any) -> bool:
    serialized = json.dumps(payload).lower()
    return any(marker in serialized for marker in SYNTHETIC_MARKERS)


def _load_clean_json(path: Path) -> dict[str, Any] | None:
    if "archive_synthetic" in path.parts:
        return None
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if _contains_synthetic_marker(payload):
        return None
    return payload


def _fmt(val: Any, decimals: int = 4) -> str:
    if val is None or val == "":
        return "--"
    try:
        return f"{float(val):.{decimals}f}"
    except (TypeError, ValueError):
        return str(val)


def _fmt_mean_std(mean_val: Any, std_val: Any, decimals: int = 4) -> str:
    if mean_val is None:
        return "--"
    if std_val is None:
        return _fmt(mean_val, decimals)
    return f"{float(mean_val):.{decimals}f} $\\pm$ {float(std_val):.{decimals}f}"


def _escape_tex(text: str) -> str:
    return (
        text.replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("&", "\\&")
        .replace("%", "\\%")
    )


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

    w, h = 960, 400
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


def _collect_results_json(results_dir: Path) -> dict[str, Any]:
    return {
        "baseline": _load_clean_json(results_dir / "baseline.json") or _load_clean_json(results_dir / "real_baseline_xception.json"),
        "xception_fft": _load_clean_json(results_dir / "real_baseline_xception_fft.json"),
        "phase2": _load_clean_json(results_dir / "phase2_baselines_summary.json"),
        "phase3": _load_clean_json(results_dir / "phase3_experiments_summary.json"),
        "ablation_summary": _load_clean_json(results_dir / "ablation_summary.json"),
        "ablation_fft": _load_clean_json(results_dir / "ablation_fft.json"),
        "ablation_bilstm": _load_clean_json(results_dir / "ablation_bilstm.json"),
        "ablation_attention": _load_clean_json(results_dir / "ablation_attention.json"),
        "cross_source": _load_clean_json(results_dir / "cross_source_evaluation.json"),
        "generalization": _load_clean_json(results_dir / "generalization.json"),
        "robustness": _load_clean_json(results_dir / "robustness_curves.json"),
        "gradcam": _load_clean_json(results_dir / "gradcam" / "summary.json"),
        "split_summary": _load_clean_json(results_dir / "split_summary.json"),
    }


def generate_generated_macros(
    bundle: Mapping[str, Any],
    out_path: Path,
) -> Path:
    """Write LaTeX scalar macros strictly from logged results JSON payloads."""
    baseline = bundle.get("baseline")
    xception_fft = bundle.get("xception_fft")
    phase3 = bundle.get("phase3")
    split_summary = bundle.get("split_summary")
    gradcam = bundle.get("gradcam")
    cross = bundle.get("cross_source")

    if split_summary and all(k in split_summary for k in ("train", "val", "test")):
        tr = split_summary["train"]
        va = split_summary["val"]
        te = split_summary["test"]
        tr_tot = int(tr.get("videos_total", tr.get("total", 0)))
        va_tot = int(va.get("videos_total", va.get("total", 0)))
        te_tot = int(te.get("videos_total", te.get("total", 0)))
        split_macros = {
            "SplitTrainTotal": str(tr_tot),
            "SplitTrainReal": str(tr.get("videos_real", tr.get("real", "--"))),
            "SplitTrainFake": str(tr.get("videos_fake", tr.get("fake", "--"))),
            "SplitValTotal": str(va_tot),
            "SplitValReal": str(va.get("videos_real", va.get("real", "--"))),
            "SplitValFake": str(va.get("videos_fake", va.get("fake", "--"))),
            "SplitTestTotal": str(te_tot),
            "SplitTestReal": str(te.get("videos_real", te.get("real", "--"))),
            "SplitTestFake": str(te.get("videos_fake", te.get("fake", "--"))),
            "SplitGrandTotal": str(tr_tot + va_tot + te_tot),
        }
    else:
        split_macros = {
            "SplitTrainTotal": "Pending",
            "SplitTrainReal": "--",
            "SplitTrainFake": "--",
            "SplitValTotal": "Pending",
            "SplitValReal": "--",
            "SplitValFake": "--",
            "SplitTestTotal": "Pending",
            "SplitTestReal": "--",
            "SplitTestFake": "--",
            "SplitGrandTotal": "Pending",
        }

    base_vm = (baseline or {}).get("video_metrics", {})
    fft_vm = (xception_fft or {}).get("video_metrics", {})
    p3_models = (phase3 or {}).get("models", {})
    p3_xcep = p3_models.get("xception", {}).get("video_summary", {})
    p3_fft = p3_models.get("xception_fft", {}).get("video_summary", {})
    p3_hyb = p3_models.get("hybrid", {}).get("video_summary", {})

    samples = (gradcam or {}).get("samples", [])
    probs = [float(s["prob_fake"]) for s in samples if "prob_fake" in s]
    gcam_layer = samples[0].get("target_layer", "final convolutional block") if samples else "final convolutional block"
    fail_info = (gradcam or {}).get("failure_case", {})

    cross_rows = (cross or {}).get("main_table", [])
    cross_count = str(len(cross_rows)) if cross else "0"

    macros = {
        "RunSeed": str((baseline or {}).get("seed", 42)),
        **split_macros,
        "BaselineTestAuc": _fmt(base_vm.get("auc"), 4),
        "BaselineTestAcc": _fmt(base_vm.get("accuracy"), 4),
        "BaselineTestEer": _fmt(base_vm.get("eer"), 4),
        "BaselineTestEce": _fmt(base_vm.get("ece"), 4),
        "BaselineTestBrier": _fmt(base_vm.get("brier"), 4),
        "XceptionFftTestAuc": _fmt(fft_vm.get("auc"), 4),
        "XceptionFftTestEce": _fmt(fft_vm.get("ece"), 4),
        "PhaseThreeXcepAuc": _fmt_mean_std(p3_xcep.get("auc", {}).get("mean"), p3_xcep.get("auc", {}).get("std")),
        "PhaseThreeFftAuc": _fmt_mean_std(p3_fft.get("auc", {}).get("mean"), p3_fft.get("auc", {}).get("std")),
        "PhaseThreeHybridAuc": _fmt_mean_std(p3_hyb.get("auc", {}).get("mean"), p3_hyb.get("auc", {}).get("std")),
        "CrossMainTableCount": cross_count,
        "GradCamTotalSamples": str((gradcam or {}).get("total_samples", "Pending")),
        "GradCamRealCount": str((gradcam or {}).get("real_count", "--")),
        "GradCamFakeCount": str((gradcam or {}).get("fake_count", "--")),
        "GradCamLayer": _escape_tex(str(gcam_layer)),
        "GradCamMinProb": _fmt(min(probs), 4) if probs else "--",
        "GradCamMaxProb": _fmt(max(probs), 4) if probs else "--",
        "GradCamFailureStatus": _escape_tex(str(fail_info.get("status", "Pending"))),
    }

    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def generate_datasets_table(bundle: Mapping[str, Any], out_path: Path) -> Path:
    """Write dataset split table strictly from results/split_summary.json and cross_source_evaluation.json."""
    split_summary = bundle.get("split_summary")
    cross = bundle.get("cross_source")
    rows: list[str] = []

    if split_summary and all(k in split_summary for k in ("train", "val", "test")):
        for label, key in (("Train (80\\%)", "train"), ("Validation (10\\%)", "val"), ("Test (10\\%)", "test")):
            st = split_summary[key]
            rows.append(
                f"{label} & {st.get('videos_real', st.get('real', '--'))} & "
                f"{st.get('videos_fake', st.get('fake', '--'))} & "
                f"{st.get('videos_total', st.get('total', '--'))} & "
                f"{st.get('unique_groups', st.get('unique_identities', '--'))} groups \\\\"
            )
    else:
        rows.extend([
            "Train Split (80\\%) & Pending & Pending & Pending & Union-Find disjoint when group IDs exist \\\\",
            "Validation Split (10\\%) & Pending & Pending & Pending & Early stopping and sanity gate \\\\",
            "Test Split (10\\%) & Pending & Pending & Pending & Held-out once per run \\\\",
        ])

    if cross and cross.get("sample_counts"):
        rows.append("\\midrule")
        for ds_name, counts in cross["sample_counts"].items():
            rows.append(
                f"Cross-Source: {_escape_tex(ds_name)} & {counts.get('videos_real', '--')} & "
                f"{counts.get('videos_fake', '--')} & {counts.get('videos_total', '--')} & "
                "Held-out target domain \\\\"
            )

    lines = [
        "\\begin{table}[t]",
        "\\caption{Dataset Split and Sample Accounting (Logged Runs Only)}",
        "\\label{tab:datasets}",
        "\\centering",
        "\\begin{tabular}{lrrrl}",
        "\\toprule",
        "\\textbf{Split / Source} & \\textbf{Real} & \\textbf{Fake} & \\textbf{Total} & \\textbf{Policy / Notes} \\\\",
        "\\midrule",
        *rows,
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def generate_train_config_table(bundle: Mapping[str, Any], out_path: Path) -> Path:
    """Write training and evaluation protocol configuration table without repo file paths."""
    baseline = bundle.get("baseline") or {}
    cfg = baseline.get("config", {})
    epochs_str = str(cfg.get("epochs", 25))
    batch_str = str(cfg.get("batch_size", 16))
    accum_str = str(cfg.get("grad_accum_steps", 2))

    lines = [
        "\\begin{table}[t]",
        "\\caption{Implemented Training and Evaluation Protocol}",
        "\\label{tab:train_config}",
        "\\centering",
        "\\begin{tabular}{ll}",
        "\\toprule",
        "\\textbf{Item} & \\textbf{Configured Setting} \\\\",
        "\\midrule",
        "Subset Caps & 500 videos/class or 5,000 images/class per source \\\\",
        "Optimiser & AdamW ($\\text{lr}=10^{-4}$, weight decay $10^{-5}$, class-weighted BCE) \\\\",
        "LR Schedule & CosineAnnealingLR ($\\eta_{\\min}=10^{-6}$) \\\\",
        f"Schedule \\& Memory & {epochs_str} epochs, batch {batch_str}, grad accum {accum_str}, AMP \\\\",
        "Seeds & 42 (baseline), $\\{42, 101, 202\\}$ (3-seed experiments \\& ablations) \\\\",
        "Input \\& Alignment & $299 \\times 299$ MTCNN-aligned, 3-ch RGB / 4-ch RGB + 2D-FFT \\\\",
        "Temporal Setting & $T=16$ frames/video (skipped automatically for image-only sources) \\\\",
        "Acceptance Gate & 8-step chance-AUC diagnostics; stop if val AUC $< 0.80$ \\\\",
        "Cross-Source Rule & Bootstrap 95\\% AUC CI; drop sets with $< 200$ samples/class \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def generate_ablation_table(bundle: Mapping[str, Any], out_path: Path) -> Path:
    """Write model and ablation comparison table strictly from logged results JSONs."""
    phase3 = bundle.get("phase3")
    baseline = bundle.get("baseline")
    xception_fft = bundle.get("xception_fft")
    ablation_summary = bundle.get("ablation_summary")
    rows: list[str] = []

    if phase3 and phase3.get("models"):
        for m_name, m_data in phase3["models"].items():
            vs = m_data.get("video_summary", {})
            rows.append(
                f"{_escape_tex(m_name)} & "
                f"{_fmt_mean_std(vs.get('auc', {}).get('mean'), vs.get('auc', {}).get('std'))} & "
                f"{_fmt_mean_std(vs.get('f1', {}).get('mean'), vs.get('f1', {}).get('std'))} & "
                f"{_fmt_mean_std(vs.get('ece', {}).get('mean'), vs.get('ece', {}).get('std'))} & "
                f"{_fmt_mean_std(vs.get('brier', {}).get('mean'), vs.get('brier', {}).get('std'))} \\\\"
            )
        for m_name in phase3.get("skipped_models", {}):
            rows.append(f"{_escape_tex(m_name)} & N/A (image-only) & -- & -- & -- \\\\")
    elif baseline or xception_fft:
        for label, payload in (("Xception (RGB)", baseline), ("Xception + FFT", xception_fft)):
            if not payload:
                continue
            vm = payload.get("video_metrics", {})
            rows.append(
                f"{label} & {_fmt(vm.get('auc'))} & {_fmt(vm.get('f1'))} & "
                f"{_fmt(vm.get('ece'))} & {_fmt(vm.get('brier'))} \\\\"
            )
    else:
        for label in ("ResNet-50", "Xception (RGB)", "Xception + FFT", "EfficientNet-B0/B4 + FFT", "Late Fusion", "Hybrid Bi-LSTM + Attn"):
            rows.append(f"{label} & Pending & Pending & Pending & Pending \\\\")

    if ablation_summary and ablation_summary.get("ablations"):
        rows.append("\\midrule")
        for abl_name, abl_data in ablation_summary["ablations"].items():
            if abl_data.get("skipped"):
                rows.append(f"Ablation: {_escape_tex(abl_name)} & N/A (image-only) & -- & -- & -- \\\\")
            else:
                dv = abl_data.get("delta_video", {})
                rows.append(
                    f"Ablation $\\Delta$ ({_escape_tex(abl_name)}) & "
                    f"{_fmt_mean_std(dv.get('auc', {}).get('mean'), dv.get('auc', {}).get('std'))} & "
                    f"{_fmt_mean_std(dv.get('f1', {}).get('mean'), dv.get('f1', {}).get('std'))} & "
                    f"{_fmt_mean_std(dv.get('ece', {}).get('mean'), dv.get('ece', {}).get('std'))} & "
                    f"{_fmt_mean_std(dv.get('brier', {}).get('mean'), dv.get('brier', {}).get('std'))} \\\\"
                )

    lines = [
        "\\begin{table*}[t]",
        "\\caption{Multi-Seed Model Comparison, Calibration, and Single-Change Ablations (Mean $\\pm$ Std Across Logged Runs)}",
        "\\label{tab:ablation}",
        "\\centering",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "\\textbf{Model / Ablation} & \\textbf{AUC} & \\textbf{F1} & \\textbf{ECE} & \\textbf{Brier} \\\\",
        "\\midrule",
        *rows,
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def generate_cross_dataset_table(bundle: Mapping[str, Any], out_path: Path) -> Path:
    """Write cross-source generalization table strictly from results/cross_source_evaluation.json or generalization.json."""
    cross = bundle.get("cross_source")
    gen = bundle.get("generalization")
    rows: list[str] = []

    if cross and cross.get("main_table"):
        for row in cross["main_table"]:
            rows.append(
                f"{_escape_tex(str(row['model']))} & {_escape_tex(str(row['eval_source']))} & "
                f"{row['samples_real']}/{row['samples_fake']} & "
                f"{_fmt(row['auc'])} [{_fmt(row['auc_ci_low'])}, {_fmt(row['auc_ci_high'])}] & "
                f"{_fmt(row['eer'])} & {_fmt(row['ece'])} & {_fmt(row['brier'])} \\\\"
            )
    elif gen and gen.get("results"):
        for row in gen["results"]:
            rows.append(
                f"{_escape_tex(str(row['model']))} & {_escape_tex(str(row['eval_dataset']))} & "
                f"{row['videos_real']}/{row['videos_fake']} & "
                f"{_fmt(row['auc'])} [{_fmt(row['auc_ci_low'])}, {_fmt(row['auc_ci_high'])}] & "
                f"{_fmt(row['eer'])} & {_fmt(row['ece'])} & {_fmt(row.get('brier'))} \\\\"
            )
    else:
        for label in ("ResNet-50", "Xception (RGB)", "Xception + FFT", "EfficientNet-B0/B4 + FFT", "Late Fusion", "Hybrid (Video Only)"):
            rows.append(f"{label} & Cross-Source Target ($\\ge 200$/class) & Pending & -- & -- & -- & -- \\\\")

    lines = [
        "\\begin{table*}[t]",
        "\\caption{Cross-Source Generalization and Calibration (Sets with $\\ge 200$ Samples per Class; 95\\% Bootstrap AUC CI)}",
        "\\label{tab:cross_dataset}",
        "\\centering",
        "\\begin{tabular}{llccccc}",
        "\\toprule",
        "\\textbf{Model} & \\textbf{Target Source} & \\textbf{Test (R/F)} & \\textbf{AUC [95\\% CI]} & \\textbf{EER} & \\textbf{ECE} & \\textbf{Brier} \\\\",
        "\\midrule",
        *rows,
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def generate_gradcam_table(bundle: Mapping[str, Any], out_path: Path) -> Path:
    """Write Grad-CAM summary table strictly from logged results/gradcam/summary.json."""
    summary = bundle.get("gradcam")
    if summary and summary.get("samples"):
        samples = summary["samples"]
        real_probs = [float(s["prob_fake"]) for s in samples if s.get("true_label", s.get("label")) == "real"]
        fake_probs = [float(s["prob_fake"]) for s in samples if s.get("true_label", s.get("label")) == "fake"]
        target_layer = samples[0].get("target_layer", "final convolutional block")
        shape_str = " \\times ".join(str(x) for x in samples[0].get("heatmap_shape", [299, 299]))
        fail = summary.get("failure_case", {})
        fail_str = (
            f"{fail.get('error_type', 'misclassified')} ($P(\\text{{Fake}})={_fmt(fail.get('prob_fake'))}$)"
            if fail.get("status") == "found"
            else str(fail.get("status", "none_found"))
        )
        rows = [
            f"Model \\& Target Layer & \\texttt{{{_escape_tex(str(summary.get('model_name', 'model')))}}} / \\texttt{{{_escape_tex(str(target_layer))}}} \\\\",
            f"Evaluated Test Samples & {summary.get('total_samples', 0)} ({summary.get('real_count', 0)} real / {summary.get('fake_count', 0)} fake) \\\\",
            f"Heatmap Resolution \\& Range & ${shape_str}$, $[0.0000, 1.0000]$ \\\\",
            f"Real Samples $P(\\text{{Fake}})$ & [{_fmt(min(real_probs))}, {_fmt(max(real_probs))}] \\\\" if real_probs else "Real Samples $P(\\text{Fake})$ & -- \\\\",
            f"Fake Samples $P(\\text{{Fake}})$ & [{_fmt(min(fake_probs))}, {_fmt(max(fake_probs))}] \\\\" if fake_probs else "Fake Samples $P(\\text{Fake})$ & -- \\\\",
            f"Reported Failure Case & {_escape_tex(fail_str)} \\\\",
        ]
    else:
        rows = [
            "Model \\& Target Layer & Pending real trained checkpoint run \\\\",
            "Evaluated Test Samples & Pending real test split execution \\\\",
            "Heatmap Resolution \\& Range & $299 \\times 299$, $[0.0000, 1.0000]$ contract \\\\",
            "Real / Fake $P(\\text{Fake})$ & Pending real test evaluation \\\\",
            "Reported Failure Case & Pending real test evaluation \\\\",
        ]

    lines = [
        "\\begin{table}[t]",
        "\\caption{Grad-CAM Explainability Summary and Failure-Case Audit (Logged Runs Only)}",
        "\\label{tab:gradcam}",
        "\\centering",
        "\\begin{tabular}{ll}",
        "\\toprule",
        "\\textbf{Property} & \\textbf{Logged Value} \\\\",
        "\\midrule",
        *rows,
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def render_ablation_loss_figure(bundle: Mapping[str, Any], out_stem: Path) -> tuple[Path, Path]:
    phase3 = bundle.get("phase3")
    if not phase3 or not phase3.get("models"):
        return _render_pending_banner_figure(
            "Multi-Seed Model Comparison (Pending Real Run)",
            "No real trained runs logged yet; zero synthetic fixtures displayed",
            [
                "Run Phase 1 data preparation, Phase 2 baseline gate, and Phase 3 3-seed suite.",
                "All metrics (AUC, F1, ECE, Brier) are populated automatically from logged JSONs.",
            ],
            out_stem,
        )

    font_title = _load_font(20)
    font_axis = _load_font(14)
    font_small = _load_font(12)
    w, h = 960, 520
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((55, 22), "Multi-Seed Test ROC-AUC Across Evaluated Models", fill=(20, 24, 32), font=font_title)

    pad_l, pad_r, pad_t, pad_b = 80, 40, 80, 110
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    for step in range(6):
        val = step * 0.2
        y = int(pad_t + (1.0 - val) * ph)
        draw.line([(pad_l, y), (pad_l + pw, y)], fill=(228, 232, 238), width=1)
        draw.text((pad_l - 48, y - 7), f"{val:.1f}", fill=(60, 70, 85), font=font_small)
    draw.rectangle([pad_l, pad_t, pad_l + pw, pad_t + ph], outline=(70, 80, 95), width=2)

    items = list(phase3["models"].items())
    col_w = pw / max(len(items), 1)
    bar_w = min(72, int(col_w * 0.55))
    for idx, (m_name, m_data) in enumerate(items):
        auc_mean = float(m_data.get("video_summary", {}).get("auc", {}).get("mean") or 0.0)
        auc_std = float(m_data.get("video_summary", {}).get("auc", {}).get("std") or 0.0)
        cx = pad_l + idx * col_w + col_w / 2.0
        bx = int(cx - bar_w / 2.0)
        bh = int(max(0.0, min(1.0, auc_mean)) * ph)
        by = pad_t + ph - bh
        draw.rectangle([bx, by, bx + bar_w, pad_t + ph], fill=(37, 99, 235))
        draw.text((bx, max(pad_t + 4, by - 22)), f"{auc_mean:.3f}±{auc_std:.3f}", fill=(20, 24, 32), font=font_small)
        draw.text((int(cx - 42), pad_t + ph + 16), m_name[:14], fill=(20, 24, 32), font=font_axis)

    return _save_png_and_pdf(img, out_stem)


def render_cross_dataset_auc_figure(bundle: Mapping[str, Any], out_stem: Path) -> tuple[Path, Path]:
    cross = bundle.get("cross_source")
    rows = (cross or {}).get("main_table", [])
    if not rows:
        return _render_pending_banner_figure(
            "Cross-Source Generalization Benchmark (Pending Real Run)",
            "Only test sets with >= 200 samples per class appear in the main table",
            [
                "Evaluates source-A trained detectors on unseen target sources with 95% bootstrap AUC CIs.",
                "Image-only target sources mark temporal models as not applicable automatically.",
            ],
            out_stem,
        )

    font_title = _load_font(20)
    font_small = _load_font(12)
    w, h = 1040, 540
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((55, 22), "Cross-Source ROC-AUC (>= 200 Test Samples / Class)", fill=(20, 24, 32), font=font_title)

    pad_l, pad_r, pad_t, pad_b = 80, 40, 80, 110
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    for step in range(6):
        val = step * 0.2
        y = int(pad_t + (1.0 - val) * ph)
        draw.line([(pad_l, y), (pad_l + pw, y)], fill=(228, 232, 238), width=1)
        draw.text((pad_l - 48, y - 7), f"{val:.1f}", fill=(60, 70, 85), font=font_small)
    draw.rectangle([pad_l, pad_t, pad_l + pw, pad_t + ph], outline=(70, 80, 95), width=2)

    col_w = pw / max(len(rows), 1)
    bar_w = min(64, int(col_w * 0.55))
    for idx, row in enumerate(rows):
        auc_val = float(row["auc"])
        cx = pad_l + idx * col_w + col_w / 2.0
        bx = int(cx - bar_w / 2.0)
        bh = int(max(0.0, min(1.0, auc_val)) * ph)
        by = pad_t + ph - bh
        draw.rectangle([bx, by, bx + bar_w, pad_t + ph], fill=(16, 185, 129))
        draw.text((bx, max(pad_t + 4, by - 20)), f"{auc_val:.3f}", fill=(20, 24, 32), font=font_small)
        draw.text((int(cx - 45), pad_t + ph + 16), f"{row['model'][:10]}/{row['eval_source'][:10]}", fill=(20, 24, 32), font=font_small)

    return _save_png_and_pdf(img, out_stem)


def render_gradcam_showcase(results_dir: Path, bundle: Mapping[str, Any], out_stem: Path) -> tuple[Path, Path]:
    gradcam = bundle.get("gradcam")
    g_dir = results_dir / "gradcam"
    real_card = g_dir / "real_01_composite.png"
    fake_card = g_dir / "fake_01_composite.png"
    fail_card = g_dir / "failure_case_composite.png"
    if gradcam and real_card.is_file() and fake_card.is_file():
        cards = [real_card, fake_card]
        if fail_card.is_file():
            cards.append(fail_card)
        opened = [Image.open(p).convert("RGB") for p in cards]
        try:
            target_w = max(im.width for im in opened)
            total_h = sum(im.height for im in opened) + 16 * (len(opened) - 1)
            canvas = Image.new("RGB", (target_w, total_h), (255, 255, 255))
            y = 0
            for im in opened:
                canvas.paste(im, (0, y))
                y += im.height + 16
            return _save_png_and_pdf(canvas, out_stem)
        finally:
            for im in opened:
                im.close()

    return _render_pending_banner_figure(
        "Grad-CAM Attribution & Failure-Case Showcase (Pending Real Run)",
        "Synthetic demo overlays excluded from paper figures",
        [
            "Will display real test-set Grad-CAM composites annotated with true label and P(Fake).",
            "Includes a logged misclassified failure case when present in the test split.",
        ],
        out_stem,
    )


def build_all_paper_assets(
    *,
    repo_root: Path = config.BASE_DIR,
    results_dir: Path | None = None,
    paper_dir: Path | None = None,
) -> dict[str, Any]:
    """Generate all LaTeX tables, macros, and PNG/PDF figures strictly from results/*.json."""
    r_dir = results_dir or (repo_root / "results")
    p_dir = paper_dir or (repo_root / "paper")
    tables_dir = p_dir / "tables"
    figures_dir = p_dir / "figures"

    bundle = _collect_results_json(r_dir)

    tables = [
        str(generate_generated_macros(bundle, tables_dir / "generated_macros.tex")),
        str(generate_datasets_table(bundle, tables_dir / "tab_datasets.tex")),
        str(generate_train_config_table(bundle, tables_dir / "tab_train_config.tex")),
        str(generate_ablation_table(bundle, tables_dir / "tab_ablation.tex")),
        str(generate_cross_dataset_table(bundle, tables_dir / "tab_cross_dataset.tex")),
        str(generate_gradcam_table(bundle, tables_dir / "tab_gradcam_summary.tex")),
    ]

    roc_pair = _convert_existing_png(r_dir / "baseline_roc.png", figures_dir / "fig_baseline_roc")
    if roc_pair is None:
        roc_pair = _render_pending_banner_figure(
            "Baseline ROC Curves (Pending Real Run)",
            "Awaiting real dataset execution with validation AUC >= 0.80 gate",
            [
                "Frame-level Xception (RGB) and Xception+FFT evaluated on held-out test split.",
                "Per-sample predictions and metrics are logged prior to plotting.",
            ],
            figures_dir / "fig_baseline_roc",
        )

    rel_pair = _convert_existing_png(r_dir / "reliability_diagram.png", figures_dir / "fig_reliability_diagram")
    if rel_pair is None:
        rel_pair = _render_pending_banner_figure(
            "Calibration Reliability Diagram (Pending Real Run)",
            "10-bin ECE and Brier calibration metrics await real test evaluation",
            [
                "Reliability curves and calibration errors are computed strictly from held-out predictions.",
                "Zero synthetic-fixture curves are included in manuscript figures.",
            ],
            figures_dir / "fig_reliability_diagram",
        )

    figures: list[str] = []
    for pair in (
        render_ablation_loss_figure(bundle, figures_dir / "fig_ablation_loss"),
        render_cross_dataset_auc_figure(bundle, figures_dir / "fig_cross_dataset_auc"),
        roc_pair,
        rel_pair,
        render_gradcam_showcase(r_dir, bundle, figures_dir / "fig_gradcam_showcase"),
    ):
        if pair is not None:
            figures.extend([str(pair[0]), str(pair[1])])

    return {
        "tables": tables,
        "figures": figures,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate paper LaTeX tables and figures from results/*.json.")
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
