from __future__ import annotations

import json
from pathlib import Path
import re

from PIL import Image
import pymupdf

from scripts.build_paper_pdf import build_html_from_main_tex
from scripts.make_paper_assets import build_all_paper_assets

REPO_ROOT = Path(__file__).resolve().parents[1]


def _parse_generated_macros(macros_path: Path) -> dict[str, str]:
    text = macros_path.read_text(encoding="utf-8")
    return dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", text))


def test_make_paper_assets_generates_live_pending_and_populated_from_results_json(tmp_path: Path) -> None:
    live_out_dir = tmp_path / "live_paper"
    live_summary = build_all_paper_assets(repo_root=REPO_ROOT, paper_dir=live_out_dir)
    assert len(live_summary["tables"]) == 6
    assert len(live_summary["figures"]) == 10
    for path_str in live_summary["tables"] + live_summary["figures"]:
        p = Path(path_str)
        assert p.is_file(), f"Missing generated live asset: {p}"
        assert p.stat().st_size > 0, f"Empty generated live asset: {p}"

    r_dir = tmp_path / "results"
    (r_dir / "gradcam").mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (120, 60), color=(20, 80, 120)).save(r_dir / "gradcam" / "real_01_composite.png")
    Image.new("RGB", (120, 60), color=(180, 40, 40)).save(r_dir / "gradcam" / "fake_01_composite.png")
    Image.new("RGB", (120, 60), color=(160, 110, 40)).save(r_dir / "gradcam" / "failure_case_composite.png")

    (r_dir / "split_summary.json").write_text(
        json.dumps(
            {
                "train": {"videos_real": 400, "videos_fake": 400, "videos_total": 800, "unique_groups": 320},
                "val": {"videos_real": 50, "videos_fake": 50, "videos_total": 100, "unique_groups": 40},
                "test": {"videos_real": 50, "videos_fake": 50, "videos_total": 100, "unique_groups": 40},
            }
        ),
        encoding="utf-8",
    )
    (r_dir / "baseline.json").write_text(
        json.dumps({"seed": 42, "video_metrics": {"auc": 0.8712, "accuracy": 0.8100, "eer": 0.1900, "ece": 0.0421, "brier": 0.1310}}),
        encoding="utf-8",
    )
    (r_dir / "real_baseline_xception_fft.json").write_text(
        json.dumps({"seed": 42, "video_metrics": {"auc": 0.8954, "accuracy": 0.8350, "eer": 0.1650, "ece": 0.0380, "brier": 0.1180}}),
        encoding="utf-8",
    )
    (r_dir / "phase3_experiments_summary.json").write_text(
        json.dumps(
            {
                "models": {
                    "xception": {"video_summary": {"auc": {"mean": 0.8712, "std": 0.0110}, "f1": {"mean": 0.8100, "std": 0.0120}, "ece": {"mean": 0.0421, "std": 0.0040}, "brier": {"mean": 0.1310, "std": 0.0080}}},
                    "xception_fft": {"video_summary": {"auc": {"mean": 0.8954, "std": 0.0095}, "f1": {"mean": 0.8350, "std": 0.0102}, "ece": {"mean": 0.0380, "std": 0.0031}, "brier": {"mean": 0.1180, "std": 0.0070}}},
                },
                "skipped_models": {"hybrid": {"status": "not_applicable"}},
            }
        ),
        encoding="utf-8",
    )
    (r_dir / "ablation_summary.json").write_text(
        json.dumps(
            {
                "ablations": {
                    "fft": {"delta_video": {"auc": {"mean": 0.0242, "std": 0.0050}, "f1": {"mean": 0.0250, "std": 0.0060}, "ece": {"mean": -0.0041, "std": 0.0020}, "brier": {"mean": -0.0130, "std": 0.0030}}},
                    "bilstm": {"skipped": True, "status": "not_applicable"},
                }
            }
        ),
        encoding="utf-8",
    )
    (r_dir / "cross_source_evaluation.json").write_text(
        json.dumps(
            {
                "sample_counts": {"Celeb-DF-v2": {"videos_real": 250, "videos_fake": 250, "videos_total": 500}},
                "main_table": [
                    {
                        "model": "xception_fft",
                        "eval_source": "Celeb-DF-v2",
                        "samples_real": 250,
                        "samples_fake": 250,
                        "auc": 0.7810,
                        "auc_ci_low": 0.7400,
                        "auc_ci_high": 0.8220,
                        "eer": 0.2850,
                        "ece": 0.0810,
                        "brier": 0.1940,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (r_dir / "gradcam" / "summary.json").write_text(
        json.dumps(
            {
                "model_name": "xception_fft",
                "total_samples": 10,
                "real_count": 5,
                "fake_count": 5,
                "samples": [{"true_label": "real", "prob_fake": 0.12, "target_layer": "backbone.conv4.pointwise", "heatmap_shape": [299, 299]}, {"true_label": "fake", "prob_fake": 0.89, "target_layer": "backbone.conv4.pointwise", "heatmap_shape": [299, 299]}],
                "failure_case": {"status": "found", "error_type": "false_positive", "prob_fake": 0.63},
            }
        ),
        encoding="utf-8",
    )

    pop_paper = tmp_path / "pop_paper"
    pop_summary = build_all_paper_assets(repo_root=REPO_ROOT, results_dir=r_dir, paper_dir=pop_paper)
    assert len(pop_summary["tables"]) == 6
    assert len(pop_summary["figures"]) == 10
    macros = _parse_generated_macros(pop_paper / "tables" / "generated_macros.tex")
    assert macros["BaselineTestAuc"] == "0.8712"
    assert macros["XceptionFftTestAuc"] == "0.8954"
    assert macros["SplitGrandTotal"] == "1000"
    assert macros["CrossMainTableCount"] == "1"
    assert macros["GradCamFailureStatus"] == "found"


def test_make_paper_assets_rejects_synthetic_markers_in_results_json(tmp_path: Path) -> None:
    r_dir = tmp_path / "results_bad"
    r_dir.mkdir(parents=True, exist_ok=True)
    (r_dir / "baseline.json").write_text(
        json.dumps({"dataset": "synthetic_dummy", "video_metrics": {"auc": 0.99}}),
        encoding="utf-8",
    )
    out_paper = tmp_path / "paper_bad"
    build_all_paper_assets(repo_root=REPO_ROOT, results_dir=r_dir, paper_dir=out_paper)
    macros = _parse_generated_macros(out_paper / "tables" / "generated_macros.tex")
    assert macros["BaselineTestAuc"] == "--"


def test_live_generated_macros_and_tables_contain_no_synthetic_numbers() -> None:
    macros = _parse_generated_macros(REPO_ROOT / "paper" / "tables" / "generated_macros.tex")
    assert macros["BaselineTestAuc"] == "--"
    assert macros["SplitTrainTotal"] == "Pending"
    assert macros["GradCamTotalSamples"] == "Pending"

    tab_ablation = (REPO_ROOT / "paper" / "tables" / "tab_ablation.tex").read_text(encoding="utf-8")
    tab_cross = (REPO_ROOT / "paper" / "tables" / "tab_cross_dataset.tex").read_text(encoding="utf-8")
    for forbidden in ("0.6862", "0.6725", "0.6521", "0.6480", "0.5000", "0.5625", "0.7431", "0.4942", "0.4956"):
        assert forbidden not in tab_ablation
        assert forbidden not in tab_cross
    assert "Pending" in tab_ablation
    assert "Pending" in tab_cross


def test_paper_main_tex_inputs_figures_macros_and_clean_prose() -> None:
    paper_dir = REPO_ROOT / "paper"
    tex = (paper_dir / "main.tex").read_text(encoding="utf-8")

    for forbidden in (
        "96.4\\%",
        "0.987",
        "94.1\\%",
        "91.8\\%",
        "84.2\\%",
        "81.5\\%",
        "0.6480",
        "Flask",
        "pytest",
        "manifest.csv",
        "GitCommit",
        ".py",
        ".json",
        ".pth",
        "tests/fixtures",
    ):
        assert forbidden not in tex, f"Forbidden token present in main.tex: {forbidden}"

    assert tex.count("https://github.com/krishkantrai27/Deep_Fake") == 1

    inputs = re.findall(r"\\input\{([^}]+)\}", tex)
    assert "tables/generated_macros.tex" in inputs
    for rel in inputs:
        assert (paper_dir / rel).is_file(), f"Missing \\input file: {rel}"

    figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
    assert len(figs) == 5
    for rel in figs:
        assert (paper_dir / rel).is_file(), f"Missing figure file: {rel}"

    macros = set(_parse_generated_macros(paper_dir / "tables" / "generated_macros.tex").keys())
    used = set(re.findall(r"\\(?:Split|Baseline|XceptionFft|PhaseThree|Cross|GradCam|Run)\w*", tex))
    missing_macros = [u.lstrip("\\") for u in used if u.lstrip("\\") not in macros]
    assert missing_macros == []

    for cite_key in (
        "rossler2019faceforensics",
        "qian2020thinking",
        "ojha2023universal",
        "wang2023dire",
        "wang2023altfreezing",
        "yan2024lsda",
        "yan2024df40",
        "yan2025effort",
    ):
        assert f"\\bibitem{{{cite_key}}}" in tex


def test_claims_to_evidence_maps_results_json_keys() -> None:
    claims_text = (REPO_ROOT / "CLAIMS_TO_EVIDENCE.md").read_text(encoding="utf-8")
    for required in (
        "results/split_summary.json",
        "results/phase3_experiments_summary.json",
        "results/ablation_summary.json",
        "results/cross_source_evaluation.json",
        "results/gradcam/summary.json",
    ):
        assert required in claims_text


def test_updated_paper_pdf_and_html_consistency() -> None:
    html_text = build_html_from_main_tex(REPO_ROOT / "paper")
    assert "TABLE I" in html_text
    assert "TABLE VI" in html_text
    assert "[25]" in html_text

    for pdf_path in (
        REPO_ROOT / "DeepFake_Detection_Paper.pdf",
        REPO_ROOT / "paper" / "DeepFake_Detection_Paper.pdf",
    ):
        assert pdf_path.is_file()
        assert pdf_path.stat().st_size > 100_000
        doc = pymupdf.open(pdf_path)
        full_text = "\n".join(page.get_text() for page in doc)
        assert len(doc) >= 4
        for forbidden in ("96.4%", "0.987", "94.1%", "91.8%", "84.2%", "81.5%", "0.6480", "Flask", "0.6862", "0.6725", "0.6521", "pytest", "manifest.csv"):
            assert forbidden not in full_text
        for required in ("github.com/krishkantrai27/Deep_Fake", "FastAPI", "DF40", "Effort"):
            assert required in full_text
