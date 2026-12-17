from __future__ import annotations

import csv
import json
from pathlib import Path
import re
import shutil

import pymupdf
import pytest

from scripts.build_paper_pdf import build_html_from_main_tex
from scripts.make_paper_assets import build_all_paper_assets

REPO_ROOT = Path(__file__).resolve().parents[1]


def _parse_generated_macros(macros_path: Path) -> dict[str, str]:
    text = macros_path.read_text(encoding="utf-8")
    return dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", text))


def test_make_paper_assets_generates_tables_and_figures(tmp_path: Path) -> None:
    work_root = tmp_path / "repo"
    shutil.copytree(REPO_ROOT / "tests" / "fixtures" / "legacy_synthetic_results", work_root / "results")
    shutil.copytree(REPO_ROOT / "tests" / "fixtures" / "splits", work_root / "splits")
    shutil.copytree(REPO_ROOT / "demo", work_root / "demo")
    out_dir = work_root / "paper"
    summary = build_all_paper_assets(repo_root=work_root, paper_dir=out_dir)

    assert len(summary["tables"]) == 6
    assert len(summary["figures"]) == 10
    for path_str in summary["tables"] + summary["figures"]:
        p = Path(path_str)
        assert p.is_file(), f"Missing generated asset: {p}"
        assert p.stat().st_size > 0, f"Empty generated asset: {p}"


def test_generated_macros_match_logged_results() -> None:
    required_paths = [
        REPO_ROOT / "results" / "baseline.json",
        REPO_ROOT / "results" / "ablation_fft.json",
        REPO_ROOT / "results" / "hybrid.json",
        REPO_ROOT / "splits" / "split_summary.json",
    ]
    if not all(p.is_file() for p in required_paths):
        pytest.skip("Real results/ and splits/ not yet generated (synthetic artifacts quarantined)")

    macros = _parse_generated_macros(REPO_ROOT / "paper" / "tables" / "generated_macros.tex")

    baseline = json.loads((REPO_ROOT / "results" / "baseline.json").read_text(encoding="utf-8"))
    ablation = json.loads((REPO_ROOT / "results" / "ablation_fft.json").read_text(encoding="utf-8"))
    hybrid = json.loads((REPO_ROOT / "results" / "hybrid.json").read_text(encoding="utf-8"))
    splits = json.loads((REPO_ROOT / "splits" / "split_summary.json").read_text(encoding="utf-8"))
    gradcam = json.loads((REPO_ROOT / "demo" / "gradcam" / "summary.json").read_text(encoding="utf-8"))

    assert macros["BaselineTestAcc"] == f"{baseline['accuracy']:.4f}"
    assert macros["BaselineTestAuc"] == f"{baseline['auc']:.4f}"
    assert macros["BaselineTestLoss"] == f"{baseline['loss']:.4f}"
    assert macros["AblationBaseTrainLoss"] == f"{ablation['rgb_baseline']['train_loss']:.4f}"
    assert macros["AblationFftTrainLoss"] == f"{ablation['rgb_fft_fusion']['train_loss']:.4f}"
    assert macros["HybridTrainLoss"] == f"{hybrid['train_loss_last_epoch']:.4f}"
    assert macros["HybridValLoss"] == f"{hybrid['val_loss_best']:.4f}"
    assert macros["HybridTestAuc"] == f"{hybrid['auc']:.4f}"
    assert macros["HybridTestSamples"] == str(hybrid["sample_counts"]["total"])
    assert macros["SplitTrainTotal"] == str(splits["train"]["total"])
    assert macros["SplitValTotal"] == str(splits["val"]["total"])
    assert macros["SplitTestTotal"] == str(splits["test"]["total"])
    assert macros["GradCamTotalSamples"] == str(gradcam["total_samples"])


def test_tab_ablation_and_cross_dataset_no_fabricated_rows() -> None:
    cross_csv = REPO_ROOT / "results" / "cross_dataset.csv"
    if not cross_csv.is_file():
        pytest.skip("Real results/cross_dataset.csv not yet generated (synthetic artifacts quarantined)")

    tab_ablation = (REPO_ROOT / "paper" / "tables" / "tab_ablation.tex").read_text(encoding="utf-8")
    assert "0.6480" not in tab_ablation
    assert "--" in tab_ablation

    tab_cross = (REPO_ROOT / "paper" / "tables" / "tab_cross_dataset.tex").read_text(encoding="utf-8")
    with cross_csv.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 12
    for row in rows:
        auc_str = f"{float(row['auc']):.4f}"
        ece_str = f"{float(row['ece']):.4f}"
        assert auc_str in tab_cross
        assert ece_str in tab_cross
    assert "0.0000" in tab_cross


def test_paper_main_tex_inputs_figures_and_macros_resolve() -> None:
    paper_dir = REPO_ROOT / "paper"
    tex = (paper_dir / "main.tex").read_text(encoding="utf-8")

    for forbidden in ("96.4\\%", "0.987", "94.1\\%", "91.8\\%", "84.2\\%", "81.5\\%", "0.6480", "Flask"):
        assert forbidden not in tex, f"Forbidden ungrounded claim present: {forbidden}"

    inputs = re.findall(r"\\input\{([^}]+)\}", tex)
    assert "tables/generated_macros.tex" in inputs
    for rel in inputs:
        assert (paper_dir / rel).is_file(), f"Missing \\input file: {rel}"

    figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
    assert len(figs) == 5
    for rel in figs:
        assert (paper_dir / rel).is_file(), f"Missing figure file: {rel}"

    macros = set(_parse_generated_macros(paper_dir / "tables" / "generated_macros.tex").keys())
    used = set(re.findall(r"\\(?:Split|Baseline|Ablation|Hybrid|Cross|GradCam|GitCommit|Run)\w*", tex))
    missing_macros = [u.lstrip("\\") for u in used if u.lstrip("\\") not in macros]
    assert missing_macros == []

    assert "\\bibitem{rossler2019faceforensics}" in tex
    assert "\\bibitem{qian2020thinking}" in tex


def test_claims_to_evidence_maps_macros() -> None:
    claims_text = (REPO_ROOT / "CLAIMS_TO_EVIDENCE.md").read_text(encoding="utf-8")
    assert "results/baseline.json" in claims_text
    assert "results/ablation_fft.json" in claims_text
    assert "results/hybrid.json" in claims_text
    assert "results/cross_dataset.csv" in claims_text
    assert "demo/gradcam/summary.json" in claims_text
    assert "splits/split_summary.json" in claims_text


def test_updated_paper_pdf_and_html_consistency() -> None:
    html_text = build_html_from_main_tex(REPO_ROOT / "paper")
    assert "TABLE I" in html_text
    assert "TABLE VII" in html_text
    assert "Fig. 6." in html_text
    assert "[19]" in html_text

    if not (REPO_ROOT / "results" / "baseline.json").is_file():
        pytest.skip("Real results not yet generated (synthetic artifacts quarantined)")

    for pdf_path in (
        REPO_ROOT / "DeepFake_Detection_Paper.pdf",
        REPO_ROOT / "paper" / "DeepFake_Detection_Paper.pdf",
    ):
        assert pdf_path.is_file()
        assert pdf_path.stat().st_size > 100_000
        doc = pymupdf.open(pdf_path)
        full_text = "\n".join(page.get_text() for page in doc)
        assert len(doc) == 7
        for forbidden in ("96.4%", "0.987", "94.1%", "91.8%", "84.2%", "81.5%", "0.6480", "Flask"):
            assert forbidden not in full_text
        for required in ("0.6862", "0.6725", "0.6521", "backbone.conv4.pointwise", "FastAPI"):
            assert required in full_text

