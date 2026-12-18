from __future__ import annotations

import json
from pathlib import Path
import re
import shutil

import pymupdf

from scripts.build_paper_pdf import build_html_from_main_tex
from scripts.make_paper_assets import build_all_paper_assets

REPO_ROOT = Path(__file__).resolve().parents[1]


def _parse_generated_macros(macros_path: Path) -> dict[str, str]:
    text = macros_path.read_text(encoding="utf-8")
    return dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", text))


def test_make_paper_assets_generates_live_pending_and_populated_tmp(tmp_path: Path) -> None:
    live_out_dir = tmp_path / "live_paper"
    live_summary = build_all_paper_assets(repo_root=REPO_ROOT, paper_dir=live_out_dir)
    assert len(live_summary["tables"]) == 6
    assert len(live_summary["figures"]) == 10
    for path_str in live_summary["tables"] + live_summary["figures"]:
        p = Path(path_str)
        assert p.is_file(), f"Missing generated live asset: {p}"
        assert p.stat().st_size > 0, f"Empty generated live asset: {p}"

    work_root = tmp_path / "populated_repo"
    shutil.copytree(REPO_ROOT / "tests" / "fixtures" / "legacy_synthetic_results", work_root / "results")
    shutil.copytree(REPO_ROOT / "tests" / "fixtures" / "splits", work_root / "splits")
    shutil.copytree(REPO_ROOT / "demo", work_root / "demo")
    pop_summary = build_all_paper_assets(repo_root=work_root, paper_dir=work_root / "paper")
    assert len(pop_summary["tables"]) == 6
    assert len(pop_summary["figures"]) == 10


def test_live_generated_macros_and_tables_contain_no_synthetic_numbers() -> None:
    macros = _parse_generated_macros(REPO_ROOT / "paper" / "tables" / "generated_macros.tex")
    gradcam = json.loads((REPO_ROOT / "demo" / "gradcam" / "summary.json").read_text(encoding="utf-8"))

    assert macros["GradCamTotalSamples"] == str(gradcam["total_samples"])
    assert macros["BaselineTestAuc"] == "--"
    assert macros["SplitTrainTotal"] == "Pending"

    tab_ablation = (REPO_ROOT / "paper" / "tables" / "tab_ablation.tex").read_text(encoding="utf-8")
    tab_cross = (REPO_ROOT / "paper" / "tables" / "tab_cross_dataset.tex").read_text(encoding="utf-8")
    for forbidden in ("0.6862", "0.6725", "0.6521", "0.6480", "0.5000", "0.5625", "0.7431"):
        assert forbidden not in tab_ablation
        assert forbidden not in tab_cross
    assert "Pending" in tab_ablation
    assert "Pending" in tab_cross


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


def test_claims_to_evidence_maps_current_artifacts() -> None:
    claims_text = (REPO_ROOT / "CLAIMS_TO_EVIDENCE.md").read_text(encoding="utf-8")
    assert "results/summary.md" in claims_text
    assert "demo/gradcam/summary.json" in claims_text
    assert "datasets/phase1_pipeline.py" in claims_text
    assert "training/diagnostics.py" in claims_text
    assert "training/real_baseline.py" in claims_text


def test_updated_paper_pdf_and_html_consistency() -> None:
    html_text = build_html_from_main_tex(REPO_ROOT / "paper")
    assert "TABLE I" in html_text
    assert "TABLE VII" in html_text
    assert "Fig. 6." in html_text
    assert "[19]" in html_text

    for pdf_path in (
        REPO_ROOT / "DeepFake_Detection_Paper.pdf",
        REPO_ROOT / "paper" / "DeepFake_Detection_Paper.pdf",
    ):
        assert pdf_path.is_file()
        assert pdf_path.stat().st_size > 100_000
        doc = pymupdf.open(pdf_path)
        full_text = "\n".join(page.get_text() for page in doc)
        assert len(doc) >= 6
        for forbidden in ("96.4%", "0.987", "94.1%", "91.8%", "84.2%", "81.5%", "0.6480", "Flask", "0.6862", "0.6725", "0.6521"):
            assert forbidden not in full_text
        for required in ("data/raw/manifest.csv", "preds_baseline.csv", "backbone.conv4.pointwise", "FastAPI"):
            assert required in full_text
