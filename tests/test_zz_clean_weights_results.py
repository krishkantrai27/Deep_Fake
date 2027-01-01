from __future__ import annotations

import json
from pathlib import Path
import subprocess

REPO_ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC_MARKERS = (
    "synthetic_dummy",
    "dummy_images",
    "dummy_id_",
    "face_crops",
    "sample_videos",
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


def test_fixtures_quarantined_and_split_csvs_relative_only() -> None:
    assert (REPO_ROOT / "tests" / "fixtures" / "sample_videos").is_dir()
    assert (REPO_ROOT / "tests" / "fixtures" / "faces").is_dir()
    assert (REPO_ROOT / "tests" / "fixtures" / "splits").is_dir()
    assert (REPO_ROOT / "tests" / "fixtures" / "legacy_synthetic_results").is_dir()
    for csv_name in ("train.csv", "val.csv", "test.csv"):
        csv_text = (REPO_ROOT / "tests" / "fixtures" / "splits" / csv_name).read_text(encoding="utf-8")
        assert "DeepFake-main" not in csv_text
        assert "\\" not in csv_text


def test_no_synthetic_data_in_active_splits_or_results() -> None:
    splits_dir = REPO_ROOT / "splits"
    for path in splits_dir.glob("*"):
        if path.name == ".gitkeep" or not path.is_file():
            continue
        text = path.read_text(encoding="utf-8").lower()
        for marker in SYNTHETIC_MARKERS:
            assert marker not in text, f"Synthetic marker {marker!r} found in {path}"

    results_dir = REPO_ROOT / "results"
    forbidden_metrics = (
        "0.6862",
        "0.6725",
        "0.6521",
        "0.5625",
        "0.7431",
    )
    doc_safe_markers = {
        "tests/fixtures",
        "tests\\fixtures",
    }
    for legacy_name in ("baseline.json", "ablation_fft.json", "hybrid.json", "cross_dataset.csv", "summary.md"):
        assert not (results_dir / legacy_name).exists(), f"Legacy file {legacy_name} should be in archive_synthetic/"

    for path in results_dir.rglob("*"):
        if "archive_synthetic" in path.parts:
            continue
        if not path.is_file() or path.suffix.lower() not in {".json", ".csv", ".md"}:
            continue
        text = path.read_text(encoding="utf-8").lower()
        if "predictions" not in path.parts:
            for forbidden in forbidden_metrics:
                assert forbidden not in text, f"Synthetic metric {forbidden!r} found in {path}"
        for marker in SYNTHETIC_MARKERS:
            if path.suffix.lower() == ".md" and marker in doc_safe_markers:
                continue
            assert marker.lower() not in text, f"Synthetic result content {marker!r} found in {path}"


def test_nothing_reads_from_archive_synthetic() -> None:
    assert (REPO_ROOT / "results" / "archive_synthetic" / "summary.md").is_file()
    for folder_name in ("scripts", "training", "datasets", "explainability", "inference", "paper"):
        folder = REPO_ROOT / folder_name
        for file_path in folder.rglob("*"):
            if not file_path.is_file() or file_path.suffix.lower() not in {".py", ".tex", ".ps1", ".sh"}:
                continue
            content = file_path.read_text(encoding="utf-8", errors="ignore")
            if file_path.name == "make_paper_assets.py":
                assert "results/archive_synthetic" not in content
                continue
            assert "archive_synthetic" not in content, f"Unexpected reference in {file_path}"


def test_colab_and_phase12_shell_artifacts_valid() -> None:
    sh_path = REPO_ROOT / "scripts" / "run_phase12.sh"
    sh_bytes = sh_path.read_bytes()
    assert b"\r\n" not in sh_bytes
    sh_text = sh_bytes.decode("utf-8")
    assert "\\" not in sh_text
    for token in (
        "set -e",
        "FFPP_ROOT",
        "CELEBDF_ROOT",
        "DFDC_ROOT",
        "DEVICE",
        "datasets.build_manifest",
        "video.preprocess",
        "datasets.splits",
        "scripts/data_sanity.py",
        "training.overfit_test",
        "training.real_baseline",
        "--small",
    ):
        assert token in sh_text

    req_text = (REPO_ROOT / "requirements-colab.txt").read_text(encoding="utf-8")
    for pkg in ("torch==", "timm==", "facenet-pytorch==", "opencv-python-headless==", "scikit-learn=="):
        assert pkg in req_text

    nb = json.loads((REPO_ROOT / "notebooks" / "phase12_colab.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    joined_src = "\n".join("".join(cell.get("source", [])) for cell in nb["cells"])
    assert "scripts/run_phase12.sh --small" in joined_src


def test_weights_git_status_clean() -> None:
    proc = subprocess.run(
        ["git", "status", "--porcelain", "weights/"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    dirty_lines = [line for line in proc.stdout.splitlines() if line.strip()]
    assert dirty_lines == [], f"Tests modified tracked/untracked files under weights/: {dirty_lines}"
