from __future__ import annotations

import json
from pathlib import Path
import subprocess

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_fixtures_moved_and_split_csvs_relative_only() -> None:
    assert (REPO_ROOT / "tests" / "fixtures" / "sample_videos").is_dir()
    assert (REPO_ROOT / "tests" / "fixtures" / "faces").is_dir()
    for csv_name in ("train.csv", "val.csv", "test.csv"):
        csv_text = (REPO_ROOT / "splits" / csv_name).read_text(encoding="utf-8")
        assert "DeepFake-main" not in csv_text
        assert "\\" not in csv_text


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


def test_weights_and_results_git_status_clean() -> None:
    proc = subprocess.run(
        ["git", "status", "--porcelain", "weights/", "results/"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    dirty_lines = [line for line in proc.stdout.splitlines() if line.strip()]
    assert dirty_lines == [], f"Tests modified tracked/untracked files under weights/ or results/: {dirty_lines}"
