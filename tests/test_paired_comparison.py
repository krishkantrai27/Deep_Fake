from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from training.metrics import bootstrap_auc_ci, paired_bootstrap_auc_diff_ci
from training.paired_comparison import run_paired_comparison

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_paired_bootstrap_resamples_by_video_not_frame() -> None:
    rng = np.random.default_rng(11)
    base_scores_a = [0.15, 0.28, 0.42, 0.55, 0.66, 0.22, 0.37, 0.51, 0.64, 0.77, 0.84, 0.91]
    base_scores_b = [0.18, 0.25, 0.46, 0.50, 0.68, 0.24, 0.41, 0.49, 0.67, 0.74, 0.88, 0.90]
    base_labels = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]

    vids_16: list[str] = []
    probs_a_16: list[float] = []
    probs_b_16: list[float] = []
    labels_16: list[int] = []

    for idx, (sa, sb, lbl) in enumerate(zip(base_scores_a, base_scores_b, base_labels)):
        vid = f"vid_{idx:02d}"
        for _ in range(16):
            vids_16.append(vid)
            probs_a_16.append(float(np.clip(sa + rng.normal(0.0, 0.002), 0.01, 0.99)))
            probs_b_16.append(float(np.clip(sb + rng.normal(0.0, 0.002), 0.01, 0.99)))
            labels_16.append(lbl)

    vids_64 = vids_16 * 4
    probs_a_64 = probs_a_16 * 4
    probs_b_64 = probs_b_16 * 4
    labels_64 = labels_16 * 4

    res_16 = paired_bootstrap_auc_diff_ci(
        vids_16,
        probs_a_16,
        probs_b_16,
        labels_16,
        n_bootstrap=400,
        seed=42,
    )
    res_64 = paired_bootstrap_auc_diff_ci(
        vids_64,
        probs_a_64,
        probs_b_64,
        labels_64,
        n_bootstrap=400,
        seed=42,
    )

    assert res_16["resampling_unit"] == "video"
    assert res_16["paired"] is True
    assert res_16["n_videos"] == 12
    assert res_64["n_videos"] == 12
    assert res_16["auc_a"] == res_64["auc_a"]
    assert res_16["auc_b"] == res_64["auc_b"]
    assert res_16["auc_diff"] == res_64["auc_diff"]
    assert res_16["auc_diff_ci_95"] == res_64["auc_diff_ci_95"]
    assert res_16["p_value_two_sided"] == res_64["p_value_two_sided"]

    _, frame_lo_64, frame_hi_64 = bootstrap_auc_ci(
        probs_a_64,
        labels_64,
        video_ids=None,
        n_bootstrap=400,
        seed=42,
    )
    _, video_lo_64, video_hi_64 = bootstrap_auc_ci(
        probs_a_64,
        labels_64,
        video_ids=vids_64,
        aggregate="video",
        n_bootstrap=400,
        seed=42,
    )
    assert (video_hi_64 - video_lo_64) > (frame_hi_64 - frame_lo_64)


def test_paired_bootstrap_resamples_same_videos_for_both_models() -> None:
    vids = [f"v_{i:02d}" for i in range(16)]
    labels = [0] * 8 + [1] * 8
    scores = [0.10, 0.20, 0.30, 0.45, 0.55, 0.65, 0.40, 0.50, 0.42, 0.52, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90]

    identical_res = paired_bootstrap_auc_diff_ci(
        vids,
        scores,
        scores,
        labels,
        n_bootstrap=300,
        seed=42,
    )
    assert identical_res["auc_diff"] == 0.0
    assert identical_res["auc_diff_ci_95"] == [0.0, 0.0]
    assert identical_res["auc_diff_bootstrap_std"] == 0.0


def test_phase2_paired_comparison_json_matches_phase2_results(tmp_path: Path) -> None:
    paired_path = REPO_ROOT / "results" / "paired_comparison.json"
    assert paired_path.is_file()
    payload = json.loads(paired_path.read_text(encoding="utf-8"))

    assert payload["baseline_model"] == "xception"
    assert payload["treatment_model"] == "xception_fft"
    assert payload["n_folds"] == 5
    assert payload["pooled_video_comparison"]["pooled_test_videos"] == 386
    assert payload["pooled_video_comparison"]["real_videos"] == 76
    assert payload["pooled_video_comparison"]["fake_videos"] == 310
    assert payload["pooled_video_comparison"]["resampling_unit"] == "video"
    assert payload["pooled_video_comparison"]["paired"] is True

    ci_lo, ci_hi = payload["pooled_video_comparison"]["auc_diff_ci_95"]
    assert ci_lo <= payload["pooled_video_comparison"]["auc_diff"] <= ci_hi
    assert ci_lo < 0.0 < ci_hi

    recomputed = run_paired_comparison(
        results_dir=REPO_ROOT / "results",
        output_path=tmp_path / "paired_comparison.json",
    )
    assert recomputed["fold_auc_diff"] == payload["fold_auc_diff"]
    assert recomputed["pooled_video_comparison"] == payload["pooled_video_comparison"]
