# Claims-to-Evidence Mapping (`paper/main.tex`)

Every number, macro, table cell, and figure in [`paper/main.tex`](file:///d:/DeepFake-main/paper/main.tex) is generated automatically by [`scripts/make_paper_assets.py`](file:///d:/DeepFake-main/scripts/make_paper_assets.py) from logged JSON files under [`results/`](file:///d:/DeepFake-main/results) with zero manual transcription.

Legacy synthetic-fixture runs remain quarantined under [`tests/fixtures/legacy_synthetic_results/`](file:///d:/DeepFake-main/tests/fixtures/legacy_synthetic_results) and [`tests/fixtures/splits/`](file:///d:/DeepFake-main/tests/fixtures/splits). Any JSON containing synthetic markers (`synthetic_dummy`, `sample_video_`, `face_crops`, `tests/fixtures`) is excluded by `scripts/make_paper_assets.py`.

---

## 1. Empirical Results Mapping (`results/*.json` -> Paper Macros & Tables)

| Paper Location | Macro / Table Column | Current Logged Value | Target `results/*.json` File | Exact JSON Key Path |
|---|---|---|---|---|
| Abstract, Table I (`tab:datasets`) | `\SplitTrainTotal`, `\SplitTrainReal`, `\SplitTrainFake` | `Pending` / `--` | `results/split_summary.json` | `train.videos_total`, `train.videos_real`, `train.videos_fake` |
| Table I (`tab:datasets`) | `\SplitValTotal`, `\SplitValReal`, `\SplitValFake` | `Pending` / `--` | `results/split_summary.json` | `val.videos_total`, `val.videos_real`, `val.videos_fake` |
| Table I (`tab:datasets`) | `\SplitTestTotal`, `\SplitTestReal`, `\SplitTestFake`, `\SplitGrandTotal` | `Pending` / `--` | `results/split_summary.json` | `test.videos_total`, `test.videos_real`, `test.videos_fake`, sum across splits |
| Abstract, Table III (`tab:ablation`) | `\BaselineTestAuc`, `\BaselineTestAcc`, `\BaselineTestEer`, `\BaselineTestEce`, `\BaselineTestBrier` | `--` (`Pending`) | `results/baseline.json` or `results/real_baseline_xception.json` | `video_metrics.auc`, `video_metrics.accuracy`, `video_metrics.eer`, `video_metrics.ece`, `video_metrics.brier` |
| Table III (`tab:ablation`) | `\XceptionFftTestAuc`, `\XceptionFftTestEce` | `--` (`Pending`) | `results/real_baseline_xception_fft.json` | `video_metrics.auc`, `video_metrics.ece` |
| Table III (`tab:ablation`), Fig. 2 | `\PhaseThreeXcepAuc`, `\PhaseThreeFftAuc`, `\PhaseThreeHybridAuc`, model mean $\pm$ std | `Pending` / `--` | `results/phase3_experiments_summary.json` | `models.<model_name>.video_summary.<metric>.{mean,std}` |
| Table III (`tab:ablation`) | Single-change ablation $\Delta$ (mean $\pm$ std over seeds `42, 101, 202`) | `Pending` | `results/ablation_summary.json` | `ablations.<ablation_name>.delta_video.<metric>.{mean,std}` |
| Table IV (`tab:cross_dataset`), Fig. 4 | `\CrossMainTableCount`, cross-source AUC [95% CI], EER, ECE, Brier ($\ge 200$/class) | `0` / `Pending` | `results/cross_source_evaluation.json` | `main_table[*].{model,eval_source,samples_real,samples_fake,auc,auc_ci_low,auc_ci_high,eer,ece,brier}` |
| Table V (`tab:gradcam`), Fig. 6 | `\GradCamTotalSamples`, `\GradCamRealCount`, `\GradCamFakeCount`, `\GradCamLayer`, `\GradCamMinProb`, `\GradCamMaxProb`, `\GradCamFailureStatus` | `Pending` / `--` | `results/gradcam/summary.json` | `total_samples`, `real_count`, `fake_count`, `samples[0].target_layer`, `min/max(samples[*].prob_fake)`, `failure_case.status` |
| Fig. 3, Fig. 5 | ROC & calibration reliability figures | `Pending Real Run` banner | `results/baseline_roc.png`, `results/reliability_diagram.png` | Converted directly when generated from logged real evaluation runs |

---

## 2. Protocol Constants & Architectural Claims

| Claim in Paper | Source Module / Config | Exact Symbol / Key |
|---|---|---|
| Balanced subset caps (`500` videos / `5,000` images per class per source) & HF `streaming=True` | [`configs/data.yaml`](file:///d:/DeepFake-main/configs/data.yaml), [`datasets/data_layer.py`](file:///d:/DeepFake-main/datasets/data_layer.py) | `DEFAULT_MAX_VIDEOS_PER_CLASS = 500`, `DEFAULT_MAX_IMAGES_PER_CLASS = 5000`, `stream_huggingface_source` |
| Union-Find 80:10:10 splitting when group IDs exist; item-level limitation when absent | [`datasets/splits.py`](file:///d:/DeepFake-main/datasets/splits.py), [`datasets/data_layer.py`](file:///d:/DeepFake-main/datasets/data_layer.py) | `_DisjointSet`, `split_by_identity`, `verify_no_identity_leakage`, `NO_GROUP_IDS_LIMITATION` |
| Image-only automatic skipping of temporal models & temporal ablations | [`datasets/data_layer.py`](file:///d:/DeepFake-main/datasets/data_layer.py), [`training/train_baselines.py`](file:///d:/DeepFake-main/training/train_baselines.py), [`training/ablation.py`](file:///d:/DeepFake-main/training/ablation.py) | `filter_models_for_sources`, `is_temporal_model_applicable` |
| `299x299` MTCNN alignment, `T=16` uniform frames, `cutoff_ratio=0.15`, `eps=1e-8` | [`image/face_aligner.py`](file:///d:/DeepFake-main/image/face_aligner.py), [`frequency/fft.py`](file:///d:/DeepFake-main/frequency/fft.py), [`app/config.py`](file:///d:/DeepFake-main/app/config.py) | `IMAGE_SIZE = 299`, `NUM_FRAMES = 16`, `create_highpass_radial_mask`, `fft_channel` |
| Six evaluated models + VRAM-based EfficientNet-B0/B4+FFT selection (`< 20 GB` -> `b0`) | [`models/__init__.py`](file:///d:/DeepFake-main/models/__init__.py), [`models/efficientnet_model.py`](file:///d:/DeepFake-main/models/efficientnet_model.py), [`training/phase3_experiments.py`](file:///d:/DeepFake-main/training/phase3_experiments.py) | `MODEL_REGISTRY`, `select_efficientnet_fft_model`, `build_phase3_model_suite` |
| Phase 2 training (`AdamW lr=1e-4, wd=1e-5`, `CosineAnnealingLR`, class-weighted BCE, AMP, grad accum, `0.80` val AUC gate) | [`training/train_baselines.py`](file:///d:/DeepFake-main/training/train_baselines.py), [`training/real_baseline.py`](file:///d:/DeepFake-main/training/real_baseline.py), [`training/diagnostics.py`](file:///d:/DeepFake-main/training/diagnostics.py) | `train_single_baseline`, `run_phase2_baselines`, `DIAGNOSTIC_ORDER` |
| 3-seed protocol (`42, 101, 202`), atomic epoch resume, `>= 200` cross-source rule, ECE/Brier, JPEG/blur sweeps | [`training/phase3_experiments.py`](file:///d:/DeepFake-main/training/phase3_experiments.py), [`training/generalization.py`](file:///d:/DeepFake-main/training/generalization.py), [`training/robustness.py`](file:///d:/DeepFake-main/training/robustness.py) | `DEFAULT_PHASE3_SEEDS`, `MIN_CROSS_SOURCE_SAMPLES_PER_CLASS = 200`, `run_cross_source_evaluation`, `run_robustness_curves` |
| Grad-CAM (`0.58 * img + 0.42 * jet`) & failure-case audit | [`explainability/gradcam.py`](file:///d:/DeepFake-main/explainability/gradcam.py), [`explainability/generate_demo_overlays.py`](file:///d:/DeepFake-main/explainability/generate_demo_overlays.py) | `GradCAM`, `generate_demo_gradcam_overlays` |
| FastAPI checkpoint serving (`TrainedSpatialDetector`, `ProposedHybridDetector`), `Suspicious` band (`0.25 < P(Fake) < 0.75`), `/api/health` readiness | [`app/services/trained_detector.py`](file:///d:/DeepFake-main/app/services/trained_detector.py), [`app/services/proposed_detector.py`](file:///d:/DeepFake-main/app/services/proposed_detector.py), [`app/api/routes.py`](file:///d:/DeepFake-main/app/api/routes.py) | `TrainedSpatialDetector`, `ProposedHybridDetector`, `health` |
