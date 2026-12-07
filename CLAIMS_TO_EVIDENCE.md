# Claims-to-Evidence Mapping (`paper/main.tex`)

Every empirical number, metric, dataset count, configuration constant, table, and figure in [`paper/main.tex`](file:///d:/DeepFake-main/paper/main.tex) is traced below to a logged file under [`results/`](file:///d:/DeepFake-main/results), [`splits/`](file:///d:/DeepFake-main/splits), [`demo/`](file:///d:/DeepFake-main/demo), [`weights/`](file:///d:/DeepFake-main/weights), or an authoritative source module/citation. All numeric results in tables and macros are generated deterministically by [`scripts/make_paper_assets.py`](file:///d:/DeepFake-main/scripts/make_paper_assets.py) into [`paper/tables/generated_macros.tex`](file:///d:/DeepFake-main/paper/tables/generated_macros.tex) with zero manual transcription.

---

## 1. Empirical Dataset Splits & Run Metadata

| Paper Location | Macro / Table Cell | Displayed Value | Source File | Exact Key / Location |
|---|---|---|---|---|
| Abstract, §IV.A, Table III | `\SplitGrandTotal` | `152` | [`splits/split_summary.json`](file:///d:/DeepFake-main/splits/split_summary.json) | `train.total + val.total + test.total` (`120 + 16 + 16`) |
| §IV.B, Table III | `\SplitTrainTotal` / `\SplitTrainReal` / `\SplitTrainFake` / `\SplitTrainIds` | `120` / `56` / `64` / `16` | [`splits/split_summary.json`](file:///d:/DeepFake-main/splits/split_summary.json) | `train.total`, `train.real`, `train.fake`, `train.unique_identities` |
| §IV.B, Table III | `\SplitValTotal` / `\SplitValReal` / `\SplitValFake` / `\SplitValIds` | `16` / `8` / `8` / `2` | [`splits/split_summary.json`](file:///d:/DeepFake-main/splits/split_summary.json) | `val.total`, `val.real`, `val.fake`, `val.unique_identities` |
| Abstract, §IV.B, Table III | `\SplitTestTotal` / `\SplitTestReal` / `\SplitTestFake` / `\SplitTestIds` | `16` / `8` / `8` / `2` | [`splits/split_summary.json`](file:///d:/DeepFake-main/splits/split_summary.json) | `test.total`, `test.real`, `test.fake`, `test.unique_identities` |
| §IV.D (Reproducibility) | `\GitCommitFull` / `\GitCommitHash` | `3b37317efdddd5681baa963bc979b05109bc9790` / `3b37317efddd` | Git HEAD | `git rev-parse HEAD` |
| Abstract, §IV.B, §IV.D, Table IV | `\RunSeed`, `\RunDevice`, `\AblationEpochs`, `\HybridBestEpoch`, `\HybridSeqLen` | `42`, `CPU`, `1`, `5`, `4` | [`results/ablation_fft.json`](file:///d:/DeepFake-main/results/ablation_fft.json), [`results/hybrid.json`](file:///d:/DeepFake-main/results/hybrid.json), [`weights/hybrid.json`](file:///d:/DeepFake-main/weights/hybrid.json) | `seed`, `device`, `epochs`, `best_epoch`, `seq_len` |

---

## 2. In-Domain Baseline, FFT Ablation & Hybrid Metrics (Table V & Fig. 2)

| Paper Location | Macro / Table Cell | Displayed Value | Source File | Exact Key / Location |
|---|---|---|---|---|
| Abstract, §V.A, §VII | `\BaselineTestAcc`, `\BaselineTestAuc`, `\BaselineTestEer` | `0.5000`, `0.5000`, `0.5000` | [`results/baseline.json`](file:///d:/DeepFake-main/results/baseline.json) | `accuracy`, `auc`, `eer` |
| §V.A | `\BaselineTestEerThresh`, `\BaselineTestLoss` | `0.4943`, `0.6932` | [`results/baseline.json`](file:///d:/DeepFake-main/results/baseline.json) | `eer_threshold`, `loss` |
| §V.A | `\BaselineTestSamples`, `\BaselineTestReal`, `\BaselineTestFake` | `16`, `8`, `8` | [`results/baseline.json`](file:///d:/DeepFake-main/results/baseline.json) | `sample_counts.total`, `sample_counts.real`, `sample_counts.fake` |
| §V.A | `tp=0, tn=8, fp=0, fn=8` | `0, 8, 0, 8` | [`results/baseline.json`](file:///d:/DeepFake-main/results/baseline.json) | `confusion_matrix.{tp,tn,fp,fn}` |
| Abstract, §V.A, Table V | `\AblationBaseTrainLoss`, `\AblationBaseValLoss`, `\AblationBaseTestLoss` | `0.6862`, `0.6490`, `0.6490` | [`results/ablation_fft.json`](file:///d:/DeepFake-main/results/ablation_fft.json) | `rgb_baseline.{train_loss,val_loss,test_loss}` |
| §V.A, Table V | `\AblationBaseTestAcc`, `\AblationBaseTestAuc` | `0.5000`, `0.5000` | [`results/ablation_fft.json`](file:///d:/DeepFake-main/results/ablation_fft.json) | `rgb_baseline.test_metrics.{accuracy,auc}` |
| Abstract, §V.A, Table V | `\AblationFftTrainLoss`, `\AblationFftValLoss`, `\AblationFftTestLoss` | `0.6725`, `0.6488`, `0.6488` | [`results/ablation_fft.json`](file:///d:/DeepFake-main/results/ablation_fft.json) | `rgb_fft_fusion.{train_loss,val_loss,test_loss}` |
| §V.A, Table V | `\AblationFftTestAcc`, `\AblationFftTestAuc` | `0.5000`, `0.5000` | [`results/ablation_fft.json`](file:///d:/DeepFake-main/results/ablation_fft.json) | `rgb_fft_fusion.test_metrics.{accuracy,auc}` |
| §V.A, Table V | `\AblationTrainLossDelta`, `\AblationTestLossDelta` | `-0.0137`, `-0.0002` | [`results/ablation_fft.json`](file:///d:/DeepFake-main/results/ablation_fft.json) | `rgb_fft_fusion.train_loss - rgb_baseline.train_loss`; `delta_fusion_minus_baseline.loss` |
| Abstract, §V.A, Table V | `\HybridTrainLoss`, `\HybridValLoss` | `0.6521`, `0.6481` | [`results/hybrid.json`](file:///d:/DeepFake-main/results/hybrid.json) | `train_loss_last_epoch`, `val_loss_best` (`test_loss` absent → `--` in Table V) |
| §V.A, Table V | `\HybridTestAcc`, `\HybridTestAuc`, `\HybridTestEer`, `\HybridTestSamples` | `0.5000`, `0.5000`, `0.5000`, `4` | [`results/hybrid.json`](file:///d:/DeepFake-main/results/hybrid.json) | `accuracy`, `auc`, `eer`, `sample_counts.total` |
| §V.A | `tp=0, tn=2, fp=0, fn=2` | `0, 2, 0, 2` | [`results/hybrid.json`](file:///d:/DeepFake-main/results/hybrid.json) | `confusion_matrix.{tp,tn,fp,fn}` |

---

## 3. Cross-Dataset & Calibration Metrics (Table VI, Figs. 3–5)

| Paper Location | Macro / Table Cell | Displayed Value | Source File | Row / Columns |
|---|---|---|---|---|
| §V.B, Table VI | `\CrossBaseCTwentyThreeEce` | `0.2291` | [`results/cross_dataset.csv`](file:///d:/DeepFake-main/results/cross_dataset.csv) | `model=baseline, eval_dataset="FF++ c23 (In-Domain)", col=ece` |
| §V.B, Table VI | `\CrossBaseCFortyAuc`, `\CrossBaseCFortySamples` | `1.0000`, `24` | [`results/cross_dataset.csv`](file:///d:/DeepFake-main/results/cross_dataset.csv) | `model=baseline, eval_dataset="FF++ c40", cols=auc,samples` |
| §V.B, Table VI | `\CrossBaseCelebAuc`, `\CrossBaseCelebEce` | `0.5069`, `0.2743` | [`results/cross_dataset.csv`](file:///d:/DeepFake-main/results/cross_dataset.csv) | `model=baseline, eval_dataset="Celeb-DF-v2", cols=auc,ece` |
| §V.B, Table VI | `\CrossBaseDfdcAuc`, `\CrossBaseDfdcEce` | `0.5625`, `0.3973` | [`results/cross_dataset.csv`](file:///d:/DeepFake-main/results/cross_dataset.csv) | `model=baseline, eval_dataset="DFDC_subset", cols=auc,ece` |
| §V.B, Table VI | `\CrossFusCTwentyThreeEce` | `0.0058` | [`results/cross_dataset.csv`](file:///d:/DeepFake-main/results/cross_dataset.csv) | `model=fusion, eval_dataset="FF++ c23 (In-Domain)", col=ece` |
| §V.B, Table VI | `\CrossFusCFortyAuc` | `0.7431` | [`results/cross_dataset.csv`](file:///d:/DeepFake-main/results/cross_dataset.csv) | `model=fusion, eval_dataset="FF++ c40", col=auc` |
| §V.B, Table VI | `\CrossFusCelebAuc` | `0.7500` | [`results/cross_dataset.csv`](file:///d:/DeepFake-main/results/cross_dataset.csv) | `model=fusion, eval_dataset="Celeb-DF-v2", col=auc` |
| §V.B, Table VI | `\CrossFusDfdcAuc` | `0.4583` | [`results/cross_dataset.csv`](file:///d:/DeepFake-main/results/cross_dataset.csv) | `model=fusion, eval_dataset="DFDC_subset", col=auc` |
| Table VI | `\CrossHybCTwentyThreeAuc`, `\CrossHybCTwentyThreeSamples` | `0.5000`, `4` | [`results/cross_dataset.csv`](file:///d:/DeepFake-main/results/cross_dataset.csv) | `model=hybrid, eval_dataset="FF++ c23 (In-Domain)", cols=auc,samples` |
| Abstract, §V.B, §VII, Table VI | `\CrossHybCFortyAuc`, `\CrossHybCFortySamples` | `0.0000`, `6` | [`results/cross_dataset.csv`](file:///d:/DeepFake-main/results/cross_dataset.csv) | `model=hybrid, eval_dataset="FF++ c40", cols=auc,samples` |
| §V.B, Table VI | `\CrossHybCelebAuc`, `\CrossHybCelebSamples` | `0.0000`, `6` | [`results/cross_dataset.csv`](file:///d:/DeepFake-main/results/cross_dataset.csv) | `model=hybrid, eval_dataset="Celeb-DF-v2", cols=auc,samples` |
| Abstract, §V.B, §VII, Table VI | `\CrossHybDfdcAuc`, `\CrossHybDfdcEce`, `\CrossHybDfdcSamples` | `1.0000`, `0.0139`, `6` | [`results/cross_dataset.csv`](file:///d:/DeepFake-main/results/cross_dataset.csv) | `model=hybrid, eval_dataset="DFDC_subset", cols=auc,ece,samples` |

---

## 4. Grad-CAM Explainability Summary (Table VII & Fig. 6)

| Paper Location | Macro / Table Cell | Displayed Value | Source File | Exact Key / Location |
|---|---|---|---|---|
| §V.C, Table VII | `\GradCamTotalSamples`, `\GradCamRealCount`, `\GradCamFakeCount` | `10`, `5`, `5` | [`demo/gradcam/summary.json`](file:///d:/DeepFake-main/demo/gradcam/summary.json) | `total_samples`, `real_count`, `fake_count` |
| Abstract, §I.B, §III.E, §V.C, §VII | `\GradCamLayer` | `backbone.conv4.pointwise` | [`demo/gradcam/summary.json`](file:///d:/DeepFake-main/demo/gradcam/summary.json) | `samples[0].target_layer` |
| §V.C, Table VII | `\GradCamMinProb`, `\GradCamMaxProb` | `0.4942`, `0.4956` | [`demo/gradcam/summary.json`](file:///d:/DeepFake-main/demo/gradcam/summary.json) | `min/max(samples[*].prob_fake)` |
| Table VII, Fig. 6 | `299 x 299` resolution, `[0.0000, 1.0000]` range, composites | `299x299`, `[0, 1]` | [`demo/gradcam/summary.json`](file:///d:/DeepFake-main/demo/gradcam/summary.json) | `samples[*].heatmap_shape`, `heatmap_min`, `heatmap_max`, `real_01_composite.png`, `fake_01_composite.png` |

---

## 5. Codebase Implementation & Literature References

| Claim in Paper | Evidence File / Citation | Exact Symbol / Constant / Line |
|---|---|---|
| Image size `299 x 299`, `T_GPU=16`, `T_CPU=4` | [`app/config.py`](file:///d:/DeepFake-main/app/config.py), [`models/hybrid.py`](file:///d:/DeepFake-main/models/hybrid.py) | `IMAGE_SIZE = 299`, `T_GPU = 16`, `T_CPU = 4` |
| 2D-FFT high-pass radial mask (`cutoff_ratio = 0.15`, `eps = 1e-8`) | [`frequency/fft.py`](file:///d:/DeepFake-main/frequency/fft.py) | `create_highpass_radial_mask(cutoff_ratio=0.15)`, `fft_channel` |
| 4-channel XceptionNet (`legacy_xception`, `2048`-d embedding) | [`models/xception_model.py`](file:///d:/DeepFake-main/models/xception_model.py), [`models/hybrid.py`](file:///d:/DeepFake-main/models/hybrid.py) | `create_4channel_model`, `backbone_dim = 2048` |
| 2-layer Bi-LSTM (`256` hidden/dir → `512`), `Dropout(0.4)`, `Linear(512 -> 1)` | [`models/hybrid.py`](file:///d:/DeepFake-main/models/hybrid.py) | `BILSTM_HIDDEN = 256`, `BILSTM_LAYERS = 2`, `DROPOUT_RATE = 0.4`, `TemporalAttentionPool`, `self.classifier` |
| Implemented peer baselines (`vgg16`, `resnet50`, `xception`, `xception_fft`, `efficientnet_b4_fft`, `hybrid`) & late fusion | [`models/__init__.py`](file:///d:/DeepFake-main/models/__init__.py), [`models/late_fusion.py`](file:///d:/DeepFake-main/models/late_fusion.py) | `MODEL_REGISTRY`, `ABLATION_MODEL_REGISTRY` |
| Union-Find 80:10:10 identity-disjoint splitting, `>=100` split & `>=500` generalization gates | [`datasets/splits.py`](file:///d:/DeepFake-main/datasets/splits.py), [`training/generalization.py`](file:///d:/DeepFake-main/training/generalization.py) | `_DisjointSet`, `verify_no_identity_leakage`, `validate_min_videos_per_class`, `validate_target_dataset_counts` |
| AdamW (`lr=1e-4`, `wd=1e-5`), CosineAnnealingLR (`eta_min=1e-6`), pre-FFT PIL augmentations | [`training/train_baselines.py`](file:///d:/DeepFake-main/training/train_baselines.py), [`training/augmentation.py`](file:///d:/DeepFake-main/training/augmentation.py) | `SanityGateError`, `train_single_model`, `RandomHorizontalFlip(0.5)`, `ColorJitter(0.2, 0.2)`, `GaussianBlur(3, (0.1, 2.0))`, `RandomJpegCompression(60, 95)` |
| 3-seed ablations (`42, 101, 202`), JPEG/blur robustness curves, 1,000-resample bootstrap AUC CI | [`training/ablation.py`](file:///d:/DeepFake-main/training/ablation.py), [`training/robustness.py`](file:///d:/DeepFake-main/training/robustness.py), [`training/metrics.py`](file:///d:/DeepFake-main/training/metrics.py) | `DEFAULT_ABLATION_SEEDS = (42, 101, 202)`, `run_robustness_curves`, `bootstrap_auc_ci(..., n_bootstrap=1000)` |
| FastAPI `0.115.0` + React `18.3.1` / Vite `5.4.10`, `weights/hybrid.pth`, `bilstm_temporal_attention_pooling`, `0.25 < P(Fake) < 0.75` `Suspicious` band | [`app/config.py`](file:///d:/DeepFake-main/app/config.py), [`app/services/proposed_detector.py`](file:///d:/DeepFake-main/app/services/proposed_detector.py), [`package.json`](file:///d:/DeepFake-main/package.json), [`requirements.txt`](file:///d:/DeepFake-main/requirements.txt) | `PROPOSED_CHECKPOINT`, `XCEPTION_CHECKPOINT`, `ProposedHybridDetector` |
| Grad-CAM overlay blending (`0.58 * img + 0.42 * jet`) & randomization sanity check | [`explainability/gradcam.py`](file:///d:/DeepFake-main/explainability/gradcam.py), [`explainability/heatmap_generator.py`](file:///d:/DeepFake-main/explainability/heatmap_generator.py), [`tests/test_phase7_gradcam.py`](file:///d:/DeepFake-main/tests/test_phase7_gradcam.py) | `TemporalGradCAM`, `overlay_heatmap(alpha=0.58)` |
| Public dataset specs (FF++ `1,000/4,000`, Celeb-DF v2 `590/5,639`, DFDC `23,654/104,500`) & MesoNet `>90% / ~91%` | Literature citations in `paper/main.tex` | `\cite{rossler2019faceforensics}`, `\cite{li2020celeb}`, `\cite{dolhansky2020deepfake}`, `\cite{afchar2018mesonet}` |
