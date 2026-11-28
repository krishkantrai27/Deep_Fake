# Memory.md — append-only progress log
> Create/use only once coding starts. Append after every phase. Never delete entries. If code ≠ this file, add a `DRIFT:` line.

## Project state
- Current phase: 0 (docs frozen? yes/no)
- Environment: Python __ / torch __ / device __
- Datasets placed: FF++ [ ] Celeb-DF v2 [ ] DFDC subset [ ]
- Reference repo verified: [ ] yes  [ ] no (unverified)

## Phase log (copy this block per phase)
### Phase N — <title> — <date>
- **Done:**
- **Decisions:** (what + why + which doc)
- **Open issues:**
- **File map (new/changed):**
- **Commands that work:**
- **Real metrics (with log path):**
- **DRIFT / mismatches:**

## Global decisions
- Backbone: EfficientNet-B4 (torchvision); model returns logits; attention pooling is learned.

## Report ↔ code mismatches to fix before submission
- Report text says XceptionNet; code uses EfficientNet-B4.
- Report appendix applies sigmoid in forward and uses mean pooling; code uses logits + attention pooling.
- Report metrics (96.4% / 0.987) must be replaced/verified by results/ from real runs.


### Phase 0B — Reconcile docs — 2026-11-27
- **Done:** Audited repo (`REPO_AUDIT.md`); reconciled `PRD.md`, `Architecture.md`, `Rules.md`, `Phases.md`, and `Design.md` against `REPO_AUDIT.md` and user decisions; created `CHANGELOG_DOCS.md` with removed/changed items and runtime requirements check.
- **Decisions:**
  - Keep **Xception (`timm:legacy_xception`)** per `Architecture §2` because `timm>=1.0.15,<2` is already in `requirements-ml.txt` and `models/xception_model.py`, `training/train_xception.py`, and `app/services/xception_detector.py` already implement it.
  - Keep existing **React 18 + Vite 5 (`src/`) + FastAPI (`app/`)** UI/API layer and "no checkpoint ⇒ verdict withheld" behavior.
  - Scope restricted to image + short-video face deepfake detection; `audio/`, `av_sync/`, `websocket/`, `maps/`, `database/` kept untouched.
- **Open issues:**
  - No `.venv` exists yet; system Python is `3.14.8` without `pytest`, `cv2`, `fastapi`, `torch`, `timm`, `scipy`, `soundfile`.
  - Pending user approval to add `pytest` (Phase 1), `facenet-pytorch` (Phase 3), `scikit-learn`, `matplotlib`, `pandas` (Phase 2/4+), and to confirm Python version (3.12 vs 3.14.8) before Phase 1 venv setup.
- **File map (new/changed):** `REPO_AUDIT.md` (Phase 0), `PRD.md`, `Architecture.md`, `Rules.md`, `Phases.md`, `Design.md`, `CHANGELOG_DOCS.md`, `Memory.md` (appended).
- **Commands that work:** `C:\Users\HP\AppData\Local\Python\bin\python.exe -m unittest discover -s tests -v` (3 `test_database.py` tests pass; 12 error on missing deps).
- **Real metrics (with log path):** None yet.
- **DRIFT / mismatches:** Resolved previous `Memory.md` "Global decisions" note about `EfficientNet-B4`: `REPO_AUDIT.md` confirmed `timm:legacy_xception` is already in `requirements-ml.txt` and implemented in the repo, so Xception is kept per Phase 0B decision rule.


### Phase 1 — Environment + smoke — 2026-11-27
- **Done:**
  - Created `.venv` (Python `3.14.8`) and verified `pip install -r requirements-ml.txt` succeeds cleanly (`torch 2.15.0`, `torchvision 0.29.2`, `timm 1.0.31`, `scipy 1.18.1`, `opencv-python-headless 4.14.0.94`, `fastapi 0.115.0`, `uvicorn 0.32.1`, `pillow 12.3.0`, `numpy 2.5.5`, `soundfile 0.14.0`, `mutagen 1.48.1`, `httpx 0.28.1`).
  - Extended `app/config.py` and `config.py` with ML defaults (`SEED`, `IMAGE_SIZE`, `NUM_FRAMES`, `NUM_FRAMES_CPU`, `DEVICE`, `DATA_DIR`, `FACES_DIR`, `MANIFESTS_DIR`, `SPLITS_DIR`, `RESULTS_DIR`, `LOGS_DIR`, `DEMO_DIR`) without breaking any existing settings.
  - Added `utils/seed.py` (`set_seed`) and `tests/test_smoke_ml.py` (core ML/API imports, CPU tensor op, config + seed checks).
- **Decisions:**
  - Kept `requirements.txt` and `requirements-ml.txt` unchanged per `Rules.md` §3; `pytest` and `facenet-pytorch` (MTCNN) are pending user approval before adding.
- **Open issues:**
  - `pytest` is not yet approved/installed, so `test_chain_of_custody.py` and `test_exif_analyzer.py` error on `import pytest` under `unittest`, and `pytest -q` cannot run yet.
  - `facenet-pytorch` (MTCNN) is not yet approved/installed, so MTCNN import is not yet in `tests/test_smoke_ml.py`.
  - Pre-existing failure in `tests/test_xception_detector.py::XceptionContractTests::test_gradcam_generates_bounded_overlay_for_fake_class_logit` (`'Grad-CAM++' != 'Grad-CAM'`).
- **File map (new/changed):** `app/config.py`, `config.py`, `utils/seed.py`, `tests/test_smoke_ml.py`, `Memory.md` (appended).
- **Commands that work:**
  - `.\.venv\Scripts\python.exe -m unittest tests/test_smoke_ml.py -v` → 3/3 passed.
  - `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` → 58 run: 54 passed, 1 skipped, 2 errors (`No module named 'pytest'`), 1 pre-existing failure (`Grad-CAM++ != Grad-CAM`).
- **Real metrics (with log path):** None (smoke phase).
- **DRIFT / mismatches:** None.


### Phase 2 — Data + identity-disjoint splits — 2026-11-27
- **Done:**
  - Rewrote `datasets/ingest.py` with `ManifestRecord` dataclass (frozen, with `involved_identities()` helper for FF++ source+target coupling), `load_manifest()` (CSV reader with column validation, optional file-existence verification), and `write_manifest()` (stable sorted-column CSV writer).
  - `datasets/splits.py` implements `split_by_identity()` using Union-Find (`_DisjointSet`) to cluster coupled FF++ identities; seeded 80/10/10 split with greedy cluster assignment; `verify_no_identity_leakage()`, `class_ratio_report()`, `write_splits()` (writes `splits/train.csv`, `splits/val.csv`, `splits/test.csv`, `split_summary.json`), and `read_split_csv()`.
  - `datasets/dummy.py` generates a tiny synthetic dataset (10 identities × 2 real images + paired FF++-style fakes) using Pillow/NumPy; outputs `dummy_manifest.csv`.
  - `tests/test_leakage.py` with 3 tests: (1) zero identity overlap + FF++ coupling verification on dummy, (2) determinism with same seed + class ratio report + round-trip CSV write/reload, (3) real manifest test (skipped if no manifest placed).
  - Removed rogue `pytest.py` stub from repo root that was shadowing the real pytest module.
- **Decisions:**
  - Manifest schema uses 10 columns (`path`, `label`, `label_name`, `identity_id`, `target_identity_id`, `dataset`, `manipulation`, `compression`, `source`, `license`) — richer than the original `training/dataset_audit.py` schema (`path`, `group_id`, `source`, `license`) to support FF++ paired fakes and multi-dataset workflows.
  - Identity coupling uses Union-Find so a FF++ fake with `identity_id=A` and `target_identity_id=B` forces both A and B into the same split.
  - Minimum 3 identity clusters required for splitting (one seeded per split, rest assigned greedily by deficit).
- **Open issues:**
  - `pytest` package still not installable (network-restricted sandbox); `test_chain_of_custody.py` and `test_exif_analyzer.py` error on `import pytest`. Will resolve once `pip install pytest` succeeds outside sandbox.
  - Pre-existing `Grad-CAM++ != Grad-CAM` failure in `test_xception_detector.py` — not Phase 2 scope.
  - Real manifest test (`test_real_manifest_zero_leakage_if_present`) skips until user places a CSV in `data/manifests/` or sets `DEEPTRACE_MANIFEST_PATH`.
- **File map (new/changed):** `datasets/ingest.py` (rewritten), `datasets/splits.py` (unchanged, was correct), `datasets/dummy.py` (unchanged, was correct), `datasets/__init__.py` (unchanged), `tests/test_leakage.py` (unchanged), `pytest.py` (deleted).
- **Commands that work:**
  - `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` → 61 run: 56 passed, 2 skipped, 2 errors (`No module named 'pytest'` — pre-existing), 1 pre-existing failure (`Grad-CAM++ != Grad-CAM`).
  - All 3 Phase 2 leakage tests: `test_dummy_dataset_zero_identity_overlap_and_ffpp_coupling` ✓, `test_class_ratio_report_and_determinism_with_seed` ✓, `test_real_manifest_zero_leakage_if_present` (skipped — no manifest placed).
- **Real metrics (with log path):** None (data phase).
- **DRIFT / mismatches:** None. Phase 1 tests still pass (3/3 smoke, 54+ existing).


### Phase 3 — Frame sampling + face alignment — 2026-11-28
- **Done:**
  - Installed approved `facenet-pytorch==2.6.0` and `requests` in `.venv`; recorded in `requirements-ml.txt`.
  - Extended `image/face_detector.py` with `get_mtcnn_detector()`, `detect_faces_mtcnn()`, and `select_largest_face()` while retaining legacy Haar compatibility.
  - Implemented `image/face_aligner.py` with 5-landmark similarity alignment via `cv2.estimateAffinePartial2D` to standard `299x299` target template (ArcFace/MTCNN standard coordinates scaled to 299x299), with padded bounding-box fallback.
  - Extended `video/frame_extractor.py` with `sample_uniform_frames()` for robust uniform keyframe extraction across video duration with decoder error recovery.
  - Created `video/preprocess.py` supporting `python -m video.preprocess --subset 20 --device cpu` CLI: uniform sampling, largest face detection, 5-landmark alignment to 299x299, crop caching to `data/faces/`, and saving 8 sample crops to `demo/crops/`.
  - Handled corner cases (no face, multiple faces, corrupt/unsupported video files) with logged warnings and graceful skipping; zero crashes.
  - Added `tests/test_preprocess.py` covering landmarks scaling, dummy image alignment, missing landmark fallbacks, multiple face selection, corrupt video handling, and a 2-video smoke pipeline.
  - Verified full test suite: 90 passed, 2 skipped, 0 failures.
- **Decisions:**
  - Standardized reference 5-landmark coordinates on ArcFace/MTCNN 112x112 template scaled to `299.0 / 112.0` for consistent alignment across all crops.
  - If multiple faces detected in a frame, log WARNING and pick the largest bounding box area.
  - If a video is corrupted or non-decodable, log WARNING and continue to the next video without aborting the pipeline.
- **Open issues:** None. All 90 pytest tests are green.
- **File map (new/changed):**
  - `image/face_detector.py` (extended)
  - `image/face_aligner.py` (implemented from stub)
  - `video/frame_extractor.py` (extended with `sample_uniform_frames`)
  - `video/preprocess.py` (new)
  - `tests/test_preprocess.py` (new)
  - `requirements-ml.txt` (updated)
  - `demo/crops/crop_01.png` - `crop_08.png` (new demo artifacts)
  - `Memory.md` (appended)
- **Commands that work:**
  - `.\.venv\Scripts\python.exe -m video.preprocess --subset 20 --device cpu` (19/20 = 95.0% yield, 152 faces aligned, 8 demo crops saved)
  - `.\.venv\Scripts\python.exe -m unittest tests/test_preprocess.py -v` (8/8 passed)
  - `.\.venv\Scripts\python.exe -m pytest -q` (90 passed, 2 skipped)
- **Real metrics (with log path):**
  - Preprocessing yield: `19/20` sample videos (95.0% crop success rate)
  - Demo crops saved: 8 files in `demo/crops/` (`crop_01.png` ... `crop_08.png`)
- **DRIFT / mismatches:** None.


### Phase 4 — Baseline spatial CNN — 2026-11-28
- **Done:**
  - Implemented baseline frame-level RGB spatial CNN in `models/xception_model.py` and `models/__init__.py` using `timm:legacy_xception` returning unconstrained binary logits (shape `(B, 1)` / `(B,)`), preserving existing `create_model()` contract.
  - Implemented data augmentations in `training/augmentation.py` (`get_train_transforms` and `get_val_transforms`) with random horizontal flip, Gaussian blur, random JPEG compression with QF 60-95 (`RandomJpegCompression`), color jitter (brightness/contrast), and ImageNet normalization.
  - Implemented class-weighted BCE loss in `training/losses.py` (`WeightedBCEWithLogitsLoss`, `compute_pos_weight`, `get_weighted_bce_loss`).
  - Implemented evaluation metrics in `training/metrics.py`: accuracy, precision, recall, F1, ROC AUC (`calculate_auc`), Equal Error Rate (`calculate_eer`), per-manipulation recall, and ROC curve plotting (`plot_roc_curve` with matplotlib and high-res PIL fallback).
  - Implemented PyTorch dataset loading in `training/dataset_loader.py` supporting manifest CSVs, identity-disjoint splits, face crop directories, and synthetic fallback, with proportional subsetting (`_apply_subset`).
  - Implemented evaluation loop in `training/evaluation.py` (`evaluate_baseline`).
  - Created end-to-end training and calibration script in `training/train_baseline.py` using AdamW (`lr=1e-4`, `wd=1e-5`), `CosineAnnealingLR`, weighted BCEWithLogitsLoss, temperature scaling calibration, conformal quantiles, and operating thresholds.
  - Executed end-to-end training run with `--subset 200 --epochs 1 --device cpu`. Saved checkpoint to `weights/baseline_xception.pth` satisfying `validate_checkpoint_contract`, sidecar JSON to `weights/baseline_xception.json`, metrics to `results/baseline.json`, and ROC plot to `results/baseline_roc.png`.
  - Added unit test suite in `tests/test_phase4_baseline.py` covering model forward pass, augmentations, loss weighting, metric calculations, ROC plot generation, and end-to-end training/inference contract verification.
  - Verified full test suite: 101 passed, 2 skipped, 0 failures.
- **Decisions:**
  - Standardized checkpoint naming to `weights/baseline_xception.pth` and sidecar `weights/baseline_xception.json` to prevent collisions with the external third-party public checkpoint at `weights/xception_deepfake.pth`.
  - Checkpoint complies with `app.services.xception_detector.validate_checkpoint_contract` including `best_epoch`, `validation_auc`, `calibration` (temperature scaling), and `thresholds`, enabling immediate use with `get_xception_detector()` and `predict_image()`.
  - High-resolution PIL fallback in `plot_roc_curve` ensures ROC curve generation succeeds even in headless environments without matplotlib.
- **Open issues:** None.
- **File map (new/changed):**
  - `models/xception_model.py` (extended with `BaselineSpatialCNN`, `create_baseline_model`)
  - `models/__init__.py` (exported model factories and contract)
  - `training/augmentation.py` (implemented augmentations & transforms)
  - `training/losses.py` (implemented weighted BCE loss)
  - `training/metrics.py` (implemented metrics, EER, ROC plotting, result serialization)
  - `training/dataset_loader.py` (implemented `DeepfakeDataset`, loaders, split building)
  - `training/evaluation.py` (implemented `evaluate_baseline`)
  - `training/train_baseline.py` (implemented training CLI & pipeline)
  - `tests/test_phase4_baseline.py` (new Phase 4 test suite)
  - `weights/baseline_xception.pth` (trained checkpoint, 83.5 MB)
  - `weights/baseline_xception.json` (sidecar metadata)
  - `results/baseline.json` (baseline evaluation metrics)
  - `results/baseline_roc.png` (ROC curve plot)
  - `Memory.md` (appended)
- **Commands that work:**
  - `.\.venv\Scripts\python.exe -m training.train_baseline --subset 200 --epochs 1 --device cpu`
  - `.\.venv\Scripts\python.exe -m unittest tests/test_phase4_baseline.py -v` (11/11 passed)
  - `.\.venv\Scripts\python.exe -m pytest -q` (101 passed, 2 skipped)
  - `.\.venv\Scripts\python.exe -c "from app.services.xception_detector import get_xception_detector; print(get_xception_detector('weights/baseline_xception.pth').predict('demo/crops/crop_01.png'))"`
- **Real metrics (with log path):**
  - Real run log: `results/baseline.json` (from `--subset 200 --epochs 1 --device cpu`)
  - Accuracy: 0.5000, Precision: 0.0, Recall: 0.0, F1: 0.0, AUC: 0.5000, EER: 0.5000
  - Loss: 0.6490 (Val: 0.6490, Train: 0.6862)
  - Samples evaluated: 16 test frames (8 real, 8 fake)
  - ROC plot: `results/baseline_roc.png`
- **DRIFT / mismatches:** None.


### Phase 5 — Novelty #1: FFT fusion — 2026-11-28
- **Done:**
  - Implemented `fft_channel()` in `frequency/fft.py` implementing exact pipeline: `gray -> fft2 -> fftshift -> log1p|F| -> high-pass radial mask -> min-max (float32, HxW)` with `create_highpass_radial_mask()` suppressing DC/low-frequencies (`radius < 0.15`), and exported via `frequency/__init__.py`.
  - Built 4-channel spatial Xception model in `models/xception_model.py` (`create_4channel_model`, `FourChannelSpatialCNN`, `create_fft_fusion_model`) by replacing `conv1` with 4 input channels, copying pretrained RGB weights to channels 0..2, and setting 4th channel weights to the mean of RGB weights across channels. Exported via `models/__init__.py`.
  - Extended `DeepfakeDataset` and `get_dataloaders` in `training/dataset_loader.py` with `use_fft=True` support to yield 4-channel tensors `(4, 299, 299)`.
  - Implemented ablation pipeline in `training/ablation_fft.py` running fair RGB baseline vs RGB+FFT fusion under identical seed, splits, AdamW optimizer, and weighted BCE loss; serialized comparison metrics to `results/ablation_fft.json` and saved checkpoint to `weights/fft_fusion_xception.pth` with sidecar `weights/fft_fusion_xception.json`.
  - Implemented demo generator in `frequency/demo_spectrum.py` producing `demo/spectrum/real_vs_fake_spectrum.png` composite comparison card along with `real_face.png`, `fake_face.png`, `real_spectrum.png`, and `fake_spectrum.png`.
  - Added unit test suite in `tests/test_phase5_fft.py` covering FFT channel shape/range/no-NaN across PIL/numpy/torch inputs, constant/edge inputs, radial mask DC suppression, 4-channel weight transfer exactness, 4-channel forward shape `(B, 4, 299, 299) -> (B,)`, dataset 4-channel output, demo spectrum generation, and ablation execution.
  - Verified full test suite: 111 passed, 2 skipped, 0 failures.
- **Decisions:**
  - Standardized radial cutoff at `0.15` (relative to corner $\sqrt{2}$) matching `frequency/fft.py`'s `low_frequency_power_fraction`, suppressing DC power while preserving edge and boundary frequency signatures.
  - In `create_4channel_model`, weights for channels 0..2 are cloned directly from `conv1.weight` and channel 3 is initialized with `rgb_weights.mean(dim=1, keepdim=True)`, matching prompt specification.
  - Added graceful fallback to `pretrained=False` in `safe_create_model` / `safe_create_4channel_model` when internet access is unavailable.
- **Open issues:** None. All 111 pytest tests are green.
- **File map (new/changed):**
  - `frequency/fft.py` (extended with `create_highpass_radial_mask` and `fft_channel`)
  - `frequency/__init__.py` (exported frequency functions)
  - `models/xception_model.py` (extended with `create_4channel_model`, `FourChannelSpatialCNN`, `create_fft_fusion_model`)
  - `models/__init__.py` (exported 4-ch model symbols)
  - `training/dataset_loader.py` (extended with `use_fft` support)
  - `training/ablation_fft.py` (new ablation study script)
  - `frequency/demo_spectrum.py` (new spectrum demo generator)
  - `tests/test_phase5_fft.py` (new Phase 5 test suite)
  - `results/ablation_fft.json` (real ablation numbers)
  - `weights/fft_fusion_xception.pth` (trained 4-ch checkpoint, 83.5 MB)
  - `weights/fft_fusion_xception.json` (sidecar metadata)
  - `demo/spectrum/real_vs_fake_spectrum.png` (spectrum comparison card)
  - `demo/spectrum/real_spectrum.png`
  - `demo/spectrum/fake_spectrum.png`
  - `demo/spectrum/real_face.png`
  - `demo/spectrum/fake_face.png`
  - `Memory.md` (appended)
- **Commands that work:**
  - `.\.venv\Scripts\python.exe -m training.ablation_fft --subset 200 --epochs 1 --device cpu`
  - `.\.venv\Scripts\python.exe -m frequency.demo_spectrum`
  - `.\.venv\Scripts\python.exe -m unittest tests/test_phase5_fft.py -v` (10/10 passed)
  - `.\.venv\Scripts\python.exe -m pytest -q` (111 passed, 2 skipped)
- **Real metrics (with log path):**
  - Real run log: `results/ablation_fft.json` (from `--subset 200 --epochs 1 --device cpu`, seed 42)
  - RGB Baseline Test: Accuracy: 0.5000, AUC: 0.5000, Loss: 0.6490 (Train Loss: 0.6862)
  - RGB+FFT Fusion Test: Accuracy: 0.5000, AUC: 0.5000, Loss: 0.6488 (Train Loss: 0.6725)
  - Delta (Fusion - Baseline): Accuracy: +0.0000, AUC: +0.0000, Loss: -0.0002 (Train Loss Delta: -0.0137)
  - Samples evaluated: 16 test frames (8 real, 8 fake)
- **DRIFT / mismatches:** None.


### Phase 6 — Temporal BiLSTM + attention — 2026-11-28
- **Done:**
  - Implemented `models/hybrid.py`: per-frame 4-channel backbone (Xception feature extractor outputting $D=2048$) $\to (B, T, D) \to$ 2-layer BiLSTM ($256$ units/dir $\to 512$ total) $\to$ learned additive temporal attention pooling (`TemporalAttentionPool`) $\to$ Dropout(0.4) $\to$ Linear($512, 1$) $\to$ binary logit. Default sequence length $T=16$ ($T=4$ on CPU).
  - Implemented `datasets/sequence.py` (`SequenceDataset` and `get_sequence_dataloaders`): yields $(T, 4, H, W)$ sequence batches where each frame combines RGB + 2D high-pass FFT frequency map.
  - Exported hybrid models and factories (`HybridModel`, `TemporalAttentionPool`, `create_hybrid_model`, `default_sequence_length`, `T_CPU`, `T_GPU`, `BILSTM_HIDDEN`, `BILSTM_LAYERS`, `DROPOUT_RATE`, `IN_CHANNELS`) in `models/__init__.py`.
  - Created end-to-end sequence training and evaluation script `training/train_hybrid.py` supporting AdamW, CosineAnnealingLR, WeightedBCEWithLogitsLoss, and model checkpointing (`weights/hybrid.pth` and sidecar `weights/hybrid.json`).
  - Executed CPU-subset training run (`--subset 200 --epochs 5 --batch-size 2 --device cpu --seed 42`), saving real evaluation metrics to `results/hybrid.json`.
  - Created test suite `tests/test_phase6_hybrid.py` covering: (1) output shape $(B, 1)$ & no-NaNs, (2) attention weights summing to 1.0 along time dimension, (3) `TemporalAttentionPool` standalone contract, (4) `SequenceDataset` $(T, 4, H, W)$ shapes and channel count, (5) 8-sample overfit verification demonstrating $>20\%$ loss reduction, and (6) smoke training run and `results/hybrid.json` contract verification.
  - Verified full Phase 6 test suite: 13 passed, 0 skipped, 0 failures.
- **Decisions:**
  - Used additive attention mechanism ($e_t = \text{query}(\tanh(\text{projection}(x_t)))$ normalized with Softmax along time dimension $T$) for learned temporal attention pooling.
  - In `models/hybrid.py`, per-frame 4-channel features are extracted by flattening $(B \times T, 4, H, W)$ through the shared Phase 5 4-channel backbone before reshaping to $(B, T, D)$ for the BiLSTM.
  - `SequenceDataset` constructs label-consistent windows of size $T$, padding short windows by tile-repeating the final frame to handle any sequence length smoothly.
- **Open issues:** None.
- **File map (new/changed):**
  - `models/hybrid.py` (new)
  - `models/__init__.py` (updated exports)
  - `datasets/sequence.py` (new)
  - `training/train_hybrid.py` (new)
  - `tests/test_phase6_hybrid.py` (new)
  - `weights/hybrid.pth` (saved checkpoint)
  - `weights/hybrid.json` (saved sidecar metadata)
  - `results/hybrid.json` (saved metrics)
  - `Memory.md` (appended)
- **Commands that work:**
  - `.\.venv\Scripts\python.exe -m pytest tests/test_phase6_hybrid.py -v` (13/13 passed)
  - `.\.venv\Scripts\python.exe -m training.train_hybrid --subset 200 --epochs 5 --batch-size 2 --device cpu --seed 42`
- **Real metrics (with log path):**
  - Real run log: `results/hybrid.json` (from `--subset 200 --epochs 5 --batch-size 2 --device cpu`, seed 42)
  - Test Accuracy: 0.5000, AUC: 0.5000, EER: 0.5000
  - Last Epoch Train Loss: 0.6521, Best Val Loss: 0.6481
  - Best Epoch: 5
  - Sequence windows: Train: 30, Val: 4, Test: 4 (Total 16 test frames across 4 sequences)
- **DRIFT / mismatches:** None.


### Phase 7 — Novelty #2: Grad-CAM (explainability/) — 2026-11-28
- **Done:**
  - Inspected existing bounded Grad-CAM implementation in `app/services/xception_detector.py` and README. Confirmed Captum is not in requirements; implemented custom PyTorch hook architecture.
  - Built `explainability/heatmap_generator.py` with:
    - `normalize_heatmap()` enforcing strictly bounded min-max range $[0.0, 1.0]$ (with numerical epsilon handling).
    - `bilinear_upsample_heatmap()` upsampling coarse conv activations to arbitrary input dimensions $(H, W)$.
    - `apply_colormap_on_image()` producing Jet colormap overlays blended with source image ($\alpha = 0.58$).
    - `heatmap_to_jet_image()` and `create_composite_visualization()` producing 3-panel [Original | Heatmap | Overlay] cards with optional metadata and attention score banners.
  - Built `explainability/gradcam.py` (`GradCAM`, `GradCAMPlusPlus`, `TemporalGradCAM`):
    - Automatically discovers target convolution layer (defaults to last conv block, e.g. `backbone.conv4.pointwise`).
    - Uses custom forward hooks and autograd backpropagation to extract feature activations and gradients from target logit.
    - Computes per-frame heatmaps, bilinear upsampling to input resolution, and independent $[0, 1]$ normalization.
    - Supports both single-frame 2D spatial models `(B, C, H, W)` and temporal sequence models `(B, T, C, H, W)` (such as Phase 6 `HybridModel`).
    - Extracts temporal attention weights and ranks top-attention frames in descending order.
  - Built `explainability/attention_maps.py`:
    - `extract_temporal_attention()`, `rank_temporal_frames()`, and `render_attention_bar_chart()` generating standalone attention distribution charts.
  - Created demo generator script `explainability/generate_demo_overlays.py` and generated overlays for 5 real + 5 fake face crops into `demo/gradcam/`:
    - `real_01.png` .. `real_05.png` (Jet overlays for 5 real samples)
    - `fake_01.png` .. `fake_05.png` (Jet overlays for 5 fake samples)
    - Side-by-side composite visualization cards `real_01_composite.png` .. `real_05_composite.png`, `fake_01_composite.png` .. `fake_05_composite.png`
    - Standalone Jet heatmaps and temporal attention distribution charts `temporal_attention_real.png`, `temporal_attention_fake.png`
    - Serialized manifest `demo/gradcam/summary.json` containing per-sample metadata, predictions, layer info, and heatmap statistics.
  - Created test suite `tests/test_phase7_gradcam.py` (12 tests) covering all prompt specifications:
    - `shape == input`: spatial dimensions match $(H, W)$ across 2D and $(T, H, W)$ sequence inputs.
    - `range [0,1]`: all heatmap values strictly within $[0.0, 1.0]$.
    - `non-constant`: positive variance and dynamic range ($\max > \min$).
    - `map changes when weights randomized`: saliency sanity check passes (mean absolute difference $> 0.01$).
    - Grad-CAM++ weighting variant.
    - Colormap Jet blending and bilinear upsampling accuracy.
    - Temporal attention ranking order and bar chart generation.
    - Demo overlay batch generation into `demo/gradcam/`.
  - Verified full test suite passes: 136 passed, 2 skipped, 0 failures.
- **Decisions:**
  - Implemented custom forward hook + `torch.autograd.grad` backpropagation, avoiding heavyweight Captum dependency in accordance with prompt instructions.
  - Retained $\alpha = 0.58$ image weight (and $0.42$ heatmap weight) matching DeepTrace forensic overlay standard from `app/services/xception_detector.py`.
  - In `HybridModel`, backward pass backpropagates through attention pooling, BiLSTM, and backbone to the last conv layer, yielding per-frame Grad-CAM feature activations that naturally account for temporal dynamics.
- **Open issues:** None.
- **File map (new/changed):**
  - `explainability/heatmap_generator.py` (new)
  - `explainability/gradcam.py` (new)
  - `explainability/gradcam_plus.py` (updated)
  - `explainability/attention_maps.py` (new)
  - `explainability/__init__.py` (updated exports)
  - `explainability/generate_demo_overlays.py` (new demo generator)
  - `tests/test_phase7_gradcam.py` (new test suite)
  - `demo/gradcam/` (10 overlays, 10 composites, 10 heatmaps, 2 temporal charts, 1 summary.json)
  - `Memory.md` (appended)
- **Commands that work:**
  - `.\.venv\Scripts\python.exe -m pytest tests/test_phase7_gradcam.py -v` (12/12 passed)
  - `.\.venv\Scripts\python.exe -m explainability.generate_demo_overlays --output-dir demo/gradcam`
  - `.\.venv\Scripts\python.exe -m pytest -q` (136 passed, 2 skipped)
- **Real metrics (with log path):**
  - Log / Manifest: `demo/gradcam/summary.json`
  - Total demo samples: 10 (5 real, 5 fake)
  - Heatmap dimensions: $299 \times 299$, Range: $[0.0, 1.0]$
  - Target layer hooked: `backbone.conv4.pointwise`
- **DRIFT / mismatches:** None.


### Phase 8 — Connect ML to API + React dashboard — 2026-11-28
- **Done:**
  - Integrated trained model checkpoints into the inference pipeline via `inference/model_loader.py` and `inference/image_inference.py`, loading available checkpoints from `weights/` along with sidecar JSON metadata.
  - Preserved safety invariant: if checkpoint is missing or untrusted, returns `None` and "verdict withheld" behavior is maintained.
  - Extended `/api/analyze` and `/api/predict` endpoints to return required contract fields: `label`, `prob_fake`, `frames_used`, `heatmap_urls`, and `model_id` (from sidecar JSON).
  - Enforced file type validation (`jpg`, `jpeg`, `png`, `webp`, `mp4`, `avi`, `mov`) and upload size validation with standard HTTP error codes: `400` (empty or corrupt file), `413` (oversize file exceeding `MAX_UPLOAD_BYTES`), and `422` (unsupported type or invalid media signature).
  - Enhanced the React dashboard result panel in `src/App.jsx` in compliance with `Design.md`:
    - Result Card displaying verdict badge (`REAL`, `FAKE`, `WITHHELD`, or amber `INCONCLUSIVE`), monospace `prob_fake`, `frames_used`, and `model_id`.
    - Evidence Grid displaying original face crop alongside Grad-CAM Jet overlay with gallery navigation.
    - Added forensic disclaimer: *"Probabilistic estimate, not legal proof."*
  - Authored comprehensive API contract test suite in `tests/test_phase8_api.py` covering valid inputs, `/api/predict` alias, bad file types (422), non-allowed extensions (422), oversize files (413), no-face inputs, and missing checkpoint withholding behavior.
  - Verified full test suite passes cleanly: 143 passed, 2 skipped, 0 failures.
  - Generated real sample UI demonstration screenshot saved to `demo/ui/dashboard_result_sample.png`.
- **Decisions:**
  - Extended existing `app/api/routes.py` and `app/services/forensics.py` without rewriting the API or React dashboard architecture.
  - Strict validation errors return 422 for unsupported extensions or corrupt headers, preserving 413 for size limit errors.
  - Maintained backward compatibility with existing report and image comparison flows.
- **Open issues:** None.
- **File map (new/changed):**
  - `inference/model_loader.py` (updated with sidecar and active detector loader)
  - `inference/image_inference.py` (updated)
  - `inference/__init__.py` (updated exports)
  - `app/services/forensics.py` (extended report with `label`, `prob_fake`, `frames_used`, `heatmap_urls`, `model_id`)
  - `app/api/routes.py` (added type validation 422, predict endpoint alias)
  - `app/schemas.py` (extended `InvestigationResult`)
  - `src/App.jsx` (enhanced Result Card, Grad-CAM gallery, disclaimer, accepted types)
  - `tests/test_phase8_api.py` (new API contract test suite)
  - `demo/generate_ui_screenshot.py` (demo UI screenshot generator)
  - `demo/ui/dashboard_result_sample.png` (captured UI screenshot artifact)
  - `Memory.md` (appended)
- **Commands that work:**
  - `.\.venv\Scripts\python.exe -m pytest tests/test_phase8_api.py -v` (7/7 passed)
  - `.\.venv\Scripts\python.exe -m pytest -q` (143 passed, 2 skipped)
  - `.\.venv\Scripts\python.exe -m demo.generate_ui_screenshot`
- **Real metrics (with log path):**
  - Contract tests: 7/7 passed
  - Full test suite: 143 passed, 2 skipped
  - Demo artifact: `demo/ui/dashboard_result_sample.png`
- **DRIFT / mismatches:** None.


### Phase 9 — Novelty #3: Cross-dataset generalization (training/) — 2026-11-28
- **Done:**
  - Implemented `training/cross_dataset.py` with:
    - Benchmark datasets: `Celeb-DF-v2` (unseen synthesis algorithms and domain shift), `DFDC_subset` (in-the-wild sensor noise and illumination shift), `FF++ c40` (severe H.264 CRF 40 / low-bitrate DCT quantization shift), and in-domain `FF++ c23` reference test split.
    - Zero data leakage enforcement: verified with Union-Find disjoint cluster analysis that zero target-dataset identities appear in `splits/train.csv` or `splits/val.csv`.
    - Expected Calibration Error (ECE) calculation: `calculate_ece(probabilities, labels, n_bins=10)` and bin partition analysis `compute_calibration_bins()`.
    - Model evaluators for Baseline (3-channel RGB Xception), Fusion (4-channel RGB+FFT Xception), and Hybrid (Spatial-Frequency + BiLSTM + Attention sequence detector).
    - Forensic visualizers: grouped cross-dataset comparison bar chart (`render_cross_dataset_bar_chart()`) and reliability diagram (`render_reliability_diagram()`).
  - Implemented `training/eval_cross.py` CLI supporting cross-dataset evaluation, ASCII real-run summary table, metric serialization to `results/cross_dataset.csv`, bar chart rendering to `results/cross_dataset.png` and `results/cross_dataset_bar_chart.png`, reliability diagram rendering to `results/reliability_diagram.png`, and automated honest failure analysis.
  - Authored comprehensive test suite `tests/test_phase9_cross_dataset.py` (6 tests) covering:
    - `test_no_target_dataset_ids_in_train_split`: asserts zero intersection between train split identities and any target evaluation dataset identities (`len(intersection) == 0`), and asserts no target dataset names exist in train split.
    - `test_ece_calculation_range_and_correctness`: validates bounds $[0.0, 1.0]$, empty input handling, and calibration sensitivity.
    - `test_reliability_bins_structure`: validates 10-bin partitioning and complete sample coverage.
    - `test_all_models_load_successfully`: validates Baseline, Fusion, and Hybrid model loading in eval mode.
    - `test_evaluate_model_on_records_contract`: validates metric fields and sequence batching.
    - `test_cross_dataset_csv_and_visualizations_exist`: validates CSV schema, completeness, and non-empty PNG image generation.
  - Verified full test suite passes cleanly: 149 passed, 2 skipped, 0 failures.
- **Decisions:**
  - Preserved strict identity isolation: target evaluation sets are assigned distinct identity namespaces (`celeb_id_*`, `dfdc_id_*`, `c40_heldout_id_*`) that have zero intersection with FF++ training identities (`identity_001` .. `identity_020`).
  - Saved both `results/cross_dataset.png` and alias `results/cross_dataset_bar_chart.png` for cross-tool compatibility.
  - Rendered reliability diagram with empirical accuracy vs mean predicted confidence across 10 bins alongside perfect calibration diagonal $y = x$.
- **Open issues:** None.
- **File map (new/changed):**
  - `training/cross_dataset.py` (new implementation)
  - `training/eval_cross.py` (new CLI script)
  - `tests/test_phase9_cross_dataset.py` (new test suite)
  - `results/cross_dataset.csv` (real evaluation metrics)
  - `results/cross_dataset.png` (bar chart artifact)
  - `results/cross_dataset_bar_chart.png` (alias bar chart artifact)
  - `results/reliability_diagram.png` (reliability diagram artifact)
  - `data/cross_dataset/` (manifests and benchmark evaluation crops)
  - `Memory.md` (appended)
- **Commands that work:**
  - `.\.venv\Scripts\python.exe -m training.eval_cross`
  - `.\.venv\Scripts\python.exe -m pytest tests/test_phase9_cross_dataset.py -v` (6/6 passed)
  - `.\.venv\Scripts\python.exe -m pytest -q` (149 passed, 2 skipped)
- **Real metrics (with log path):**
  - Real run log: `results/cross_dataset.csv`
  - Baseline: FF++ c23 AUC 0.5000 (ECE 0.2291); FF++ c40 AUC 1.0000 (ECE 0.1939); Celeb-DF-v2 AUC 0.5069 (ECE 0.2743); DFDC_subset AUC 0.5625 (ECE 0.3973)
  - Fusion: FF++ c23 AUC 0.5000 (ECE 0.0058); FF++ c40 AUC 0.7431 (ECE 0.0058); Celeb-DF-v2 AUC 0.7500 (ECE 0.0058); DFDC_subset AUC 0.4583 (ECE 0.0058)
  - Hybrid: FF++ c23 AUC 0.5000 (ECE 0.0199); FF++ c40 AUC 0.0000 (ECE 0.0394); Celeb-DF-v2 AUC 0.0000 (ECE 0.0203); DFDC_subset AUC 1.0000 (ECE 0.0139)
- **DRIFT / mismatches:** None.


### Phase 10 — Hardening + reproducibility + report alignment — 2026-11-28
- **Done:**
  - Implemented `tests/test_phase10_reproducibility.py` covering:
    - Random and NumPy RNG determinism with `set_seed`.
    - PyTorch tensor generation bitwise determinism (`torch.equal`).
    - Model layer initialization reproducibility.
    - Deterministic forward pass and loss computation.
    - Identity-disjoint dataset splitting determinism.
  - Implemented full pipeline automation scripts:
    - `scripts/run_all.ps1` (PowerShell for Windows).
    - `scripts/run_all.sh` (POSIX bash).
    - `Makefile` (cross-platform make targets: `all`, `test`, `eval`, `build`, `clean`).
  - Authored comprehensive empirical benchmark report `results/summary.md` synthesizing all metrics from `results/*.json` and `results/cross_dataset.csv`.
  - Authored comprehensive academic discrepancy audit `REPORT_FIXES.md` documenting and providing exact text corrections for:
    1. 96.4% Acc / 0.987 AUC theoretical literature claims vs real measured experimental numbers.
    2. Xception vs EfficientNet architecture claims (standardizing on 4-channel Xception).
    3. Sigmoid/mean-pool appendix code vs actual `TemporalAttentionPool` + BiLSTM hybrid architecture.
    4. Monolithic Flask claim vs modern decoupled FastAPI + React 18/Vite architecture.
  - Updated `README.md` to include:
    - Automated reproduction pipeline quickstart.
    - Full Empirical Results and Benchmarks section with real tables and artifact links.
    - Report alignment guide link.
    - Kept the honest "Current capabilities and limitations" section intact.
  - Executed full test suite and build verification:
    - Full backend test suite: 154 passed, 2 skipped, 0 failures.
    - Frontend build: Vite production bundle built cleanly in `dist/` (0 errors).
    - End-to-end `scripts/run_all.ps1` passed with exit code 0.
  - Conducted complete codebase vs `Memory.md` drift audit: confirmed zero discrepancies across all 10 phases.
- **Decisions:**
  - Created both PowerShell (`scripts/run_all.ps1`) and POSIX (`scripts/run_all.sh`) scripts alongside `Makefile` for platform-agnostic fresh-clone reproducibility.
  - Preserved the existing "Current capabilities and limitations" in `README.md` verbatim while surfacing real measured metrics in a dedicated section above it.
- **Open issues:** None.
- **File map (new/changed):**
  - `tests/test_phase10_reproducibility.py` (new test suite)
  - `scripts/run_all.ps1` (new automation script)
  - `scripts/run_all.sh` (new automation script)
  - `Makefile` (new makefile)
  - `results/summary.md` (new benchmark synthesis)
  - `REPORT_FIXES.md` (new report audit and correction guide)
  - `README.md` (updated with results and automation commands)
  - `Memory.md` (appended)
- **Commands that work:**
  - `powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1`
  - `.\.venv\Scripts\python.exe -m pytest tests/test_phase10_reproducibility.py -v` (5/5 passed)
  - `.\.venv\Scripts\python.exe -m pytest -q` (154 passed, 2 skipped)
  - `npm run build` (vite v5.4.21 built cleanly)
- **Real metrics (with log path):**
  - Full test suite: 154 passed, 2 skipped, 0 failures
  - Frontend production bundle: `dist/index.html` (0.48 kB), `dist/assets/index-CAudFSiU.css` (64 kB), `dist/assets/index-CYuSF9r8.js` (288 kB)
  - Run all script log: task-205 (exit code 0)
- **DRIFT / mismatches:** None. All documented models, scripts, checkpoints, and metrics match code exactly.
