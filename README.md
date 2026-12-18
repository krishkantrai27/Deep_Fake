# DeepTrace AI: DeepFake Detection & Forensic Review Prototype

DeepTrace AI combines a modular PyTorch training/evaluation pipeline with a decoupled FastAPI backend (`app/`) and React 18 / Vite 5 forensic dashboard (`src/`) for media intake, integrity hashing, EXIF/metadata inspection, multi-domain inference, Grad-CAM attribution overlays, and tamper-evident SQLite case/report tracking.

This repository is a research and forensic workflow prototype, not a production deepfake detector. All legacy synthetic-fixture benchmark numbers have been quarantined to `tests/fixtures/` so `results/` and `splits/` remain free of synthetic data while real licensed dataset runs are pending.

## Contents

- [Features](#features)
- [Architecture & Implemented Models](#architecture--implemented-models)
- [Quick Start (Web Application)](#quick-start-web-application)
- [Phase 1: Real Data Pipeline](#phase-1-real-data-pipeline)
- [Phase 2: Baseline Training & Ordered Diagnostics](#phase-2-baseline-training--ordered-diagnostics)
- [Colab / Kaggle GPU Execution](#colab--kaggle-gpu-execution)
- [Additional Training & Evaluation Modules](#additional-training--evaluation-modules)
- [Configuration](#configuration)
- [API Overview](#api-overview)
- [Tests](#tests)
- [Paper & Asset Regeneration](#paper--asset-regeneration)
- [Current Capabilities & Limitations](#current-capabilities--limitations)
- [Project Layout](#project-layout)

## Features

- **Real Video Data Pipeline (`datasets/phase1_pipeline.py`):** Reads 5-column raw manifests (`path,label,group_id,source,license`), samples `T=16` uniform frames per video, aligns largest faces via `facenet-pytorch` MTCNN 5-point similarity transforms to `299x299`, caches aligned PNG crops and `299x299` high-pass 2D-FFT spectral maps (`.npy`) under `data/cache/`, and builds identity-disjoint `80:10:10` splits using Union-Find over `group_id`.
- **Reproducible Baseline & Chance-AUC Diagnostics (`training/real_baseline.py`, `training/diagnostics.py`):** Trains frame-level Xception (RGB) with class-weighted `BCEWithLogitsLoss`, `AdamW` (`lr=1e-4`, `weight_decay=1e-5`), `CosineAnnealingLR`, `seed=42`, early stopping on validation AUC, video-level mean score aggregation, and 1,000-resample 95% bootstrap CIs. If validation AUC remains near chance (`0.50`), executes an ordered 8-step diagnostic report.
- **Grad-CAM Explainability (`explainability/gradcam.py`):** Hooks the final convolutional block (`backbone.conv4.pointwise`), generating `[0.0, 1.0]` normalized heatmaps, Jet colormap blends, and temporal attention rankings (`TemporalGradCAM`), verified by weight-randomization saliency sanity tests.
- **Forensic Web Application (`app/`, `src/`):** Supports image (`JPG`, `PNG`, `WEBP`), video (`MP4`, `AVI`, `MOV`), and descriptive audio inspection; SHA-256 evidence hashing; two-image comparison (`/api/compare-images`); `P(Fake)` scoring via `ProposedHybridDetector`; case/report management; and hash-linked SQLite audit chains.

## Architecture & Implemented Models

| Component / Model | Registry Key / Module | Input | Details |
| --- | --- | --- | --- |
| Proposed Hybrid | `hybrid` (`models/hybrid.py`) | `(B, T, 4, 299, 299)` | 4-ch `legacy_xception` (RGB + 2D-FFT `cutoff_ratio=0.15`), 2-layer BiLSTM (`256`/dir), `TemporalAttentionPool`, `Dropout(0.4)`, `Linear(512 -> 1)` |
| Baseline Xception RGB | `xception` (`models/xception_model.py`) | `(B, 3, 299, 299)` | Frame-level `legacy_xception`, video-level score by mean probability aggregation |
| Xception + FFT | `xception_fft` (`models/xception_model.py`) | `(B, 4, 299, 299)` | Expanded 4-channel conv1 (`mean(RGB)` init for FFT channel) |
| EfficientNet-B4 + FFT | `efficientnet_b4_fft` (`models/efficientnet_model.py`) | `(B, 4, 299, 299)` | 4-channel EfficientNet-B4 backbone |
| VGG-16 / ResNet-50 | `vgg16`, `resnet50` (`models/vgg_model.py`, `models/resnet_model.py`) | `(B, 3, 299, 299)` | Standardized peer spatial baselines |
| Separate Late Fusion | `models/late_fusion.py` | RGB + FFT branches | Separate spectral branch fused prior to classification |

## Quick Start (Web Application)

Prerequisites: Python 3.11+ (3.12 recommended) and Node.js with npm.

### 1. Install Dependencies

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
npm ci
```

If ML inference or training is needed, also install `requirements-ml.txt` (or `requirements-colab.txt` on CUDA Colab/Kaggle hosts).

### 2. Configure & Run

Copy `.env.example` to `.env` if custom overrides are required, then start the API and frontend:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

```powershell
npm run dev
```

Or launch both together on Windows:

```powershell
powershell -ExecutionPolicy Bypass -File .\launch-project.ps1
```

- Frontend dashboard: `http://localhost:5173`
- API health check: `http://localhost:8000/api/health`
- Interactive OpenAPI docs: `http://localhost:8000/docs`

## Phase 1: Real Data Pipeline

Place real video entries in `data/raw/manifest.csv` with exact columns:

```csv
path,label,group_id,source,license
```

- `label`: `0` / `real` or `1` / `fake`
- `group_id`: shared person/identity/pair cluster identifier so source and manipulated clips stay together

Run Phase 1 end-to-end:

```powershell
.\.venv\Scripts\python.exe -m datasets.phase1_pipeline `
  --raw-manifest data/raw/manifest.csv `
  --device cpu
```

*(Use `--device cuda` on a CUDA GPU machine.)*

What this enforces:
1. Validates all `path,label,group_id,source,license` fields and file existence, rejecting synthetic fixture paths (`assert_real_records`).
2. Extracts `T=16` uniform frames (`video/preprocess.py`), detects and aligns faces to `299x299` via `facenet-pytorch` MTCNN 5-point similarity alignment, and caches PNG crops + 2D-FFT `.npy` maps under `data/cache/`.
3. Builds deterministic `80:10:10` identity-disjoint splits via Union-Find (`_DisjointSet` in `datasets/splits.py`) over `group_id`, asserting zero identity, `group_id`, `video_id`, and SHA-256 frame overlap across splits.
4. Fails loudly if any split (`train`, `val`, `test`) has fewer than `100` videos per class (`MIN_VIDEOS_PER_CLASS = 100`) and prints per-split counts of videos and frames by class and by `source`.

Dataset-specific manifest building is also supported via `datasets/build_manifest.py` using environment variables `FFPP_ROOT`, `CELEBDF_ROOT`, or `DFDC_ROOT` (supporting `metadata.json` or `real/` + `fake/` directories).

## Phase 2: Baseline Training & Ordered Diagnostics

Run the overfit sanity check and real Xception RGB baseline on Phase 1 splits:

```powershell
.\.venv\Scripts\python.exe -m training.overfit_test `
  --train-csv splits/train.csv `
  --data-root . `
  --device cpu `
  --output results/overfit_test.json

.\.venv\Scripts\python.exe -m training.real_baseline `
  --epochs 25 `
  --lr 1e-4 `
  --seed 42 `
  --device cpu
```

Key Phase 2 contracts:
- Optimizer & schedule: `AdamW` (`lr=1e-4`, `weight_decay=1e-5`), `CosineAnnealingLR` (`eta_min=1e-6`), class-weighted `BCEWithLogitsLoss`, `seed=42`.
- Artifacts written: `results/baseline.json`, `results/real_baseline_xception.json`, `results/preds_baseline.csv` (`video_id,frame_id,label,score`), `results/real_baseline_xception_config.json`, `weights/real_baseline_xception.pth`, and 1,000-resample bootstrap 95% AUC confidence intervals.
- **Sanity & Acceptance Gates:**
  - `SanityGateError` aborts training with exit code `1` if validation AUC stays within `0.05` of `0.50` after epoch 3, executing and persisting the 8-step ordered diagnostic suite (`training/diagnostics.py`) to `results/real_baseline_xception_diagnostics.json`:
    `label_mapping` -> `label_balance_per_batch` -> `normalization_stats` -> `backbone_frozen_or_not` -> `learning_rate` -> `shuffling` -> `train_val_leakage` -> `video_level_aggregation`.
  - Gate 3 checks `validation AUC >= 0.80` (failing with exit code `1` and curve/size diagnostics if unmet).

## Colab / Kaggle GPU Execution

For GPU execution using `FFPP_ROOT`, `CELEBDF_ROOT`, or `DFDC_ROOT`:

- Runner script: `scripts/run_phase12.sh` (supports `--dataset <ffpp|celebdf|dfdc>`, `--small`, `--epochs N`)
- Notebook wrapper: `notebooks/phase12_colab.ipynb`
- Pinned CUDA dependencies: `requirements-colab.txt`

Example on Kaggle/Colab:

```bash
export DFDC_ROOT="/kaggle/input/<dfdc-folder>"
export DEVICE="cuda"
bash scripts/run_phase12.sh --dataset dfdc --small
```

## Additional Training & Evaluation Modules

- Unified 6-model trainer: `python -m training.train_baselines`
- Data sanity report (6x8 visual grids, channel/FFT statistics, DataLoader label check): `python scripts/data_sanity.py`
- 3-seed controlled ablations: `python -m training.ablation`
- Cross-dataset generalization & 95% bootstrap CIs: `python -m training.generalization`
- JPEG quality & Gaussian blur robustness curves: `python -m training.robustness`

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `APP_TITLE` | `DeepTrace AI` | FastAPI application title |
| `APP_VERSION` | `0.1.0` | FastAPI application version |
| `CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Allowed browser origins |
| `DEEPTRACE_DATABASE_PATH` | `data/deeptrace.sqlite3` | Local SQLite database path |
| `MAX_UPLOAD_BYTES` | `524288000` | Max individual upload size (500 MiB) |
| `PROPOSED_CHECKPOINT` | `weights/hybrid.pth` | Default hybrid model checkpoint path |
| `XCEPTION_CHECKPOINT` | `weights/hybrid.pth` | Compatibility model checkpoint path |
| `FFPP_ROOT`, `CELEBDF_ROOT`, `DFDC_ROOT` | unset | Dataset root environment variables for `datasets/build_manifest.py` |

## API Overview

All routes are served under `/api` (schema at `/docs`):

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Service health check |
| `POST` | `/auth/register`, `/auth/login` | Demonstration-only auth responses |
| `GET`, `POST` | `/cases` | List and create case records |
| `POST` | `/analyze` | Upload and inspect image, video, or audio media |
| `POST` | `/compare-images` | Compare two still images (byte hash, pixel diff, model scores) |
| `GET` | `/reports`, `/reports/{report_id}` | List or retrieve stored reports |
| `POST` | `/reports/{report_id}/reanalyze` | Re-run analysis on stored evidence |
| `GET` | `/reports/{report_id}/evidence` | Retrieve evidence asset when permitted |
| `PATCH` | `/reports/{report_id}/review` | Append analyst review |
| `GET` | `/reports/audit.csv` | Export tamper-evident hash-chained audit events |

## Tests

Run the full test suite from repository root:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Tests that inspect live `results/` or `splits/` skip cleanly when real dataset runs have not yet been executed; synthetic test fixtures are quarantined under `tests/fixtures/` (`faces/`, `sample_videos/`, `splits/`, `legacy_synthetic_results/`).

## Paper & Asset Regeneration

The IEEE manuscript source lives in `paper/main.tex`, with automated table/figure generation and headless-Chromium PDF compilation:

```powershell
.\.venv\Scripts\python.exe scripts/make_paper_assets.py
.\.venv\Scripts\python.exe scripts/build_paper_pdf.py
```

- Output PDFs: `DeepFake_Detection_Paper.pdf` and `paper/DeepFake_Detection_Paper.pdf`
- Claim-to-evidence traceability map: `CLAIMS_TO_EVIDENCE.md`

## Current Capabilities & Limitations

- **Empirical Run Status:** Real licensed corpora (`FF++ c23`, `Celeb-DF v2`, `DFDC`) are not distributed in this repository. Legacy synthetic-fixture runs (`0.5000` chance metrics / tiny-$n$ probes) have been quarantined out of `results/` and `splits/` into `tests/fixtures/`; real empirical numbers will only be populated after executing Phase 1 and Phase 2 on real video data (`results/summary.md`).
- **Web Serving Scope:** `ProposedHybridDetector` (`weights/hybrid.pth`) performs single-frame image analysis and `T <= 16` BiLSTM temporal attention pooling for video analysis, flagging `0.25 < P(Fake) < 0.75` as `Suspicious`. Untrained/smoke-weight checkpoints must not be treated as calibrated forensic proof.
- **Unconfigured Modalities:** Audio synthetic-speech detection, speaker embeddings, and audio-visual lip-synchronization remain unconfigured (`status: "not_configured"`, verdicts withheld; waveform/spectral descriptors are descriptive only).
- **Explainability Scope:** Grad-CAM overlays (`backbone.conv4.pointwise`) highlight model attention regions rather than ground-truth pixel forgery masks.

## Project Layout

| Path | Responsibility |
| --- | --- |
| `app/` | FastAPI application, routes, schemas, and inference services |
| `src/` | React 18 / Vite 5 frontend dashboard |
| `datasets/` | Manifest ingestion (`ingest.py`, `build_manifest.py`), Phase 1 runner (`phase1_pipeline.py`), Union-Find splitting (`splits.py`), sequences (`sequence.py`) |
| `video/`, `image/`, `frequency/` | Frame sampling, `facenet-pytorch` MTCNN alignment, `299x299` caching, 2D-FFT high-pass maps |
| `models/` | Backbones (`xception_model.py`, `efficientnet_model.py`, `vgg_model.py`, `resnet_model.py`, `late_fusion.py`, `hybrid.py`) |
| `training/` | Real baseline (`real_baseline.py`), 8-step diagnostics (`diagnostics.py`), overfit test (`overfit_test.py`), multi-baseline/ablation/generalization/robustness trainers & metrics |
| `explainability/` | Spatial & temporal Grad-CAM engines and demo overlay generator |
| `scripts/` | `run_phase12.sh`, `data_sanity.py`, `make_paper_assets.py`, `build_paper_pdf.py` |
| `splits/` | Destination for real identity-disjoint `80:10:10` split CSVs and summaries (`.gitkeep` until Phase 1 executes) |
| `results/` | Destination for real run metrics, `preds_baseline.csv`, and `summary.md` (no synthetic data) |
| `tests/` | Full `pytest` suite plus quarantined fixtures under `tests/fixtures/` |
| `paper/` | IEEE LaTeX manuscript (`main.tex`), generated tables/figures, and compiled PDF |
