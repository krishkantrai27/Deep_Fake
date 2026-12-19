# DeepTrace AI: DeepFake Detection & Forensic Review Prototype

DeepTrace AI combines a dataset-agnostic PyTorch training/evaluation pipeline with a FastAPI backend (`app/`) and React 18 / Vite 5 forensic dashboard (`src/`) for media intake, integrity hashing, EXIF/metadata inspection, multi-domain inference, Grad-CAM attribution overlays, and tamper-evident SQLite case/report tracking.

This repository is a research and forensic workflow prototype, not a production deepfake detector. Legacy synthetic-fixture results remain quarantined under `tests/fixtures/` so `results/` and `splits/` never contain synthetic benchmark tables; every reported empirical metric must come from a logged run in `results/`.

## Contents

- [Features](#features)
- [Architecture & Implemented Models](#architecture--implemented-models)
- [Quick Start (Web Application)](#quick-start-web-application)
- [Phase 1: Dataset-Agnostic Low-Resource Data Layer](#phase-1-dataset-agnostic-low-resource-data-layer)
- [Phase 2: Baseline Fix & Sanity Gate](#phase-2-baseline-fix--sanity-gate)
- [Phase 3: Multi-Seed Experiments, Ablations, Cross-Source & Robustness](#phase-3-multi-seed-experiments-ablations-cross-source--robustness)
- [Phase 4: Grad-CAM Explainability & FastAPI Checkpoint Serving](#phase-4-grad-cam-explainability--fastapi-checkpoint-serving)
- [Configuration](#configuration)
- [API Overview](#api-overview)
- [Tests](#tests)
- [Current Capabilities & Limitations](#current-capabilities--limitations)
- [Project Layout](#project-layout)

## Features

- **Dataset-Agnostic Data Layer (`configs/data.yaml`, `datasets/data_layer.py`):** Loads balanced capped subsets (default `500` videos or `5000` images per class per source) from Kaggle/local paths or Hugging Face datasets with `streaming=True` without downloading full corpora, caches `299x299` MTCNN-aligned face crops and `float16` 2D-FFT spectral maps to disk, builds Union-Find `80:10:10` identity-disjoint splits when group IDs exist (logging an explicit limitation note when absent), and automatically marks temporal models as `not_applicable` for image-only sources.
- **Baseline Fix & Sanity Gate (`training/real_baseline.py`, `training/train_baselines.py`, `training/diagnostics.py`):** Trains frame-level `xception` (RGB) and `xception_fft` (RGB+FFT) with class-weighted `BCEWithLogitsLoss`, `AdamW` (`lr=1e-4`), `CosineAnnealingLR`, `seed=42`, CUDA mixed precision (`AMP`), and gradient accumulation (`grad_accum_steps`). Diagnoses chance-AUC runs in strict 8-step order, stops if validation AUC `< 0.80`, and writes per-sample predictions CSV and metrics JSON.
- **Multi-Seed Experiments & Robustness (`training/phase3_experiments.py`, `training/ablation.py`, `training/generalization.py`, `training/robustness.py`):** Runs 3-seed (`42, 101, 202`) experiments with atomic per-epoch checkpointing and `--resume`, memory-aware EfficientNet-B0/B4+FFT selection, single-change ablations (`fft`, `bilstm`, `attention`, `late_fusion`) with mean/std, cross-source generalization with sample counts, 95% bootstrap AUC CIs, `< 200`/class main-table filtering, calibration (`ECE`, `Brier`), and JPEG/Gaussian blur robustness curves.
- **Grad-CAM & Honest Serving (`explainability/generate_demo_overlays.py`, `app/services/trained_detector.py`, `app/services/proposed_detector.py`):** Generates Grad-CAM overlays on real and fake test samples with true label and predicted `P(Fake)` plus failure-case reporting, and serves trained spatial (`TrainedSpatialDetector`) or temporal hybrid (`ProposedHybridDetector`) checkpoints in FastAPI with `/api/health` reporting live checkpoint and modality readiness.

## Architecture & Implemented Models

| Component / Model | Registry Key / Module | Input | Applicability & Details |
| --- | --- | --- | --- |
| ResNet-50 | `resnet50` (`models/resnet_model.py`) | `(B, 3, 299, 299)` | Video frames & image-only sources |
| Baseline Xception RGB | `xception` (`models/xception_model.py`) | `(B, 3, 299, 299)` | Video frames & image-only sources; video score by mean probability |
| Xception + FFT | `xception_fft` (`models/xception_model.py`) | `(B, 4, 299, 299)` | RGB + high-pass 2D-FFT (`cutoff_ratio=0.15`) |
| EfficientNet-B0/B4 + FFT | `efficientnet_b0_fft`, `efficientnet_b4_fft` (`models/efficientnet_model.py`) | `(B, 4, 299, 299)` | `select_efficientnet_fft_model` picks `b0` on T4/CPU (`< 20 GB` VRAM) and `b4` on `>= 20 GB` VRAM |
| Separate Late Fusion | `xception_late_fusion` (`models/late_fusion.py`) | `(B, 4, 299, 299)` | Separate RGB and spectral CNN branches fused before classifier |
| Proposed Hybrid | `hybrid` (`models/hybrid.py`) | `(B, T, 4, 299, 299)` | **Video sources only** (`not_applicable` on image-only sources); 4-ch Xception + 2-layer BiLSTM + `TemporalAttentionPool` |

## Quick Start (Web Application)

Prerequisites: Python 3.11+ and Node.js with npm.

### 1. Install Dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
npm ci
```

For ML training, Hugging Face streaming, or checkpoint inference, also install `requirements-ml.txt` (or `requirements-colab.txt` on CUDA Colab/Kaggle hosts).

### 2. Configure & Run

Set `XCEPTION_CHECKPOINT` (or `PROPOSED_CHECKPOINT`) to a trained checkpoint under `weights/`, or copy `.env.example` to `.env`, then start the API and frontend:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
npm run dev
```

Or launch both together on Windows:

```powershell
powershell -ExecutionPolicy Bypass -File .\launch-project.ps1
```

- Frontend dashboard: `http://localhost:5173`
- API health & checkpoint status: `http://localhost:8000/api/health`
- Interactive OpenAPI docs: `http://localhost:8000/docs`

## Phase 1: Dataset-Agnostic Low-Resource Data Layer

Configure sources in `configs/data.yaml` (`name`, `kind`, `path` or `hf_dataset_id`, `license_note`, `max_videos_per_class`, `max_frames_per_video`, `split_seed`) and run:

```powershell
.\.venv\Scripts\python.exe -m datasets.data_layer --config configs/data.yaml --device cuda
```

What this enforces:
1. Never downloads a full corpus: local/Kaggle paths scan lazily and Hugging Face datasets stream with `streaming=True`, stopping as soon as per-class caps (`500` videos / `5000` images by default) are filled and balanced.
2. Aligns faces with MTCNN and caches `299x299` PNG crops plus `float16` 2D-FFT `.npy` maps under `data/cache/`.
3. Builds Union-Find `80:10:10` identity-disjoint splits when group IDs exist and asserts zero identity, group, video, and frame-hash overlap across splits; when a source has no group IDs, logs an explicit item-level limitation note.
4. Prints per-split counts by class and source, and marks temporal models as `not_applicable` and skips them for `image`-only sources.

Raw CSV video manifests (`path,label,group_id,source,license`) are also supported via `python -m datasets.phase1_pipeline` and `python -m datasets.build_manifest`.

## Phase 2: Baseline Fix & Sanity Gate

Train frame-level `xception` (RGB) and `xception_fft` (RGB+FFT) with class-weighted BCE, `AdamW` (`lr=1e-4`), `CosineAnnealingLR`, `seed=42`, mixed precision (`AMP` on CUDA), and gradient accumulation (`--grad-accum-steps 2`):

```powershell
.\.venv\Scripts\python.exe -m training.real_baseline `
  --splits-dir splits `
  --data-root . `
  --epochs 25 `
  --batch-size 16 `
  --grad-accum-steps 2 `
  --lr 1e-4 `
  --seed 42 `
  --device cuda
```

Key Phase 2 checks:
- If validation AUC stays near `0.50`, executes and prints the ordered 8-step diagnostic suite (`training/diagnostics.py`) to `results/<tag>_diagnostics.json`:
  `label_mapping` -> `label_balance_per_batch` -> `normalization_stats` -> `backbone_frozen_or_not` -> `learning_rate` -> `shuffling` -> `train_val_leakage` -> `video_level_aggregation`.
- Stops with exit code `1` if validation AUC is below `0.80`, after saving per-sample predictions CSV (`results/predictions/`, `results/preds_baseline.csv`, `results/preds_xception_fft.csv`) and metrics JSON (`results/real_baseline_xception.json`, `results/real_baseline_xception_fft.json`).

## Phase 3: Multi-Seed Experiments, Ablations, Cross-Source & Robustness

Run the 3-seed (`42, 101, 202`) experiment suite with per-epoch atomic resume checkpoints for Kaggle 9–12h sessions:

```powershell
.\.venv\Scripts\python.exe -m training.phase3_experiments `
  --splits-dir splits `
  --data-root . `
  --train-source-name ffpp_c23 `
  --target-manifest celeb_df_v2=data/manifests/celebdf_v2_manifest.csv `
  --epochs 15 `
  --batch-size 16 `
  --grad-accum-steps 2 `
  --device cuda
```

Artifacts produced in `results/`:
- Model comparison mean/std across seeds (`phase3_model_comparison.csv`, `phase3_experiments_summary.json`).
- Controlled single-change ablations (`ablation_fft.json`, `ablation_bilstm.json`, `ablation_attention.json`, `ablation_summary.json`; temporal ablations skipped automatically on image-only sources).
- Cross-source evaluation (`cross_source_evaluation.json`, `cross_source_main_table.csv`) with printed per-set sample counts, 95% bootstrap AUC CIs, and automatic exclusion of results with `< 200` test samples per class from the main table.
- Calibration (`ECE`, `Brier`) and JPEG/Gaussian blur robustness curves (`robustness_curves.csv`, `robustness_curves.json`, `robustness_jpeg.png`, `robustness_blur.png`).

## Phase 4: Grad-CAM Explainability & FastAPI Checkpoint Serving

Generate Grad-CAM overlays on real and fake test samples with true labels, predicted `P(Fake)`, and failure-case reporting:

```powershell
.\.venv\Scripts\python.exe -m explainability.generate_demo_overlays `
  --test-csv splits/test.csv `
  --weights weights/real_baseline_xception_fft.pth `
  --output-dir demo/gradcam `
  --device cpu
```

This writes `real_01..real_05` and `fake_01..fake_05` overlays/composites, `failure_case.png` / `failure_case_composite.png` (when a misclassified sample exists), and `demo/gradcam/summary.json`.

To serve any trained Phase 2/3 spatial checkpoint (`xception`, `xception_fft`, `resnet50`, `efficientnet_b0_fft`, `efficientnet_b4_fft`, `xception_late_fusion`) or temporal `hybrid` checkpoint in FastAPI, set `XCEPTION_CHECKPOINT` (or `PROPOSED_CHECKPOINT`) to that `.pth` path; if no valid checkpoint is present, `/api/analyze` withholds verdicts (`label: "withheld"`, `prob_fake: null`).

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `APP_TITLE` | `DeepTrace AI` | FastAPI application title |
| `APP_VERSION` | `0.1.0` | FastAPI application version |
| `CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Allowed browser origins |
| `DEEPTRACE_DATABASE_PATH` | `data/deeptrace.sqlite3` | Local SQLite database path |
| `MAX_UPLOAD_BYTES` | `524288000` | Max individual upload size (500 MiB) |
| `PROPOSED_CHECKPOINT` | `weights/hybrid.pth` | Default hybrid model checkpoint path |
| `XCEPTION_CHECKPOINT` | `weights/hybrid.pth` | Primary served checkpoint path (`TrainedSpatialDetector` or `ProposedHybridDetector`) |
| `FFPP_ROOT`, `CELEBDF_ROOT`, `DFDC_ROOT` | unset | Dataset root environment variables expanded by `configs/data.yaml` and `datasets/build_manifest.py` |

## API Overview

All routes are served under `/api` (OpenAPI schema at `/docs`):

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Service health plus configured/active checkpoint and modality status |
| `POST` | `/auth/register`, `/auth/login` | Demonstration-only auth responses |
| `GET`, `POST` | `/cases` | List and create case records |
| `POST` | `/analyze`, `/predict` | Upload and inspect image (`JPG`, `PNG`, `WEBP`) or video (`MP4`, `AVI`, `MOV`) media |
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

Synthetic test fixtures are isolated under `tests/fixtures/` for unit tests only; tests that inspect live `results/` or `splits/` skip cleanly when real dataset runs have not been executed locally.

## Current Capabilities & Limitations

- **Empirical Run Status:** Public/licensed corpora are not bundled in this repository. No real empirical result tables exist in `results/` until Phases 1–3 are executed against real data.
- **Identity / Group Disjointness:** Union-Find `80:10:10` splitting enforces zero identity/group/video overlap where group IDs exist; for image datasets lacking identity or source-media group IDs (such as streamed HF image corpora without subject metadata), splitting is media-item-disjoint only and cannot guarantee person/source disjointness.
- **Image-Only vs. Video Scope:** Temporal sequence models (`hybrid`, `hybrid_no_bilstm`, `hybrid_mean_pool`) and temporal ablations (`bilstm`, `attention`) are marked `not_applicable` and skipped automatically on image-only sources.
- **Web Serving & Unconfigured Modalities:** FastAPI `/api/analyze` serves whichever compatible trained checkpoint is configured at `XCEPTION_CHECKPOINT` / `PROPOSED_CHECKPOINT` (or candidate files in `weights/`) and withholds verdicts when none is configured. Audio deepfake detection, speaker verification, and audio-visual lip-synchronization remain unconfigured (`audio_deepfake: "not_configured"` in `/api/health`; waveform/spectral stats are descriptive only).
- **Explainability Scope:** Grad-CAM overlays highlight model attention regions influencing the fake-class logit and are not pixel-level ground-truth forgery masks.

## Project Layout

| Path | Responsibility |
| --- | --- |
| `configs/data.yaml` | Declarative Kaggle and Hugging Face streaming source configuration |
| `app/` | FastAPI application, routes, schemas, `TrainedSpatialDetector`, `ProposedHybridDetector`, and `XceptionDetector` |
| `src/` | React 18 / Vite 5 frontend dashboard |
| `datasets/` | `data_layer.py`, `phase1_pipeline.py`, `ingest.py`, `build_manifest.py`, `splits.py`, `sequence.py` |
| `video/`, `image/`, `frequency/` | Frame sampling, MTCNN alignment, `299x299` caching, 2D-FFT high-pass maps |
| `models/` | Backbones (`xception_model.py`, `efficientnet_model.py`, `vgg_model.py`, `resnet_model.py`, `late_fusion.py`, `hybrid.py`) |
| `training/` | `real_baseline.py`, `diagnostics.py`, `train_baselines.py`, `ablation.py`, `generalization.py`, `robustness.py`, `phase3_experiments.py` |
| `explainability/` | Spatial & temporal Grad-CAM engines and `generate_demo_overlays.py` |
| `splits/`, `results/`, `weights/` | Outputs for real runs only (free of synthetic fixtures) |
| `tests/` | Full `pytest` suite plus unit-test-only fixtures under `tests/fixtures/` |
| `paper/` | IEEE LaTeX manuscript, generated tables/figures, and PDF build scripts |
