# PRD.md — DeepFake Detection (PENDING APPROVAL → FROZEN after "frozen")

## 1. Product
Image and short-video **face** deepfake detection system with a **Python ML core** integrated into the existing **FastAPI (`app/`) + React 18 / Vite 5 (`src/`)** forensic dashboard. Given an image or short video, it decides **Real vs Fake** with a calibrated probability, withholds a verdict when no validated checkpoint is configured, and shows **Grad-CAM evidence** of where the face was tampered.

## 2. Target users
- B.Tech evaluators / viva panel (primary): need reproducible, honest results.
- Media-verification analysts (secondary): need a verdict + visual evidence + audit trail.

## 3. Assumptions & Constraints
- Compute: training on GPU (Colab T4 / RTX 3060, 12–16 GB) if available. Every train/eval command also supports a **CPU small-subset fallback** (`--subset N --epochs 1 --device cpu`).
- Datasets are placed manually by the user (access/licence terms apply). The AI never downloads data.
- Preserve existing safety behavior: no configured/validated model checkpoint in `weights/` ⇒ app **withholds verdict** (never fakes a result).

## 4. Features (in scope)
- F1: Uniform keyframe sampling + MTCNN face detect/align (`299×299`) (`video/`, `image/`)
- F2: Identity-disjoint 80/10/10 splits with leakage tests (`datasets/`, `training/`)
- F3: Baseline frame-level CNN (RGB, Xception `timm:legacy_xception`) (`models/`, `training/`)
- F4: **Novelty 1** — Spatial + FFT fusion (4-channel input) (`frequency/`, `models/`)
- F5: Temporal BiLSTM + learned attention pooling over `T=16` frames (`T=4` CPU fallback) (`models/`, `fusion/`)
- F6: **Novelty 2** — Grad-CAM explainability (`explainability/`, `app/services/`)
- F7: **Novelty 3** — Cross-dataset generalization (train FF++ → test Celeb-DF v2 / DFDC; c23 vs c40) (`training/`)
- F8: Connect ML pipeline to existing FastAPI `/api/*` + React dashboard (`app/api/`, `inference/`, `services/`, `src/`)
- F9: Reproducible README, scripts, and honest report alignment (`README.md`, `REPORT_FIXES.md`)

## 5. Novelty hooks (exactly 3) with acceptance criteria
| Hook | Why | Acceptance (measurable) | Demo artifact |
|---|---|---|---|
| Spatial + FFT fusion | GAN/VAE upsampling leaves spectral traces that survive compression better | Ablation RGB vs RGB+FFT, same seed/split, saved in `results/ablation_fft.json`; report real delta (positive or negative) | `demo/spectrum/` side-by-side spectrum image real vs fake |
| Grad-CAM | Black-box outputs are not trusted in forensics | Heatmap shape/range tests pass; sanity check (random weights ⇒ different map) passes | `demo/gradcam/` 5 real + 5 fake overlays |
| Cross-dataset | Detectors overfit to dataset artifacts | `results/cross_dataset.csv` from real runs for baseline/fusion/hybrid on FF++ → Celeb-DF v2 / DFDC / FF++ c40 | Bar chart + honest failure analysis |

## 6. Success metrics (all must come from real runs)
Accuracy, Precision, Recall, F1, AUC, EER, per-manipulation recall (FF++), cross-dataset AUC, ECE (optional).
**No target number is pre-promised.** Numbers in any report (e.g., 96.4% / 0.987) must be replaced by, or verified against, logged runs in `results/` traced to `logs/`.

## 7. Data plan
- Sources: FaceForensics++ (1,000 real / 4,000 fake; c0/c23/c40), Celeb-DF v2 (590 / 5,639), DFDC (subset only). Licences: research-use, request-based; do not redistribute.
- Size limit: use subsets that fit disk (e.g., FF++ c23 only for main training; DFDC ≤ 5k videos).
- Split: **identity-disjoint**. A fake goes to the same split as BOTH its source and target identities. Seeded, saved to `splits/*.csv`.
- Class imbalance (~4:1): stratified batches + weighted BCE (`pos_weight`).
- Augmentation (train only): h-flip, Gaussian blur, JPEG QF 60–95, brightness/contrast jitter.

## 8. Non-goals (Out of scope — kept untouched)
Audio deepfakes (`audio/`), audio-visual sync (`av_sync/`), WebSocket streaming (`websocket/`), maps (`maps/`), database schema rewrites (`database/`), live webcam streaming, mobile app, training on full DFDC, claiming SOTA, rewriting the existing React + FastAPI UI layer.
