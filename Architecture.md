# Architecture.md — (PENDING APPROVAL → FROZEN after "frozen")

## 1. Flow
```text
Input (jpg/png/webp/mp4/avi/mov)
 → validate signature/type/size (app/services/forensics.py)
 → uniform keyframe sampling (T=16; CPU fallback T=4) (video/frame_extractor.py)
 → MTCNN: box + 5 landmarks → similarity-affine align → 299x299x3 (image/, video/)
 → FFT channel: gray→fft2→fftshift→log1p|F|→high-pass radial mask→minmax → 299x299x1 (frequency/fft.py)
 → stack → 4-channel tensor (T, 4, 299, 299)
 → Xception (timm:legacy_xception, conv1 modified to 4ch) → (B, T, 2048) (models/)
 → 2-layer BiLSTM (256/dir) → learned temporal attention pooling → Dropout 0.4 → Linear → LOGIT (models/hybrid.py)
 → sigmoid at inference only → P(Fake) (inference/)
 → Grad-CAM on last conv block (custom hooks) → Jet overlay + top-attention frames (explainability/)
 → FastAPI JSON + heatmap files (app/api/routes.py) → React 18 + Vite 5 dashboard (src/App.jsx)
```
Image input = sequence of length 1 (or the frame repeated); document this behaviour in code.

## 2. Key decisions
- **Backbone:** Keep **Xception (`timm:legacy_xception`)** per `REPO_AUDIT.md` (`timm>=1.0.15,<2` is already in `requirements-ml.txt`, and `models/xception_model.py`, `training/train_xception.py`, and `app/services/xception_detector.py` already implement it).
- **Logits & Loss:** Models output **logits**; loss is `BCEWithLogitsLoss(pos_weight)`. Sigmoid is applied at inference only.
- **Temporal Pooling:** Learned temporal attention pooling over BiLSTM hidden states (not `mean`).
- **UI & API Layer:** Keep the existing FastAPI backend (`app/main.py`, `app/api/routes.py`) and React 18 + Vite 5 dashboard (`src/App.jsx`). Preserve the "no configured/validated checkpoint ⇒ verdict withheld" behavior.
- **CPU Fallback:** `T=4`, `--subset N --epochs 1 --device cpu`, image size configurable via `config.py` / `app/config.py`.

## 3. Folder Structure (Mapped to Real Existing Folders)
```text
DeepFake-main/
├─ PRD.md Architecture.md Rules.md Phases.md Design.md Memory.md REPO_AUDIT.md CHANGELOG_DOCS.md
├─ README.md  requirements.txt  requirements-ml.txt  package.json  vite.config.js
├─ config.py  main.py  dependencies.py  scaffold.py  launch-project.ps1
├─ app/             FastAPI app, config, schemas, routes (app/api/routes.py), live services (app/services/)
├─ api/             Modular API package (re-exports live_demo_router)
├─ core/            Shared constants, exceptions, validators
├─ datasets/        Manifest ingestion, identity-disjoint splitting, dummy generator (datasets/)
├─ image/           Image loading, MTCNN face detection & 5-landmark alignment (299x299)
├─ video/           Keyframe sampling & video preprocessing pipeline
├─ frequency/       FFT 4th-channel & spectral analysis (fft.py, dct.py)
├─ fusion/          Evidence & temporal fusion integration
├─ models/          Xception baseline, 4-ch wrapper, BiLSTM+attention hybrid (models/)
├─ training/        Dataset audit, training, ablation, metrics, cross-dataset evaluation (training/)
├─ explainability/  Custom-hook Grad-CAM + top-attention frame overlays
├─ inference/       Checkpoint + sidecar loader, image/video prediction adapters
├─ forensics/       Existing file-integrity, EXIF, chain-of-custody, ELA, PRNU modules
├─ services/        Service adapters wiring ML inference to API
├─ utils/           Seed (utils/seed.py) and shared helpers
├─ src/ & public/   Existing React 18 + Vite 5 dashboard
├─ tests/           pytest suite (smoke, leakage, preprocess, fft, models, gradcam, api, repro)
├─ weights/         Model checkpoints + sidecar JSON metadata (git-ignored)
├─ data/            User-placed raw/, faces/, manifests/ (git-ignored)
├─ splits/          train.csv, val.csv, test.csv
├─ results/         *.json, *.csv, *.png (generated only by real runs)
├─ demo/            gradcam/, spectrum/, crops/, ui/
├─ logs/            Run logs (every number in results/ must trace here)
└─ Out of scope (untouched): audio/, av_sync/, websocket/, maps/, database/, tasks/, ai_assistant/
```

## 4. Tech Stack (from `requirements.txt` & `requirements-ml.txt`)
- **Backend / API (`requirements.txt`):** `fastapi==0.115.0`, `uvicorn==0.32.1`, `python-multipart==0.0.9`, `pillow>=12.0,<13` (py>=3.14) / `>=11,<12` (py<3.14), `numpy>=2.3.1,<3` (py>=3.14) / `>=2.1,<2.3` (py<3.14), `opencv-python-headless>=4.10,<5`, `soundfile>=0.12,<1`, `mutagen>=1.47,<2`, `python-dotenv==1.0.1`, `httpx==0.28.1`.
- **ML (`requirements-ml.txt`):** `torch>=2.2,<3`, `torchvision>=0.17,<1`, `timm>=1.0.15,<2`, `scipy>=1.11.0`.
- **Frontend (`package.json`):** React `^18.3.1`, React-DOM `^18.3.1`, Vite `^5.4.10`, `docx` `^9.8.1`.
- **Missing / Pending User Approval for Phase 1+:** `pytest` (test runner), `facenet-pytorch` (MTCNN 5-landmark alignment in Phase 3), `scikit-learn` (metrics in Phase 4+), `matplotlib` (ROC/spectrum/cross-dataset plots), `pandas` (CSV splits/results). **Compatibility note:** System currently has Python `3.14.8`, whereas `README.md` targets Python `3.11+` (`3.12` default) and `torch`/`facenet-pytorch` wheels may require Python `3.10–3.12`.

## 5. API Contract (`app/api/routes.py`)
- Existing routes preserved: `GET /api/health`, `POST /api/analyze`, `POST /api/compare-images`, `GET /api/cases`, `POST /api/cases`, `GET /api/reports`, `GET /api/reports/audit.csv`, `GET /api/reports/{id}`, `POST /api/reports/{id}/reanalyze`, `GET /api/reports/{id}/evidence`, `PATCH /api/reports/{id}/review`.
- Phase 8 extension to `POST /api/analyze`: include `label` (`real|fake|withheld`), `prob_fake` (`float | null`), `frames_used` (`int`), `heatmap_urls` (`list[str]`), `model_id` (`str | null` from sidecar JSON).
- Validation errors: `400` invalid/corrupt payload, `413` oversize, `415` unsupported media type/signature, `422` no face found (for face-required inference), `500`/`503` internal/unconfigured.

## 6. Hardware
Training: GPU 12–16 GB preferred. Inference: CPU laptop (i5/i7, 16 GB). All phases runnable with `--device cpu --subset N`.
