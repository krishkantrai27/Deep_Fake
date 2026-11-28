  # REPO_AUDIT.md — Phase 0 Read-Only Audit

Generated from direct file inspection and command execution on `d:\DeepFake-main`. No source files were modified.

---

## 1. Repository Tree (2 Levels) & Entry Points

### Top-Level & 2nd-Level Tree
```text
d:\DeepFake-main\
├─ .vscode\                  (settings.json)
├─ ai_assistant\             (__init__.py, case_summary.py, explanation_generator.py, forensic_assistant.py, recommendation_engine.py)
├─ api\                      (__init__.py, audio_analysis.py, auth.py, cases.py, datasets.py, evidence.py, experiments.py, health.py, image_analysis.py, metadata.py, models.py, notifications.py, reports.py, training.py, users.py, video_analysis.py)
├─ app\                      (__init__.py, config.py, main.py, schemas.py, api\routes.py, services\forensics.py, services\fusion_pipeline.py, services\xception_detector.py)
├─ audio\                    (audio analysis modules)
├─ av_sync\                  (audio-visual sync modules)
├─ core\                     (__init__.py, auth_manager.py, constants.py, exceptions.py, permissions.py, security.py, validators.py)
├─ database\                 (SQLite persistence modules)
├─ datasets\                 (faces\.gitkeep, fake\.gitkeep, real\.gitkeep, test\.gitkeep, train\.gitkeep, validation\.gitkeep)
├─ explainability\           (__init__.py, attention_maps.py, explanation_engine.py, gradcam.py, gradcam_plus.py, heatmap_generator.py, integrated_gradients.py, saliency.py)
├─ forensics\                (__init__.py, chain_of_custody.py, compression_analyzer.py, exif_analyzer.py, file_signature.py, file_validator.py, hash_analyzer.py, image_comparison.py, jpeg_forensics.py, metadata_extractor.py, noise_analysis.py, prnu_analysis.py, provenance.py, steganography_detector.py)
├─ frequency\                (__init__.py, dct.py, dwt.py, fft.py, frequency_features.py, frequency_pipeline.py, spectrum.py)
├─ fusion\                   (__init__.py, confidence_engine.py, evidence_fusion.py, final_decision.py, risk_engine.py, score_fusion.py)
├─ image\                    (__init__.py, artifact_detector.py, face_aligner.py, face_detector.py, face_landmarks.py, face_tracker.py, image_features.py, image_loader.py, image_pipeline.py, image_preprocessor.py)
├─ inference\                (__init__.py, audio_inference.py, batch_inference.py, image_inference.py, model_loader.py, multimodal_inference.py, prediction_manager.py, video_inference.py)
├─ maps\                     (map visualization modules)
├─ models\                   (__init__.py, audio_cnn.py, audio_transformer.py, calibration.py, dtf_net.py, efficientnet_model.py, ensemble.py, frequency_cnn.py, fusion_network.py, lip_sync_model.py, ood_detector.py, public_xception.py, resnet_model.py, swin_model.py, uncertainty.py, video_lstm.py, video_transformer.py, xception_model.py)
├─ public\                   (static frontend assets)
├─ services\                 (__init__.py, analysis_service.py, case_service.py, evidence_service.py, notification_service.py, report_service.py, upload_service.py)
├─ src\                      (App.jsx, main.jsx, reportDocument.js, styles.css)
├─ tasks\                    (__init__.py, analysis_tasks.py, audio_tasks.py, celery_app.py, report_tasks.py, training_tasks.py, video_tasks.py)
├─ tests\                    (19 test_*.py files)
├─ training\                 (__init__.py, ablation.py, augmentation.py, cross_dataset.py, dataset_audit.py, dataset_loader.py, dataset_split.py, evaluation.py, hyperparameter_search.py, losses.py, metrics.py, preprocessing.py, train_audio.py, train_dtf.py, train_efficientnet.py, train_frequency.py, train_swin.py, train_video.py, train_xception.py)
├─ utils\                    (__init__.py, audio_utils.py, file_utils.py, gpu.py, image_utils.py, serialization.py, timing.py, video_utils.py)
├─ video\                    (__init__.py, face_tracking.py, frame_analyzer.py, frame_extractor.py, keyframe_detector.py, scene_detector.py, temporal_consistency.py, temporal_features.py, video_loader.py, video_pipeline.py)
├─ websocket\                (__init__.py, analysis_socket.py, manager.py)
├─ weights\                  (.gitkeep)
└─ Root files: .env.example, .gitignore, __init__.py, Architecture.md, config.py, dependencies.py, Design.md, index.html, launch-project.ps1, logging_config.py, main.py, Memory.md, package-lock.json, package.json, Phases.md, PRD.md, README.md, requirements-ml.txt, requirements.txt, Rules.md, scaffold.py, vite.config.js
```

### Entry Points
| File | Role |
|---|---|
| `main.py` | Compatibility wrapper re-exporting `app` from `app.main`. |
| `scaffold.py` | Defines `require_implementation(feature)` raising `FeatureNotConfigured` for unimplemented stubs. |
| `launch-project.ps1` | Starts backend (`uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload`) using `.backend-venv` or `.venv` and frontend (`npm run dev`). |
| `dependencies.py` | Defines `get_application_state(request)` returning `request.app.state`. |
| `config.py` | Re-exports `ALLOWED_EXTENSIONS`, `APP_TITLE`, `APP_VERSION`, `BASE_DIR`, `CORS_ORIGINS`, `DATABASE_PATH`, `MAX_UPLOAD_BYTES`, `REPORT_DIR`, `UPLOAD_DIR`, `WEIGHTS_DIR`, `XCEPTION_CHECKPOINT`, `ensure_storage_dirs` from `app.config`. |
| `package.json` | Scripts: `dev` (Vite on `:5173`), `build` (`vite build`), `preview` (`vite preview --port 4173`), `dev:all` (runs `launch-project.ps1`). |

---

## 2. Folder-by-Folder Implementation Audit

| Folder | Status | Summary (from inspected files) |
|---|---|---|
| `image/` | **PARTIAL (mostly stubs)** | **Implemented:** `face_detector.py` (Haar-cascade adapter via `app.services.xception_detector`), `image_loader.py` (Pillow EXIF-transposed RGB load), `image_preprocessor.py` (299×299 ImageNet normalize), `image_pipeline.py` (re-exports `analyze_media`). **Stubs (`scaffold_only`):** `artifact_detector.py`, `face_aligner.py`, `face_landmarks.py`, `face_tracker.py`, `image_features.py`. |
| `video/` | **PARTIAL (mostly stubs)** | **Implemented:** `frame_extractor.py` (`extract_keyframes` up to 8 frames via OpenCV + Haar face review), `video_pipeline.py` (`analyze_video` running optional per-frame detector, withholding video-level verdict). **Stubs (`scaffold_only`):** `face_tracking.py`, `frame_analyzer.py`, `keyframe_detector.py`, `scene_detector.py`, `temporal_consistency.py`, `temporal_features.py`, `video_loader.py`. |
| `frequency/` | **PARTIAL** | **Implemented:** `fft.py` (`measure_frequency_spectrum` 2D FFT band power fractions), `frequency_pipeline.py` (`analyze_image_frequency` descriptive wrapper), `dct.py` (`analyze_dct_coefficients` 8×8 DCT + Benford distance). **Stubs (`scaffold_only`):** `dwt.py`, `frequency_features.py`, `spectrum.py`. |
| `fusion/` | **PARTIAL (mostly stubs)** | **Implemented:** `evidence_fusion.py` (`fuse_evidence` weighted average of available heuristic/model scores). **Stubs (`scaffold_only`):** `confidence_engine.py`, `final_decision.py`, `risk_engine.py`, `score_fusion.py`. |
| `models/` | **PARTIAL (mostly stubs)** | **Implemented:** `xception_model.py` (`timm:legacy_xception` factory + contract), `public_xception.py` (pure-PyTorch Xception architecture). **Stubs (`scaffold_only`):** `audio_cnn.py`, `audio_transformer.py`, `calibration.py`, `dtf_net.py`, `efficientnet_model.py`, `ensemble.py`, `frequency_cnn.py`, `fusion_network.py`, `lip_sync_model.py`, `ood_detector.py`, `resnet_model.py`, `swin_model.py`, `uncertainty.py`, `video_lstm.py`, `video_transformer.py`. |
| `training/` | **PARTIAL (mostly stubs)** | **Implemented:** `dataset_audit.py` (manifest/group/provenance/SHA-256 leak audit), `train_xception.py` (full Xception training, temperature scaling, conformal calibration, evaluation). **Stubs (`scaffold_only`):** `ablation.py`, `augmentation.py`, `cross_dataset.py`, `dataset_loader.py`, `dataset_split.py`, `evaluation.py`, `hyperparameter_search.py`, `losses.py`, `metrics.py`, `preprocessing.py`, `train_audio.py`, `train_dtf.py`, `train_efficientnet.py`, `train_frequency.py`, `train_swin.py`, `train_video.py`. |
| `explainability/` | **STUB/EMPTY** | All 7 modules (`attention_maps.py`, `explanation_engine.py`, `gradcam.py`, `gradcam_plus.py`, `heatmap_generator.py`, `integrated_gradients.py`, `saliency.py`) are `scaffold_only`. Note: bounded Grad-CAM lives in `app/services/xception_detector.py`. |
| `inference/` | **PARTIAL (mostly stubs)** | **Implemented:** `image_inference.py` (calls `get_xception_detector`), `model_loader.py` (re-exports `get_xception_detector`). **Stubs (`scaffold_only`):** `audio_inference.py`, `batch_inference.py`, `multimodal_inference.py`, `prediction_manager.py`, `video_inference.py`. |
| `datasets/` | **EMPTY** | Contains only empty subdirs (`faces/`, `fake/`, `real/`, `test/`, `train/`, `validation/`) with `.gitkeep` (0 B). No manifests or loaders inside `datasets/`. |
| `forensics/` | **IMPLEMENTED (mostly)** | **Implemented:** `chain_of_custody.py`, `compression_analyzer.py`, `exif_analyzer.py`, `file_signature.py`, `file_validator.py`, `image_comparison.py`, `jpeg_forensics.py`, `metadata_extractor.py`, `noise_analysis.py`, `prnu_analysis.py`, `steganography_detector.py`. **Stubs (`scaffold_only`):** `hash_analyzer.py`, `provenance.py`. |
| `services/` | **STUB/EMPTY** | All 6 modules (`analysis_service.py`, `case_service.py`, `evidence_service.py`, `notification_service.py`, `report_service.py`, `upload_service.py`) are `scaffold_only`. Live logic is in `app/services/`. |
| `api/` | **STUB/EMPTY** | All 15 router modules are `scaffold_only`; `api/__init__.py` re-exports `live_demo_router` from `app.api.routes`. |
| `app/` | **IMPLEMENTED** | Live FastAPI backend: `main.py`, `config.py`, `schemas.py`, `api/routes.py` (484 lines), `services/forensics.py` (1,097 lines), `services/fusion_pipeline.py` (995 lines), `services/xception_detector.py` (687 lines, includes bounded Grad-CAM & Haar face crop). |
| `core/` | **PARTIAL** | **Implemented:** `constants.py` (`REAL_LABEL=0`, `FAKE_LABEL=1`), `exceptions.py` (`DeepTraceError`, `FeatureNotConfigured`), `validators.py` (re-exports `ALLOWED_EXTENSIONS`, `detect_media_type`). **Stubs (`scaffold_only`):** `auth_manager.py`, `permissions.py`, `security.py`. |
| `tests/` | **PARTIAL** | 19 test files: 13 have real tests (`test_audio_detector.py`, `test_chain_of_custody.py`, `test_database.py`, `test_exif_analyzer.py`, `test_face_analysis.py`, `test_forensics.py`, `test_image_comparison.py`, `test_reports.py`, `test_report_evidence_route.py`, `test_scaffold.py`, `test_training_accuracy.py`, `test_video_detector.py`, `test_xception_detector.py`); 6 are `scaffold_only` stubs (`test_auth.py`, `test_frequency.py`, `test_fusion.py`, `test_image_detector.py`, `test_metadata.py`, `test_upload.py`). |
| `weights/` | **EMPTY** | Only `.gitkeep` (0 B). No model checkpoints present. |
| `tasks/` | **STUB/EMPTY** | All 6 Celery/task modules are `scaffold_only`. |
| `utils/` | **STUB/EMPTY** | All 7 utility modules (`audio_utils.py`, `file_utils.py`, `gpu.py`, `image_utils.py`, `serialization.py`, `timing.py`, `video_utils.py`) are `scaffold_only`. |
| `src/` & `public/` | **IMPLEMENTED (UI)** | React 18 + Vite 5 forensic dashboard (`src/App.jsx` 140 KB, `src/reportDocument.js` 25.6 KB, `src/styles.css` 75.5 KB). |
| `audio/`, `av_sync/`, `database/`, `maps/`, `websocket/`, `ai_assistant/` | **OUT OF SCOPE / OTHER** | `database/` is implemented (SQLite persistence used by `app/main.py` & `app/api/routes.py`); `ai_assistant/` & `websocket/` are stubs; `audio/`, `av_sync/`, `maps/` are out of scope per Global Preamble. |

---

## 3. Dependencies (`requirements.txt` & `requirements-ml.txt`)

### `requirements.txt`
- `fastapi==0.115.0`
- `uvicorn==0.32.1`
- `python-multipart==0.0.9`
- `pillow>=12.0,<13; python_version >= "3.14"` / `pillow>=11,<12; python_version < "3.14"`
- `numpy>=2.3.1,<3; python_version >= "3.14"` / `numpy>=2.1,<2.3; python_version < "3.14"`
- `opencv-python-headless>=4.10,<5`
- `soundfile>=0.12,<1`
- `mutagen>=1.47,<2`
- `python-dotenv==1.0.1`
- `httpx==0.28.1`

### `requirements-ml.txt`
- `-r requirements.txt`
- `torch>=2.2,<3`
- `torchvision>=0.17,<1`
- `timm>=1.0.15,<2`
- `scipy>=1.11.0`

### Required Library Checklist
| Library | Present? | Where / Notes |
|---|---|---|
| `torch` | **Yes** | `requirements-ml.txt` (`torch>=2.2,<3`) |
| `torchvision` | **Yes** | `requirements-ml.txt` (`torchvision>=0.17,<1`) |
| `timm` / Xception | **Yes** | `requirements-ml.txt` (`timm>=1.0.15,<2`; `legacy_xception` used in `app/services/xception_detector.py` & `models/xception_model.py`) |
| `facenet-pytorch` / MTCNN | **No** | Missing from both files (currently uses OpenCV Haar-cascade) |
| `opencv` | **Yes** | `requirements.txt` (`opencv-python-headless>=4.10,<5`) |
| `captum` | **No** | Missing from both files (custom Grad-CAM hook exists in `app/services/xception_detector.py`) |
| `scikit-learn` | **No** | Missing from both files |
| `pytest` | **No** | Missing from both files (needed to run `tests/`) |

---

## 4. Existing API Endpoints & Dashboard Pages

### FastAPI Endpoints (`app/api/routes.py`, prefix `/api`)
| Method & Path | Handler | Purpose |
|---|---|---|
| `GET /api/health` | `health` | Service health check |
| `POST /api/auth/register` | `register_user` | Demo user registration |
| `POST /api/auth/login` | `login_user` | Demo bearer token login |
| `GET /api/cases` | `list_cases` | List stored cases |
| `POST /api/cases` | `create_case` | Create a new case |
| `POST /api/compare-images` | `compare_images` | Pairwise image comparison |
| `POST /api/analyze` | `analyze_upload` | Multipart upload + forensic/Xception analysis |
| `GET /api/reports` | `list_reports` | List public forensic reports |
| `GET /api/reports/audit.csv` | `export_audit_csv` | Export hash-linked audit log CSV |
| `GET /api/reports/{report_id}` | `get_report` | Fetch single report |
| `POST /api/reports/{report_id}/reanalyze` | `reanalyze_stored_evidence` | Re-run analysis after SHA-256 verification |
| `GET /api/reports/{report_id}/evidence` | `get_report_evidence` | Token-gated inline image evidence preview |
| `PATCH /api/reports/{report_id}/review` | `save_analyst_review` | Record human analyst review + audit event |

### React Dashboard Views (`src/App.jsx`)
| View (`NAV_ITEMS`) | Endpoints Called |
|---|---|
| `overview` (Dashboard, Settings) | `GET /api/health`, `GET /api/cases`, `GET /api/reports` |
| `analysis` (Image/Video/Audio analysis, Metadata inspector) | `POST /api/analyze`, `POST /api/compare-images`, `GET /api/reports/{id}/evidence`, `PATCH /api/reports/{id}/review`, `POST /api/reports/{id}/reanalyze` |
| `reports` (Forensic reports) | `GET /api/reports`, `GET /api/reports/audit.csv`, `PATCH /api/reports/{id}/review`, `POST /api/reports/{id}/reanalyze` |
| `cases` (Case history, Model comparison) | `GET /api/cases`, `GET /api/reports` |

---

## 5. Existing Tests Run

- **Environment found:** No `.venv` or `.backend-venv` exists. System `C:\Users\HP\AppData\Local\Python\bin\python.exe` is **Python 3.14.8** with minimal packages (`numpy 2.5.3`, `pandas 3.0.6`, `pillow 12.3.0`, `httpx 0.28.1`, `uvicorn 0.54.0`; **missing** `pytest`, `fastapi`, `cv2`, `soundfile`, `torch`, `torchvision`, `timm`, `scipy`).
- **`python -m pytest -q`:** Failed — `No module named pytest`.
- **`python -m unittest discover -s tests -v`:** Discovered 15 tests: **3 passed**, **12 ERROR** (all 12 errors are `ModuleNotFoundError` during test import):
  - **Passed (3):** `test_database.DatabasePersistenceTests` (`test_analysis_case_and_report_are_saved_atomically`, `test_case_and_report_survive_database_reinitialization`, `test_report_update_preserves_nested_analyst_review`).
  - **Errored (12):**
    - `test_audio_detector`: `No module named 'soundfile'`
    - `test_chain_of_custody`, `test_exif_analyzer`: `No module named 'pytest'`
    - `test_reports`: `No module named 'fastapi'`
    - `test_face_analysis`, `test_forensics`, `test_image_comparison`, `test_report_evidence_route`, `test_scaffold`, `test_training_accuracy`, `test_video_detector`, `test_xception_detector`: `No module named 'cv2'`

---

## 6. `weights/` and `datasets/` Check

- **`weights/`:** Empty (only `.gitkeep`, 0 B). No `.pth` / `.pt` / `.safetensors` checkpoints present. `XCEPTION_CHECKPOINT` defaults to `weights/xception_deepfake.pth`.
- **`datasets/`:** Empty subdirectories (`faces/`, `fake/`, `real/`, `test/`, `train/`, `validation/`), each containing only `.gitkeep` (0 B). No manifests or loaders exist in `datasets/`; dataset split collection and manifest/provenance auditing currently live in `training/dataset_audit.py`.

---

## 7. Doc Conflicts (`docs/new/*.md` vs Repo Docs & Codebase)

`docs/new/` does **not** exist (`Test-Path docs/new` returned `False`). Instead, the root `PRD.md`, `Architecture.md`, `Rules.md`, `Phases.md`, `Design.md`, and `Memory.md` already contain the new project specification, while `README.md` and the codebase reflect the original DeepTrace AI prototype. Key conflicts:

| Topic | Root `PRD`/`Architecture`/`Rules`/`Design`/`Memory.md` | Existing Codebase & `README.md` |
|---|---|---|
| **Backbone** | `torchvision` EfficientNet-B4 (`efficientnet_b0` CPU fallback); `timm` is **forbidden** in `Rules.md` §3 | `timm:legacy_xception` in `app/services/xception_detector.py`, `models/xception_model.py`, `training/train_xception.py`, and `requirements-ml.txt` |
| **UI Stack** | `PRD.md` §8: Python-only, no `react/node`; `Architecture.md` §3: `src/api/static/index.html`; `Design.md`: single-page HTML | `README.md` & `package.json`: React 18 + Vite 5 dashboard in `src/App.jsx` (per `Phases.md` Global Preamble, React + FastAPI is kept) |
| **API Contract** | `Architecture.md` §5: `GET /health`, `POST /predict` | `app/api/routes.py`: `/api/health`, `/api/analyze`, `/api/compare-images`, `/api/cases`, `/api/reports/*` |
| **Folder Layout** | `Architecture.md` §3: `src/data/`, `src/preprocess/`, `src/features/`, `src/models/`, `src/explain/`, `src/api/` | Root modular folders (`datasets/`, `image/`, `video/`, `frequency/`, `fusion/`, `models/`, `training/`, `explainability/`, `inference/`, `api/`, `app/`) |
| **Audio / Multimodal** | `PRD.md` §8: Audio deepfakes out of scope | `README.md`, `app/api/routes.py`, `audio/`, `av_sync/`, `requirements.txt` (`soundfile`, `mutagen`) include audio |
| **Python & Pinned Libs** | `Rules.md` / `Architecture.md`: Python 3.10 + exact pins (`torch 2.2.2`, `facenet-pytorch 2.6.0`, `scikit-learn 1.4.2`, `pytest 8.1.1`) | `README.md`: Python 3.11+ (system has 3.14.8); `requirements-ml.txt` uses loose `>=` ranges and lacks `facenet-pytorch`, `scikit-learn`, `pytest` |

---

## 8. Gap List (Phase Mapping)

| Phase | Action | Target Folder(s) | Notes |
|---|---|---|---|
| **Data & Splits** | **Extend / Create-new** | `datasets/`, `training/` | Reuse `training/dataset_audit.py` conventions; create `datasets/ingest.py`, `datasets/splits.py`, `datasets/dummy.py`, `tests/test_leakage.py` for identity-disjoint 80/10/10 splits. |
| **Preprocess** | **Extend** | `video/`, `image/` | Extend `video/frame_extractor.py` and `image/face_detector.py` (currently Haar-cascade) with MTCNN 5-landmark alignment (299×299) and `data/faces/` caching. |
| **Baseline CNN** | **Reuse / Extend** | `models/`, `training/`, `app/services/` | Reuse `models/xception_model.py` & `training/train_xception.py` (or add `efficientnet_b4` if approved in Phase 0B); preserve `weights/` checkpoint contract. |
| **FFT Fusion** | **Extend** | `frequency/`, `models/` | Extend `frequency/fft.py` (`measure_frequency_spectrum` exists) with `fft_channel()` returning `(H, W)` float32 high-pass log-magnitude map + 4-ch model wrapper. |
| **Hybrid (BiLSTM + Attn)** | **Create-new / Extend** | `models/`, `fusion/` | Create `models/hybrid.py` (per-frame 4-ch backbone → 2-layer BiLSTM → learned temporal attention → logit); integrate with `fusion/` rather than duplicating `fusion/evidence_fusion.py`. |
| **Grad-CAM** | **Extend** | `explainability/`, `app/services/` | Extract/extend the existing bounded Grad-CAM in `app/services/xception_detector.py` into `explainability/gradcam.py` with custom hooks + top-attention frame overlays. |
| **API / UI** | **Extend** | `app/api/`, `inference/`, `services/`, `src/` | Keep existing FastAPI (`app/api/routes.py`) and React (`src/App.jsx`) intact; wire hybrid/FFT/Grad-CAM outputs into `inference/` and existing `/api/analyze` + UI evidence views. |
| **Cross-Dataset Eval** | **Extend** | `training/` | Replace stub `training/cross_dataset.py` & `training/evaluation.py` with real FF++ → Celeb-DF v2 / DFDC evaluation outputting `results/cross_dataset.csv`. |
