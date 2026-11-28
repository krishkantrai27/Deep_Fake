# Phases.md — Execution Roadmap (PENDING APPROVAL → FROZEN after "frozen")

## GLOBAL PREAMBLE
```text
You are a senior ML engineer working INSIDE an existing repo (DeepFake-main, "DeepTrace AI"). Python for all ML/core. The existing React dashboard (src/) + FastAPI (app/) stays; do not rewrite it.
Before any work read: REPO_AUDIT.md, PRD.md, Architecture.md, Rules.md, Phases.md, Memory.md.
Rules:
- Do ONLY the phase I give. Extend existing code; never delete/rename existing files or folders without asking. Reuse existing folders (image/, video/, frequency/, fusion/, models/, training/, explainability/, inference/, datasets/, tests/, app/, api/).
- Never invent files, functions, APIs or repo internals. Check by opening the file first. If unsure → "unverified" + verification step.
- No new dependency without my approval (state name, version, reason). Check requirements.txt / requirements-ml.txt first.
- Out of scope, do not touch: audio/, av_sync/, websocket/, maps/, database/ (unless a phase says so).
- Preserve the behaviour: no configured/validated model checkpoint => the app withholds a verdict (never fake a result).
- Every train/eval command needs CPU small-subset fallback (--subset N --epochs 1 --device cpu).
- Never write accuracy/AUC/F1/EER anywhere unless produced by a real run; save logs in logs/ and results in results/.
- Finish: run tests, APPEND to Memory.md (Done / Decisions / Open issues / File map / DRIFT), then STOP and report.
```

---

## PHASE 0 — Repo audit (DONE)
Completed in [REPO_AUDIT.md](REPO_AUDIT.md).

## PHASE 0B — Reconcile docs (CURRENT)
Reconciled `PRD.md`, `Architecture.md`, `Rules.md`, `Phases.md`, `Design.md` with `REPO_AUDIT.md` and user decisions; recorded changes in `CHANGELOG_DOCS.md`; appended to `Memory.md`.

---

## PHASE 1 — Environment + smoke (`config.py`, `utils/`, `tests/`)
- Verify Python version compatibility and install `requirements-ml.txt` in a clean `.venv` (ask user approval first for adding `pytest` and any missing Phase 1+ packages).
- Add `tests/test_smoke_ml.py`: import `torch`, `torchvision`, `timm`, `cv2`, `fastapi`; tensor op on CPU; config loads.
- Extend `config.py` / `app/config.py` with ML settings (`SEED`, `IMAGE_SIZE`, `NUM_FRAMES`, `DEVICE`, `FACES_DIR`, `SPLITS_DIR`, `RESULTS_DIR`, `LOGS_DIR`) without breaking existing settings.
- Add `utils/seed.py` (`set_seed`).
- **Accept:** `tests/test_smoke_ml.py` passes; previously passing tests (`test_database.py` and existing suite) pass. Append to `Memory.md`.

## PHASE 2 — Data + identity-disjoint splits (`datasets/`, `training/`, `tests/`)
- Reuse `training/dataset_audit.py` conventions; add `datasets/ingest.py`, `datasets/splits.py`, `datasets/dummy.py`, `tests/test_leakage.py`.
- Configurable manifest paths; user places data manually; download nothing.
- 80/10/10 split by identity/source-video-ID; for FF++, a fake goes to the same split as BOTH its source and target identities. Seeded; write `splits/*.csv`.
- **Accept:** Leakage test passes on dummy AND real manifest; zero identity overlap; deterministic with seed. Append to `Memory.md`.

## PHASE 3 — Frame sampling + face alignment (`video/`, `image/`, `tests/`)
- Extend `video/frame_extractor.py` and `image/face_detector.py` (currently Haar-cascade) with uniform keyframe sampling, MTCNN detect (requires `facenet-pytorch` approval), largest face, 5-landmark similarity align → `299×299`, cache crops to `data/faces/`.
- Handle no face, multiple faces, corrupt/unsupported video → log WARNING + skip, never crash.
- CLI: `python -m video.preprocess --subset 20 --device cpu`.
- **Accept:** ≥95% of sample videos give crops; failures logged; save 8 sample crops to `demo/crops/`. Append to `Memory.md`.

## PHASE 4 — Baseline spatial CNN (`models/`, `training/`, `weights/`, `tests/`)
- Reuse `models/xception_model.py` (`timm:legacy_xception`) & `training/train_xception.py`; preserve `weights/` checkpoint + sidecar JSON contract.
- Training: AdamW `lr=1e-4`, `wd=1e-5`, cosine schedule, weighted `BCEWithLogitsLoss` (model returns logits); aug: flip, blur, JPEG QF 60–95, brightness/contrast.
- Metrics (`training/metrics.py`): acc, precision, recall, F1, AUC, EER, per-manipulation recall → `results/baseline.json` + ROC PNG.
- Fallback: `--subset 200 --epochs 1 --device cpu`.
- **Accept:** End-to-end subset run writes `results/baseline.json` and checkpoint + sidecar JSON in `weights/`. Append to `Memory.md`.

## PHASE 5 — Novelty #1: FFT fusion (`frequency/`, `models/`, `training/`, `tests/`)
- Extend `frequency/fft.py` (`measure_frequency_spectrum` exists) with `fft_channel()`: `gray → fft2 → fftshift → log1p|F| → high-pass radial mask → min-max` (`float32`, `H×W`).
- Build 4-ch Xception model in `models/`: copy pretrained `conv1` weights to RGB, 4th channel = mean of RGB weights.
- **Accept:** Shape/range/no-NaN tests pass; 4-ch forward shape test passes; ablation RGB vs RGB+FFT (same seed + split) → `results/ablation_fft.json`; real-vs-fake spectrum image in `demo/spectrum/`. Append to `Memory.md`.

## PHASE 6 — Temporal BiLSTM + attention (`models/`, `fusion/`, `training/`, `tests/`)
- `models/hybrid.py`: per-frame 4-ch Xception backbone → `(B, T, D)` → 2-layer BiLSTM (`256`/dir) → learned temporal attention pooling → Dropout `0.4` → Linear → logit (`T=16`, `T=4` on CPU). Sequence dataset returns `(T, 4, H, W)`.
- Check `fusion/evidence_fusion.py` and integrate rather than duplicate.
- **Accept:** Output `(B, 1)`, attention weights sum to 1, 8-sample overfit loss drops, CPU-subset training saves `results/hybrid.json`. Append to `Memory.md`.

## PHASE 7 — Novelty #2: Grad-CAM (`explainability/`, `app/services/`, `tests/`)
- Check and extract/extend the existing bounded Grad-CAM in `app/services/xception_detector.py` into `explainability/gradcam.py`: custom hooks on last conv block, bilinear upsample, Jet overlay, plus top-attention frames from temporal attention.
- **Accept:** Shape == input, range `[0, 1]`, non-constant, sanity check (random weights ⇒ different map); 5 real + 5 fake overlays in `demo/gradcam/`. Append to `Memory.md`.

## PHASE 8 — Connect to existing API + React dashboard (`app/api/`, `inference/`, `services/`, `src/`, `tests/`)
- Wire trained checkpoint + sidecar JSON via `inference/` into `app/api/routes.py` (`POST /api/analyze`); preserve "no checkpoint / untrusted ⇒ verdict withheld".
- Return `label`, `prob_fake`, `frames_used`, `heatmap_urls`, `model_id`; validate type (`jpg/png/webp/mp4/avi/mov`) + size; errors `400`/`413`/`415`/`422`.
- Add result & Grad-CAM gallery panel in `src/App.jsx` following `Design.md`.
- **Accept:** API contract tests pass; UI screenshot saved to `demo/ui/`. Append to `Memory.md`.

## PHASE 9 — Novelty #3: Cross-dataset generalization (`training/`, `tests/`)
- `training/cross_dataset.py` (or `training/eval_cross.py`): train on FF++ only → test on Celeb-DF v2, DFDC subset, FF++ c40 (no target-domain training). Compare baseline vs fusion vs hybrid.
- **Accept:** `results/cross_dataset.csv` + bar chart from real runs; test asserts zero target-dataset IDs in train split; honest failure analysis. Append to `Memory.md`.

## PHASE 10 — Hardening + reproducibility + report alignment
- Update `README.md` (keep limitations, add real results); add `scripts/run_all.ps1` / `Makefile`, seed-reproducibility test, full `pytest` run, `results/summary.md`, `Memory.md` drift audit, and `REPORT_FIXES.md`.
- **Accept:** Fresh-clone setup works; all tests green; drift list empty or explained. Append to `Memory.md`.
