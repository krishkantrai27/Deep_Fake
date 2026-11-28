# Antigravity Phase Prompts v2 — for the cloned repo (DeepFake-main / "DeepTrace AI")

Repo facts seen in your screenshots (everything else = UNVERIFIED until Phase 0 audit):
- README: "research/workflow prototype, not a production detector"; most classifiers NOT configured; app WITHHOLDS verdict when no configured model.
- Stack seen: FastAPI + React (package.json, vite.config.js, index.html), requirements.txt + requirements-ml.txt.
- Folders: api, app, audio, av_sync, core, database, datasets, explainability, forensics, frequency, fusion, image, inference, maps, models, public, services, src, tasks, tests, training, utils, video, websocket, weights.
- Existing docs: Architecture.md, Design.md, Memory.md, Phases.md, PRD.md, Rules.md (repo's own).

Strategy: DON'T rebuild. Audit → align docs → fill the real ML core (image/video/frequency/models/training/explainability/inference) → connect to existing API + React dashboard. Keep the "no model = no verdict" behaviour.

Setup once:
1. Copy my 6 docs into `docs/new/` (do NOT overwrite the repo's own).
2. Paste Global Preamble into Antigravity Rules.
3. One phase = one new chat.

---
## GLOBAL PREAMBLE
```
You are a senior ML engineer working INSIDE an existing repo (DeepFake-main, "DeepTrace AI"). Python for all ML/core. The existing React dashboard + FastAPI stays; do not rewrite it.
Before any work read: REPO_AUDIT.md (if present), PRD.md, Architecture.md, Rules.md, Phases.md, Memory.md.
Rules:
- Do ONLY the phase I give. Extend existing code; never delete/rename existing files or folders without asking. Reuse existing folders (image/, video/, frequency/, models/, training/, explainability/, inference/, datasets/, tests/, api/) — if unsure which folder owns something, say "unverified" and ask.
- Never invent files, functions, APIs or repo internals. Check by opening the file first. If unsure → "unverified" + verification step.
- No new dependency without my approval (state name, version, reason). Check requirements.txt / requirements-ml.txt first.
- Out of scope, do not touch: audio/, av_sync/, websocket/, maps/, database/ (unless a phase says so).
- Preserve the behaviour: no configured model/checkpoint => the app withholds a verdict (never fake a result).
- Every train/eval command needs CPU small-subset fallback (--subset N --epochs 1 --device cpu).
- Never write accuracy/AUC/F1/EER anywhere unless produced by a real run; save logs in logs/ and results in results/.
- Finish: run tests, APPEND to Memory.md (Done / Decisions / Open issues / File map / Drift), then STOP and report.
```

---
## PHASE 0 — Repo audit (read-only, no code changes)
```
PHASE 0 (audit only, change NO source code):
1. Print the real tree (2 levels) and list entry points (main.py, scaffold.py, launch-project.ps1, dependencies.py, config.py, package.json scripts).
2. For EACH folder (image, video, frequency, fusion, models, training, explainability, inference, datasets, forensics, services, api, app, core, tests, weights, tasks, utils): state in 1–2 lines what is IMPLEMENTED (real logic), STUB/EMPTY, or UNRELATED. Open files before judging.
3. Read requirements.txt and requirements-ml.txt: list libs + versions; note whether torch, torchvision, timm/xception lib, facenet-pytorch/MTCNN, opencv, captum, scikit-learn are present.
4. List existing API endpoints (read api/ and main.py) and the dashboard pages that call them.
5. Run the existing tests (find the test runner first) and report pass/fail honestly with errors.
6. Check weights/ for checkpoints (names, sizes) and datasets/ for manifests/loaders.
7. Compare repo's own PRD/Architecture/Rules/Phases/Design/Memory.md with docs/new/*.md: list conflicts (e.g., Xception vs EfficientNet-B4, React vs Python-only, Flask vs FastAPI, audio/multimodal scope).
Output: REPO_AUDIT.md (tables) + "Gap list" mapping each of my phases (data, preprocess, baseline, FFT, hybrid, Grad-CAM, API/UI, cross-dataset) to: reuse / extend / create-new + target folder.
Do not fix anything. Stop for my review.
```

## PHASE 0B — Reconcile docs (no code)
```
PHASE 0B: Using REPO_AUDIT.md and my decisions below, produce MERGED PRD.md, Architecture.md, Rules.md, Phases.md, Design.md (keep the repo's existing content that is still true; mark removed/changed lines in a CHANGELOG_DOCS.md). Do not touch Memory.md history, only append.
My decisions: scope = image + short-video FACE deepfake detection (audio/av_sync/websocket = out of scope, kept untouched). Core ML = Python. Existing React dashboard + FastAPI are kept as the UI layer. Novelty hooks (exactly 3): spatial+FFT fusion, Grad-CAM explainability, cross-dataset generalization — each with measurable acceptance + demo artifact. Identity-disjoint splits mandatory. Backbone: <decide from audit: keep Xception if already in requirements-ml.txt, else EfficientNet-B4 via torchvision>. Models output logits. Pinned versions must match requirements-ml.txt unless I approve.
Map every phase to REAL existing folders from the audit. Stop for approval; docs freeze after I say "frozen".
```

---
## PHASE 1 — Environment + smoke (existing structure)
```
PHASE 1: Make the existing project runnable and testable without changing features.
- Pin/verify requirements-ml.txt per Rules.md (ask before changing any version). Ensure `pip install -r requirements-ml.txt` works in a fresh venv.
- Add tests/test_smoke_ml.py: import torch, cv2, MTCNN lib, fastapi; tensor op on CPU; config loads.
- Add/extend config.py with ML settings (seed, image_size, T, device, paths) without breaking existing settings.
- Add utils/seed.py (set_seed).
Commands: python -m venv .venv; pip install -r requirements-ml.txt; pytest -q
Accept: new smoke test passes; previously passing tests still pass (compare with REPO_AUDIT.md). Update Memory.md.
```

## PHASE 2 — Data + identity-disjoint splits (datasets/, training/)
```
PHASE 2: In datasets/ (reuse existing loaders if the audit found them) add manifest ingestion + identity-disjoint splitting.
- Configurable manifest paths; I place data myself; download nothing.
- 80/10/10 split by identity/source-video-ID; for FF++ a fake goes to the same split as BOTH its source and target identities. Seeded; write splits/*.csv.
- Tiny synthetic dummy dataset generator (tests only, labelled as dummy).
Files (adapt names to existing conventions): datasets/ingest.py, datasets/splits.py, datasets/dummy.py, tests/test_leakage.py
Tests: zero identity overlap across train/val/test, class-ratio report, determinism with seed.
Accept: leakage test passes on dummy AND on my real manifest. Update Memory.md.
```

## PHASE 3 — Frame sampling + face alignment (video/, image/)
```
PHASE 3: Reuse existing video/ and image/ code if present (check audit; extend, don't duplicate). Implement/complete: uniform keyframe sampling; MTCNN detect; largest face; 5-landmark similarity align -> 299x299; cache crops to data/faces/.
Handle: no face, multiple faces, corrupt/unsupported video -> log WARNING + skip, never crash.
Tests: dummy images, 2-video smoke. CLI: python -m video.preprocess --subset 20 --device cpu (use the existing module naming style).
Accept: >=95% of sample videos give crops; failures logged. Save 8 sample crops to demo/crops/. Update Memory.md.
```

## PHASE 4 — Baseline spatial CNN (models/, training/)
```
PHASE 4: Baseline frame-level RGB model in models/, train/eval in training/. Reuse the existing Xception loader if the audit found one; do not break existing inference that loads weights/.
Training: AdamW lr1e-4 wd1e-5, cosine, weighted BCEWithLogitsLoss (model returns logits), aug: flip, blur, JPEG QF60-95, brightness/contrast.
Metrics (training/metrics.py): acc, precision, recall, F1, AUC, EER, per-manipulation recall -> results/baseline.json + ROC png.
Fallback: --subset 200 --epochs 1 --device cpu.
Accept: end-to-end run on subset; metrics file written; checkpoint saved to weights/ with a sidecar JSON (dataset, seed, date, metrics). Update Memory.md.
```

## PHASE 5 — Novelty #1: FFT fusion (frequency/)
```
PHASE 5: In frequency/ (reuse what exists) implement fft_channel(): gray -> fft2 -> fftshift -> log1p|F| -> high-pass radial mask -> min-max (float32, HxW). Build 4-ch model: copy pretrained conv1 weights to RGB, 4th channel = mean of RGB weights.
Tests: shape/range/no-NaN, 4-ch forward shape, ablation RGB vs RGB+FFT with same seed + split -> results/ablation_fft.json (report real numbers, good or bad).
Demo: demo/spectrum/ real-vs-fake spectrum image. Update Memory.md.
```

## PHASE 6 — Temporal BiLSTM + attention (models/, fusion/)
```
PHASE 6: models/hybrid.py: per-frame 4-ch backbone -> (B,T,D) -> 2-layer BiLSTM (256/dir) -> learned temporal attention pooling -> Dropout 0.4 -> Linear -> logit. T=16 (T=4 on CPU). Sequence dataset returns (T,4,H,W). If fusion/ already has fusion logic, check it first and integrate rather than duplicate.
Tests: output (B,1); attention weights sum to 1; 8-sample overfit (loss drops).
Accept: CPU-subset training runs; results/hybrid.json saved with real metrics. Update Memory.md.
```

## PHASE 7 — Novelty #2: Grad-CAM (explainability/)
```
PHASE 7: Check explainability/ and the existing "bounded Grad-CAM" from the README first. Extend it (custom hooks; Captum only if already in requirements) to: per-frame heatmap on the last conv block, bilinear upsample, Jet overlay, plus top-attention frames from the temporal attention.
Tests: shape == input, range [0,1], non-constant, map changes when weights randomized.
Accept: overlays for 5 real + 5 fake in demo/gradcam/. Update Memory.md.
```

## PHASE 8 — Connect to existing API + React dashboard (api/, inference/, services/, public/)
```
PHASE 8: Do NOT rewrite the app. Wire the trained model into the existing inference path: inference/ loads checkpoint from weights/ (+ sidecar JSON); if checkpoint missing or untrusted => keep the existing "verdict withheld" behaviour.
Extend the existing predict/analysis endpoint (find it in api/) to return: label, prob_fake, frames_used, heatmap_urls, model_id (from sidecar). Validate type (jpg/png/webp/mp4/avi/mov) + size; errors 400/413/422.
Dashboard: add a result panel (verdict, probability, Grad-CAM gallery) following Design.md, inside the existing React app.
Tests: API contract tests (valid, bad type, no-face, oversize, no-checkpoint => withheld). Screenshot -> demo/ui/.
Accept: contract tests pass; UI shows real output for one sample. Update Memory.md.
```

## PHASE 9 — Novelty #3: Cross-dataset generalization (training/)
```
PHASE 9: training/eval_cross.py: train on FF++ only -> test on Celeb-DF v2, DFDC subset, FF++ c40 (no target-domain training). Compare baseline vs fusion vs hybrid. Optional: reliability diagram + ECE.
Output results/cross_dataset.csv + bar chart. Test: assert no target-dataset ids in train split.
Accept: real-run table + short honest failure analysis. Update Memory.md.
```

## PHASE 10 — Hardening + reproducibility + report alignment
```
PHASE 10: Update README (keep the existing honest "limitations" section; add real results). scripts/run_all (or Makefile), seed-reproducibility test, full test run (backend + any frontend tests that exist), results/summary.md from results/*.json, Memory.md vs code drift audit.
Also output REPORT_FIXES.md: every claim in my B.Tech report (96.4% acc, 0.987 AUC, Xception vs EfficientNet, sigmoid/mean-pool appendix code, Flask/React) that disagrees with real code/results.
Accept: fresh-clone setup works; tests green; drift list empty or explained. Update Memory.md.
```
