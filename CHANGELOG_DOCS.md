# CHANGELOG_DOCS.md — Phase 0B Documentation Reconciliation

Reconciled `PRD.md`, `Architecture.md`, `Rules.md`, `Phases.md`, and `Design.md` against `REPO_AUDIT.md` and user decisions.

## Summary of Changes
| Document | What Changed / Removed | Reason |
|---|---|---|
| `PRD.md` | Replaced "Python-only... no react/node" and "simple HTML upload page" with keeping existing React 18 + Vite 5 (`src/`) + FastAPI (`app/`). Explicitly listed `audio/`, `av_sync/`, `websocket/`, `maps/`, `database/` as out-of-scope untouched folders. Added "no checkpoint ⇒ verdict withheld" requirement. | User decision + `REPO_AUDIT.md` §2, §4, §7 |
| `Architecture.md` | Switched backbone from `torchvision EfficientNet-B4` to **Xception (`timm:legacy_xception`)** (2048-d features). Mapped folder structure to real root folders (`app/`, `datasets/`, `image/`, `video/`, `frequency/`, `fusion/`, `models/`, `training/`, `explainability/`, `inference/`, `forensics/`, `services/`, `api/`, `core/`, `utils/`, `src/`, `tests/`, `weights/`) instead of `src/data/`, `src/api/static/`, etc. Aligned tech stack with `requirements.txt` & `requirements-ml.txt` and API contract with `/api/*`. | `timm` + Xception already in `requirements-ml.txt`, `models/xception_model.py`, `training/train_xception.py`, `app/services/xception_detector.py` |
| `Rules.md` | Removed `timm` from forbidden libraries (allowed via `requirements-ml.txt`). Removed `react/node` from forbidden list (kept as existing UI). Updated `src/data/dummy.py` → `datasets/dummy.py`. Updated Python 3.10 pin note to Python `3.11+` (`3.12` recommended). Flagged `pytest`, `facenet-pytorch`, `scikit-learn`, `matplotlib`, `pandas` as pending user approval. | `REPO_AUDIT.md` §3, §5, §7 |
| `Design.md` | Scoped layout to a Result & Evidence panel inside the existing React dashboard (`src/App.jsx`, `src/styles.css`) and added `WITHHELD` state. | Keep existing React + Vite UI |
| `Phases.md` | Mapped every phase (1–10) to real existing folders from `REPO_AUDIT.md` and aligned with Xception + React/FastAPI decisions. | `REPO_AUDIT.md` §2, §8 |

---

## Requirements Check to Run & Test the Project
1. **Runtime & Python version:** System currently has Python `3.14.8` with only base packages (`numpy`, `pandas`, `pillow`, `httpx`, `uvicorn`) — **no `.venv` or `.backend-venv` exists**, and `cv2`, `fastapi`, `torch`, `torchvision`, `timm`, `scipy`, `soundfile`, `pytest` are not installed. `README.md` recommends **Python 3.12** (`3.11+`); Python `3.14.8` may lack prebuilt wheels for `torch` / `facenet-pytorch`.
2. **Existing `requirements.txt` & `requirements-ml.txt`:** Cover FastAPI, Uvicorn, Pillow, NumPy, OpenCV, SoundFile, Mutagen, httpx, PyTorch, Torchvision, timm, SciPy.
3. **Missing packages needed (Pending User Approval):**
   - `pytest>=8.0,<9` — required to run `tests/` (currently `test_chain_of_custody.py` and `test_exif_analyzer.py` fail on `import pytest`).
   - `facenet-pytorch==2.6.0` (or compatible) — required in **Phase 3** for MTCNN 5-landmark face alignment (note: check `pillow`/`torch` version constraints before installing).
   - `scikit-learn>=1.4,<2` — needed in **Phase 4+** for ROC/AUC/metrics.
   - `matplotlib>=3.8,<4` — needed in **Phase 4/5/9** for ROC, spectrum, and cross-dataset charts.
   - `pandas>=2.2,<3` — needed in **Phase 2/9** for `splits/*.csv` and `results/cross_dataset.csv`.
4. **Frontend:** `package.json` + `package-lock.json` present (`npm ci` / `npm run dev` on port `5173`).
