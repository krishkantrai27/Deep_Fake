# Rules.md — Hard boundaries for the AI (PENDING APPROVAL → FROZEN after "frozen")

## 1. Workflow
1. Read `REPO_AUDIT.md`, `PRD.md`, `Architecture.md`, `Rules.md`, `Phases.md`, `Memory.md` before every task.
2. Do ONLY the phase the user names. No extra features, no "while I'm here" refactors.
3. Extend existing code in existing folders (`image/`, `video/`, `frequency/`, `fusion/`, `models/`, `training/`, `explainability/`, `inference/`, `datasets/`, `tests/`, `app/`, `src/`). Never delete/rename existing files or folders without asking.
4. Finish every phase by running its tests, then APPEND to `Memory.md`. Then stop and report.
5. Never edit `PRD.md` / `Architecture.md` / `Rules.md` / `Phases.md` / `Design.md` without the user's explicit approval once frozen.

## 2. Anti-hallucination
- Never invent files, functions, APIs, or repo internals. Check by opening the file first. If unknown → write "unverified" and add a verification step.
- Never write metrics (accuracy/AUC/F1/EER…) that were not produced by a real run in this repo. Each number in `results/` must be reproducible from `logs/`.
- If a command/test fails, show the real error. Do not fake or mock results to make tests pass (dummy-data fixtures are OK only inside tests and must be labeled).
- Cite the context doc a decision comes from (e.g., "per Architecture §2").

## 3. Libraries
- **Allowed:** Pinned/declared packages in `requirements.txt`, `requirements-ml.txt`, `package.json`, and Python stdlib (includes `torch`, `torchvision`, `timm`, `scipy`, `opencv-python-headless`, `fastapi`, `uvicorn`, `httpx`, `pillow`, `numpy`, `soundfile`, `mutagen`, `python-dotenv`, `python-multipart`).
- **Forbidden without written approval:** `captum`, `tensorflow`, `keras`, `dlib`, `mediapipe`, `onnx*`, `tensorrt`, `flask`, `django`, and any library not in `requirements.txt` / `requirements-ml.txt`.
- **Dependency-approval rule:** To add a new dependency (including `pytest`, `facenet-pytorch`, `scikit-learn`, `matplotlib`, `pandas`), stop, state name + version + reason + alternatives, and wait for the user's "approved".

## 4. Code standards
- Python `3.11+` (`3.12` recommended per `README.md`; verify compatibility on system Python before Phase 1), type hints, docstrings on public functions, no wildcard imports.
- Config via `config.py` / `app/config.py` (no magic numbers in scripts). Fixed seeds via `utils/seed.py` (`set_seed`).
- Models return **logits**. Sigmoid only at inference.
- Every train/eval CLI supports `--subset N --epochs E --device {cpu,cuda}`.
- No data downloads, no network calls in code, no secrets in repo. `data/` and `weights/` are git-ignored.
- Preserve "no configured/validated checkpoint ⇒ verdict withheld" behavior.

## 5. Error-handling policy
- Preprocessing: no face / corrupt video → log WARNING with filename, skip, continue; never crash a batch.
- API: validate type/size first; return defined HTTP status codes (`400`, `413`, `415`, `422`, `503`); never expose stack traces to clients.
- Fail fast on config errors (missing paths, bad split files) with a clear message.
- No bare `except:`; catch specific exceptions and log them.

## 6. Testing
- `pytest` for every phase; leakage test (`tests/test_leakage.py`) is mandatory and must stay green.
- Tests must run on CPU in < 2 min without real datasets (use `datasets/dummy.py`).
- Previously passing tests (`test_database.py` and others once env is installed) must remain green.

## 7. Memory.md & Scope
- Append-only after each phase: Done / Decisions / Open issues / File map / Commands / Metrics / DRIFT.
- Out of scope, do not touch: `audio/`, `av_sync/`, `websocket/`, `maps/`, `database/` (unless a phase explicitly says so).

## 8. May / May not
- MAY: create/edit files listed in the current phase, run tests, run phase commands.
- MAY NOT: change pinned versions without approval, skip tests, expand scope, delete user data, run training on the full dataset unless told, claim results not obtained.
