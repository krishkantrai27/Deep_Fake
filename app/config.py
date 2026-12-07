from pathlib import Path
import os

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
REPORT_DIR = DATA_DIR / "reports"
FACES_DIR = DATA_DIR / "faces"
MANIFESTS_DIR = DATA_DIR / "manifests"
SPLITS_DIR = BASE_DIR / "splits"
RESULTS_DIR = BASE_DIR / "results"
LOGS_DIR = BASE_DIR / "logs"
DEMO_DIR = BASE_DIR / "demo"
DATABASE_PATH = Path(
    os.getenv("DEEPTRACE_DATABASE_PATH", str(BASE_DIR / "data" / "deeptrace.sqlite3"))
).expanduser()
WEIGHTS_DIR = BASE_DIR / "weights"
PROPOSED_CHECKPOINT = Path(
    os.getenv("PROPOSED_CHECKPOINT", str(WEIGHTS_DIR / "hybrid.pth"))
).expanduser()
XCEPTION_CHECKPOINT = Path(
    os.getenv("XCEPTION_CHECKPOINT", str(PROPOSED_CHECKPOINT))
).expanduser()

# ML pipeline defaults (Phase 1)
SEED = int(os.getenv("DEEPTRACE_SEED", "42"))
IMAGE_SIZE = int(os.getenv("DEEPTRACE_IMAGE_SIZE", "299"))
NUM_FRAMES = int(os.getenv("DEEPTRACE_NUM_FRAMES", "16"))
NUM_FRAMES_CPU = int(os.getenv("DEEPTRACE_NUM_FRAMES_CPU", "4"))
DEVICE = os.getenv("DEEPTRACE_DEVICE", "cpu")
ALLOWED_EXTENSIONS = {
    "image": {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".tif", ".tiff"},
    "video": {".mp4", ".m4v", ".mov", ".avi", ".mkv", ".webm"},
    "audio": {".wav", ".mp3", ".flac", ".m4a", ".aac"},
}

def ensure_storage_dirs() -> None:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)


APP_TITLE = os.getenv("APP_TITLE", "DeepTrace AI")
APP_VERSION = os.getenv("APP_VERSION", "0.1.0")
CORS_ORIGINS = [origin.strip() for origin in os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if origin.strip()]
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(500 * 1024 * 1024)))
