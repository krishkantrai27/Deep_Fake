"""CLI utility to test any image for deepfake detection."""

import sys
from pathlib import Path

# Add project root to path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from app.services.forensics import analyze_media


def check_image(image_path: str):
    path = Path(image_path)
    if not path.is_file():
        print(f"\n[ERROR] File nahi mili: {image_path}")
        print("Kripya sahi image path enter karein.\n")
        return

    print(f"\n[Analyzing] {path.name} ...")
    res = analyze_media(str(path), path.name)

    fake_prob = res.get("deepfake_probability")
    real_prob = res.get("authenticity_probability")
    verdict = res.get("verdict", "Unknown")

    print("\n" + "=" * 55)
    print("           DEEPTRACE AI FORENSIC REPORT")
    print("=" * 55)
    print(f" File Name             : {path.name}")
    print(f" Verdict               : {verdict}")
    if fake_prob is not None:
        print(f" Deepfake Probability  : {fake_prob * 100:.2f}%")
        print(f" Real / Authentic Prob : {real_prob * 100:.2f}%")
    else:
        print(f" Deepfake Score        : Not computed ({res.get('decision_status')})")

    face = res.get("face_review") or {}
    print(f" Face Detection        : {face.get('status', 'N/A')} ({face.get('detected_face_count', 0)} face(s))")

    cam = res.get("explanation")
    if isinstance(cam, dict) and cam.get("status") == "generated":
        print(f" Heatmap (Grad-CAM++)  : Generated successfully")
    elif isinstance(cam, list) and len(cam) > 0:
        print(f" Heatmap (Grad-CAM++)  : {len(cam)} explanation items generated")
    print("=" * 55 + "\n")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("\nUsage:")
        print("  ./.venv/Scripts/python.exe predict.py <path_to_image>")
        print("\nExample:")
        print("  ./.venv/Scripts/python.exe predict.py demo/crops/crop_01.png\n")
    else:
        check_image(sys.argv[1])
