import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.forensics import analyze_media

res = analyze_media('demo/crops/crop_01.png', 'crop_01.png')

print("=" * 45)
print(f"Verdict: {res['verdict']}")
print(f"Deepfake Probability: {res['deepfake_probability'] * 100:.2f}%")
print(f"Authenticity (Real) Probability: {res['authenticity_probability'] * 100:.2f}%")
print(f"Status: {res['decision_status']}")
print("=" * 45)
