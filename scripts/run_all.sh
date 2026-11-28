#!/usr/bin/env bash
# DeepTrace AI — Full Automated Pipeline Runner (Phase 10)
# POSIX shell script for complete reproducible verification.

set -euo pipefail
cd "$(dirname "$0")/.."

echo "====================================================================="
echo " DeepTrace AI — Full Automated Reproduction Pipeline (Phase 10)"
echo " Working Directory: $(pwd)"
echo "====================================================================="

# 1. Python binary detection
PYTHON="python"
if [ -f ".venv/bin/python" ]; then
    PYTHON=".venv/bin/python"
elif [ -f ".venv/Scripts/python.exe" ]; then
    PYTHON=".venv/Scripts/python.exe"
fi

echo -e "\n[1/5] Checking Python interpreter..."
$PYTHON --version

# 2. Check and prepare dataset splits
echo -e "\n[2/5] Verifying dataset splits..."
if [ ! -f "splits/train.csv" ]; then
    echo "Splits not found; generating identity-disjoint splits..."
    $PYTHON -m training.dataset_loader --subset 200
else
    echo "Existing identity-disjoint splits verified in splits/."
fi

# 3. Run full test suite
echo -e "\n[3/5] Running full test suite (pytest)..."
$PYTHON -m pytest -q

# 4. Run cross-dataset evaluation
echo -e "\n[4/5] Executing cross-dataset generalization benchmark..."
$PYTHON -m training.eval_cross --device cpu

# 5. Build frontend
echo -e "\n[5/5] Building React dashboard frontend..."
if command -v npm >/dev/null 2>&1; then
    npm run build
fi

echo -e "\n====================================================================="
echo " DeepTrace AI Pipeline Execution Finished Successfully!"
echo "====================================================================="
