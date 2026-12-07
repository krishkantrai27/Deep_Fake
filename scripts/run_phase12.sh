#!/usr/bin/env bash
set -euo pipefail

SMALL_MODE=0
EPOCHS=25
DATASET_TARGET="ffpp"

while [ "$#" -gt 0 ]; do
  case "$1" in
    --small)
      SMALL_MODE=1
      shift
      ;;
    --epochs)
      EPOCHS="$2"
      shift 2
      ;;
    --dataset)
      DATASET_TARGET="$2"
      shift 2
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

if command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="python3"
elif command -v python >/dev/null 2>&1; then
  PYTHON_BIN="python"
else
  echo "Python executable not found on PATH." >&2
  exit 1
fi

export FFPP_ROOT="${FFPP_ROOT:-}"
export CELEBDF_ROOT="${CELEBDF_ROOT:-}"
export DFDC_ROOT="${DFDC_ROOT:-}"
REQ_DEVICE="${DEVICE:-}"

RESOLVED_DEVICE="$("$PYTHON_BIN" -c '
import os, sys, torch
req = os.environ.get("DEVICE", "").strip().lower()
has_cuda = torch.cuda.is_available()
if req == "cuda":
    if not has_cuda:
        sys.stderr.write("ERROR: DEVICE=cuda was requested, but torch.cuda.is_available() is False." + chr(10))
        sys.exit(1)
    print("cuda")
elif req == "cpu":
    print("cpu")
elif req == "":
    print("cuda" if has_cuda else "cpu")
else:
    sys.stderr.write(f"ERROR: Unsupported DEVICE={req!r}; expected cuda or cpu." + chr(10))
    sys.exit(1)
')"
export DEVICE="$RESOLVED_DEVICE"

if [ "$DATASET_TARGET" = "ffpp" ] && { [ -z "$FFPP_ROOT" ] || [ ! -d "$FFPP_ROOT" ]; }; then
  echo "ERROR: FFPP_ROOT is unset or not an existing directory: '$FFPP_ROOT'" >&2
  exit 1
fi
if [ "$DATASET_TARGET" = "celebdf" ] && { [ -z "$CELEBDF_ROOT" ] || [ ! -d "$CELEBDF_ROOT" ]; }; then
  echo "ERROR: CELEBDF_ROOT is unset or not an existing directory: '$CELEBDF_ROOT'" >&2
  exit 1
fi
if [ "$DATASET_TARGET" = "dfdc" ] && { [ -z "$DFDC_ROOT" ] || [ ! -d "$DFDC_ROOT" ]; }; then
  echo "ERROR: DFDC_ROOT is unset or not an existing directory: '$DFDC_ROOT'" >&2
  exit 1
fi

MANIFEST_CAP_ARGS=()
SPLIT_SMALL_ARGS=()
BASELINE_SMALL_ARGS=()
if [ "$SMALL_MODE" -eq 1 ]; then
  MANIFEST_CAP_ARGS=(--max-videos-per-class 250)
  SPLIT_SMALL_ARGS=(--small)
  BASELINE_SMALL_ARGS=(--small)
fi

mkdir -p data/manifests data/cache splits results/data_sanity weights

VIDEO_MANIFEST="data/manifests/${DATASET_TARGET}_manifest.csv"
CACHED_MANIFEST="data/manifests/${DATASET_TARGET}_cached.csv"

"$PYTHON_BIN" -m datasets.build_manifest --dataset "$DATASET_TARGET" --output "$VIDEO_MANIFEST" "${MANIFEST_CAP_ARGS[@]}"

if [ -n "$CELEBDF_ROOT" ] && [ -d "$CELEBDF_ROOT" ] && [ "$DATASET_TARGET" != "celebdf" ]; then
  "$PYTHON_BIN" -m datasets.build_manifest --dataset celebdf --output "data/manifests/celebdf_v2_manifest.csv" "${MANIFEST_CAP_ARGS[@]}"
fi
if [ -n "$DFDC_ROOT" ] && [ -d "$DFDC_ROOT" ] && [ "$DATASET_TARGET" != "dfdc" ]; then
  "$PYTHON_BIN" -m datasets.build_manifest --dataset dfdc --output "data/manifests/dfdc_manifest.csv" "${MANIFEST_CAP_ARGS[@]}"
fi

"$PYTHON_BIN" -m video.preprocess --manifest "$VIDEO_MANIFEST" --cache-root "data/cache" --output-manifest "$CACHED_MANIFEST" --device "$RESOLVED_DEVICE"

"$PYTHON_BIN" -m datasets.splits --manifest "$CACHED_MANIFEST" --dataset "$DATASET_TARGET" --data-root "$REPO_ROOT" --out-dir "splits" --seed 42 "${SPLIT_SMALL_ARGS[@]}"

"$PYTHON_BIN" scripts/data_sanity.py --splits-dir "splits" --output-dir "results/data_sanity" --data-root "$REPO_ROOT" --seed 42

"$PYTHON_BIN" -m training.overfit_test --train-csv "splits/train.csv" --data-root "$REPO_ROOT" --device "$RESOLVED_DEVICE" --pretrained --output "results/overfit_test.json"

"$PYTHON_BIN" -m training.real_baseline --splits-dir "splits" --data-root "$REPO_ROOT" --weights-dir "weights" --results-dir "results" --device "$RESOLVED_DEVICE" --epochs "$EPOCHS" --seed 42 --overfit-passed "${BASELINE_SMALL_ARGS[@]}"
