#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
python -B score_complexes.py
python -B summarize.py
python -B family_sensitivity.py
