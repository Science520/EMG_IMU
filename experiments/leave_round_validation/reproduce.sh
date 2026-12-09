#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python_exe="${PYTHON:-python}"
out="${1:-output-v1-recomputed}"
mkdir -p "$out"
"$python_exe" -u baselines.py rebuild "$out/baseline" >"$out/baselines.log" 2>&1
"$python_exe" -u run.py "$out" P1 >"$out/pilot.log" 2>&1
"$python_exe" -u run.py "$out" P2 P3 P4 P5 >"$out/group.log" 2>&1
"$python_exe" -u summarize.py "$out" >"$out/summary.log" 2>&1
