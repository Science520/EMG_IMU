#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -ne 2 ]; then
    printf '%s\n' 'Usage: bash reproduce_v2.sh /absolute/path/processed.zip /absolute/path/new-output' >&2
    exit 2
fi
bundle="$(realpath "$1")"
out="$(realpath -m "$2")"
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python_exe="${PYTHON:-python}"
mkdir -p "$out"
if compgen -G "$out/P[1-5]" >/dev/null; then
    printf 'Choose a fresh output directory: %s\n' "$out" >&2
    exit 2
fi
"$python_exe" -u reproduce_from_processed.py "$bundle" "$out" >"$out/run.log" 2>&1
"$python_exe" -u summarize_v2.py "$out" >"$out/summary.log" 2>&1
"$python_exe" -u verify_v2.py "$out" >"$out/verify.log" 2>&1
