#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin="${PYTHON:-python}"
"$python_bin" -B setup_v13.py
"$python_bin" -B -m v13.machine plan --stage "${1:-pilot}"
"$python_bin" -B -m unittest -v v13.test_machine
"$python_bin" -B -u -m v13.machine run --stage "${1:-pilot}" --workers 12 --solver "${2:-../aacbo-solver}" --out "${3:-../aacbo-v13-result}"
