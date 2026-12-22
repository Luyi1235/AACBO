#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py="${1:-python3.12}"
"$py" -B -m confirm12.start plan
"$py" -B -m unittest -v confirm12.test_run
"$py" -B -u -m confirm12.start run --solver "${2:-../aacbo-solver}" --out "${3:-../aacbo-v12-result}" --workers 12
