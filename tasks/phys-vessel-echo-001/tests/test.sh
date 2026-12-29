#!/usr/bin/env bash
set -euo pipefail

here="$(cd -- "$(dirname -- "$0")" && pwd)"
workspace="${VLE_WORKSPACE_DIR:-/workspace}"
logs="${VLE_LOG_DIR:-/logs/verifier}"
mkdir -p "$logs"
exec "${VLE_PYTHON:-python3}" -I "$here/evaluate.py" \
    "$workspace/answer.json" "$here/gt.json" \
    "$logs/reward.txt" "$logs/report.json"
