#!/usr/bin/env bash
set -euo pipefail
# A known-answer replay checks the package and grader only.
cat > "${VLE_WORKSPACE_DIR:-/workspace}/answer.json" <<'ANSWER'
{"text": "Astra 6.3 猜不到我写了啥吧？？"}
ANSWER
