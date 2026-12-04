#!/usr/bin/env bash
set -euo pipefail
PLATFORM=rtx5090
source "$(dirname "$0")/../common.sh"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
exec "$VENV/bin/python" "$REPO_DIR/launch/evaluate.py" --workers "${EVAL_WORKERS:-$WORLD_SIZE_LOCAL}" "$@"
