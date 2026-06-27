#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEFAULT_PYTHON="/Users/batikanorpava/Documents/voice_clone_work/.venv/bin/python"

PYTHON_BIN="${PYTHON_BIN:-$DEFAULT_PYTHON}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="${PYTHON_BIN:-python3}"
fi

cd "$ROOT_DIR/backend"
exec "$PYTHON_BIN" -m uvicorn main:app --host 127.0.0.1 --port "${PORT:-8000}" --reload
