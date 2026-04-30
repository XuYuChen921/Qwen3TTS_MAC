#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$ROOT_DIR/.venv"
LOCAL_MODEL="$ROOT_DIR/models/Qwen-Qwen3-TTS-12Hz-1.7B-Base"
REMOTE_MODEL="Qwen/Qwen3-TTS-12Hz-1.7B-Base"
HOST="127.0.0.1"
PORT="8000"
LOG_DIR="$ROOT_DIR/logs"
LOG_FILE="$LOG_DIR/webui.log"
PID_FILE="$LOG_DIR/webui.pid"

if [[ ! -d "$VENV_DIR" ]]; then
  echo "[ERROR] .venv was not found."
  echo "Run: bash setup_macos.sh"
  exit 1
fi

if ! command -v brew >/dev/null 2>&1; then
  echo "[ERROR] Homebrew was not found."
  echo "Run setup on a Mac with Homebrew installed."
  exit 1
fi

BREW_PREFIX="$(brew --prefix)"
export PATH="$BREW_PREFIX/bin:$PATH"

if ! command -v sox >/dev/null 2>&1; then
  echo "[ERROR] sox was not found in PATH."
  echo "Run: bash setup_macos.sh"
  exit 1
fi

if lsof -iTCP:"$PORT" -sTCP:LISTEN -t >/dev/null 2>&1; then
  echo "[ERROR] Port $PORT is already in use."
  exit 1
fi

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

mkdir -p "$LOG_DIR"
: > "$LOG_FILE"

if [[ -d "$LOCAL_MODEL" ]]; then
  MODEL_ID="$LOCAL_MODEL"
  echo "[INFO] Using local model:"
  echo "$MODEL_ID"
else
  MODEL_ID="$REMOTE_MODEL"
  echo "[INFO] Local model folder not found. Falling back to:"
  echo "$MODEL_ID"
fi

export PYTORCH_ENABLE_MPS_FALLBACK=1

nohup python -m qwen_tts.cli.demo \
  "$MODEL_ID" \
  --device mps \
  --dtype float16 \
  --no-flash-attn \
  --ip "$HOST" \
  --port "$PORT" \
  > "$LOG_FILE" 2>&1 &

PID=$!
echo "$PID" > "$PID_FILE"

sleep 6

if ! kill -0 "$PID" >/dev/null 2>&1; then
  echo "[ERROR] Qwen3-TTS exited early."
  echo "[ERROR] See log: $LOG_FILE"
  tail -n 40 "$LOG_FILE" || true
  exit 1
fi

open "http://$HOST:$PORT"

echo "[INFO] WebUI PID: $PID"
echo "[INFO] Log file: $LOG_FILE"
echo "[INFO] Opening: http://$HOST:$PORT"
