#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$ROOT_DIR/.venv"
PYTHON_BIN="$(command -v python3.11 || true)"

if [[ -z "$PYTHON_BIN" ]]; then
  echo "[ERROR] python3.11 was not found."
  echo "Install Python 3.11 first, then rerun this script."
  exit 1
fi

if ! command -v brew >/dev/null 2>&1; then
  echo "[ERROR] Homebrew was not found."
  echo "Install Homebrew first so this script can install sox."
  exit 1
fi

BREW_PREFIX="$(brew --prefix)"
export PATH="$BREW_PREFIX/bin:$PATH"

if [[ ! -d "$VENV_DIR" ]]; then
  "$PYTHON_BIN" -m venv "$VENV_DIR"
fi

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

python -m pip install --upgrade pip setuptools wheel
python -m pip install --upgrade torch torchaudio qwen-tts

if ! command -v sox >/dev/null 2>&1; then
  brew install sox
fi

python - <<'PY'
import sys
import torch

print("python", sys.executable)
print("torch", torch.__version__)
print("mps_built", torch.backends.mps.is_built())
print("mps_available", torch.backends.mps.is_available())

if not torch.backends.mps.is_available():
    raise SystemExit("MPS is not available. This Mac setup expects Apple GPU acceleration.")
PY

sox --version

echo
echo "[INFO] macOS setup finished."
echo "[INFO] Activate the environment with: source .venv/bin/activate"
echo "[INFO] Start the WebUI with: bash start_webui_macos.sh"
