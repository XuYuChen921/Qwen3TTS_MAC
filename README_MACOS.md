# Qwen3TTS on macOS (M3 Max)

This branch targets Apple Silicon macOS with:

- Python 3.11
- PyTorch MPS
- `qwen-tts`
- `sox`
- `Qwen/Qwen3-TTS-12Hz-1.7B-Base`

The WebUI startup path on this branch does not use `flash-attn` or any Windows wrapper.

## 1. Clone and switch to the branch

```bash
git clone https://github.com/XuYuChen921/Qwen3TTS_MAC.git
cd Qwen3TTS_MAC
git checkout codex/macos-m3max
```

## 2. Copy the local model from the Windows machine

Create this directory in the Mac checkout:

```text
models/Qwen-Qwen3-TTS-12Hz-1.7B-Base/
```

Copy these items into it:

- `model.safetensors`
- `config.json`
- `configuration.json`
- `generation_config.json`
- `merges.txt`
- `preprocessor_config.json`
- `tokenizer_config.json`
- `vocab.json`
- `speech_tokenizer/`

Skip these items:

- `.cache/`
- `._____temp/`
- `.msc`
- `.mv`
- the model directory `README.md`
- top-level `logs/`, `outputs/`, `__pycache__/`

## 3. Install the macOS runtime

```bash
bash setup_macos.sh
```

What this script does:

- checks `python3.11`
- creates `.venv`
- installs `torch`, `torchaudio`, and `qwen-tts`
- installs `sox` through Homebrew if needed
- verifies that PyTorch can see MPS

## 4. Start the WebUI

```bash
bash start_webui_macos.sh
```

Runtime defaults:

- local model path: `./models/Qwen-Qwen3-TTS-12Hz-1.7B-Base`
- fallback model id: `Qwen/Qwen3-TTS-12Hz-1.7B-Base`
- device: `mps`
- dtype: `float16`
- attention: `--no-flash-attn`
- host: `127.0.0.1`
- port: `8000`

The script writes logs to `logs/webui.log` and opens `http://127.0.0.1:8000`.

## 5. Quick checks

Verify MPS:

```bash
. .venv/bin/activate
python -c "import torch; print(torch.backends.mps.is_available())"
```

Verify SoX:

```bash
sox --version
```

If the local model directory is missing, the startup script prints a fallback message and uses the remote Hugging Face model id instead of failing silently.
