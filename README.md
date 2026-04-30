# Qwen3TTS Mac Workspace

This repository is the Git-tracked source layer for a local Qwen3-TTS setup.
Model weights, logs, outputs, and Python virtual environments stay outside version control.

## Branch layout

- `main`: shared source and repository skeleton
- `codex/macos-m3max`: macOS WebUI startup scripts and macOS-specific docs

## Shared source

- `voice_clone.py`: cross-platform voice-clone CLI entrypoint
- `.gitignore`: keeps models, logs, outputs, virtualenvs, and local-only Windows wrappers out of Git

## Model transfer summary

Copy the model directory below from the Windows machine to the Mac repository checkout:

`models/Qwen-Qwen3-TTS-12Hz-1.7B-Base/`

Required contents:

- `model.safetensors`
- `config.json`
- `configuration.json`
- `generation_config.json`
- `merges.txt`
- `preprocessor_config.json`
- `tokenizer_config.json`
- `vocab.json`
- `speech_tokenizer/`

Do not copy:

- `.cache/`
- `._____temp/`
- `.msc`
- `.mv`
- `README.md` inside the model directory
- top-level `logs/`, `outputs/`, `__pycache__/`

For the runnable macOS setup, switch to the `codex/macos-m3max` branch and follow `README_MACOS.md`.
