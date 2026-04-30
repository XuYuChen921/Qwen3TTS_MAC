import argparse
import os
import sys
from pathlib import Path


def prepend_runtime_dirs_to_path():
    python_exe = Path(sys.executable).resolve()
    candidate_dirs = [
        python_exe.parent,
        python_exe.parent / "Scripts",
        python_exe.parent / "Library" / "bin",
    ]
    path_entries = []
    seen = set()

    for candidate in candidate_dirs:
        if candidate.exists():
            candidate_str = str(candidate)
            if candidate_str not in seen:
                path_entries.append(candidate_str)
                seen.add(candidate_str)

    existing = os.environ.get("PATH", "")
    if existing:
        path_entries.append(existing)
    os.environ["PATH"] = os.pathsep.join(path_entries)


prepend_runtime_dirs_to_path()

import soundfile as sf
import torch
from qwen_tts import Qwen3TTSModel


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run local Qwen3-TTS voice cloning with a reference audio clip."
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen3-TTS-12Hz-1.7B-Base",
        help="Hugging Face model id or a local model directory.",
    )
    parser.add_argument("--text", required=True, help="Target text to synthesize.")
    parser.add_argument(
        "--language",
        default="Auto",
        help="Target language, for example Chinese, English, or Auto.",
    )
    parser.add_argument(
        "--ref-audio",
        required=True,
        help="Reference audio path or URL.",
    )
    parser.add_argument(
        "--ref-text",
        default="",
        help="Transcript for the reference audio. Optional only with --x-vector-only-mode.",
    )
    parser.add_argument(
        "--output",
        default="outputs/voice_clone.wav",
        help="Output wav path.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help='Device map, for example "cuda:0", "cpu", or "auto".',
    )
    parser.add_argument(
        "--dtype",
        default="auto",
        choices=["auto", "bfloat16", "float16", "float32"],
        help="Torch dtype used to load the model.",
    )
    parser.add_argument(
        "--attn-implementation",
        default="auto",
        choices=["auto", "flash_attention_2", "sdpa", "eager"],
        help="Attention implementation passed to from_pretrained.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=None,
        help="Optional generation override.",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=None,
        help="Optional generation override.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Optional generation override.",
    )
    parser.add_argument(
        "--x-vector-only-mode",
        action="store_true",
        help="Use only speaker embedding and skip ref_text.",
    )
    return parser.parse_args()


def resolve_device(device_arg):
    if device_arg != "auto":
        return device_arg
    if torch.cuda.is_available():
        return "cuda:0"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_dtype(dtype_arg, device):
    if dtype_arg == "bfloat16":
        return torch.bfloat16
    if dtype_arg == "float16":
        return torch.float16
    if dtype_arg == "float32":
        return torch.float32
    if device.startswith("cuda"):
        if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    if device == "mps":
        return torch.float16
    return torch.float32


def resolve_attn_impl(attn_arg, device):
    if attn_arg != "auto":
        return attn_arg
    if device.startswith("cuda"):
        return "sdpa"
    return "eager"


def main():
    args = parse_args()
    if not args.x_vector_only_mode and not args.ref_text:
        raise SystemExit("--ref-text is required unless --x-vector-only-mode is set.")

    device = resolve_device(args.device)
    dtype = resolve_dtype(args.dtype, device)
    attn_impl = resolve_attn_impl(args.attn_implementation, device)

    if device == "mps":
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

    model_kwargs = {
        "device_map": device,
        "dtype": dtype,
    }
    if attn_impl:
        model_kwargs["attn_implementation"] = attn_impl

    print(f"Loading model: {args.model}")
    print(f"Device: {device}")
    print(f"DType: {dtype}")
    print(f"Attention: {attn_impl}")

    model = Qwen3TTSModel.from_pretrained(args.model, **model_kwargs)

    ref_audio = args.ref_audio
    if not args.ref_audio.startswith(("http://", "https://")):
        ref_audio_path = Path(args.ref_audio)
        if ref_audio_path.exists():
            ref_audio = str(ref_audio_path.resolve())

    generate_kwargs = {
        "text": args.text,
        "language": args.language,
        "ref_audio": ref_audio,
        "x_vector_only_mode": args.x_vector_only_mode,
    }
    if not args.x_vector_only_mode:
        generate_kwargs["ref_text"] = args.ref_text
    if args.max_new_tokens is not None:
        generate_kwargs["max_new_tokens"] = args.max_new_tokens
    if args.top_p is not None:
        generate_kwargs["top_p"] = args.top_p
    if args.temperature is not None:
        generate_kwargs["temperature"] = args.temperature

    print("Generating audio...")
    wavs, sr = model.generate_voice_clone(**generate_kwargs)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output_path, wavs[0], sr)
    print(f"Saved output to: {output_path.resolve()}")
    print(f"Sample rate: {sr}")


if __name__ == "__main__":
    main()
