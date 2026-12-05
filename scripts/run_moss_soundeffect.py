#!/usr/bin/env python3
"""MOSS-SoundEffect v2.0 offline inference runner (Option A).

Called by sonic3d's Rust engine (`generate_offline`) after the model
has been downloaded from Hugging Face
(`OpenMOSS-Team/MOSS-SoundEffect-v2.0`).

Install once (sonic3d does it for you — see `sonic3d setup-local
--with-moss`):
    git clone https://github.com/OpenMOSS/MOSS-TTS.git
    cd MOSS-TTS/moss_soundeffect_v2
    pip install -e ".[torch-cu128,finetune]"

Usage:
    python3 run_moss_soundeffect.py --model ~/.cache/sonic3d/models/moss-soundeffect-v2 \
        --prompt "A dog barking loudly in a park." --seconds 10 --out dog.wav

Reference (upstream model card): MossSoundEffectPipeline.from_pretrained(
"OpenMOSS-Team/MOSS-SoundEffect-v2.0", torch_dtype=torch.bfloat16,
device="cuda"); pipe(prompt=..., seconds=10, num_inference_steps=100,
cfg_scale=4.0); pipe.save_audio(audio, path). Output is 48 kHz mono,
up to 30 s.
"""
import argparse
import sys


def main():
    parser = argparse.ArgumentParser(description="Run MOSS-SoundEffect v2.0 text-to-sound")
    parser.add_argument("--model", required=True, help="Local model dir (downloaded from HF)")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--out", required=True, help="Output .wav path")
    args = parser.parse_args()

    try:
        import torch
        from moss_soundeffect_v2 import MossSoundEffectPipeline
    except ImportError as exc:
        print(f"MOSS-SoundEffect is not installed: {exc}", file=sys.stderr)
        print("Install: sonic3d setup-local --with-moss", file=sys.stderr)
        print("  (clones OpenMOSS/MOSS-TTS and installs moss_soundeffect_v2)", file=sys.stderr)
        return 2

    seconds = max(0.1, min(args.seconds, 30.0))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("WARNING: no CUDA GPU found — MOSS-SoundEffect on CPU will be very slow.", file=sys.stderr)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    pipe = MossSoundEffectPipeline.from_pretrained(
        args.model,
        torch_dtype=dtype,
        device=device,
    )
    audio = pipe(
        prompt=args.prompt,
        seconds=seconds,
        num_inference_steps=args.steps,
        cfg_scale=4.0,
    )
    pipe.save_audio(audio, args.out)
    print(f"Wrote {args.out} (48 kHz, {seconds:.1f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
