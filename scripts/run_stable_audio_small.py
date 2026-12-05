#!/usr/bin/env python3
"""Stable Audio Open Small offline inference runner (Option A).

Called by sonic3d's Rust engine (`generate_offline`) after the model
has been downloaded from Hugging Face
(`stabilityai/stable-audio-open-small`).

Install once (sonic3d does it for you — see `sonic3d setup-local`):
    pip install torch diffusers transformers soundfile

Usage:
    python3 run_stable_audio_small.py --model ~/.cache/sonic3d/models/stable-audio-open-small \
        --prompt "hammer hitting a wooden surface" --seconds 5 --out hammer.wav

Reference: diffusers StableAudioPipeline — pipe(prompt,
num_inference_steps=100, audio_end_in_s=..., num_waveforms_per_prompt=1)
returns `.audios`; the first waveform is saved with soundfile at
`pipe.vae.sampling_rate` (44.1 kHz). The small model generates up to
11 seconds per call.
"""
import argparse
import sys


def main():
    parser = argparse.ArgumentParser(description="Run Stable Audio Open Small text-to-audio")
    parser.add_argument("--model", required=True, help="Local model dir (downloaded from HF)")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--out", required=True, help="Output .wav path")
    args = parser.parse_args()

    try:
        import torch
        import soundfile as sf
        from diffusers import StableAudioPipeline
    except ImportError as exc:
        print(f"Stable Audio dependencies are not installed: {exc}", file=sys.stderr)
        print("Install: sonic3d setup-local   (or: pip install torch diffusers transformers soundfile)", file=sys.stderr)
        return 2

    seconds = max(1.0, min(args.seconds, 11.0))  # small model: max 11 s
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("WARNING: no CUDA GPU found — Stable Audio on CPU will be slow.", file=sys.stderr)
    dtype = torch.float16 if device == "cuda" else torch.float32
    pipe = StableAudioPipeline.from_pretrained(args.model, torch_dtype=dtype)
    pipe = pipe.to(device)
    audio = pipe(
        args.prompt,
        negative_prompt="Low quality.",
        num_inference_steps=args.steps,
        audio_end_in_s=seconds,
        num_waveforms_per_prompt=1,
    ).audios
    output = audio[0].T.float().cpu().numpy()
    sf.write(args.out, output, pipe.vae.sampling_rate)
    print(f"Wrote {args.out} ({pipe.vae.sampling_rate} Hz, {seconds:.1f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
