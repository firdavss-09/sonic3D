#!/usr/bin/env python3
"""TangoFlux offline inference runner (Option A).

Called by sonic3d's Rust engine (`generate_offline`) after the model
has been downloaded from Hugging Face (`declare-lab/TangoFlux`).

Install once (needs a CUDA GPU for reasonable speed):
    pip install git+https://github.com/declare-lab/TangoFlux

Usage:
    python3 run_tangoflux.py --model ~/.cache/sonic3d/models/tangoflux \
        --prompt "heavy metal door slams shut" --seconds 5 --out door.wav
"""
import argparse
import sys


def main():
    parser = argparse.ArgumentParser(description="Run TangoFlux text-to-audio")
    parser.add_argument("--model", required=True, help="Local model dir (downloaded from HF)")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--out", required=True, help="Output .wav path")
    args = parser.parse_args()

    try:
        import torch
        from tangoflux import TangoFluxInference
    except ImportError as exc:
        print(f"TangoFlux is not installed: {exc}", file=sys.stderr)
        print("Install: pip install git+https://github.com/declare-lab/TangoFlux", file=sys.stderr)
        return 2

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("WARNING: no CUDA GPU found — TangoFlux on CPU will be very slow.", file=sys.stderr)
    model = TangoFluxInference(name=args.model)
    audio = model.generate(args.prompt, steps=50, duration=args.seconds)
    # TangoFluxInference.generate returns (waveform, sample_rate) in the
    # reference implementation; save via torchaudio if available.
    import torchaudio

    waveform, sample_rate = audio
    torchaudio.save(args.out, waveform.cpu(), sample_rate)
    print(f"Wrote {args.out} ({sample_rate} Hz, {args.seconds:.1f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
