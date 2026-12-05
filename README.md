# sonic3d — 3D Physics + Spatial Audio + Dual-Mode AI Foley for Blender

A Rust engine that turns Blender scene telemetry into synchronised,
spatialised Foley audio for 3D animation. Four ways to make a sound —
procedural DSP (always works), local AI models, or two cloud APIs —
mixed in 3D space with real physics.

**Repository:** https://github.com/firdavss-09/sonic3d

![Audio Studio panel](docs/audio-studio.png)

## The pipeline

```mermaid
flowchart TD
    A[Blender scene] -->|sonic3d_bridge.py| B[scene_events.json]
    B --> C{Audio for each event?}
    C -->|has .wav| D[Spatial Mixer]
    C -->|missing| E[Procedural Synth\nRust DSP, 0 MB]
    E --> D
    F[Text prompt] --> G{Backend}
    G -->|procedural| E
    G -->|offline HF| H[Local AI runners\nStable Audio Small / TangoFlux / MOSS]
    G -->|elevenlabs| I[ElevenLabs Sound Generation]
    G -->|fal.ai| J[fal.ai Stable Audio]
    H --> K[.wav Foley]
    I --> K
    J --> K
    K --> D
    D -->|Inverse Square + Pan + Doppler| L[master_foley.wav]
    L --> M[Blender VSE\n+ Studio waveform player]
    N[Hardware Profiler\nsysinfo + wgpu] -->|tier gate| H
    N -->|tier gate| G
```

## Quick start

```bash
cargo build --release
./target/release/sonic3d profile        # hardware + tier
./target/release/sonic3d models         # which models your tier unlocks
./target/release/sonic3d serve          # Audio Studio: http://127.0.0.1:8765
./smoke-test.sh                          # full check suite (45+ checks)
```

No model, no key, no GPU? This still works on any machine:

```bash
./target/release/sonic3d synth --material metal --velocity 4 --out metal.wav
./target/release/sonic3d mix --scene examples/scene_events.json \
    --audio-dir output/scene-audio --synth-missing --out output/master_foley.wav
```

## Step 1 — the foundation

| Module | File | What it does |
|---|---|---|
| Hardware Profiler | `src/hardware.rs` | RAM / CPU via `sysinfo`, GPU via `wgpu` adapter info; tier gating (Unsupported / Light / Pro) |
| Blender Telemetry Bridge | `blender_addon/sonic3d_bridge.py` | Motion, collision/velocity frames, material, camera-relative 3D coords → `scene_events.json`; places ready `.wav` in the VSE |
| 3D Spatial Audio Mixer | `src/spatial.rs` | Pure Rust DSP: Inverse Square Law attenuation, equal-power stereo panning, Doppler shift, `rubato` resampling, `hound` WAV I/O → `master_foley.wav` |
| Dual-Backend Audio Engine | `src/generator.rs` | **A** Offline Hugging Face download + local run interface · **B** Cloud: ElevenLabs + fal.ai |
| Control panel | `src/server.rs` + `static/index.html` | Axum Audio Studio on `http://127.0.0.1:8765` |

## Step 2 — what is new

### 2.1 Procedural Foley Synthesizer (`src/synth.rs`, 0 MB, offline fallback)

Pure Rust DSP — damped-resonance partials (inharmonic bar/bell model
per material), filtered noise burst, click transient, pitch drop after
the strike, plus footstep thuds shaped by the surface. Deterministic:
the same request always renders the same WAV.

* Materials: `metal`, `wood`, `glass`, `stone` (+ generic fallback).
* `impact_velocity` (m/s) drives loudness, brightness and ring length.
* Open on **every** device — even a 2 GB RAM machine with no GPU and
  no API key. Backend name: `procedural` (also `synth`, `dsp`).
* `mix --synth-missing` / panel "Synthesize missing Foley" fills in
  every scene event that has no audio yet, so a demo scene mixes
  end-to-end with zero setup.

### 2.2 Full local AI runners + `setup-local`

All three registry models now have a working Python runner in
`scripts/` (each calls the model's official inference API):

| Model | Runner | Notes |
|---|---|---|
| `stabilityai/stable-audio-open-small` | `run_stable_audio_small.py` | diffusers `StableAudioPipeline`, up to 11 s, 44.1 kHz |
| `declare-lab/TangoFlux` | `run_tangoflux.py` | `TangoFluxInference`, up to 30 s, 44.1 kHz |
| `OpenMOSS-Team/MOSS-SoundEffect-v2.0` | `run_moss_soundeffect.py` | `MossSoundEffectPipeline`, up to 30 s, 48 kHz |

```bash
sonic3d setup-local --dry-run        # show the plan, change nothing
sonic3d setup-local                  # CPU torch wheels (default)
sonic3d setup-local --with-cuda      # CUDA 12.8 torch wheels (NVIDIA GPU)
sonic3d setup-local --with-moss      # also clone + install MOSS-SoundEffect
sonic3d setup-local --check          # what is installed in the venv
```

Setup creates an isolated venv at `~/.sonic3d/venv` (never touching
system Python) and installs torch, torchaudio, diffusers, transformers,
soundfile and TangoFlux. The panel has an **Install Local AI Runtime**
button with live status polling (`GET /api/setup-local/status`).
Runners use the venv Python when it exists, otherwise system `python3`.

### 2.3 Audio Studio UI (strict, no AI slop)

The panel at http://127.0.0.1:8765 is a strict, minimal Audio
Engineering Studio: deep zinc `#09090B` background, 1px solid `#27272A`
borders, no gradients, no emoji, tabular-nums everywhere.

* **Hardware Diagnostics Panel** — RAM, CPU, GPU, VRAM and the tier,
  with models that cannot run shown locked as
  *"Hardware insufficient (requires 6 GB VRAM and 16 GB RAM — Pro tier)"*.
* **Event Timeline & Waveform Player** — load the demo scene (or your
  own `scene_events.json`); every collision frame, material and camera
  distance is listed. **Generate & Spatial Mix** renders
  `master_foley.wav`, draws its waveform on canvas (Web Audio API)
  and plays it back in the browser.

## Hardware tiers

| Tier | Condition | Local models |
|---|---|---|
| **Unsupported** | < 8 GB RAM and no GPU | none — Cloud API or Procedural only. Message: *"Your device is not powerful enough to run local AI models. Please use Cloud API mode."* |
| **Light** | 8–16 GB RAM, or < 6 GB VRAM | `stabilityai/stable-audio-open-small` only; heavier models are locked as *Hardware insufficient* |
| **Pro** | 16+ GB RAM and 6+ GB VRAM (or Apple Silicon M1–M4 with 16+ GB) | all: stable-audio-open-small, TangoFlux (`declare-lab/TangoFlux`), MOSS-SoundEffect v2.0 (`OpenMOSS-Team/MOSS-SoundEffect-v2.0`) |

Honest limit: `wgpu`'s `AdapterInfo` does not expose VRAM size. VRAM is
read from `nvidia-smi` (NVIDIA) or `/sys/class/drm/…/mem_info_vram_total`
(AMD/Linux) when available; otherwise it is `unknown` and the tier logic
stays conservative (never Pro on unknown VRAM, except Apple Silicon).

## Blender add-on

Blender → Edit → Preferences → Add-ons → Install… → pick
`blender_addon/sonic3d_bridge.py` → enable it. Panel: 3D Viewport →
Sidebar (N) → Sonic3D → *Export scene_events.json*.

It samples mesh objects per frame, detects movement onsets (speed
crossing 0.5 m/s) and collisions (two objects coming within 0.6 m while
approaching), classifies materials from material names
(metal / wood / stone / glass), records camera distance, and places any
`<Object>_<frame>.wav` found in the audio folder into the Video
Sequencer at the matching frame.

## CLI

```bash
sonic3d synth --material metal --velocity 4 --kind impact --out metal.wav
sonic3d synth --material wood --kind footstep --out step.wav
sonic3d download tangoflux
sonic3d generate --prompt "heavy metal door slams shut" --backend procedural --out door.wav
sonic3d generate --prompt "heavy metal door slams shut" --backend offline --model tangoflux --duration 5 --out door.wav
sonic3d generate --prompt "rain on a wooden roof" --backend elevenlabs --out rain.mp3
sonic3d generate --prompt "glass shattering" --backend fal --out glass.wav
sonic3d mix --scene scene_events.json --audio-dir ./audio --out master_foley.wav
sonic3d mix --scene scene_events.json --audio-dir ./audio --synth-missing --out master_foley.wav
sonic3d demo-mix --out master_foley.wav   # two sine tones, near + far
sonic3d config --show                    # keys masked, never printed
```

Cloud keys: `SONIC3D_ELEVENLABS_API_KEY`, `SONIC3D_FAL_API_KEY`,
`HF_TOKEN` env vars, or the panel's Settings (saved to
`~/.config/sonic3d/config.json`, mode 0600).

## Spatial mixer — the math

* **Attenuation:** `gain = (1 m / distance)²`, clamped to `[0, 1]`.
  A source at 2 m is 0.25× as loud as at 1 m; at 10 m, 0.01×.
* **Panning:** equal-power pan from the source's position in
  camera space (left `cos`, right `sin` of `(pan+1)·π/4`).
* **Doppler:** `f' = f · 343 / (343 − v_radial)`; a source moving
  toward the camera at 34.3 m/s sounds ~11% higher.
* **Resampling:** every clip is converted to the master rate
  (default 48 kHz) with rubato's sinc resampler before mixing.
* **Mix:** summed stereo master, soft-limited to peak ≤ 1.0,
  written as 16-bit PCM `master_foley.wav`.

## API (panel backend)

| Route | What it does |
|---|---|
| `GET /api/profile` | Live hardware profile + tier |
| `GET /api/models` | Model registry with tier gating |
| `GET /api/config` / `POST /api/config` | Cloud-key status (masked) / save keys |
| `POST /api/download` | Download a model from Hugging Face |
| `POST /api/generate` | Generate one effect (`procedural` / `offline` / `elevenlabs` / `fal`) |
| `POST /api/synth` | Procedural synth render |
| `POST /api/mix` | Spatial mix (`synthesize_missing: true` fills gaps procedurally) |
| `GET /api/scene` | Demo `scene_events.json` |
| `GET /api/audio/:file` | Stream a generated WAV/MP3 for playback |
| `POST /api/setup-local` | Start (or dry-run) the local AI runtime install |
| `GET /api/setup-local/status` | Install progress + installed packages |

## Tests

```bash
cargo test            # unit tests: tier rules, DSP math, synth, model gating, setup plans
./smoke-test.sh       # end-to-end: build, CLI, Blender add-on, synth, demo mix,
                      # scene mix with procedural fallback, server API, UI rules, workflows
```

CI runs on every push (`.github/workflows/ci.yml`); tagged pushes
build release binaries (`.github/workflows/release.yml`).
