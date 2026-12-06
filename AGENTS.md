# AGENTS.md — sonic3d

## Run, build, test

```bash
export PATH="$HOME/.cargo/bin:$PATH"   # cargo lives here on this VM
cargo build --release
cargo test
./smoke-test.sh                        # MUST pass after every change
./target/release/sonic3d serve         # panel on http://127.0.0.1:8765
```

## Architecture (one file per concern)

| File | Owns |
|---|---|
| `src/hardware.rs` | sysinfo RAM/CPU + wgpu GPU + `classify_tier` (pure, unit-tested) |
| `src/spatial.rs` | Pure Rust DSP: attenuation, pan, Doppler, rubato resample, hound WAV, scene_events → tracks |
| `src/models.rs` | Local model registry (real HF repos, verified) + tier gating |
| `src/generator.rs` | HF download, offline generate (tier gate → Python runner), ElevenLabs + fal.ai cloud |
| `src/config.rs` | Keys from env, then `~/.config/sonic3d/config.json` (0600); masked display only |
| `src/server.rs` | Axum panel + JSON API |
| `src/main.rs` | CLI (manual arg parsing, no clap) |
| `blender_addon/sonic3d_bridge.py` | Blender add-on; pure functions (`classify_material`, `compute_velocity`, `detect_events`) need no bpy |
| `src/synth.rs` | Procedural Foley synth (Step 2.1): damped-resonance DSP, deterministic xorshift noise, `synthesize` / `synthesize_to_wav` / `request_for_scene_event` |
| `src/setup.rs` | Local AI runtime setup (Step 2.2): `~/.sonic3d/venv`, plan/dry-run/status, `resolve_python` |
| `scripts/run_stable_audio_small.py` | Stable Audio Open Small runner (diffusers `StableAudioPipeline`, ≤ 11 s) |
| `scripts/run_moss_soundeffect.py` | MOSS-SoundEffect v2.0 runner (`MossSoundEffectPipeline`, ≤ 30 s, 48 kHz) |
| `scripts/run_tangoflux.py` | TangoFlux runner (`TangoFluxInference`, ≤ 30 s) |

## Rules that matter

- **Tier gate is single-sourced:** `hardware::classify_tier` (pure) +
  `models::model_allowed` + `generator::check_model_allowed`. Never
  re-implement the rule in the UI or CLI.
- **wgpu does not expose VRAM.** VRAM comes from `nvidia-smi` / sysfs
  or is `None`; unknown VRAM never yields Pro (except Apple Silicon).
- **Never return fake audio.** If a local runner or a cloud key is
  missing, fail with the exact install/config step. No silent sine
  tone as a "generated" effect (the sine tones exist only in
  `demo-mix` / unit tests, clearly labelled). The Procedural backend
  is the honest fallback: it synthesizes a real (if synthetic) sound
  and says so in the report (`procedural`).
- **Keys are never logged or returned raw.** API returns masked
  (`sk-…abcd`) only; config file is 0600.
- **Procedural synth is deterministic** — same request, same WAV
  (seeded xorshift). Never add wall-clock / random seeds to it.
- **`setup-local` never touches system Python** — everything goes
  into `~/.sonic3d/venv`. `--dry-run` changes nothing; the smoke
  test only ever runs `--dry-run` / `--check` / `--status` (a real
  install downloads gigabytes).
- **Runners use the venv Python when it exists** (`setup::resolve_python`);
  never hard-code `python3` in a runner call path.
- **UI style (Step 2.3):** dark zinc `#09090B`, 1px `#27272A`
  borders, no gradients, no emoji, tabular-nums. The smoke test
  greps `static/index.html` for gradients and emoji — keep it clean.
- **`PPID` is a readonly bash variable** — never use it as a PID
  variable in `smoke-test.sh` (see meta-erp AGENTS.md for the story).
- **Blender add-on must stay importable without bpy** — the smoke
  test imports it with a stubbed `bpy` and unit-tests the pure
  functions. Keep Blender-only code behind `if bpy is not None:`.
- **`PPID` is a readonly bash variable** — never use it as a PID
  variable in `smoke-test.sh` (see meta-erp AGENTS.md for the story).
- **Axum 0.8 routes use `{param}`, not `:param`.**
- **Windows (Git Bash) paths:** MSYS paths (`/d/...`, `/tmp/...`) never
  reach native programs inside `python3 -c` scripts or JSON bodies —
  MSYS converts paths only in standalone arguments. `smoke-test.sh`
  converts `ROOT`/`TMP` with `cygpath -m` (`D:/...`, forward slashes
  work in Win32 APIs and are JSON-safe) on MINGW/MSYS/CYGWIN.**
- **GitHub repo is SHA-256** — `actions/checkout@v4` inits a SHA-1 repo
  and cannot fetch SHA-256 refs (`couldn't find remote ref` — CI failed
  on the first push for exactly this reason). Workflows must use a manual
  `git clone` + `git checkout ${{ github.sha }}` instead.**
