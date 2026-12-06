#!/usr/bin/env bash
# sonic3d smoke test — Step 1 + Step 2 end-to-end suite.
# Usage: ./smoke-test.sh   (from the sonic3d repo root)
set -u
export PATH="$HOME/.cargo/bin:$PATH"

PASS=0
FAIL=0
ROOT="$(cd "$(dirname "$0")" && pwd)"
TMP="$(mktemp -d /tmp/sonic3d-smoke-XXXXXX)"
BIN="$ROOT/target/release/sonic3d"
# Windows (Git Bash): native programs (sonic3d.exe, python3) and JSON
# payloads cannot use MSYS paths (/d/..., /tmp/...). MSYS converts paths
# only in standalone arguments — not inside `python3 -c` scripts or JSON
# bodies. Convert to mixed Windows paths (D:/...) — forward slashes work
# in Win32 APIs and are JSON-safe.
case "$(uname -s)" in
  MINGW*|MSYS*|CYGWIN*)
    ROOT="$(cygpath -m "$ROOT")"
    TMP="$(cygpath -m "$TMP")"
    BIN="$ROOT/target/release/sonic3d"
    ;;
esac
trap 'rm -rf "$TMP"; [ -n "${SERVER_PID:-}" ] && kill "$SERVER_PID" 2>/dev/null; true' EXIT

check() { # check <name> <command...>
  local name="$1"; shift
  if "$@" >/dev/null 2>&1; then
    PASS=$((PASS+1)); echo "PASS: $name"
  else
    FAIL=$((FAIL+1)); echo "FAIL: $name"
  fi
}

check_out_contains() { # check_out_contains <name> <needle> <command...>
  local name="$1" needle="$2"; shift 2
  local out
  out="$("$@" 2>&1)" || true
  if echo "$out" | grep -qF "$needle"; then
    PASS=$((PASS+1)); echo "PASS: $name"
  else
    FAIL=$((FAIL+1)); echo "FAIL: $name (wanted '$needle', got: $(echo "$out" | head -c 300))"
  fi
}

check_not_contains() { # check_not_contains <name> <needle> <file>
  local name="$1" needle="$2" file="$3"
  if grep -qF "$needle" "$file" 2>/dev/null; then
    FAIL=$((FAIL+1)); echo "FAIL: $name (found '$needle' in $file)"
  else
    PASS=$((PASS+1)); echo "PASS: $name"
  fi
}

yaml_ok() { # yaml_ok <file> <expected-name> — strict PyYAML parse when
  # available; macOS/Windows runners ship python3 without PyYAML, so fall
  # back to a structural check (no tabs, top-level name + jobs present).
  # (GitHub itself rejects invalid workflow YAML before any job runs.)
  python3 - "$1" "$2" <<'PYEOF'
import sys
path, want = sys.argv[1], sys.argv[2]
try:
    import yaml
    d = yaml.safe_load(open(path))
    assert d['name'] == want and 'jobs' in d
except ImportError:
    text = open(path).read()
    assert '\t' not in text, 'tabs in YAML'
    assert 'name: ' + want in text, 'name missing'
    assert '\njobs:' in text, 'jobs missing'
PYEOF
}

wav_ok() { # wav_ok <path> <min_seconds> <max_seconds> — stereo or mono, 48kHz
  python3 -c "
import wave, sys
w = wave.open('$1')
assert w.getframerate() == 48000, w.getframerate()
dur = w.getnframes() / 48000
assert $2 < dur < $3, dur
frames = w.readframes(w.getnframes())
import struct
peak = max(abs(v) for v in struct.unpack('<%d' % (len(frames)//2) + 'h', frames)) if frames else 0
assert peak > 1000, peak
"
}

echo "== sonic3d smoke test =="
echo "tmp: $TMP"

# 1. Unit tests (tier rules, DSP math, synth, model gating, setup plans)
check "cargo test" cargo test --quiet --manifest-path "$ROOT/Cargo.toml"

# 2. Release build
check "cargo build --release" cargo build --release --quiet --manifest-path "$ROOT/Cargo.toml"
[ -x "$BIN" ] || { echo "FAIL: binary missing at $BIN"; FAIL=$((FAIL+1)); }

# 3. CLI: profile / models / config
check_out_contains "profile shows tier" "Tier:" "$BIN" profile
check_out_contains "profile --json is valid JSON with tier" '"tier"' "$BIN" profile --json
check_out_contains "models lists stable-audio-open-small" "stable-audio-open-small" "$BIN" models
check_out_contains "models lists tangoflux" "tangoflux" "$BIN" models
check_out_contains "models lists moss-soundeffect-v2" "moss-soundeffect-v2" "$BIN" models
check_out_contains "models locked reason says Hardware insufficient" "Hardware insufficient" "$BIN" models
check_out_contains "config --show masks keys" "elevenlabs_configured" "$BIN" config --show

# 4. Blender add-on: syntax + pure functions (no Blender needed)
check "addon py_compile" python3 -m py_compile "$ROOT/blender_addon/sonic3d_bridge.py"
cat > "$TMP/test_addon.py" <<'PYEOF'
import importlib.util, sys
spec = importlib.util.spec_from_file_location(
    "sonic3d_bridge", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
assert mod.classify_material("Steel Plate") == "metal"
assert mod.classify_material("Oak Wood") == "wood"
assert mod.classify_material("Granite Rock") == "stone"
assert mod.classify_material("Crystal Glass") == "glass"
assert mod.classify_material("Plastic Toy") == "unknown"
v = mod.compute_velocity((0, 0, 0), (2, 0, 0), 0.5)
assert abs(v[0] - 4.0) < 1e-6, v
samples = [
    {"frame": 0, "objects": {"Ball": {"position": (0, 0, 0), "material": "metal"}}},
    {"frame": 1, "objects": {"Ball": {"position": (0, 0, 0), "material": "metal"}}},
    {"frame": 2, "objects": {"Ball": {"position": (0, 2, 0), "material": "metal"}}},
]
evs = mod.detect_events(samples, fps=24)
assert any(e["event_type"] == "movement" and e["object"] == "Ball" for e in evs), evs
samples = [
    {"frame": 0, "objects": {"A": {"position": (0, 0, 0), "material": "metal"},
                             "B": {"position": (0, 3, 0), "material": "wood"}}},
    {"frame": 1, "objects": {"A": {"position": (0, 1, 0), "material": "metal"},
                             "B": {"position": (0, 1.4, 0), "material": "wood"}}},
]
evs = mod.detect_events(samples, fps=24)
assert any(e["event_type"] == "collision" for e in evs), evs
print("addon pure functions OK")
PYEOF
check "addon pure functions (material/velocity/detect)" python3 "$TMP/test_addon.py" "$ROOT/blender_addon/sonic3d_bridge.py"

# 5. Demo mix: two sine tones (near + far) -> stereo master
check "demo-mix" "$BIN" demo-mix --out "$TMP/demo_master.wav"
check "demo master is 1.5s stereo 48kHz" python3 -c "
import wave
w=wave.open('$TMP/demo_master.wav')
assert w.getnchannels()==2 and w.getframerate()==48000 and 1.4 < w.getnframes()/48000 < 1.6
"

# 6. Mix the example scene: generate 3 fixture tones, mix via CLI
mkdir -p "$TMP/audio"
python3 - "$TMP/audio" <<'PYEOF'
import math, struct, sys, wave, os
outdir = sys.argv[1]
for name, freq in [("MetalBall_24.wav", 220), ("WoodBox_48.wav", 330), ("GlassVase_72.wav", 880)]:
    path = os.path.join(outdir, name)
    w = wave.open(path, "wb")
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(48000)
    frames = b"".join(struct.pack("<h", int(12000 * math.sin(2 * math.pi * freq * i / 48000)))
                      for i in range(48000))
    w.writeframes(frames); w.close()
print("fixture tones OK")
PYEOF
check "mix example scene (CLI)" "$BIN" mix --scene "$ROOT/examples/scene_events.json" --audio-dir "$TMP/audio" --out "$TMP/master_foley.wav"
check "scene master is ~4s stereo 48kHz" python3 -c "
import wave
w=wave.open('$TMP/master_foley.wav')
assert w.getnchannels()==2 and w.getframerate()==48000 and 3.9 < w.getnframes()/48000 < 4.1, (w.getnframes()/48000)
"

# 7. Cloud without a key must fail fast (no network call, clear message)
check_out_contains "elevenlabs without key fails fast" "not configured" env -u SONIC3D_ELEVENLABS_API_KEY "$BIN" generate --prompt "test sound" --backend elevenlabs --out "$TMP/should-not-exist.mp3"
check_out_contains "fal.ai without key fails fast" "not configured" env -u SONIC3D_FAL_API_KEY "$BIN" generate --prompt "test sound" --backend fal --out "$TMP/should-not-exist2.wav"
if [ -e "$TMP/should-not-exist.mp3" ] || [ -e "$TMP/should-not-exist2.wav" ]; then
  FAIL=$((FAIL+1)); echo "FAIL: cloud generate wrote a file without a key"
else
  PASS=$((PASS+1)); echo "PASS: cloud generate wrote no file without a key"
fi

# 8. Offline generate without a downloaded model fails with a clear reason
OUT="$("$BIN" generate --prompt "test sound" --backend offline --model tangoflux --out "$TMP/x.wav" 2>&1 || true)"
if echo "$OUT" | grep -qE "Hardware insufficient|not downloaded"; then
  PASS=$((PASS+1)); echo "PASS: offline generate fails clearly without model/tier"
else
  FAIL=$((FAIL+1)); echo "FAIL: offline generate unclear: $(echo "$OUT" | head -c 300)"
fi

# 9. Procedural synth (Step 2.1) — always available, no tier, no key
check "synth metal impact" "$BIN" synth --material metal --velocity 4 --out "$TMP/metal.wav"
check "synth metal wav is 1s 48kHz audible" wav_ok "$TMP/metal.wav" 0.9 1.1
check "synth wood footstep" "$BIN" synth --material wood --kind footstep --velocity 3 --duration 1 --out "$TMP/step.wav"
check "synth footstep wav is 1s 48kHz audible" wav_ok "$TMP/step.wav" 0.9 1.1
check "synth glass impact" "$BIN" synth --material glass --velocity 5 --out "$TMP/glass.wav"
check "synth unknown material falls back" "$BIN" synth --material plastic --velocity 3 --out "$TMP/plastic.wav"
check "synth metal and stone sound different" python3 -c "
import wave, struct
def zcr(p):
    w = wave.open(p); n = w.getnframes(); raw = w.readframes(n)
    s = struct.unpack('<%dh' % n, raw)
    return sum(1 for a, b in zip(s, s[1:]) if (a >= 0) != (b >= 0)) / max(n, 1)
import subprocess
subprocess.run(['$BIN', 'synth', '--material', 'stone', '--velocity', '3', '--out', '$TMP/stone.wav'], check=True, capture_output=True)
assert zcr('$TMP/metal.wav') > zcr('$TMP/stone.wav') * 1.5, (zcr('$TMP/metal.wav'), zcr('$TMP/stone.wav'))
"
check_out_contains "generate --backend procedural" "generated:" "$BIN" generate --prompt "heavy metal door slams" --backend procedural --out "$TMP/proc.wav"
check "procedural generate wav is 5s 48kHz audible" wav_ok "$TMP/proc.wav" 4.9 5.1
check_out_contains "generate --backend synth alias" "generated:" "$BIN" generate --prompt "glass shattering" --backend synth --duration 2 --out "$TMP/proc2.wav"

# 10. Mix with procedural fallback — empty audio dir, scene mixes anyway
mkdir -p "$TMP/empty-audio"
check "mix --synth-missing (empty audio dir)" "$BIN" mix --scene "$ROOT/examples/scene_events.json" --audio-dir "$TMP/empty-audio" --synth-missing --out "$TMP/proc_master.wav"
check "procedural master is ~4s stereo 48kHz" python3 -c "
import wave
w=wave.open('$TMP/proc_master.wav')
assert w.getnchannels()==2 and w.getframerate()==48000 and 3.9 < w.getnframes()/48000 < 4.1
"
check "synth-missing wrote 3 event wavs" bash -c "[ \"\$(ls $TMP/empty-audio/*.wav | wc -l)\" -eq 3 ]"

# 11. Local AI runners (Step 2.2) — syntax + CLI surface (no heavy install)
check "runner stable-audio py_compile" python3 -m py_compile "$ROOT/scripts/run_stable_audio_small.py"
check "runner tangoflux py_compile" python3 -m py_compile "$ROOT/scripts/run_tangoflux.py"
check "runner moss py_compile" python3 -m py_compile "$ROOT/scripts/run_moss_soundeffect.py"
check "runner stable-audio --help" python3 "$ROOT/scripts/run_stable_audio_small.py" --help
check "runner tangoflux --help" python3 "$ROOT/scripts/run_tangoflux.py" --help
check "runner moss --help" python3 "$ROOT/scripts/run_moss_soundeffect.py" --help
check_out_contains "setup-local --dry-run plans torch" "torch" "$BIN" setup-local --dry-run
check_out_contains "setup-local --dry-run plans TangoFlux" "TangoFlux" "$BIN" setup-local --dry-run
check_out_contains "setup-local --dry-run --with-moss plans MOSS" "MOSS-TTS" "$BIN" setup-local --dry-run --with-moss
check_out_contains "setup-local --dry-run --with-cuda uses cu128" "cu128" "$BIN" setup-local --dry-run --with-cuda
check "setup-local --check runs" "$BIN" setup-local --check
check "setup-local --status is valid JSON" python3 -c "
import json, subprocess
out = subprocess.run(['$BIN', 'setup-local', '--status'], capture_output=True, text=True, check=True).stdout
json.loads(out)
"

# 12. Web server + API
"$BIN" serve --host 127.0.0.1 --port 18765 >/tmp/sonic3d-smoke-server.log 2>&1 &
SERVER_PID=$!
for _ in $(seq 1 30); do
  curl -sf http://127.0.0.1:18765/health >/dev/null 2>&1 && break
  sleep 0.5
done
check "server /health" curl -sf http://127.0.0.1:18765/health
check_out_contains "server /api/profile" '"tier"' curl -s http://127.0.0.1:18765/api/profile
check_out_contains "server /api/models" 'tangoflux' curl -s http://127.0.0.1:18765/api/models
check_out_contains "server /api/models locked reason" 'Hardware insufficient' curl -s http://127.0.0.1:18765/api/models
check_out_contains "server /api/config masked" 'elevenlabs_configured' curl -s http://127.0.0.1:18765/api/config
check_out_contains "server control panel HTML" 'sonic3d' curl -s http://127.0.0.1:18765/
check_out_contains "server control panel has Hardware Diagnostics" 'Hardware Diagnostics' curl -s http://127.0.0.1:18765/
check_out_contains "server control panel has Event Timeline" 'Event Timeline' curl -s http://127.0.0.1:18765/
check_out_contains "server control panel has Install Local AI Runtime" 'Install Local AI Runtime' curl -s http://127.0.0.1:18765/
check_out_contains "server /api/mix" '"track_count":3' curl -s -X POST http://127.0.0.1:18765/api/mix -H 'Content-Type: application/json' -d "{\"scene_events_path\":\"$ROOT/examples/scene_events.json\",\"audio_dir\":\"$TMP/audio\",\"output_path\":\"$TMP/api_master.wav\",\"sample_rate\":48000}"
check_out_contains "server /api/scene demo" '"MetalBall"' curl -s http://127.0.0.1:18765/api/scene
check_out_contains "server /api/synth" '"peak"' curl -s -X POST http://127.0.0.1:18765/api/synth -H 'Content-Type: application/json' -d '{"material":"wood","kind":"impact","impact_velocity":3,"duration_seconds":1}'
check_out_contains "server /api/setup-local dry-run" 'torch' curl -s -X POST http://127.0.0.1:18765/api/setup-local -H 'Content-Type: application/json' -d '{"dry_run":true}'
check_out_contains "server /api/setup-local/status" '"state"' curl -s http://127.0.0.1:18765/api/setup-local/status
check_out_contains "server /api/mix synthesize_missing" '"synthesized"' curl -s -X POST http://127.0.0.1:18765/api/mix -H 'Content-Type: application/json' -d "{\"scene_events_path\":\"$ROOT/examples/scene_events.json\",\"audio_dir\":\"$TMP/api-empty-audio\",\"output_path\":\"output/api-proc-master.wav\",\"sample_rate\":48000,\"synthesize_missing\":true}"
check "server /api/audio serves master wav" bash -c "curl -sf -o /dev/null -w '%{content_type}' http://127.0.0.1:18765/api/audio/api-proc-master.wav | grep -q audio/wav"
check "server /api/audio rejects path traversal" bash -c "curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:18765/api/audio/..%2F..%2Fetc%2Fpasswd | grep -qE '400|404'"
check_out_contains "server /api/generate procedural" 'output_path' curl -s -X POST http://127.0.0.1:18765/api/generate -H 'Content-Type: application/json' -d '{"prompt":"metal door slams","backend":"procedural","duration_seconds":2,"output_path":"output/api-proc.wav"}'
kill "$SERVER_PID" 2>/dev/null; SERVER_PID=""; wait 2>/dev/null; true

# 13. UI style rules (Step 2.3 — NO AI SLOP)
check_not_contains "UI has no linear gradient" "linear-gradient" "$ROOT/static/index.html"
check_not_contains "UI has no radial gradient" "radial-gradient" "$ROOT/static/index.html"
check "UI has no emoji" python3 -c "
import re
html = open('$ROOT/static/index.html', encoding='utf-8').read()
assert not re.search(r'[\U0001F300-\U0001FAFF\u2600-\u27BF]', html), 'emoji found'
"
check_out_contains "UI uses studio palette #09090b" "#09090b" grep -F "#09090b" "$ROOT/static/index.html"
check_out_contains "UI uses border #27272a" "#27272a" grep -F "#27272a" "$ROOT/static/index.html"
check_out_contains "UI has canvas waveform" "waveform" grep -F "waveform" "$ROOT/static/index.html"

# 14. Docs + workflows
check_out_contains "README has Mermaid diagram" '```mermaid' grep -F '```mermaid' "$ROOT/README.md"
check_out_contains "README links firdavss-09/sonic3d" "firdavss-09/sonic3d" grep -F "firdavss-09/sonic3d" "$ROOT/README.md"
check_out_contains "README documents procedural synth" "Procedural Foley Synthesizer" grep -F "Procedural Foley Synthesizer" "$ROOT/README.md"
check "CI workflow is valid YAML" yaml_ok "$ROOT/.github/workflows/ci.yml" CI
check "Release workflow is valid YAML" yaml_ok "$ROOT/.github/workflows/release.yml" Release
check_out_contains "CI workflow runs smoke test" "smoke-test.sh" grep -F "smoke-test.sh" "$ROOT/.github/workflows/ci.yml"
check_out_contains "Release workflow triggers on tags" 'v*' grep -F "v*" "$ROOT/.github/workflows/release.yml"

echo
echo "== $PASS passed, $FAIL failed =="
[ "$FAIL" -eq 0 ]
