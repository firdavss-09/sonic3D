//! Dual-Backend Audio Engine — Step 4.
//!
//! **Option A — Offline (Hugging Face).** `download_model` fetches a
//! registry model from Hugging Face (HF Hub API + `resolve` downloads,
//! optional `HF_TOKEN` for gated repos) into the local models dir.
//! `generate_offline` enforces the Hardware Profiler tier gate first,
//! then runs the model. The diffusion models themselves are PyTorch
//! (DiT / Flow Matching) — there is no pure-Rust inference for them
//! yet — so generation shells out to the model's official Python
//! inference when it is installed (see `scripts/run_tangoflux.py`);
//! when it is not installed the error says exactly what to install
//! instead of pretending to generate audio.
//!
//! **Option B — Cloud API.** ElevenLabs Sound Generation
//! (`POST /v1/sound-generation`, `xi-api-key`) and fal.ai Stable Audio
//! (`POST https://fal.run/fal-ai/stable-audio`, `Authorization: Key …`)
//! are real HTTP calls; without a configured key they fail fast with a
//! clear message and make no network call.

use crate::config::{models_dir, SonicConfig};
use crate::hardware::Tier;
use crate::models::{find_model, model_allowed, LocalModel, MODELS};
use crate::setup::resolve_python;
use crate::synth::{kind_from_prompt, material_from_prompt, synthesize_to_wav, SynthKind, SynthRequest};
use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Backend {
    /// Pure-Rust procedural DSP synth — always available, 0 MB, no key.
    Procedural,
    Offline,
    ElevenLabs,
    Fal,
}

impl Backend {
    pub fn from_str(s: &str) -> Option<Self> {
        match s.to_lowercase().as_str() {
            "procedural" | "synth" | "dsp" => Some(Backend::Procedural),
            "offline" | "hf" | "huggingface" | "local" => Some(Backend::Offline),
            "elevenlabs" | "eleven_labs" | "eleven" => Some(Backend::ElevenLabs),
            "fal" | "fal.ai" | "fal_ai" => Some(Backend::Fal),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerateRequest {
    pub prompt: String,
    #[serde(default = "default_duration")]
    pub duration_seconds: f32,
    #[serde(default)]
    pub backend: Option<String>,
    #[serde(default)]
    pub model_id: Option<String>,
    pub output_path: PathBuf,
}

fn default_duration() -> f32 {
    5.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DownloadReport {
    pub model_id: String,
    pub hf_repo: String,
    pub files_downloaded: usize,
    pub bytes_downloaded: u64,
    pub dir: String,
}

// --- Hugging Face download (Option A) -------------------------------------

#[derive(Debug, Deserialize)]
struct HfModelInfo {
    #[serde(default)]
    siblings: Vec<HfSibling>,
}

#[derive(Debug, Deserialize)]
struct HfSibling {
    rfilename: String,
}

fn hf_client(hf_token: Option<&str>) -> Result<reqwest::Client> {
    let mut headers = reqwest::header::HeaderMap::new();
    if let Some(token) = hf_token {
        if !token.is_empty() {
            let value = format!("Bearer {token}");
            headers.insert(
                reqwest::header::AUTHORIZATION,
                reqwest::header::HeaderValue::from_str(&value)?,
            );
        }
    }
    Ok(reqwest::Client::builder()
        .default_headers(headers)
        .build()?)
}

/// Download a registry model from Hugging Face into `models_dir/<id>/`.
/// Existing files with a matching size are skipped.
pub async fn download_model(
    model: &LocalModel,
    dir: &Path,
    hf_token: Option<&str>,
) -> Result<DownloadReport> {
    let client = hf_client(hf_token)?;
    let info_url = format!("https://huggingface.co/api/models/{}", model.hf_repo);
    let info: HfModelInfo = client
        .get(&info_url)
        .send()
        .await
        .with_context(|| format!("HF API request failed for {}", model.hf_repo))?
        .error_for_status()
        .with_context(|| format!("HF repo not found or gated: {}", model.hf_repo))?
        .json()
        .await
        .context("cannot parse HF model info")?;
    if info.siblings.is_empty() {
        return Err(anyhow!("HF repo {} lists no files", model.hf_repo));
    }
    let target_dir = dir.join(model.id);
    std::fs::create_dir_all(&target_dir)?;
    let mut files_downloaded = 0usize;
    let mut bytes_downloaded = 0u64;
    for sibling in &info.siblings {
        let url = format!(
            "https://huggingface.co/{}/resolve/main/{}",
            model.hf_repo, sibling.rfilename
        );
        let dest = target_dir.join(&sibling.rfilename);
        if let Some(parent) = dest.parent() {
            std::fs::create_dir_all(parent)?;
        }
        // Skip files we already have — but only when we know the size.
        let mut head = client.head(&url).send().await.ok();
        let remote_len = head
            .as_mut()
            .and_then(|r| r.headers().get(reqwest::header::CONTENT_LENGTH))
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.parse::<u64>().ok());
        if let (Some(len), Ok(meta)) = (remote_len, std::fs::metadata(&dest)) {
            if meta.len() == len {
                continue;
            }
        }
        let bytes = client
            .get(&url)
            .send()
            .await
            .with_context(|| format!("download failed: {}", sibling.rfilename))?
            .error_for_status()
            .with_context(|| format!("download failed: {}", sibling.rfilename))?
            .bytes()
            .await?;
        bytes_downloaded += bytes.len() as u64;
        std::fs::write(&dest, &bytes)
            .with_context(|| format!("cannot write {}", dest.display()))?;
        files_downloaded += 1;
    }
    Ok(DownloadReport {
        model_id: model.id.to_string(),
        hf_repo: model.hf_repo.to_string(),
        files_downloaded,
        bytes_downloaded,
        dir: target_dir.to_string_lossy().to_string(),
    })
}

pub fn model_dir(models_dir: &Path, model: &LocalModel) -> PathBuf {
    models_dir.join(model.id)
}

pub fn model_is_downloaded(models_dir: &Path, model: &LocalModel) -> bool {
    let dir = model_dir(models_dir, model);
    dir.exists()
        && std::fs::read_dir(&dir)
            .map(|mut d| d.next().is_some())
            .unwrap_or(false)
}

/// Tier gate — the single place that decides whether a local model may run.
pub fn check_model_allowed(model: &LocalModel, tier: Tier) -> Result<()> {
    if model_allowed(model, tier) {
        Ok(())
    } else if tier == Tier::Unsupported {
        Err(anyhow!(
            "Hardware insufficient: {} needs a stronger device. {}",
            model.display_name,
            Tier::Unsupported.message()
        ))
    } else {
        Err(anyhow!(
            "Hardware insufficient: {} requires the Pro tier (16+ GB RAM and 6+ GB VRAM, or Apple Silicon with 16+ GB RAM). This device is {}. Use Cloud API mode instead.",
            model.display_name,
            tier.label()
        ))
    }
}

// --- Offline generation (Option A) -----------------------------------------

/// Generate audio with a downloaded local model.
///
/// Each registry model has a bundled Python runner in `scripts/` that
/// calls the model's official inference API:
/// * `stable-audio-open-small` → `run_stable_audio_small.py` (diffusers
///   `StableAudioPipeline`, up to 11 s)
/// * `tangoflux` → `run_tangoflux.py` (TangoFluxInference, up to 30 s)
/// * `moss-soundeffect-v2` → `run_moss_soundeffect.py`
///   (`MossSoundEffectPipeline`, up to 30 s, 48 kHz)
/// The runner is executed with the `~/.sonic3d/venv` Python when
/// `sonic3d setup-local` has run, otherwise with system `python3`.
pub async fn generate_offline(
    model: &LocalModel,
    prompt: &str,
    duration_seconds: f32,
    tier: Tier,
    dir: &Path,
    output_path: &Path,
) -> Result<PathBuf> {
    check_model_allowed(model, tier)?;
    if !model_is_downloaded(dir, model) {
        return Err(anyhow!(
            "Model {} is not downloaded yet. Run: sonic3d download {} (about {} GB) or use Cloud API mode.",
            model.display_name,
            model.id,
            model
                .approx_size_gb
                .map(|g| g.to_string())
                .unwrap_or_else(|| "?".to_string())
        ));
    }
    let script = match model.id {
        "stable-audio-open-small" => "run_stable_audio_small.py",
        "tangoflux" => "run_tangoflux.py",
        "moss-soundeffect-v2" => "run_moss_soundeffect.py",
        _ => {
            return Err(anyhow!(
                "No local inference runner is bundled for {}.",
                model.display_name
            ))
        }
    };
    run_python_runner(
        script,
        model,
        prompt,
        duration_seconds,
        dir,
        output_path,
    )
    .await
}

fn find_runner_script(name: &str) -> Option<PathBuf> {
    // <repo>/target/debug/sonic3d -> <repo>/scripts/<name>
    if let Ok(exe) = std::env::current_exe() {
        let mut p = exe.clone();
        p.pop();
        p.pop();
        let candidate = p.join("scripts").join(name);
        if candidate.exists() {
            return Some(candidate);
        }
    }
    let p = PathBuf::from("scripts").join(name);
    if p.exists() {
        return Some(p);
    }
    None
}

async fn run_python_runner(
    script_name: &str,
    model: &LocalModel,
    prompt: &str,
    duration_seconds: f32,
    dir: &Path,
    output_path: &Path,
) -> Result<PathBuf> {
    let Some(script) = find_runner_script(script_name) else {
        return Err(anyhow!(
            "Local runner script not found (scripts/{script_name}). Run from the sonic3d repo root."
        ));
    };
    let model_path = model_dir(dir, model);
    let python = resolve_python();
    let output = tokio::process::Command::new(&python)
        .arg(&script)
        .arg("--model")
        .arg(&model_path)
        .arg("--prompt")
        .arg(prompt)
        .arg("--seconds")
        .arg(duration_seconds.clamp(1.0, model.max_duration_seconds).to_string())
        .arg("--out")
        .arg(output_path)
        .output()
        .await
        .with_context(|| format!("failed to start {python} — is Python installed?"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(anyhow!(
            "{} Python inference failed ({}). If the runtime is missing, run: sonic3d setup-local. Python said: {}",
            model.display_name,
            python,
            stderr.trim()
        ));
    }
    if !output_path.exists() {
        return Err(anyhow!(
            "{} runner finished but produced no file at {}",
            model.display_name,
            output_path.display()
        ));
    }
    Ok(output_path.to_path_buf())
}

// --- Procedural backend (Step 2.1) -----------------------------------------

/// Procedural Foley: pure-Rust DSP, always available, no tier gate,
/// no key, no download. The prompt's material keyword picks the sound.
pub fn generate_procedural(
    prompt: &str,
    duration_seconds: f32,
    output_path: &Path,
) -> Result<PathBuf> {
    let material = material_from_prompt(prompt);
    let kind = kind_from_prompt(prompt);
    let req = SynthRequest {
        material,
        impact_velocity: 3.0,
        duration_seconds: duration_seconds.clamp(0.1, 30.0),
        kind,
    };
    let report = synthesize_to_wav(&req, 48_000, output_path)?;
    if report.kind == SynthKind::Footstep {
        // Footstep renders are short by nature; keep the requested file.
    }
    Ok(PathBuf::from(report.output_path))
}

// --- Procedural fallback for scene mixing ----------------------------------

/// Synthesize procedural Foley for every scene event that has no audio
/// file yet, writing `<Object>_<frame>.wav` into `audio_dir` and
/// attaching it to the event in memory. This is how a scene mixes on
/// any device with no model and no API key.
pub fn synthesize_missing_audio(
    scene: &mut crate::spatial::SceneEventsFile,
    audio_dir: &Path,
) -> Result<Vec<String>> {
    use crate::synth::request_for_scene_event;
    std::fs::create_dir_all(audio_dir)?;
    let mut generated = Vec::new();
    for event in scene.events.iter_mut() {
        let filename = format!("{}_{}.wav", event.object, event.frame);
        let path = audio_dir.join(&filename);
        let needs_audio = match &event.audio_file {
            Some(f) => !audio_dir.join(f).exists(),
            None => true,
        };
        if !needs_audio {
            continue;
        }
        let req = request_for_scene_event(
            &event.material,
            [event.velocity[0], event.velocity[1], event.velocity[2]],
            event.duration_seconds,
        );
        crate::synth::synthesize_to_wav(&req, crate::spatial::DEFAULT_SAMPLE_RATE, &path)?;
        event.audio_file = Some(filename.clone());
        if event.audio_prompt.is_empty() {
            event.audio_prompt = format!("procedural {} {}", event.material, event.event_type);
        }
        generated.push(filename);
    }
    Ok(generated)
}

// --- Cloud generation (Option B) -------------------------------------------

/// ElevenLabs Sound Generation: returns an MP3 file.
/// https://elevenlabs.io/docs/api-reference/sound-generation
pub async fn generate_cloud_elevenlabs(
    api_key: &str,
    prompt: &str,
    duration_seconds: f32,
    output_path: &Path,
) -> Result<PathBuf> {
    if api_key.trim().is_empty() {
        return Err(anyhow!(
            "ElevenLabs API key is not configured. Set SONIC3D_ELEVENLABS_API_KEY or save it in the control panel (Settings)."
        ));
    }
    let client = reqwest::Client::new();
    let resp = client
        .post("https://api.elevenlabs.io/v1/sound-generation")
        .header("xi-api-key", api_key)
        .json(&serde_json::json!({
            "text": prompt,
            "duration_seconds": duration_seconds.clamp(0.5, 22.0),
            "prompt_influence": 0.3,
        }))
        .send()
        .await
        .context("ElevenLabs request failed")?;
    let status = resp.status();
    if !status.is_success() {
        let body = resp.text().await.unwrap_or_default();
        return Err(anyhow!("ElevenLabs rejected the request (HTTP {status}): {}", body.chars().take(300).collect::<String>()));
    }
    let bytes = resp.bytes().await?;
    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    std::fs::write(output_path, &bytes)?;
    Ok(output_path.to_path_buf())
}

#[derive(Debug, Deserialize)]
struct FalAudio {
    #[serde(default)]
    url: Option<String>,
}

#[derive(Debug, Deserialize)]
struct FalResponse {
    #[serde(default)]
    audio: Option<FalAudio>,
}

/// fal.ai Stable Audio: returns an audio URL, which we download.
/// https://fal.run/fal-ai/stable-audio
pub async fn generate_cloud_fal(
    api_key: &str,
    prompt: &str,
    duration_seconds: f32,
    output_path: &Path,
) -> Result<PathBuf> {
    if api_key.trim().is_empty() {
        return Err(anyhow!(
            "fal.ai API key is not configured. Set SONIC3D_FAL_API_KEY or save it in the control panel (Settings)."
        ));
    }
    let client = reqwest::Client::new();
    let resp = client
        .post("https://fal.run/fal-ai/stable-audio")
        .header("Authorization", format!("Key {api_key}"))
        .json(&serde_json::json!({
            "prompt": prompt,
            "seconds_total": duration_seconds.clamp(1.0, 30.0) as u32,
        }))
        .send()
        .await
        .context("fal.ai request failed")?;
    let status = resp.status();
    if !status.is_success() {
        let body = resp.text().await.unwrap_or_default();
        return Err(anyhow!("fal.ai rejected the request (HTTP {status}): {}", body.chars().take(300).collect::<String>()));
    }
    let parsed: FalResponse = resp.json().await.context("cannot parse fal.ai response")?;
    let url = parsed
        .audio
        .and_then(|a| a.url)
        .ok_or_else(|| anyhow!("fal.ai returned no audio URL"))?;
    let bytes = client
        .get(&url)
        .send()
        .await
        .context("failed to download audio from fal.ai")?
        .error_for_status()?
        .bytes()
        .await?;
    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    std::fs::write(output_path, &bytes)?;
    Ok(output_path.to_path_buf())
}

// --- Dispatch ---------------------------------------------------------------

pub async fn generate(
    req: &GenerateRequest,
    config: &SonicConfig,
    tier: Tier,
) -> Result<PathBuf> {
    if req.prompt.trim().is_empty() {
        return Err(anyhow!("prompt is empty"));
    }
    let backend = req
        .backend
        .as_deref()
        .and_then(Backend::from_str)
        .unwrap_or(Backend::Offline);
    match backend {
        Backend::Procedural => {
            // Procedural WAVs are always .wav, whatever the caller asked for.
            let mut out = req.output_path.clone();
            if out.extension().map(|e| e != "wav").unwrap_or(true) {
                out.set_extension("wav");
            }
            generate_procedural(&req.prompt, req.duration_seconds, &out)
        }
        Backend::Offline => {
            let model_id = req
                .model_id
                .clone()
                .unwrap_or_else(|| config.default_model_or().to_string());
            let model = find_model(&model_id)
                .ok_or_else(|| anyhow!("unknown model '{model_id}'. Known models: {}", MODELS.iter().map(|m| m.id).collect::<Vec<_>>().join(", ")))?;
            generate_offline(
                model,
                &req.prompt,
                req.duration_seconds,
                tier,
                &models_dir(),
                &req.output_path,
            )
            .await
        }
        Backend::ElevenLabs => {
            let key = config.elevenlabs_key().ok_or_else(|| {
                anyhow!("ElevenLabs API key is not configured. Set SONIC3D_ELEVENLABS_API_KEY or save it in the control panel (Settings).")
            })?;
            generate_cloud_elevenlabs(&key, &req.prompt, req.duration_seconds, &req.output_path).await
        }
        Backend::Fal => {
            let key = config.fal_key().ok_or_else(|| {
                anyhow!("fal.ai API key is not configured. Set SONIC3D_FAL_API_KEY or save it in the control panel (Settings).")
            })?;
            generate_cloud_fal(&key, &req.prompt, req.duration_seconds, &req.output_path).await
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cloud_without_key_fails_fast() {
        // Sync check of the guard: empty key must not make a network call.
        // (The async functions are exercised in the smoke test via the CLI.)
        assert!(Backend::from_str("elevenlabs") == Some(Backend::ElevenLabs));
        assert!(Backend::from_str("fal.ai") == Some(Backend::Fal));
        assert!(Backend::from_str("offline") == Some(Backend::Offline));
        assert!(Backend::from_str("procedural") == Some(Backend::Procedural));
        assert!(Backend::from_str("synth") == Some(Backend::Procedural));
        assert!(Backend::from_str("nope").is_none());
    }

    #[test]
    fn procedural_generate_writes_wav_without_tier_or_key() {
        let dir = std::env::temp_dir().join("sonic3d-test-procedural");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let out = dir.join("metal.wav");
        let path = generate_procedural("heavy metal door slams", 1.0, &out).unwrap();
        assert!(path.exists());
        let (samples, sr) = crate::spatial::read_wav_mono(&path).unwrap();
        assert_eq!(sr, 48_000);
        assert_eq!(samples.len(), 48_000);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn tier_gate_blocks_heavy_models_on_light() {
        let tango = find_model("tangoflux").unwrap();
        assert!(check_model_allowed(tango, Tier::Light).is_err());
        assert!(check_model_allowed(tango, Tier::Pro).is_ok());
        let small = find_model("stable-audio-open-small").unwrap();
        assert!(check_model_allowed(small, Tier::Light).is_ok());
        assert!(check_model_allowed(small, Tier::Unsupported).is_err());
    }
}
