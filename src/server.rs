//! Web control panel (Step 4) — Axum server + embedded static UI.
//!
//! Routes:
//! * `GET /` — control panel (embedded `static/index.html`)
//! * `GET /health` — `{"status":"ok"}`
//! * `GET /api/profile` — live HardwareProfile (RAM / CPU / GPU / tier)
//! * `GET /api/models` — model registry with tier gating per model
//! * `GET /api/config` — cloud-key status (masked, never the raw key)
//! * `POST /api/config` — save keys / defaults (empty key fields are ignored)
//! * `POST /api/download` — `{"model_id"}` → HF download report
//! * `POST /api/generate` — `{"prompt","duration_seconds","backend","model_id","output_path"}`
//! * `POST /api/mix` — `{"scene_events_path","audio_dir","output_path","sample_rate"}`

use crate::config::{config_status, load_config, save_config};
use crate::generator::{download_model, generate, GenerateRequest};
use crate::hardware::{profile, HardwareProfile, Tier};
use crate::models::{find_model, model_statuses};
use crate::setup::{plan, read_status, run_setup};
use crate::spatial::{
    load_scene_events, material_prompt, mix_tracks, tracks_from_scene, Listener, Vec3,
    DEFAULT_SAMPLE_RATE,
};
use crate::synth::{synthesize_to_wav, SynthKind, SynthRequest};
use anyhow::Result;
use axum::{
    body::Body,
    extract::{Path as AxumPath, State},
    http::{header, StatusCode},
    response::{Html, IntoResponse, Json, Response},
    routing::{get, post},
    Router,
};
use rust_embed::RustEmbed;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::Arc;

#[derive(RustEmbed)]
#[folder = "static"]
struct StaticAssets;

#[derive(Clone)]
pub struct AppState {
    pub tier: Tier,
    pub profile: HardwareProfile,
}

#[derive(Debug, Serialize)]
struct ApiError {
    error: String,
}

fn err(status: StatusCode, msg: String) -> (StatusCode, Json<ApiError>) {
    (status, Json(ApiError { error: msg }))
}

async fn index() -> impl IntoResponse {
    match StaticAssets::get("index.html") {
        Some(file) => Html(String::from_utf8_lossy(&file.data).to_string()).into_response(),
        None => (StatusCode::NOT_FOUND, "control panel not embedded").into_response(),
    }
}

async fn health() -> Json<serde_json::Value> {
    Json(serde_json::json!({"status": "ok", "service": "sonic3d"}))
}

async fn api_profile(State(state): State<Arc<AppState>>) -> Json<HardwareProfile> {
    Json(state.profile.clone())
}

async fn api_models(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let dir = crate::config::models_dir();
    Json(serde_json::json!({
        "tier": state.tier,
        "models": model_statuses(state.tier, &dir),
    }))
}

async fn api_config_get() -> Json<crate::config::ConfigStatus> {
    Json(config_status(&load_config()))
}

#[derive(Debug, Deserialize)]
struct ConfigUpdate {
    elevenlabs_api_key: Option<String>,
    fal_api_key: Option<String>,
    hf_token: Option<String>,
    default_model: Option<String>,
    default_backend: Option<String>,
}

async fn api_config_post(
    Json(update): Json<ConfigUpdate>,
) -> Result<Json<crate::config::ConfigStatus>, (StatusCode, Json<ApiError>)> {
    let mut config = load_config();
    // Empty strings mean "leave unchanged" — keys are never cleared here.
    if let Some(k) = update.elevenlabs_api_key {
        if !k.trim().is_empty() {
            config.elevenlabs_api_key = Some(k.trim().to_string());
        }
    }
    if let Some(k) = update.fal_api_key {
        if !k.trim().is_empty() {
            config.fal_api_key = Some(k.trim().to_string());
        }
    }
    if let Some(k) = update.hf_token {
        if !k.trim().is_empty() {
            config.hf_token = Some(k.trim().to_string());
        }
    }
    if let Some(m) = update.default_model {
        if !m.trim().is_empty() && find_model(&m).is_some() {
            config.default_model = m.trim().to_string();
        }
    }
    if let Some(b) = update.default_backend {
        if !b.trim().is_empty() {
            config.default_backend = b.trim().to_string();
        }
    }
    save_config(&config).map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(config_status(&config)))
}

#[derive(Debug, Deserialize)]
struct DownloadRequest {
    model_id: String,
}

async fn api_download(
    State(state): State<Arc<AppState>>,
    Json(req): Json<DownloadRequest>,
) -> Result<Json<crate::generator::DownloadReport>, (StatusCode, Json<ApiError>)> {
    let model = find_model(&req.model_id)
        .ok_or_else(|| err(StatusCode::BAD_REQUEST, format!("unknown model '{}'", req.model_id)))?;
    crate::generator::check_model_allowed(model, state.tier)
        .map_err(|e| err(StatusCode::FORBIDDEN, e.to_string()))?;
    let config = load_config();
    let dir = crate::config::models_dir();
    download_model(model, &dir, config.hf_token().as_deref())
        .await
        .map(Json)
        .map_err(|e| err(StatusCode::BAD_GATEWAY, e.to_string()))
}

#[derive(Debug, Deserialize)]
struct MixRequest {
    scene_events_path: PathBuf,
    audio_dir: PathBuf,
    #[serde(default)]
    output_path: Option<PathBuf>,
    #[serde(default)]
    sample_rate: Option<u32>,
    /// Synthesize procedural Foley for events that have no audio yet.
    #[serde(default)]
    synthesize_missing: bool,
}

async fn api_mix(
    Json(req): Json<MixRequest>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<ApiError>)> {
    let mut scene = load_scene_events(&req.scene_events_path)
        .map_err(|e| err(StatusCode::BAD_REQUEST, e.to_string()))?;
    let mut synthesized: Vec<String> = Vec::new();
    if req.synthesize_missing {
        synthesized = crate::generator::synthesize_missing_audio(&mut scene, &req.audio_dir)
            .map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    }
    let (tracks, missing) = tracks_from_scene(&scene, &req.audio_dir)
        .map_err(|e| err(StatusCode::BAD_REQUEST, e.to_string()))?;
    if tracks.is_empty() {
        return Err(err(
            StatusCode::BAD_REQUEST,
            format!(
                "no usable audio tracks: {} event(s) without audio. Generate the Foley first (see missing list).",
                missing.len()
            ),
        ));
    }
    let cam = Vec3::new(
        scene.camera_position[0],
        scene.camera_position[1],
        scene.camera_position[2],
    );
    let fwd = scene
        .camera_forward
        .map(|f| Vec3::new(f[0], f[1], f[2]))
        .unwrap_or_else(|| Vec3::new(0.0, -1.0, 0.0));
    let listener = Listener::new(cam, fwd, Vec3::new(0.0, 0.0, 1.0));
    let out = req
        .output_path
        .unwrap_or_else(|| PathBuf::from("master_foley.wav"));
    let sr = req.sample_rate.unwrap_or(DEFAULT_SAMPLE_RATE);
    let report = mix_tracks(&tracks, &listener, sr, &out)
        .map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    // Suggested prompts for events that still need Foley, by material.
    let suggested_prompts: Vec<serde_json::Value> = scene
        .events
        .iter()
        .filter(|e| e.audio_file.is_none())
        .map(|e| {
            serde_json::json!({
                "object": e.object,
                "frame": e.frame,
                "prompt": if e.audio_prompt.is_empty() { material_prompt(&e.material) } else { e.audio_prompt.clone() },
            })
        })
        .collect();
    Ok(Json(serde_json::json!({
        "report": report,
        "missing_audio": missing,
        "synthesized": synthesized,
        "suggested_prompts": suggested_prompts,
    })))
}

async fn api_scene_demo() -> Json<serde_json::Value> {
    let text = include_str!("../examples/scene_events.json");
    match serde_json::from_str::<serde_json::Value>(text) {
        Ok(v) => Json(v),
        Err(_) => Json(serde_json::json!({"events": []})),
    }
}

async fn api_synth(
    Json(mut req): Json<SynthRequest>,
) -> Result<Json<crate::synth::SynthReport>, (StatusCode, Json<ApiError>)> {
    if req.material.trim().is_empty() {
        req.material = "wood".to_string();
    }
    let out = PathBuf::from(format!(
        "output/synth-{}-{}.wav",
        req.material,
        match req.kind {
            SynthKind::Impact => "impact",
            SynthKind::Footstep => "footstep",
        }
    ));
    synthesize_to_wav(&req, DEFAULT_SAMPLE_RATE, &out)
        .map(Json)
        .map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))
}

#[derive(Debug, Deserialize)]
struct SetupLocalRequest {
    #[serde(default)]
    with_cuda: bool,
    #[serde(default)]
    with_moss: bool,
    #[serde(default)]
    dry_run: bool,
}

async fn api_setup_local(
    Json(req): Json<SetupLocalRequest>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<ApiError>)> {
    if req.dry_run {
        return Ok(Json(serde_json::json!({ "plan": plan(req.with_cuda, req.with_moss) })));
    }
    let status = read_status();
    if status.state == "running" {
        return Ok(Json(serde_json::json!({ "started": false, "reason": "setup already running" })));
    }
    let (with_cuda, with_moss) = (req.with_cuda, req.with_moss);
    std::thread::spawn(move || {
        let _ = run_setup(with_cuda, with_moss);
    });
    Ok(Json(serde_json::json!({ "started": true })))
}

async fn api_setup_local_status() -> Json<crate::setup::SetupStatus> {
    let mut status = read_status();
    if status.venv_python.is_none() {
        let py = crate::setup::venv_python();
        if py.exists() {
            status.venv_python = Some(py.to_string_lossy().to_string());
            status.installed = true;
        }
    }
    status.packages = crate::setup::check_packages();
    Json(status)
}

/// Serve a generated audio file by bare filename (no subdirectories,
/// no `..`). Files live in `./output/` (or the working directory).
async fn api_audio(
    AxumPath(file): AxumPath<String>,
) -> Result<Response, (StatusCode, Json<ApiError>)> {
    if file.contains('/') || file.contains('\\') || file.contains("..") {
        return Err(err(StatusCode::BAD_REQUEST, "invalid audio file name".to_string()));
    }
    let candidates = [PathBuf::from("output").join(&file), PathBuf::from(&file)];
    let path = candidates
        .iter()
        .find(|p| p.exists())
        .ok_or_else(|| err(StatusCode::NOT_FOUND, format!("audio file not found: {file}")))?;
    let bytes = std::fs::read(path).map_err(|e| err(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let content_type = if file.ends_with(".mp3") {
        "audio/mpeg"
    } else {
        "audio/wav"
    };
    Ok(Response::builder()
        .header(header::CONTENT_TYPE, content_type)
        .body(Body::from(bytes))
        .unwrap())
}

async fn api_generate(
    State(state): State<Arc<AppState>>,
    Json(mut req): Json<GenerateRequest>,
) -> Result<Json<serde_json::Value>, (StatusCode, Json<ApiError>)> {
    if req.output_path.as_os_str().is_empty() {
        req.output_path = PathBuf::from(format!(
            "output/foley-{}.wav",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0)
        ));
    }
    let config = load_config();
    let path = generate(&req, &config, state.tier)
        .await
        .map_err(|e| err(StatusCode::BAD_GATEWAY, e.to_string()))?;
    Ok(Json(serde_json::json!({"output_path": path})))
}

pub fn router(state: AppState) -> Router {
    Router::new()
        .route("/", get(index))
        .route("/health", get(health))
        .route("/api/profile", get(api_profile))
        .route("/api/models", get(api_models))
        .route("/api/config", get(api_config_get).post(api_config_post))
        .route("/api/download", post(api_download))
        .route("/api/generate", post(api_generate))
        .route("/api/mix", post(api_mix))
        .route("/api/synth", post(api_synth))
        .route("/api/scene", get(api_scene_demo))
        .route("/api/audio/{file}", get(api_audio))
        .route("/api/setup-local", post(api_setup_local))
        .route("/api/setup-local/status", get(api_setup_local_status))
        .with_state(Arc::new(state))
}

pub async fn serve(host: &str, port: u16) -> Result<()> {
    let prof = profile();
    tracing::info!(
        "hardware: {:.1} GB RAM, {} CPU cores, GPU: {}, tier: {}",
        prof.total_ram_gb(),
        prof.cpu_cores_logical,
        prof.gpu_name(),
        prof.tier
    );
    let state = AppState {
        tier: prof.tier,
        profile: prof,
    };
    let app = router(state);
    let listener = tokio::net::TcpListener::bind(format!("{host}:{port}")).await?;
    tracing::info!("sonic3d control panel: http://{host}:{port}");
    axum::serve(listener, app).await?;
    Ok(())
}
