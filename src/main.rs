//! sonic3d — CLI entry point.
//!
//! Commands:
//!   sonic3d profile [--json]
//!   sonic3d models [--json]
//!   sonic3d download <model-id>
//!   sonic3d generate --prompt "..." [--backend offline|elevenlabs|fal]
//!                    [--model <id>] [--duration 5] [--out <path>]
//!   sonic3d mix --scene <scene_events.json> --audio-dir <dir>
//!               [--out master_foley.wav] [--sr 48000]
//!   sonic3d demo-mix [--out master_foley.wav]
//!   sonic3d config --show
//!   sonic3d serve [--host 127.0.0.1] [--port 8765]
//! With no command, `serve` starts (the Web/TUI control panel).

mod config;
mod generator;
mod hardware;
mod models;
mod server;
mod setup;
mod spatial;
mod synth;

use anyhow::{anyhow, Result};
use std::path::PathBuf;

fn flag_value(args: &[String], name: &str) -> Option<String> {
    args.windows(2)
        .find(|w| w[0] == name)
        .map(|w| w[1].clone())
        .or_else(|| {
            args.iter().find_map(|a| {
                a.strip_prefix(&format!("{name}="))
                    .map(|v| v.to_string())
            })
        })
}

fn has_flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

fn print_help() {
    println!("sonic3d 0.1.0 — 3D Physics + Spatial Audio + Dual-Mode AI Foley for Blender");
    println!();
    println!("Commands:");
    println!("  profile [--json]              Show hardware profile and tier");
    println!("  models [--json]               List local models and tier gating");
    println!("  download <model-id>           Download a model from Hugging Face");
    println!("  generate --prompt \"...\"      Generate one sound effect");
    println!("    [--backend procedural|offline|elevenlabs|fal] [--model <id>]");
    println!("    [--duration 5] [--out <path>]");
    println!("  synth --material metal [--velocity 3] [--kind impact|footstep]");
    println!("    [--duration 1] [--out <path>]");
    println!("                              Procedural DSP Foley (always available, 0 MB)");
    println!("  setup-local [--dry-run] [--with-cuda] [--with-moss] [--check] [--status]");
    println!("                              Install the local AI runtime into ~/.sonic3d/venv");
    println!("  mix --scene <scene_events.json> --audio-dir <dir>");
    println!("    [--out master_foley.wav] [--sr 48000] [--synth-missing]");
    println!("  demo-mix [--out master_foley.wav]");
    println!("                              Mix two sine test tones (near + far)");
    println!("  config --show                 Show config status (keys masked)");
    println!("  serve [--host 127.0.0.1] [--port 8765]");
    println!("                              Web control panel (default command)");
}

fn print_profile(json: bool) -> Result<()> {
    let prof = hardware::profile();
    if json {
        println!("{}", serde_json::to_string_pretty(&prof)?);
        return Ok(());
    }
    println!("Hardware profile");
    println!("  RAM:      {:.1} GB total / {:.1} GB available", prof.total_ram_gb(), prof.available_ram_gb());
    println!("  CPU:      {} ({} logical / {:?} physical cores)", prof.cpu_brand, prof.cpu_cores_logical, prof.cpu_cores_physical);
    match &prof.gpu {
        Some(g) => println!(
            "  GPU:      {} ({} / {}, VRAM: {})",
            g.name,
            g.backend,
            g.device_type,
            g.vram_bytes
                .map(|b| format!("{:.1} GB ({})", b as f64 / 1_073_741_824.0, g.vram_source.clone().unwrap_or_default()))
                .unwrap_or_else(|| "unknown".to_string())
        ),
        None => println!("  GPU:      none detected"),
    }
    println!("  Apple Silicon: {}", prof.is_apple_silicon);
    println!("  Tier:     {} — {}", prof.tier, prof.tier.message());
    Ok(())
}

fn print_models(json: bool) -> Result<()> {
    let prof = hardware::profile();
    let dir = config::models_dir();
    let statuses = models::model_statuses(prof.tier, &dir);
    if json {
        println!("{}", serde_json::to_string_pretty(&serde_json::json!({
            "tier": prof.tier,
            "models": statuses,
        }))?);
        return Ok(());
    }
    println!("Local models (tier: {})", prof.tier);
    for s in statuses {
        let state = if s.allowed { "open" } else { "blocked" };
        let extra = s
            .blocked_reason
            .clone()
            .unwrap_or_else(|| format!("downloaded: {}", s.downloaded));
        println!("  {:<26} {:<7} {} — {}", s.id, state, s.hf_repo, extra);
    }
    Ok(())
}

fn demo_mix(out: PathBuf) -> Result<()> {
    use spatial::{Listener, Track, Vec3};
    let listener = Listener::new(Vec3::zero(), Vec3::new(0.0, -1.0, 0.0), Vec3::new(0.0, 0.0, 1.0));
    let near = Track {
        samples: spatial::sine_tone(440.0, 1.0, 48_000),
        sample_rate: 48_000,
        source_position: Vec3::new(0.0, -1.0, 0.0),
        source_velocity: Vec3::zero(),
        start_seconds: 0.0,
        gain: 1.0,
    };
    let far = Track {
        samples: spatial::sine_tone(880.0, 1.0, 44_100),
        sample_rate: 44_100,
        source_position: Vec3::new(10.0, -10.0, 0.0),
        source_velocity: Vec3::new(0.0, 5.0, 0.0),
        start_seconds: 0.5,
        gain: 1.0,
    };
    let report = spatial::mix_tracks(&[near, far], &listener, 48_000, &out)?;
    println!(
        "demo mix: {} tracks -> {} ({:.2} s, peak {:.2})",
        report.track_count, report.output_path, report.duration_seconds, report.peak
    );
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .init();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cmd = args.first().map(|s| s.as_str()).unwrap_or("serve");
    match cmd {
        "profile" => print_profile(has_flag(&args, "--json")),
        "models" => print_models(has_flag(&args, "--json")),
        "download" => {
            let model_id = args
                .get(1)
                .ok_or_else(|| anyhow!("usage: sonic3d download <model-id>"))?;
            let model = models::find_model(model_id)
                .ok_or_else(|| anyhow!("unknown model '{model_id}' — see: sonic3d models"))?;
            let prof = hardware::profile();
            generator::check_model_allowed(model, prof.tier)?;
            let cfg = config::load_config();
            let report = generator::download_model(model, &config::models_dir(), cfg.hf_token().as_deref()).await?;
            println!(
                "downloaded {}: {} file(s), {:.1} MB -> {}",
                report.model_id,
                report.files_downloaded,
                report.bytes_downloaded as f64 / 1_048_576.0,
                report.dir
            );
            Ok(())
        }
        "generate" => {
            let prompt = flag_value(&args, "--prompt")
                .ok_or_else(|| anyhow!("usage: sonic3d generate --prompt \"...\" [--backend ...] [--model ...] [--duration 5] [--out <path>]"))?;
            let out = flag_value(&args, "--out").map(PathBuf::from).unwrap_or_else(|| {
                PathBuf::from(format!(
                    "output/foley-{}.wav",
                    std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_secs())
                        .unwrap_or(0)
                ))
            });
            let req = generator::GenerateRequest {
                prompt,
                duration_seconds: flag_value(&args, "--duration")
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(5.0),
                backend: flag_value(&args, "--backend"),
                model_id: flag_value(&args, "--model"),
                output_path: out,
            };
            let cfg = config::load_config();
            let prof = hardware::profile();
            let path = generator::generate(&req, &cfg, prof.tier).await?;
            println!("generated: {}", path.display());
            Ok(())
        }
        "mix" => {
            let scene_path = flag_value(&args, "--scene")
                .ok_or_else(|| anyhow!("usage: sonic3d mix --scene <scene_events.json> --audio-dir <dir> [--out master_foley.wav]"))?;
            let audio_dir = flag_value(&args, "--audio-dir")
                .ok_or_else(|| anyhow!("usage: sonic3d mix --scene <scene_events.json> --audio-dir <dir> [--out master_foley.wav]"))?;
            let out = flag_value(&args, "--out")
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("master_foley.wav"));
            let sr: u32 = flag_value(&args, "--sr").and_then(|v| v.parse().ok()).unwrap_or(spatial::DEFAULT_SAMPLE_RATE);
            let mut scene = spatial::load_scene_events(&PathBuf::from(scene_path))?;
            if has_flag(&args, "--synth-missing") {
                let made = generator::synthesize_missing_audio(&mut scene, &PathBuf::from(&audio_dir))?;
                for f in &made {
                    println!("synthesized (procedural): {f}");
                }
            }
            let (tracks, missing) = spatial::tracks_from_scene(&scene, &PathBuf::from(audio_dir))?;
            for m in &missing {
                eprintln!("warning: {m}");
            }
            if tracks.is_empty() {
                return Err(anyhow!("no usable audio tracks — generate the Foley first"));
            }
            let cam = spatial::Vec3::new(scene.camera_position[0], scene.camera_position[1], scene.camera_position[2]);
            let fwd = scene
                .camera_forward
                .map(|f| spatial::Vec3::new(f[0], f[1], f[2]))
                .unwrap_or_else(|| spatial::Vec3::new(0.0, -1.0, 0.0));
            let listener = spatial::Listener::new(cam, fwd, spatial::Vec3::new(0.0, 0.0, 1.0));
            let report = spatial::mix_tracks(&tracks, &listener, sr, &out)?;
            println!(
                "mixed: {} tracks -> {} ({:.2} s, peak {:.2})",
                report.track_count, report.output_path, report.duration_seconds, report.peak
            );
            Ok(())
        }
        "demo-mix" => {
            let out = flag_value(&args, "--out")
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("master_foley.wav"));
            demo_mix(out)
        }
        "synth" => {
            let material = flag_value(&args, "--material").unwrap_or_else(|| "wood".to_string());
            let kind = match flag_value(&args, "--kind").as_deref() {
                Some("footstep") | Some("step") => synth::SynthKind::Footstep,
                _ => synth::SynthKind::Impact,
            };
            let req = synth::SynthRequest {
                material,
                impact_velocity: flag_value(&args, "--velocity").and_then(|v| v.parse().ok()).unwrap_or(3.0),
                duration_seconds: flag_value(&args, "--duration").and_then(|v| v.parse().ok()).unwrap_or(1.0),
                kind,
            };
            let out = flag_value(&args, "--out")
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("synth.wav"));
            let report = synth::synthesize_to_wav(&req, spatial::DEFAULT_SAMPLE_RATE, &out)?;
            println!(
                "synthesized: {} ({} {:?}, {:.2} s, peak {:.2}, rms {:.2})",
                report.output_path, report.material, report.kind, report.duration_seconds, report.peak, report.rms
            );
            Ok(())
        }
        "setup-local" => {
            if has_flag(&args, "--status") {
                let status = setup::read_status();
                println!("{}", serde_json::to_string_pretty(&status)?);
                return Ok(());
            }
            if has_flag(&args, "--check") {
                let status = setup::read_status();
                println!("venv python: {}", setup::resolve_python());
                println!("installed: {}", status.installed);
                println!("packages found: {}", setup::check_packages().join(", "));
                return Ok(());
            }
            let with_cuda = has_flag(&args, "--with-cuda");
            let with_moss = has_flag(&args, "--with-moss");
            if has_flag(&args, "--dry-run") {
                let p = setup::plan(with_cuda, with_moss);
                println!("{}", serde_json::to_string_pretty(&p)?);
                return Ok(());
            }
            let status = setup::run_setup(with_cuda, with_moss)?;
            println!("setup-local: {} — {}", status.state, status.detail);
            println!("venv python: {}", status.venv_python.unwrap_or_default());
            Ok(())
        }
        "config" => {
            if has_flag(&args, "--show") {
                let cfg = config::load_config();
                println!("{}", serde_json::to_string_pretty(&config::config_status(&cfg))?);
                Ok(())
            } else {
                print_help();
                Ok(())
            }
        }
        "serve" => {
            let host = flag_value(&args, "--host").unwrap_or_else(|| "127.0.0.1".to_string());
            let port: u16 = flag_value(&args, "--port").and_then(|v| v.parse().ok()).unwrap_or(8765);
            server::serve(&host, port).await
        }
        "--help" | "-h" | "help" => {
            print_help();
            Ok(())
        }
        other => Err(anyhow!("unknown command '{other}' — see: sonic3d --help")),
    }
}
