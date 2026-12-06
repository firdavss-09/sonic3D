//! Local AI runtime setup — Step 2.2.
//!
//! `sonic3d setup-local` creates an isolated virtual environment at
//! `~/.sonic3d/venv` (never touching the user's system Python) and
//! installs the libraries the three local runners need:
//! torch (+ torchaudio), diffusers, transformers, soundfile, and the
//! TangoFlux package from GitHub. MOSS-SoundEffect is optional
//! (`--with-moss`: clones OpenMOSS/MOSS-TTS and installs
//! `moss_soundeffect_v2`).
//!
//! CPU is the default (works everywhere, slow for diffusion). `--with-cuda`
//! installs the CUDA 12.8 torch wheels instead (needs an NVIDIA GPU +
//! driver). `--dry-run` prints the plan and changes nothing — this is
//! what the smoke test exercises, because a real install downloads
//! gigabytes and takes many minutes.

use anyhow::{anyhow, Context, Result};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::process::Command;

pub fn sonic3d_dir() -> PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
    PathBuf::from(home).join(".sonic3d")
}

pub fn venv_dir() -> PathBuf {
    sonic3d_dir().join("venv")
}

pub fn venv_python() -> PathBuf {
    venv_dir().join("bin").join("python")
}

pub fn status_path() -> PathBuf {
    sonic3d_dir().join("setup-status.json")
}

/// The Python used by the local runners: the venv one when the runtime
/// was installed, otherwise the system `python3`.
pub fn resolve_python() -> String {
    let venv = venv_python();
    if venv.exists() {
        venv.to_string_lossy().to_string()
    } else {
        "python3".to_string()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SetupPlan {
    pub venv_dir: String,
    pub with_cuda: bool,
    pub with_moss: bool,
    pub torch_index_url: String,
    pub steps: Vec<String>,
}

pub fn plan(with_cuda: bool, with_moss: bool) -> SetupPlan {
    let torch_index_url = if with_cuda {
        "https://download.pytorch.org/whl/cu128".to_string()
    } else {
        "https://download.pytorch.org/whl/cpu".to_string()
    };
    let mut steps = vec![
        "python3 -m venv ~/.sonic3d/venv".to_string(),
        "venv pip install --upgrade pip".to_string(),
        format!("venv pip install torch torchaudio --index-url {torch_index_url}"),
        "venv pip install diffusers transformers soundfile".to_string(),
        "venv pip install git+https://github.com/declare-lab/TangoFlux".to_string(),
    ];
    if with_moss {
        steps.push("git clone https://github.com/OpenMOSS/MOSS-TTS.git ~/.sonic3d/src/MOSS-TTS".to_string());
        steps.push("venv pip install -e ~/.sonic3d/src/MOSS-TTS/moss_soundeffect_v2".to_string());
    }
    SetupPlan {
        venv_dir: venv_dir().to_string_lossy().to_string(),
        with_cuda,
        with_moss,
        torch_index_url,
        steps,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SetupStatus {
    pub installed: bool,
    pub venv_python: Option<String>,
    #[serde(default)]
    pub step: String,
    #[serde(default)]
    pub state: String, // idle | running | ok | error
    #[serde(default)]
    pub detail: String,
    #[serde(default)]
    pub packages: Vec<String>,
}

fn write_status(status: &SetupStatus) -> Result<()> {
    let path = status_path();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&path, serde_json::to_string_pretty(status)?)?;
    Ok(())
}

pub fn read_status() -> SetupStatus {
    std::fs::read_to_string(status_path())
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or(SetupStatus {
            installed: venv_python().exists(),
            venv_python: None,
            step: String::new(),
            state: "idle".to_string(),
            detail: String::new(),
            packages: vec![],
        })
}

fn run_step(status: &mut SetupStatus, step: &str, cmd: &mut Command) -> Result<()> {
    status.step = step.to_string();
    status.state = "running".to_string();
    let _ = write_status(status);
    println!("sonic3d setup: {step}");
    let output = cmd
        .output()
        .with_context(|| format!("failed to start step: {step}"))?;
    if !output.status.success() {
        let tail = String::from_utf8_lossy(&output.stderr);
        let tail: String = tail.lines().rev().take(5).collect::<Vec<_>>().iter().rev().cloned().collect::<Vec<_>>().join("\n");
        status.state = "error".to_string();
        status.detail = tail.clone();
        let _ = write_status(status);
        return Err(anyhow!("setup step failed: {step}\n{tail}"));
    }
    Ok(())
}

/// Run the full install. Long (gigabytes of wheels) — callers should run
/// it in the background and poll `read_status()`.
pub fn run_setup(with_cuda: bool, with_moss: bool) -> Result<SetupStatus> {
    let venv = venv_dir();
    let mut status = SetupStatus {
        installed: false,
        venv_python: None,
        step: String::new(),
        state: "running".to_string(),
        detail: String::new(),
        packages: vec![],
    };
    let _ = write_status(&status);
    if !venv.join("bin").join("python").exists() {
        run_step(
            &mut status,
            "python3 -m venv ~/.sonic3d/venv",
            Command::new("python3").args(["-m", "venv"]).arg(&venv),
        )?;
    }
    let py = venv_python();
    run_step(
        &mut status,
        "pip install --upgrade pip",
        Command::new(&py).args(["-m", "pip", "install", "--upgrade", "pip"]),
    )?;
    let index = plan(with_cuda, with_moss).torch_index_url;
    run_step(
        &mut status,
        "pip install torch torchaudio",
        Command::new(&py).args([
            "-m", "pip", "install", "torch", "torchaudio", "--index-url", &index,
        ]),
    )?;
    run_step(
        &mut status,
        "pip install diffusers transformers soundfile",
        Command::new(&py).args([
            "-m", "pip", "install", "diffusers", "transformers", "soundfile",
        ]),
    )?;
    run_step(
        &mut status,
        "pip install TangoFlux (GitHub)",
        Command::new(&py).args([
            "-m",
            "pip",
            "install",
            "git+https://github.com/declare-lab/TangoFlux",
        ]),
    )?;
    if with_moss {
        let src = sonic3d_dir().join("src").join("MOSS-TTS");
        if !src.exists() {
            run_step(
                &mut status,
                "git clone OpenMOSS/MOSS-TTS",
                Command::new("git")
                    .args(["clone", "https://github.com/OpenMOSS/MOSS-TTS.git"])
                    .arg(&src),
            )?;
        }
        run_step(
            &mut status,
            "pip install moss_soundeffect_v2",
            Command::new(&py).args([
                "-m",
                "pip",
                "install",
                "-e",
            ])
            .arg(src.join("moss_soundeffect_v2")),
        )?;
    }
    status.installed = true;
    status.venv_python = Some(py.to_string_lossy().to_string());
    status.step = "done".to_string();
    status.state = "ok".to_string();
    status.detail = "Local AI runtime installed.".to_string();
    status.packages = check_packages();
    let _ = write_status(&status);
    Ok(status)
}

/// Which of the runtime packages import cleanly in the venv (or system
/// python when no venv exists yet).
pub fn check_packages() -> Vec<String> {
    let py = resolve_python();
    let mut found = Vec::new();
    for pkg in ["torch", "diffusers", "transformers", "soundfile", "tangoflux", "moss_soundeffect_v2"] {
        let probe = format!("import {pkg}");
        let ok = Command::new(&py)
            .args(["-c", &probe])
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        if ok {
            found.push(pkg.to_string());
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_cpu_is_default_and_lists_tangoflux() {
        let p = plan(false, false);
        assert!(p.torch_index_url.contains("/cpu"));
        assert!(p.steps.iter().any(|s| s.contains("TangoFlux")));
        assert!(!p.steps.iter().any(|s| s.contains("MOSS")));
    }

    #[test]
    fn plan_cuda_and_moss() {
        let p = plan(true, true);
        assert!(p.torch_index_url.contains("cu128"));
        assert!(p.steps.iter().any(|s| s.contains("MOSS-TTS")));
    }

    #[test]
    fn venv_paths_are_under_sonic3d_dir() {
        // Windows paths use `\` — normalise separators before matching.
        let norm = |p: PathBuf| p.to_string_lossy().replace('\\', "/");
        assert!(norm(venv_dir()).contains(".sonic3d/venv"));
        assert!(norm(status_path()).contains(".sonic3d/setup-status.json"));
    }

    #[test]
    fn resolve_python_falls_back_to_python3_without_venv() {
        if !venv_python().exists() {
            assert_eq!(resolve_python(), "python3");
        }
    }
}
