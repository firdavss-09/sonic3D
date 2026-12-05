//! Configuration — Cloud API keys and defaults.
//!
//! Keys are read in this order: environment variable, then the local
//! config file (`$SONIC3D_CONFIG` or `~/.config/sonic3d/config.json`).
//! The file is created with mode 0600 on Unix. Keys are **never** logged
//! or returned by the API — only a masked form (`sk-…abcd`) is shown.

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SonicConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elevenlabs_api_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fal_api_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hf_token: Option<String>,
    #[serde(default)]
    pub default_model: String,
    #[serde(default)]
    pub default_backend: String,
}

impl SonicConfig {
    pub fn default_model_or(&self) -> &str {
        if self.default_model.is_empty() {
            "stable-audio-open-small"
        } else {
            &self.default_model
        }
    }

    pub fn elevenlabs_key(&self) -> Option<String> {
        std::env::var("SONIC3D_ELEVENLABS_API_KEY")
            .ok()
            .filter(|v| !v.is_empty())
            .or_else(|| self.elevenlabs_api_key.clone())
    }

    pub fn fal_key(&self) -> Option<String> {
        std::env::var("SONIC3D_FAL_API_KEY")
            .ok()
            .filter(|v| !v.is_empty())
            .or_else(|| self.fal_api_key.clone())
    }

    pub fn hf_token(&self) -> Option<String> {
        std::env::var("HF_TOKEN")
            .ok()
            .filter(|v| !v.is_empty())
            .or_else(|| self.hf_token.clone())
    }
}

pub fn config_path() -> PathBuf {
    if let Ok(p) = std::env::var("SONIC3D_CONFIG") {
        if !p.is_empty() {
            return PathBuf::from(p);
        }
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
    PathBuf::from(home)
        .join(".config")
        .join("sonic3d")
        .join("config.json")
}

pub fn models_dir() -> PathBuf {
    if let Ok(p) = std::env::var("SONIC3D_MODELS_DIR") {
        if !p.is_empty() {
            return PathBuf::from(p);
        }
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
    PathBuf::from(home).join(".cache").join("sonic3d").join("models")
}

pub fn load_config() -> SonicConfig {
    let path = config_path();
    std::fs::read_to_string(&path)
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_default()
}

pub fn save_config(config: &SonicConfig) -> Result<()> {
    let path = config_path();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let text = serde_json::to_string_pretty(config)?;
    std::fs::write(&path, text).with_context(|| format!("cannot write {}", path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600));
    }
    Ok(())
}

/// Mask a secret for display/logs: first 3 + last 4 chars, rest `…`.
pub fn mask_secret(secret: &str) -> String {
    let chars: Vec<char> = secret.chars().collect();
    if chars.len() <= 8 {
        return "********".to_string();
    }
    format!(
        "{}…{}",
        chars[..3].iter().collect::<String>(),
        chars[chars.len() - 4..].iter().collect::<String>()
    )
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConfigStatus {
    pub elevenlabs_configured: bool,
    pub elevenlabs_masked: Option<String>,
    pub fal_configured: bool,
    pub fal_masked: Option<String>,
    pub hf_token_configured: bool,
    pub default_model: String,
    pub default_backend: String,
    pub config_path: String,
    pub models_dir: String,
}

pub fn config_status(config: &SonicConfig) -> ConfigStatus {
    ConfigStatus {
        elevenlabs_configured: config.elevenlabs_key().is_some(),
        elevenlabs_masked: config.elevenlabs_key().as_deref().map(mask_secret),
        fal_configured: config.fal_key().is_some(),
        fal_masked: config.fal_key().as_deref().map(mask_secret),
        hf_token_configured: config.hf_token().is_some(),
        default_model: config.default_model_or().to_string(),
        default_backend: if config.default_backend.is_empty() {
            "offline".to_string()
        } else {
            config.default_backend.clone()
        },
        config_path: config_path().to_string_lossy().to_string(),
        models_dir: models_dir().to_string_lossy().to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mask_secret_hides_middle() {
        assert_eq!(mask_secret("sk-abcdef123456"), "sk-…3456");
        assert_eq!(mask_secret("short"), "********");
    }
}
