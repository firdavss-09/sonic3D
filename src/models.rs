//! Local model registry — the three models from the spec, with their
//! real Hugging Face repos (verified 2026-12-05):
//!
//! * `stabilityai/stable-audio-open-small` — Stability AI, Light tier.
//! * `declare-lab/TangoFlux` — 515M params, 44.1 kHz, up to 30 s,
//!   ~4.1 GB of weights (3.44 GB transformer + 624 MB VAE),
//!   Stability AI Community License. Pro tier.
//! * `OpenMOSS-Team/MOSS-SoundEffect-v2.0` — 1.3B DiT + Flow Matching,
//!   DAC VAE, Qwen3 text encoder, 48 kHz, up to 30 s, Apache-2.0.
//!   Pro tier.

use crate::hardware::Tier;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalModel {
    /// Short slug used on the CLI and in the panel, e.g. `tangoflux`.
    pub id: &'static str,
    pub display_name: &'static str,
    /// `owner/repo` on Hugging Face.
    pub hf_repo: &'static str,
    /// Minimum hardware tier that unlocks this model.
    pub min_tier: Tier,
    pub sample_rate: u32,
    pub max_duration_seconds: f32,
    /// Approximate download size in GB, when known from the model page.
    pub approx_size_gb: Option<f32>,
    pub license: &'static str,
    pub notes: &'static str,
}

pub const MODELS: &[LocalModel] = &[
    LocalModel {
        id: "stable-audio-open-small",
        display_name: "Stable Audio Open Small",
        hf_repo: "stabilityai/stable-audio-open-small",
        min_tier: Tier::Light,
        sample_rate: 44_100,
        max_duration_seconds: 11.0,
        approx_size_gb: Some(1.0),
        license: "Stability AI Community License",
        notes: "Small open text-to-audio model; the only model unlocked on the Light tier.",
    },
    LocalModel {
        id: "tangoflux",
        display_name: "TangoFlux",
        hf_repo: "declare-lab/TangoFlux",
        min_tier: Tier::Pro,
        sample_rate: 44_100,
        max_duration_seconds: 30.0,
        approx_size_gb: Some(4.1),
        license: "Stability AI Community License",
        notes: "515M-param DiT/MMDiT with rectified flow; ~3.7 s for 30 s of audio on an A40.",
    },
    LocalModel {
        id: "moss-soundeffect-v2",
        display_name: "MOSS-SoundEffect v2.0",
        hf_repo: "OpenMOSS-Team/MOSS-SoundEffect-v2.0",
        min_tier: Tier::Pro,
        sample_rate: 48_000,
        max_duration_seconds: 30.0,
        approx_size_gb: None,
        license: "Apache-2.0",
        notes: "1.3B DiT + Flow Matching, DAC VAE, Qwen3 text encoder; EN + ZH prompts.",
    },
];

pub fn find_model(id: &str) -> Option<&'static LocalModel> {
    MODELS
        .iter()
        .find(|m| m.id == id || m.hf_repo.eq_ignore_ascii_case(id))
}

/// Is this model unlocked on this tier? `Pro` unlocks everything,
/// `Light` only models whose `min_tier` is `Light`, `Unsupported` none.
pub fn model_allowed(model: &LocalModel, tier: Tier) -> bool {
    match tier {
        Tier::Pro => true,
        Tier::Light => model.min_tier == Tier::Light,
        Tier::Unsupported => false,
    }
}

/// Every model with its availability on this tier, for the panel/API.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelStatus {
    pub id: String,
    pub display_name: String,
    pub hf_repo: String,
    pub min_tier: Tier,
    pub allowed: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub blocked_reason: Option<String>,
    pub sample_rate: u32,
    pub max_duration_seconds: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub approx_size_gb: Option<f32>,
    pub downloaded: bool,
}

pub fn model_statuses(tier: Tier, models_dir: &std::path::Path) -> Vec<ModelStatus> {
    MODELS
        .iter()
        .map(|m| {
            let allowed = model_allowed(m, tier);
            ModelStatus {
                id: m.id.to_string(),
                display_name: m.display_name.to_string(),
                hf_repo: m.hf_repo.to_string(),
                min_tier: m.min_tier,
                allowed,
                blocked_reason: if allowed {
                    None
                } else if tier == Tier::Unsupported {
                    Some("Hardware insufficient (requires 8 GB RAM or a GPU — use Cloud API mode).".to_string())
                } else {
                    Some(format!(
                        "Hardware insufficient (requires 6 GB VRAM and 16 GB RAM — Pro tier) for {}.",
                        m.display_name
                    ))
                },
                sample_rate: m.sample_rate,
                max_duration_seconds: m.max_duration_seconds,
                approx_size_gb: m.approx_size_gb,
                downloaded: models_dir.join(m.id).join("config.json").exists()
                    || models_dir.join(m.id).exists()
                        && std::fs::read_dir(models_dir.join(m.id))
                            .map(|mut d| d.next().is_some())
                            .unwrap_or(false),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::Tier;

    #[test]
    fn light_tier_only_small_model() {
        let statuses = model_statuses(Tier::Light, std::path::Path::new("/nonexistent"));
        let small = statuses.iter().find(|s| s.id == "stable-audio-open-small").unwrap();
        assert!(small.allowed);
        assert!(statuses.iter().filter(|s| s.id != "stable-audio-open-small").all(|s| !s.allowed));
        assert!(statuses
            .iter()
            .filter(|s| !s.allowed)
            .all(|s| s.blocked_reason.as_deref().unwrap_or("").contains("Hardware insufficient")));
    }

    #[test]
    fn pro_tier_unlocks_all() {
        let statuses = model_statuses(Tier::Pro, std::path::Path::new("/nonexistent"));
        assert!(statuses.iter().all(|s| s.allowed));
    }

    #[test]
    fn unsupported_unlocks_none() {
        let statuses = model_statuses(Tier::Unsupported, std::path::Path::new("/nonexistent"));
        assert!(statuses.iter().all(|s| !s.allowed));
    }

    #[test]
    fn registry_repos_are_real() {
        assert_eq!(find_model("tangoflux").unwrap().hf_repo, "declare-lab/TangoFlux");
        assert_eq!(
            find_model("moss-soundeffect-v2").unwrap().hf_repo,
            "OpenMOSS-Team/MOSS-SoundEffect-v2.0"
        );
        assert_eq!(
            find_model("stable-audio-open-small").unwrap().hf_repo,
            "stabilityai/stable-audio-open-small"
        );
    }
}
