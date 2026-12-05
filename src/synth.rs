//! Built-in Procedural Foley Synthesizer — Step 2.1. Pure Rust DSP.
//!
//! For users whose machine is `Unsupported` and who have no Cloud API
//! key, the program still works out of the box: this synthesizer
//! renders audible impact and footstep sounds from first principles —
//! no model download, no network, no GPU, ~0 MB. It runs on any
//! device, including a 2 GB RAM machine.
//!
//! How each sound is built:
//! * **Resonant partials** — a struck object rings as a sum of damped
//!   sinusoids at inharmonic ratios (a bar/bell model). Each material
//!   has its own partial ratios, base pitch and decay times, and the
//!   pitch glides down slightly after the strike (frequency drop).
//! * **Noise burst** — filtered white noise for the strike's "thock" /
//!   "clink" attack (one-pole low-pass, cutoff rises with velocity).
//! * **Click** — a 1–3 ms transient at the very start.
//! * **Footsteps** — a low sine thud + a band of filtered noise, shaped
//!   by the surface material (wood is brighter, stone is duller).
//!
//! Rendering is deterministic: the noise generator is a seeded
//! xorshift PRNG, so the same request always produces the same WAV.

use crate::spatial::write_wav_mono;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Impact or footstep.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SynthKind {
    #[default]
    Impact,
    Footstep,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SynthRequest {
    /// Material: `metal`, `wood`, `glass`, `stone` (anything else falls
    /// back to a generic dull thud).
    pub material: String,
    /// Impact speed in m/s. Louder, brighter and longer when higher.
    #[serde(default = "default_velocity")]
    pub impact_velocity: f32,
    /// Output length in seconds.
    #[serde(default = "default_duration")]
    pub duration_seconds: f32,
    #[serde(default)]
    pub kind: SynthKind,
}

impl Default for SynthRequest {
    fn default() -> Self {
        Self {
            material: "wood".to_string(),
            impact_velocity: 3.0,
            duration_seconds: 1.0,
            kind: SynthKind::Impact,
        }
    }
}

fn default_velocity() -> f32 {
    3.0
}
fn default_duration() -> f32 {
    1.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SynthReport {
    pub output_path: String,
    pub material: String,
    pub kind: SynthKind,
    pub duration_seconds: f32,
    pub sample_rate: u32,
    pub peak: f32,
    pub rms: f32,
}

/// Acoustic parameters of one material (one partial = ratio, amp, decay).
struct MaterialParams {
    base_freq_hz: f32,
    partials: &'static [(f32, f32, f32)],
    /// Noise-burst amount (0–1) and its low-pass cutoff at 1 m/s.
    noise_amount: f32,
    noise_cutoff_hz: f32,
    /// How far the pitch drops after the strike (fraction of base freq).
    pitch_drop: f32,
}

fn material_params(material: &str) -> MaterialParams {
    match material.to_lowercase().as_str() {
        "metal" => MaterialParams {
            base_freq_hz: 320.0,
            partials: &[
                (1.0, 1.0, 1.8),
                (2.76, 0.55, 1.1),
                (5.40, 0.30, 0.6),
                (8.93, 0.15, 0.35),
            ],
            noise_amount: 0.25,
            noise_cutoff_hz: 5_000.0,
            pitch_drop: 0.06,
        },
        "glass" => MaterialParams {
            base_freq_hz: 1_400.0,
            partials: &[
                (1.0, 1.0, 0.9),
                (2.70, 0.5, 0.5),
                (4.20, 0.28, 0.3),
                (6.80, 0.12, 0.18),
            ],
            noise_amount: 0.45,
            noise_cutoff_hz: 8_000.0,
            pitch_drop: 0.03,
        },
        "wood" => MaterialParams {
            base_freq_hz: 170.0,
            partials: &[(1.0, 1.0, 0.16), (2.0, 0.45, 0.08), (3.1, 0.2, 0.05)],
            noise_amount: 0.5,
            noise_cutoff_hz: 2_200.0,
            pitch_drop: 0.18,
        },
        "stone" => MaterialParams {
            base_freq_hz: 95.0,
            partials: &[(1.0, 1.0, 0.12), (1.5, 0.4, 0.07), (2.2, 0.18, 0.04)],
            noise_amount: 0.35,
            noise_cutoff_hz: 900.0,
            pitch_drop: 0.12,
        },
        _ => MaterialParams {
            // Generic dull thud (unknown material).
            base_freq_hz: 130.0,
            partials: &[(1.0, 1.0, 0.14), (2.0, 0.35, 0.07)],
            noise_amount: 0.4,
            noise_cutoff_hz: 1_500.0,
            pitch_drop: 0.15,
        },
    }
}

/// Deterministic xorshift64 PRNG (seeded from the request).
struct XorShift64(u64);

impl XorShift64 {
    fn next_f32(&mut self) -> f32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        // Uniform in [-1, 1).
        (x as f64 / u64::MAX as f64 * 2.0 - 1.0) as f32
    }
}

fn seed_for(req: &SynthRequest) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in req.material.to_lowercase().bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h ^= (req.impact_velocity.to_bits() as u64).wrapping_mul(0x9e3779b97f4a7c15);
    h ^= (req.duration_seconds.to_bits() as u64) << 1;
    if h == 0 {
        h = 0x123456789abcdef;
    }
    h
}

/// One-pole low-pass filter coefficient for cutoff `fc` at rate `sr`.
fn lp_coeff(fc: f32, sr: f32) -> f32 {
    let x = (-2.0 * std::f32::consts::PI * fc / sr).exp();
    1.0 - x
}

fn rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    (samples.iter().map(|s| s * s).sum::<f32>() / samples.len() as f32).sqrt()
}

/// Render a procedural Foley sound. Deterministic for a given request.
pub fn synthesize(req: &SynthRequest, sample_rate: u32) -> Vec<f32> {
    let sr = sample_rate as f32;
    let n = ((req.duration_seconds.max(0.05).min(30.0)) * sample_rate as f32) as usize;
    let velocity = req.impact_velocity.clamp(0.1, 20.0);
    // Louder + longer + brighter with velocity.
    let amp = (0.15 + velocity / 8.0).clamp(0.0, 1.0);
    let decay_scale = (0.7 + velocity * 0.09).clamp(0.7, 2.2);
    let mut rng = XorShift64(seed_for(req));
    let mut out = vec![0.0f32; n];

    match req.kind {
        SynthKind::Footstep => {
            // Low thud (sine burst) + filtered noise, shaped by surface.
            let surface = material_params(&req.material);
            let thud_freq = (surface.base_freq_hz * 0.55).clamp(55.0, 160.0);
            let thud_decay = 0.10 * decay_scale;
            let noise_cutoff = (surface.noise_cutoff_hz * 0.45).clamp(300.0, 3_000.0);
            let a = lp_coeff(noise_cutoff, sr);
            let mut lp = 0.0f32;
            let mut phase = 0.0f32;
            for i in 0..n {
                let t = i as f32 / sr;
                phase += 2.0 * std::f32::consts::PI * thud_freq / sr;
                let thud = phase.sin() * (-t / thud_decay).exp();
                let noise = rng.next_f32();
                lp += a * (noise - lp);
                let noise_env = (-t / (0.06 * decay_scale)).exp();
                // Attack: first 4 ms ramp up to avoid a click at sample 0.
                let attack = (t / 0.004).min(1.0);
                out[i] = amp * attack * (0.85 * thud + 0.5 * surface.noise_amount * lp * noise_env * 2.0);
            }
        }
        SynthKind::Impact => {
            let p = material_params(&req.material);
            let base = p.base_freq_hz * (1.0 + velocity * 0.012);
            let noise_cutoff = (p.noise_cutoff_hz * (1.0 + velocity * 0.06)).clamp(400.0, 12_000.0);
            let a = lp_coeff(noise_cutoff, sr);
            let mut lp = 0.0f32;
            // Per-partial phase accumulators (pitch glides down after strike).
            let mut phases = vec![0.0f32; p.partials.len()];
            for i in 0..n {
                let t = i as f32 / sr;
                let glide = 1.0 - p.pitch_drop * (1.0 - (-t / 0.03).exp());
                let mut s = 0.0f32;
                for (j, (ratio, part_amp, decay)) in p.partials.iter().enumerate() {
                    phases[j] += 2.0 * std::f32::consts::PI * base * ratio * glide / sr;
                    s += part_amp * phases[j].sin() * (-t / (decay * decay_scale)).exp();
                }
                let noise = rng.next_f32();
                lp += a * (noise - lp);
                let noise_env = (-t / (0.02 * decay_scale)).exp();
                let attack = (t / 0.002).min(1.0);
                // Short click transient at the very start.
                let click = if i < (0.003 * sr) as usize {
                    0.6 * (-(i as f32) / (0.001 * sr)).exp()
                } else {
                    0.0
                };
                out[i] = amp * attack * (0.8 * s + p.noise_amount * lp * noise_env + click * p.noise_amount);
            }
        }
    }

    // Peak-normalise to 0.85 so every material is equally loud at the top.
    let peak = out.iter().fold(0.0f32, |m, s| m.max(s.abs()));
    if peak > 1e-6 {
        let scale = 0.85 / peak;
        for s in out.iter_mut() {
            *s *= scale;
        }
    }
    out
}

/// Render a procedural sound straight to a WAV file.
pub fn synthesize_to_wav(req: &SynthRequest, sample_rate: u32, path: &Path) -> Result<SynthReport> {
    let samples = synthesize(req, sample_rate);
    let peak = samples.iter().fold(0.0f32, |m, s| m.max(s.abs()));
    let report = SynthReport {
        output_path: path.to_string_lossy().to_string(),
        material: req.material.clone(),
        kind: req.kind,
        duration_seconds: samples.len() as f32 / sample_rate as f32,
        sample_rate,
        peak,
        rms: rms(&samples),
    };
    write_wav_mono(path, &samples, sample_rate)?;
    Ok(report)
}

/// Pick a material keyword out of a free-text prompt ("metal door slam"
/// → "metal"). Used by the Procedural backend and by scene mixing.
pub fn material_from_prompt(prompt: &str) -> String {
    let p = prompt.to_lowercase();
    for m in ["metal", "wood", "glass", "stone"] {
        if p.contains(m) {
            return m.to_string();
        }
    }
    if p.contains("footstep") || p.contains("step") || p.contains("walk") {
        return "wood".to_string();
    }
    "wood".to_string()
}

/// Build a synth request for one Blender scene event: material from
/// the event, velocity from its speed, duration from the event.
pub fn request_for_scene_event(material: &str, velocity: [f32; 3], duration_seconds: f32) -> SynthRequest {
    let speed = (velocity[0] * velocity[0] + velocity[1] * velocity[1] + velocity[2] * velocity[2]).sqrt();
    SynthRequest {
        material: material.to_string(),
        impact_velocity: speed.clamp(0.5, 12.0),
        duration_seconds: duration_seconds.clamp(0.3, 5.0),
        kind: SynthKind::Impact,
    }
}

/// Is this prompt a footstep?
pub fn kind_from_prompt(prompt: &str) -> SynthKind {
    let p = prompt.to_lowercase();
    if p.contains("footstep") || p.contains("step") || p.contains("walk") || p.contains("stomp") {
        SynthKind::Footstep
    } else {
        SynthKind::Impact
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req(material: &str, velocity: f32, kind: SynthKind) -> SynthRequest {
        SynthRequest {
            material: material.to_string(),
            impact_velocity: velocity,
            duration_seconds: 1.0,
            kind,
        }
    }

    #[test]
    fn renders_exact_duration_and_peak() {
        let s = synthesize(&req("metal", 3.0, SynthKind::Impact), 48_000);
        assert_eq!(s.len(), 48_000);
        let peak = s.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        assert!(peak > 0.1 && peak <= 0.85 + 1e-6, "peak {peak}");
        assert!(rms(&s) > 0.01, "too quiet: rms {}", rms(&s));
    }

    #[test]
    fn deterministic_same_request_same_wav() {
        let a = synthesize(&req("wood", 4.0, SynthKind::Impact), 44_100);
        let b = synthesize(&req("wood", 4.0, SynthKind::Impact), 44_100);
        assert_eq!(a, b);
    }

    #[test]
    fn materials_sound_different() {
        // Metal rings bright (high zero-crossing rate); stone is dull.
        fn zcr(s: &[f32]) -> f32 {
            let mut c = 0;
            for w in s.windows(2) {
                if (w[0] >= 0.0) != (w[1] >= 0.0) {
                    c += 1;
                }
            }
            c as f32 / s.len() as f32
        }
        let metal = synthesize(&req("metal", 3.0, SynthKind::Impact), 48_000);
        let stone = synthesize(&req("stone", 3.0, SynthKind::Impact), 48_000);
        assert!(zcr(&metal) > zcr(&stone) * 1.5, "metal zcr {} vs stone {}", zcr(&metal), zcr(&stone));
        let glass = synthesize(&req("glass", 3.0, SynthKind::Impact), 48_000);
        assert!(zcr(&glass) > zcr(&stone) * 2.0);
    }

    #[test]
    fn harder_hit_is_louder_in_rms() {
        let soft = synthesize(&req("metal", 1.0, SynthKind::Impact), 48_000);
        let hard = synthesize(&req("metal", 8.0, SynthKind::Impact), 48_000);
        assert!(rms(&hard) > rms(&soft), "hard rms {} vs soft {}", rms(&hard), rms(&soft));
    }

    #[test]
    fn footstep_differs_from_impact() {
        let impact = synthesize(&req("wood", 3.0, SynthKind::Impact), 48_000);
        let step = synthesize(&req("wood", 3.0, SynthKind::Footstep), 48_000);
        // Footstep energy is concentrated early; impact rings longer.
        let late = |s: &[f32]| rms(&s[24_000..]);
        assert!(late(&impact) > late(&step) * 1.5, "impact late {} vs step late {}", late(&impact), late(&step));
    }

    #[test]
    fn unknown_material_falls_back_without_panic() {
        let s = synthesize(&req("plastic", 3.0, SynthKind::Impact), 48_000);
        assert_eq!(s.len(), 48_000);
        assert!(rms(&s) > 0.01);
    }

    #[test]
    fn prompt_material_detection() {
        assert_eq!(material_from_prompt("heavy metal door slams"), "metal");
        assert_eq!(material_from_prompt("glass shattering"), "glass");
        assert_eq!(material_from_prompt("footsteps on wood"), "wood");
        assert_eq!(kind_from_prompt("footsteps echoing"), SynthKind::Footstep);
        assert_eq!(kind_from_prompt("stone falls"), SynthKind::Impact);
    }

    #[test]
    fn writes_valid_wav() {
        let dir = std::env::temp_dir().join("sonic3d-test-synth");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("metal.wav");
        let report = synthesize_to_wav(&req("metal", 5.0, SynthKind::Impact), 48_000, &path).unwrap();
        assert!(report.peak > 0.1);
        let (samples, sr) = crate::spatial::read_wav_mono(&path).unwrap();
        assert_eq!(sr, 48_000);
        assert_eq!(samples.len(), 48_000);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
