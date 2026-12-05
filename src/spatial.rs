//! 3D Spatial Audio Mixer — Step 3. Pure Rust DSP.
//!
//! For every sound effect the mixer applies, in this order:
//! 1. **Distance attenuation** — Inverse Square Law:
//!    `gain = (ref_distance / distance)^2`, clamped to `[0, 1]`.
//! 2. **Stereo panning** — equal-power pan from the source's position
//!    relative to the listener (camera) in listener space.
//! 3. **Doppler effect** — the source's radial velocity shifts its pitch;
//!    implemented as a resample by the Doppler factor.
//! 4. **Sample-rate conversion** — `rubato` (`SincFixedIn`) brings every
//!    input clip to the master sample rate before mixing.
//! 5. **Mix** — all tracks are summed into one synchronised stereo
//!    `master_foley.wav` (16-bit PCM, `hound`).
//!
//! Per-event snapshot: attenuation / pan / Doppler are computed from the
//! event's position and velocity at its trigger time (the Blender bridge
//! exports one event per collision / movement keyframe). A source that
//! moves continuously is represented by a series of events.

use anyhow::{anyhow, Context, Result};
use rubato::{
    Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType, WindowFunction,
};
use serde::{Deserialize, Serialize};
use std::path::Path;

pub const SPEED_OF_SOUND_M_S: f32 = 343.0;
pub const DEFAULT_SAMPLE_RATE: u32 = 48_000;
pub const DEFAULT_REFERENCE_DISTANCE_M: f32 = 1.0;

/// A 3D point / vector in Blender world coordinates (metres).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    pub fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }
    pub fn zero() -> Self {
        Self::new(0.0, 0.0, 0.0)
    }
    pub fn sub(self, other: Vec3) -> Vec3 {
        Vec3::new(self.x - other.x, self.y - other.y, self.z - other.z)
    }
    pub fn dot(self, other: Vec3) -> f32 {
        self.x * other.x + self.y * other.y + self.z * other.z
    }
    pub fn cross(self, other: Vec3) -> Vec3 {
        Vec3::new(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x,
        )
    }
    pub fn length(self) -> f32 {
        self.dot(self).sqrt()
    }
    pub fn normalized(self) -> Vec3 {
        let len = self.length();
        if len < 1e-6 {
            Vec3::zero()
        } else {
            Vec3::new(self.x / len, self.y / len, self.z / len)
        }
    }
    pub fn distance_to(self, other: Vec3) -> f32 {
        self.sub(other).length()
    }
}

/// The listener — normally the Blender camera.
#[derive(Debug, Clone, Copy)]
pub struct Listener {
    pub position: Vec3,
    /// Camera forward direction (unit vector).
    pub forward: Vec3,
    /// Camera up direction (unit vector).
    pub up: Vec3,
}

impl Listener {
    pub fn new(position: Vec3, forward: Vec3, up: Vec3) -> Self {
        Self {
            position,
            forward: forward.normalized(),
            up: up.normalized(),
        }
    }
    /// Camera-space right vector.
    pub fn right(&self) -> Vec3 {
        self.forward.cross(self.up).normalized()
    }
}

/// Inverse Square Law attenuation.
/// `distance` in metres; `reference_distance` is the distance at which
/// the gain is 1.0 (default 1 m). Never exceeds 1.0, never below 0.
pub fn attenuation(distance_m: f32, reference_distance_m: f32) -> f32 {
    let d = distance_m.max(0.1);
    let r = reference_distance_m.max(0.1);
    ((r / d) * (r / d)).clamp(0.0, 1.0)
}

/// Equal-power stereo pan from the source position.
/// Returns `(left_gain, right_gain)`; pan -1 = hard left, +1 = hard right.
/// `max_range_m` is the distance at which the source is fully to one side.
pub fn pan_gains(source: Vec3, listener: &Listener, max_range_m: f32) -> (f32, f32) {
    let rel = source.sub(listener.position);
    let pan = (rel.dot(listener.right()) / max_range_m.max(0.1)).clamp(-1.0, 1.0);
    let angle = (pan + 1.0) * std::f32::consts::FRAC_PI_4;
    (angle.cos(), angle.sin())
}

/// Doppler factor for a moving source.
/// `source_velocity` in m/s; positive radial speed = moving *toward* the
/// listener, which raises the pitch. Returns a resample factor clamped
/// to `[0.5, 2.0]` (a stationary source returns exactly 1.0).
pub fn doppler_factor(
    source_pos: Vec3,
    source_velocity: Vec3,
    listener_pos: Vec3,
) -> f32 {
    let dir = listener_pos.sub(source_pos).normalized();
    let radial_speed = source_velocity.dot(dir);
    if radial_speed.abs() < 1e-6 {
        return 1.0;
    }
    (SPEED_OF_SOUND_M_S / (SPEED_OF_SOUND_M_S - radial_speed)).clamp(0.5, 2.0)
}

/// Linear-interpolation resample by a rate factor.
/// `factor > 1` shortens the clip (pitch up, Doppler toward listener);
/// `factor < 1` lengthens it. Used for the Doppler shift only — sample
/// rate conversion uses `rubato` (`resample_rubato`).
pub fn resample_linear(samples: &[f32], factor: f32) -> Vec<f32> {
    if (factor - 1.0).abs() < 1e-6 || samples.is_empty() {
        return samples.to_vec();
    }
    let out_len = ((samples.len() as f32) / factor).round().max(1.0) as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f32 * factor;
        let idx = pos.floor() as usize;
        let frac = pos - idx as f32;
        let a = samples[idx.min(samples.len() - 1)];
        let b = samples[(idx + 1).min(samples.len() - 1)];
        out.push(a + (b - a) * frac);
    }
    out
}

/// Sample-rate conversion with rubato's sinc resampler (mono).
/// Output length is `round(in_len * out_sr / in_sr)`; the tail is
/// trimmed / zero-padded to that exact length so the mixer stays in sync.
pub fn resample_rubato(samples: &[f32], in_sr: u32, out_sr: u32) -> Result<Vec<f32>> {
    if in_sr == out_sr || samples.is_empty() {
        return Ok(samples.to_vec());
    }
    let ratio = out_sr as f64 / in_sr as f64;
    let params = SincInterpolationParameters {
        sinc_len: 256,
        f_cutoff: 0.95,
        interpolation: SincInterpolationType::Linear,
        oversampling_factor: 256,
        window: WindowFunction::BlackmanHarris2,
    };
    let chunk_size = 1024usize;
    let mut resampler = SincFixedIn::<f32>::new(ratio, 2.0, params, chunk_size, 1)
        .map_err(|e| anyhow!("rubato resampler init failed: {e}"))?;
    let expected_len = ((samples.len() as f64) * ratio).round() as usize;
    let mut out: Vec<f32> = Vec::with_capacity(expected_len + chunk_size);
    let mut chunks = samples.chunks(chunk_size).peekable();
    while let Some(chunk) = chunks.next() {
        let is_last = chunks.peek().is_none();
        let input = vec![chunk.to_vec()];
        let processed = if is_last {
            resampler
                .process_partial(Some(input.as_slice()), None)
                .map_err(|e| anyhow!("rubato resample failed: {e}"))?
        } else {
            resampler
                .process(input.as_slice(), None)
                .map_err(|e| anyhow!("rubato resample failed: {e}"))?
        };
        if let Some(channel) = processed.into_iter().next() {
            out.extend_from_slice(&channel);
        }
    }
    out.truncate(expected_len);
    while out.len() < expected_len {
        out.push(0.0);
    }
    Ok(out)
}

/// One sound-effect track to place in 3D space.
#[derive(Debug, Clone)]
pub struct Track {
    /// Mono samples (any sample rate — converted to the master rate).
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub source_position: Vec3,
    pub source_velocity: Vec3,
    /// Start offset in the master timeline, seconds.
    pub start_seconds: f32,
    /// Extra user gain, 0.0–1.0 (default 1.0).
    pub gain: f32,
}

impl Track {
    pub fn new(samples: Vec<f32>, sample_rate: u32, source_position: Vec3) -> Self {
        Self {
            samples,
            sample_rate,
            source_position,
            source_velocity: Vec3::zero(),
            start_seconds: 0.0,
            gain: 1.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MixReport {
    pub output_path: String,
    pub sample_rate: u32,
    pub duration_seconds: f32,
    pub track_count: usize,
    pub peak: f32,
}

/// Mix tracks into one synchronised stereo master WAV.
/// Returns the mix report; the file is written as 16-bit PCM.
pub fn mix_tracks(
    tracks: &[Track],
    listener: &Listener,
    output_sr: u32,
    output_path: &Path,
) -> Result<MixReport> {
    if tracks.is_empty() {
        return Err(anyhow!("nothing to mix: no tracks"));
    }
    // Master length: latest track end, in samples.
    let mut total_samples = 0usize;
    let mut prepared: Vec<(Vec<f32>, f32, f32, usize)> = Vec::new(); // (mono, left, right, start_sample)
    for track in tracks {
        let converted = resample_rubato(&track.samples, track.sample_rate, output_sr)?;
        let doppler = doppler_factor(
            track.source_position,
            track.source_velocity,
            listener.position,
        );
        let pitched = resample_linear(&converted, doppler);
        let distance = track.source_position.distance_to(listener.position);
        let gain = attenuation(distance, DEFAULT_REFERENCE_DISTANCE_M) * track.gain;
        let (left, right) = pan_gains(track.source_position, listener, 20.0);
        let start_sample = (track.start_seconds.max(0.0) * output_sr as f32) as usize;
        total_samples = total_samples.max(start_sample + pitched.len());
        prepared.push((pitched, gain * left, gain * right, start_sample));
    }
    let mut stereo = vec![0.0f32; total_samples * 2];
    for (mono, left_gain, right_gain, start) in &prepared {
        for (i, sample) in mono.iter().enumerate() {
            let idx = (*start + i) * 2;
            stereo[idx] += sample * left_gain;
            stereo[idx + 1] += sample * right_gain;
        }
    }
    // Limiter: scale down only if the mix clips.
    let peak = stereo.iter().fold(0.0f32, |m, s| m.max(s.abs()));
    if peak > 1.0 {
        let scale = 1.0 / peak;
        for s in stereo.iter_mut() {
            *s *= scale;
        }
    }
    let peak_after = stereo.iter().fold(0.0f32, |m, s| m.max(s.abs()));
    write_wav_stereo(output_path, &stereo, output_sr)?;
    Ok(MixReport {
        output_path: output_path.to_string_lossy().to_string(),
        sample_rate: output_sr,
        duration_seconds: total_samples as f32 / output_sr as f32,
        track_count: tracks.len(),
        peak: peak_after,
    })
}

/// Read any WAV file as mono f32 samples + its sample rate.
/// Stereo is averaged to mono; 16/24/32-bit PCM and float are supported.
pub fn read_wav_mono(path: &Path) -> Result<(Vec<f32>, u32)> {
    let mut reader = hound::WavReader::open(path)
        .with_context(|| format!("cannot open WAV {}", path.display()))?;
    let spec = reader.spec();
    let channels = spec.channels as usize;
    if channels == 0 {
        return Err(anyhow!("WAV {} has no channels", path.display()));
    }
    let mut mono = Vec::new();
    match spec.sample_format {
        hound::SampleFormat::Float => {
            for s in reader.samples::<f32>() {
                mono.push(s?);
            }
        }
        hound::SampleFormat::Int => {
            let scale = match spec.bits_per_sample {
                16 => 32768.0,
                24 => 8_388_608.0,
                32 => 2_147_483_648.0,
                8 => 128.0,
                b => return Err(anyhow!("unsupported WAV bit depth {b}")),
            };
            for s in reader.samples::<i32>() {
                mono.push(s? as f32 / scale);
            }
        }
    }
    if channels > 1 {
        let mut mixed = Vec::with_capacity(mono.len() / channels);
        for frame in mono.chunks_exact(channels) {
            mixed.push(frame.iter().sum::<f32>() / channels as f32);
        }
        Ok((mixed, spec.sample_rate))
    } else {
        Ok((mono, spec.sample_rate))
    }
}

/// Write interleaved stereo f32 samples as 16-bit PCM WAV.
pub fn write_wav_stereo(path: &Path, stereo: &[f32], sample_rate: u32) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let spec = hound::WavSpec {
        channels: 2,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec)
        .with_context(|| format!("cannot create WAV {}", path.display()))?;
    for sample in stereo {
        let v = (sample.clamp(-1.0, 1.0) * 32767.0) as i16;
        writer.write_sample(v)?;
    }
    writer.finalize()?;
    Ok(())
}

/// Write mono f32 samples as 16-bit PCM WAV (synth output / fixtures).
pub fn write_wav_mono(path: &Path, mono: &[f32], sample_rate: u32) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec)?;
    for sample in mono {
        writer.write_sample((sample.clamp(-1.0, 1.0) * 32767.0) as i16)?;
    }
    writer.finalize()?;
    Ok(())
}

/// Generate a sine test tone (fixture helper, also used by the smoke test).
pub fn sine_tone(freq_hz: f32, duration_seconds: f32, sample_rate: u32) -> Vec<f32> {
    let n = (duration_seconds * sample_rate as f32) as usize;
    (0..n)
        .map(|i| {
            (2.0 * std::f32::consts::PI * freq_hz * i as f32 / sample_rate as f32).sin() * 0.5
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Blender bridge events (scene_events.json) — the mixer's input format.
// ---------------------------------------------------------------------------

/// One event exported by `blender_addon/sonic3d_bridge.py`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SceneEvent {
    pub object: String,
    #[serde(rename = "event_type")]
    pub event_type: String,
    pub frame: u32,
    pub time_seconds: f32,
    pub position: [f32; 3],
    pub velocity: [f32; 3],
    pub material: String,
    pub distance_to_camera: f32,
    #[serde(default)]
    pub audio_prompt: String,
    #[serde(default)]
    pub audio_file: Option<String>,
    #[serde(default = "default_event_duration")]
    pub duration_seconds: f32,
}

fn default_event_duration() -> f32 {
    1.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SceneEventsFile {
    pub scene: String,
    pub fps: f32,
    pub camera_position: [f32; 3],
    #[serde(default)]
    pub camera_forward: Option<[f32; 3]>,
    pub events: Vec<SceneEvent>,
}

pub fn load_scene_events(path: &Path) -> Result<SceneEventsFile> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("cannot read {}", path.display()))?;
    serde_json::from_str(&text).with_context(|| format!("invalid scene_events JSON in {}", path.display()))
}

/// Suggested Foley prompt for a material, used when the bridge did not
/// supply its own `audio_prompt`.
pub fn material_prompt(material: &str) -> String {
    match material.to_lowercase().as_str() {
        "metal" => "sharp metallic clang, resonant steel impact".to_string(),
        "wood" => "hollow wooden knock, dry timber thud".to_string(),
        "stone" => "heavy stone thud, rough rock impact".to_string(),
        "glass" => "bright glass clink, shattering crystal".to_string(),
        _ => format!("soft impact sound, {material} material"),
    }
}

/// Build mix tracks from a scene file: every event that already has a
/// generated `.wav` (`audio_file`) becomes one track. Events without
/// audio are reported so the caller can generate them first.
pub fn tracks_from_scene(
    scene: &SceneEventsFile,
    audio_dir: &Path,
) -> Result<(Vec<Track>, Vec<String>)> {
    let mut tracks = Vec::new();
    let mut missing = Vec::new();
    for event in &scene.events {
        let Some(file) = &event.audio_file else {
            missing.push(format!("{} @ frame {}: no audio_file", event.object, event.frame));
            continue;
        };
        let path = audio_dir.join(file);
        if !path.exists() {
            missing.push(format!("{} @ frame {}: missing {}", event.object, event.frame, path.display()));
            continue;
        }
        let (samples, sr) = read_wav_mono(&path)?;
        let mut track = Track::new(
            samples,
            sr,
            Vec3::new(event.position[0], event.position[1], event.position[2]),
        );
        track.source_velocity = Vec3::new(event.velocity[0], event.velocity[1], event.velocity[2]);
        track.start_seconds = event.time_seconds;
        tracks.push(track);
    }
    Ok((tracks, missing))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn listener() -> Listener {
        Listener::new(Vec3::zero(), Vec3::new(0.0, -1.0, 0.0), Vec3::new(0.0, 0.0, 1.0))
    }

    #[test]
    fn attenuation_inverse_square() {
        assert!((attenuation(1.0, 1.0) - 1.0).abs() < 1e-6);
        assert!((attenuation(2.0, 1.0) - 0.25).abs() < 1e-6);
        assert!((attenuation(10.0, 1.0) - 0.01).abs() < 1e-6);
        assert_eq!(attenuation(0.05, 1.0), 1.0); // clamped at reference
    }

    #[test]
    fn pan_center_is_equal_power() {
        let (l, r) = pan_gains(Vec3::new(0.0, -5.0, 0.0), &listener(), 20.0);
        assert!((l - r).abs() < 1e-6);
        assert!((l - 0.7071).abs() < 1e-3);
    }

    #[test]
    fn pan_hard_left_and_right() {
        // Listener faces -Y (south) with up +Z: its right hand points -X,
        // so a source at x=-20 is hard right and x=+20 is hard left.
        let (l, r) = pan_gains(Vec3::new(-20.0, -5.0, 0.0), &listener(), 20.0);
        assert!(r > 0.99 && l < 0.01);
        let (l, r) = pan_gains(Vec3::new(20.0, -5.0, 0.0), &listener(), 20.0);
        assert!(l > 0.99 && r < 0.01);
    }

    #[test]
    fn doppler_stationary_is_one() {
        assert_eq!(
            doppler_factor(Vec3::new(0.0, -5.0, 0.0), Vec3::zero(), Vec3::zero()),
            1.0
        );
    }

    #[test]
    fn doppler_toward_listener_raises_pitch() {
        // Source 10 m away moving toward the listener at 34.3 m/s (0.1c).
        let f = doppler_factor(
            Vec3::new(0.0, -10.0, 0.0),
            Vec3::new(0.0, 34.3, 0.0),
            Vec3::zero(),
        );
        assert!(f > 1.0 && f < 1.2, "factor was {f}");
    }

    #[test]
    fn doppler_away_lowers_pitch() {
        let f = doppler_factor(
            Vec3::new(0.0, -10.0, 0.0),
            Vec3::new(0.0, -34.3, 0.0),
            Vec3::zero(),
        );
        assert!(f < 1.0 && f > 0.8, "factor was {f}");
    }

    #[test]
    fn rubato_resample_changes_rate() {
        let tone = sine_tone(440.0, 1.0, 48_000);
        let out = resample_rubato(&tone, 48_000, 44_100).unwrap();
        assert_eq!(out.len(), 44_100);
        assert!(out.iter().any(|s| s.abs() > 0.1));
    }

    #[test]
    fn mix_two_tracks_produces_stereo_master() {
        let dir = std::env::temp_dir().join("sonic3d-test-mix");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let out_path = dir.join("master_foley.wav");
        let near = Track {
            samples: sine_tone(440.0, 1.0, 48_000),
            sample_rate: 48_000,
            source_position: Vec3::new(0.0, -1.0, 0.0),
            source_velocity: Vec3::zero(),
            start_seconds: 0.0,
            gain: 1.0,
        };
        let far = Track {
            samples: sine_tone(880.0, 1.0, 44_100),
            sample_rate: 44_100,
            source_position: Vec3::new(0.0, -10.0, 0.0),
            source_velocity: Vec3::zero(),
            start_seconds: 0.5,
            gain: 1.0,
        };
        let report = mix_tracks(&[near, far], &listener(), 48_000, &out_path).unwrap();
        assert_eq!(report.track_count, 2);
        assert!(report.duration_seconds > 1.4 && report.duration_seconds < 1.6);
        assert!(report.peak > 0.0 && report.peak <= 1.0);
        // The far track (10 m, gain 0.01) must be far quieter than the near one.
        let (samples, sr) = read_wav_mono(&out_path).unwrap();
        assert_eq!(sr, 48_000);
        let first_half_peak = samples[..24_000].iter().fold(0.0f32, |m, s| m.max(s.abs()));
        assert!(first_half_peak > 0.1, "near track too quiet: {first_half_peak}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn material_prompts_cover_known_materials() {
        assert!(material_prompt("metal").contains("metallic"));
        assert!(material_prompt("wood").contains("wooden"));
        assert!(material_prompt("stone").contains("stone"));
        assert!(material_prompt("glass").contains("glass"));
    }
}
