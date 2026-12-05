//! Hardware Profiler — Step 1.
//!
//! Detects Total/Available RAM and CPU cores via `sysinfo`, and the GPU
//! (name, backend, device type) via `wgpu` adapter enumeration.
//!
//! Honest limit, documented here and in the README: `wgpu`'s
//! `AdapterInfo` does **not** expose VRAM size, so VRAM is read from a
//! platform source when one exists (`nvidia-smi` on NVIDIA,
//! `/sys/class/drm/.../mem_info_vram_total` on AMD/Linux). When no
//! source reports VRAM, `vram_bytes` is `None` and the tier logic treats
//! VRAM as unknown (conservative: never Pro on an unknown VRAM, unless
//! the machine is Apple Silicon with 16+ GB unified memory).

use serde::{Deserialize, Serialize};
use std::fmt;

pub const GB: u64 = 1024 * 1024 * 1024;

/// Hardware tier — decides which local AI models are unlocked.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Tier {
    /// < 8 GB RAM and no GPU. Local models are off; Cloud API only.
    Unsupported,
    /// 8–16 GB RAM, or < 6 GB VRAM. Only the small model is unlocked.
    Light,
    /// 16+ GB RAM and 6+ GB VRAM (or Apple Silicon M1–M4 with 16+ GB).
    /// All local models are unlocked.
    Pro,
}

impl Tier {
    pub fn label(&self) -> &'static str {
        match self {
            Tier::Unsupported => "Unsupported",
            Tier::Light => "Light",
            Tier::Pro => "Pro",
        }
    }

    /// The exact user-facing message for the Unsupported tier.
    pub fn message(&self) -> &'static str {
        match self {
            Tier::Unsupported => {
                "Your device is not powerful enough to run local AI models. Please use Cloud API mode."
            }
            Tier::Light => {
                "Light tier: only stabilityai/stable-audio-open-small is available locally. Heavier models are blocked (Hardware insufficient)."
            }
            Tier::Pro => "Pro tier: all local models are available.",
        }
    }
}

impl fmt::Display for Tier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.label())
    }
}

/// Pure tier classification — unit-tested, no hardware access.
///
/// Rules (as specified):
/// * `< 8 GB RAM` and no GPU -> Unsupported
/// * `16+ GB RAM` and (`6+ GB VRAM` or Apple Silicon) -> Pro
/// * everything else that reaches here -> Light
///   (8–16 GB RAM, or < 6 GB VRAM, or VRAM unknown with a GPU, or
///   16+ GB RAM with no GPU — CPU fallback for the small model only)
pub fn classify_tier(
    total_ram_bytes: u64,
    has_gpu: bool,
    vram_bytes: Option<u64>,
    is_apple_silicon: bool,
) -> Tier {
    let ram_gb = total_ram_bytes as f64 / GB as f64;
    if ram_gb < 8.0 && !has_gpu {
        return Tier::Unsupported;
    }
    if ram_gb >= 16.0 {
        if is_apple_silicon {
            return Tier::Pro;
        }
        if let Some(vram) = vram_bytes {
            if vram >= 6 * GB {
                return Tier::Pro;
            }
        }
    }
    Tier::Light
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuInfo {
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub backend: String,
    pub device_type: String,
    /// VRAM in bytes when a platform source reported it, else `None`.
    pub vram_bytes: Option<u64>,
    /// Where the VRAM number came from (`nvidia-smi`, `sysfs`, …).
    pub vram_source: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub total_ram_bytes: u64,
    pub available_ram_bytes: u64,
    pub cpu_cores_physical: Option<usize>,
    pub cpu_cores_logical: usize,
    pub cpu_brand: String,
    pub gpu: Option<GpuInfo>,
    pub is_apple_silicon: bool,
    pub tier: Tier,
}

impl HardwareProfile {
    pub fn total_ram_gb(&self) -> f64 {
        self.total_ram_bytes as f64 / GB as f64
    }
    pub fn available_ram_gb(&self) -> f64 {
        self.available_ram_bytes as f64 / GB as f64
    }
    pub fn gpu_name(&self) -> String {
        self.gpu
            .as_ref()
            .map(|g| g.name.clone())
            .unwrap_or_else(|| "none".to_string())
    }
}

fn is_apple_silicon_cpu(brand: &str) -> bool {
    let b = brand.to_lowercase();
    // Apple Silicon chips report as "Apple M1", "Apple M2 Pro", …
    (b.contains("apple m1")
        || b.contains("apple m2")
        || b.contains("apple m3")
        || b.contains("apple m4"))
        && std::env::consts::ARCH == "aarch64"
}

/// NVIDIA VRAM via `nvidia-smi` (MiB -> bytes). Returns `None` when the
/// tool is absent or fails — that is normal on non-NVIDIA machines.
fn vram_from_nvidia_smi() -> Option<u64> {
    let out = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=memory.total", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let first = text.lines().next()?.trim();
    let mib: u64 = first.parse().ok()?;
    Some(mib * 1024 * 1024)
}

/// AMD VRAM on Linux via sysfs (`mem_info_vram_total`, bytes).
fn vram_from_sysfs() -> Option<u64> {
    let drm = std::fs::read_dir("/sys/class/drm").ok()?;
    for entry in drm.flatten() {
        let path = entry
            .path()
            .join("device/mem_info_vram_total");
        if let Ok(text) = std::fs::read_to_string(&path) {
            if let Ok(bytes) = text.trim().parse::<u64>() {
                if bytes > 0 {
                    return Some(bytes);
                }
            }
        }
    }
    None
}

fn detect_vram() -> (Option<u64>, Option<String>) {
    if let Some(b) = vram_from_nvidia_smi() {
        return (Some(b), Some("nvidia-smi".to_string()));
    }
    if let Some(b) = vram_from_sysfs() {
        return (Some(b), Some("sysfs".to_string()));
    }
    (None, None)
}

/// Enumerate GPUs with wgpu. Never panics: a machine with no usable
/// graphics backend simply yields `None` (headless VM, no drivers).
fn detect_gpu() -> Option<GpuInfo> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::default());
    let adapters = instance.enumerate_adapters(wgpu::Backends::all());
    // Prefer a discrete GPU, then integrated, then anything else.
    let adapter = adapters
        .iter()
        .find(|a| a.get_info().device_type == wgpu::DeviceType::DiscreteGpu)
        .or_else(|| {
            adapters
                .iter()
                .find(|a| a.get_info().device_type == wgpu::DeviceType::IntegratedGpu)
        })
        .or_else(|| adapters.first())?;
    let info = adapter.get_info();
    let (vram_bytes, vram_source) = detect_vram();
    Some(GpuInfo {
        name: info.name,
        vendor_id: info.vendor,
        device_id: info.device,
        backend: format!("{:?}", info.backend),
        device_type: format!("{:?}", info.device_type),
        vram_bytes,
        vram_source,
    })
}

/// Full live profile of this machine.
pub fn profile() -> HardwareProfile {
    let mut sys = sysinfo::System::new_all();
    sys.refresh_all();
    let total_ram_bytes = sys.total_memory();
    let available_ram_bytes = sys.available_memory();
    let cpu_brand = sys
        .cpus()
        .first()
        .map(|c| c.brand().to_string())
        .unwrap_or_else(|| "unknown".to_string());
    let cpu_cores_logical = sys.cpus().len();
    let cpu_cores_physical = sys.physical_core_count();
    let is_apple_silicon = is_apple_silicon_cpu(&cpu_brand);
    let gpu = detect_gpu();
    let has_gpu = gpu.is_some();
    let vram_bytes = gpu.as_ref().and_then(|g| g.vram_bytes);
    let tier = classify_tier(total_ram_bytes, has_gpu, vram_bytes, is_apple_silicon);
    HardwareProfile {
        total_ram_bytes,
        available_ram_bytes,
        cpu_cores_physical,
        cpu_cores_logical,
        cpu_brand,
        gpu,
        is_apple_silicon,
        tier,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unsupported_below_8gb_no_gpu() {
        assert_eq!(
            classify_tier(7 * GB, false, None, false),
            Tier::Unsupported
        );
    }

    #[test]
    fn light_8_to_16gb() {
        assert_eq!(classify_tier(8 * GB, false, None, false), Tier::Light);
        assert_eq!(classify_tier(12 * GB, true, Some(4 * GB), false), Tier::Light);
    }

    #[test]
    fn light_below_6gb_vram_even_with_16gb_ram() {
        assert_eq!(
            classify_tier(32 * GB, true, Some(4 * GB), false),
            Tier::Light
        );
    }

    #[test]
    fn pro_16gb_ram_and_6gb_vram() {
        assert_eq!(
            classify_tier(16 * GB, true, Some(6 * GB), false),
            Tier::Pro
        );
        assert_eq!(
            classify_tier(32 * GB, true, Some(12 * GB), false),
            Tier::Pro
        );
    }

    #[test]
    fn pro_apple_silicon_with_16gb() {
        assert_eq!(classify_tier(16 * GB, true, None, true), Tier::Pro);
    }

    #[test]
    fn light_apple_silicon_with_8gb() {
        // Apple Silicon alone does not unlock Pro below 16 GB unified memory.
        assert_eq!(classify_tier(8 * GB, true, None, true), Tier::Light);
    }

    #[test]
    fn unknown_vram_never_pro() {
        assert_eq!(classify_tier(64 * GB, true, None, false), Tier::Light);
    }

    #[test]
    fn live_profile_is_well_formed() {
        let p = profile();
        assert!(p.total_ram_bytes > 0);
        assert!(p.cpu_cores_logical >= 1);
        assert!(!p.cpu_brand.is_empty());
        // Tier must agree with the pure classifier.
        assert_eq!(
            p.tier,
            classify_tier(
                p.total_ram_bytes,
                p.gpu.is_some(),
                p.gpu.as_ref().and_then(|g| g.vram_bytes),
                p.is_apple_silicon
            )
        );
    }
}
