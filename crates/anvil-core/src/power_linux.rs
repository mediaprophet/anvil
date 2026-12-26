// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0 during active development, transitioning to finite-recoupment commercial licensing (https://github.com/mediaprophet/license — free for natural persons; preserving moral and material interests under UDHR Art. 27(2) and ICESCR Art. 15(1)(c)).

//! Linux sysfs readers for `/sys/class/powercap/intel-rapl` and `/sys/class/hwmon`.
//!
//! All helpers fail gracefully with `None` when running on non-Linux hosts or when
//! the kernel exposes no readable sensor files. No synthetic fallback values are emitted.

use crate::power::{EnergySourceClass, PowerTelemetrySample};

/// Reads the first readable Intel RAPL package energy counter (`energy_uj`) in microjoules.
pub fn read_intel_rapl_energy_uj() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        read_rapl_field_uj("energy_uj")
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Reads the first readable Intel RAPL `max_energy_range_uj` wrap-around bound in microjoules.
pub fn read_intel_rapl_max_energy_range_uj() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        read_rapl_field_uj("max_energy_range_uj")
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Reads the CPU package temperature in millicelsius from `/sys/class/hwmon/hwmon*`.
///
/// Prefers sensors labeled `Package`, `Tctl`, `Tdie`, or `Core`; falls back to the
/// first readable `temp*_input` entry.
pub fn read_hwmon_package_temp_mc() -> Option<i32> {
    #[cfg(target_os = "linux")]
    {
        use std::fs;
        use std::path::Path;

        let dir = fs::read_dir(Path::new("/sys/class/hwmon")).ok()?;
        let mut fallback: Option<i32> = None;
        for entry in dir.flatten() {
            let path = entry.path();
            let files = match fs::read_dir(&path) {
                Ok(it) => it,
                Err(_) => continue,
            };
            for file in files.flatten() {
                let name = file.file_name();
                let name = match name.to_str() {
                    Some(s) => s,
                    None => continue,
                };
                if let (Some(prefix), Some(())) = (name.strip_suffix("_input"), name.starts_with("temp").then_some(())) {
                    let val = match read_trimmed_i32(&file.path()) {
                        Some(v) => v,
                        None => continue,
                    };
                    let label_path = path.join(std::format!("{prefix}_label"));
                    if let Ok(label) = fs::read_to_string(label_path) {
                        let l = label.trim();
                        if l.contains("Package") || l.contains("Tctl") || l.contains("Tdie") || l.contains("Core") {
                            return Some(val);
                        }
                    }
                    if fallback.is_none() {
                        fallback = Some(val);
                    }
                }
            }
        }
        fallback
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Reads the first readable instantaneous power reading from `/sys/class/hwmon/hwmon*`
/// (`power*_input`, reported in microwatts by Linux hwmon) converted to milliwatts.
pub fn read_hwmon_power_mw() -> Option<u32> {
    #[cfg(target_os = "linux")]
    {
        use std::fs;
        use std::path::Path;

        let dir = fs::read_dir(Path::new("/sys/class/hwmon")).ok()?;
        for entry in dir.flatten() {
            let files = match fs::read_dir(entry.path()) {
                Ok(it) => it,
                Err(_) => continue,
            };
            for file in files.flatten() {
                let name = file.file_name();
                let name = match name.to_str() {
                    Some(s) => s,
                    None => continue,
                };
                if name.starts_with("power") && name.ends_with("_input") {
                    if let Some(uw) = read_trimmed_u64(&file.path()) {
                        if let Ok(mw) = u32::try_from(uw / 1_000) {
                            return Some(mw);
                        }
                    }
                }
            }
        }
        None
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = ();
        None
    }
}

/// Assembles a [`PowerTelemetrySample`] from live Linux hwmon readings if at least one
/// live sensor (`power*_input` or `temp*_input`) is readable. Returns `None` otherwise.
pub fn read_linux_power_sample(sample_timestamp_ms: u64) -> Option<PowerTelemetrySample> {
    let power_mw = read_hwmon_power_mw();
    let die_temp_mc = read_hwmon_package_temp_mc();
    if power_mw.is_none() && die_temp_mc.is_none() {
        return None;
    }
    Some(PowerTelemetrySample {
        instantaneous_milliwatts: power_mw.unwrap_or(0),
        die_temp_mc: die_temp_mc.unwrap_or(0),
        battery_soc_bps: 0,
        flags: 0,
        exergy_recovered_bps: 0,
        energy_source_class: EnergySourceClass::UnmatchedGridMix as u8,
        reserved_pad: 0,
        solar_surplus_milliwatts: 0,
        thermal_tank_temp_mc: 0,
        sample_timestamp_ms,
    })
}

#[cfg(target_os = "linux")]
fn read_rapl_field_uj(field: &str) -> Option<u64> {
    use std::fs;
    use std::path::Path;

    let base = Path::new("/sys/class/powercap/intel-rapl");
    let primary = base.join("intel-rapl:0").join(field);
    if let Some(val) = read_trimmed_u64(&primary) {
        return Some(val);
    }
    let dir = fs::read_dir(base).ok()?;
    for entry in dir.flatten() {
        let name = entry.file_name();
        if name.to_str().is_some_and(|s| s.starts_with("intel-rapl:")) {
            if let Some(val) = read_trimmed_u64(&entry.path().join(field)) {
                return Some(val);
            }
        }
    }
    None
}

#[cfg(target_os = "linux")]
fn read_trimmed_u64(path: &std::path::Path) -> Option<u64> {
    std::fs::read_to_string(path).ok()?.trim().parse::<u64>().ok()
}

#[cfg(target_os = "linux")]
fn read_trimmed_i32(path: &std::path::Path) -> Option<i32> {
    std::fs::read_to_string(path).ok()?.trim().parse::<i32>().ok()
}
