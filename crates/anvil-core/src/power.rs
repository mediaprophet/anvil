// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0 during active development, transitioning to finite-recoupment commercial licensing (https://github.com/mediaprophet/license — free for natural persons; preserving moral and material interests under UDHR Art. 27(2) and ICESCR Art. 15(1)(c)).

//! Hardware power telemetry, off-grid scheduler modes, and deterministic Compute-Joule estimation.

#![forbid(unsafe_code)]

use core::mem::{align_of, offset_of, size_of};
use crate::hw_profile::AnvilHwProfile;
use crate::ir::{AnvilInstruction, AnvilOpcode};

pub const TELEMETRY_FLAG_ON_BATTERY: u16 = 1 << 0;
pub const TELEMETRY_FLAG_SOLAR_SURPLUS: u16 = 1 << 1;
pub const TELEMETRY_FLAG_THERMAL_65C_DEMAND: u16 = 1 << 2;
pub const BPS_SCALE: u64 = 10_000;
pub const BATTERY_CONSERVATION_THRESHOLD_BPS: u16 = 8_000;
pub const MAX_GUILD_CONSENSUS_CAP_BPS: u16 = 3_500;
pub const THERMAL_TARGET_MILLICELSIUS: i32 = 65_000;

/// EnergyTag Granular Certificate (GC) v2 source provenance class.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum EnergySourceClass {
    CurtailedOrOffGridSolar = 0x01,
    TimeMatchedGridRenewable = 0x02,
    MicrogridBatteryStorage = 0x03,
    UnmatchedGridMix = 0x04,
}

impl EnergySourceClass {
    #[inline]
    pub const fn from_u8(value: u8) -> Option<Self> {
        match value {
            0x01 => Some(Self::CurtailedOrOffGridSolar),
            0x02 => Some(Self::TimeMatchedGridRenewable),
            0x03 => Some(Self::MicrogridBatteryStorage),
            0x04 => Some(Self::UnmatchedGridMix),
            _ => None,
        }
    }
}

/// Off-grid / AERMP PoUW dispatch mode derived from [`PowerTelemetrySample`].
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PowerSchedulerMode {
    BatteryConservation = 0,
    SolarAbsorption = 1,
    ThermalDemand = 2,
    NormalBalanced = 3,
}

/// 32-byte zero-copy hardware power telemetry sample (`wasm32`/`x86_64`/`aarch64` uniform).
#[repr(C, align(8))]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub struct PowerTelemetrySample {
    pub instantaneous_milliwatts: u32,
    pub die_temp_mc: i32,
    pub battery_soc_bps: u16,
    pub flags: u16,
    pub exergy_recovered_bps: u16,
    pub energy_source_class: u8,
    pub reserved_pad: u8,
    pub solar_surplus_milliwatts: u32,
    pub thermal_tank_temp_mc: i32,
    pub sample_timestamp_ms: u64,
}

const _: () = {
    assert!(size_of::<PowerTelemetrySample>() == 32);
    assert!(align_of::<PowerTelemetrySample>() == 8);
    assert!(offset_of!(PowerTelemetrySample, instantaneous_milliwatts) == 0);
    assert!(offset_of!(PowerTelemetrySample, die_temp_mc) == 4);
    assert!(offset_of!(PowerTelemetrySample, battery_soc_bps) == 8);
    assert!(offset_of!(PowerTelemetrySample, flags) == 10);
    assert!(offset_of!(PowerTelemetrySample, sample_timestamp_ms) == 24);
};

impl PowerTelemetrySample {
    #[inline]
    pub const fn new(battery_soc_bps: u16, instantaneous_milliwatts: u32, die_temp_mc: i32, flags: u16) -> Self {
        Self {
            instantaneous_milliwatts, die_temp_mc, battery_soc_bps, flags,
            exergy_recovered_bps: 0,
            energy_source_class: EnergySourceClass::UnmatchedGridMix as u8,
            reserved_pad: 0, solar_surplus_milliwatts: 0, thermal_tank_temp_mc: 0, sample_timestamp_ms: 0,
        }
    }

    #[inline] pub const fn has_flag(self, bit: u16) -> bool { (self.flags & bit) != 0 }
    #[inline] pub const fn on_battery(self) -> bool { self.has_flag(TELEMETRY_FLAG_ON_BATTERY) }
    #[inline] pub const fn solar_surplus(self) -> bool { self.has_flag(TELEMETRY_FLAG_SOLAR_SURPLUS) }
    #[inline] pub const fn thermal_65c_demand(self) -> bool { self.has_flag(TELEMETRY_FLAG_THERMAL_65C_DEMAND) }

    #[inline]
    pub const fn scheduler_mode(self) -> PowerSchedulerMode {
        if self.on_battery() && !self.solar_surplus() && self.battery_soc_bps < BATTERY_CONSERVATION_THRESHOLD_BPS {
            PowerSchedulerMode::BatteryConservation
        } else if self.solar_surplus() {
            PowerSchedulerMode::SolarAbsorption
        } else if self.thermal_65c_demand() {
            PowerSchedulerMode::ThermalDemand
        } else {
            PowerSchedulerMode::NormalBalanced
        }
    }
}

/// Platform telemetry reader interface (implemented in `std`/OS crates for RAPL/hwmon/MPPT).
pub trait PowerTelemetrySource {
    fn sample_power(&self) -> PowerTelemetrySample;
}

/// Accumulates hardware power samples into deterministic millijoule totals with 65C exergy recovery.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub struct AnvilPowerTelemetry {
    latest: PowerTelemetrySample,
    total_millijoules: u64,
    net_exergy_millijoules: u64,
    sample_count: u64,
}

impl AnvilPowerTelemetry {
    #[inline]
    pub const fn new() -> Self {
        Self {
            latest: PowerTelemetrySample::new(10_000, 0, 25_000, 0),
            total_millijoules: 0,
            net_exergy_millijoules: 0,
            sample_count: 0,
        }
    }

    #[inline]
    pub const fn from_sample(sample: PowerTelemetrySample) -> Self {
        Self { latest: sample, total_millijoules: 0, net_exergy_millijoules: 0, sample_count: 1 }
    }

    /// Integrates `sample` over `elapsed_ms` (`mW * ms / 1000 = mJ`) using pure integer math.
    pub fn record_sample(&mut self, sample: PowerTelemetrySample, elapsed_ms: u64) -> u64 {
        let raw_mj = ((sample.instantaneous_milliwatts as u128) * (elapsed_ms as u128) / 1_000) as u64;
        let net_mj = DeterministicInstructionEstimator::apply_exergy_recovery_mj(raw_mj, sample.exergy_recovered_bps);
        self.latest = sample;
        self.total_millijoules = self.total_millijoules.saturating_add(raw_mj);
        self.net_exergy_millijoules = self.net_exergy_millijoules.saturating_add(net_mj);
        self.sample_count = self.sample_count.saturating_add(1);
        raw_mj
    }

    #[inline] pub const fn latest(&self) -> PowerTelemetrySample { self.latest }
    #[inline] pub const fn scheduler_mode(&self) -> PowerSchedulerMode { self.latest.scheduler_mode() }
    #[inline] pub const fn total_millijoules(&self) -> u64 { self.total_millijoules }
    #[inline] pub const fn net_exergy_millijoules(&self) -> u64 { self.net_exergy_millijoules }
    #[inline] pub const fn sample_count(&self) -> u64 { self.sample_count }
}

/// Deterministic integer-only Compute-Joule millijoule estimator for heterogeneous nodes and ASERT normalization.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DeterministicInstructionEstimator {
    pub profile_scale_bps: u32,
}

impl Default for DeterministicInstructionEstimator {
    fn default() -> Self { Self::canonical() }
}

impl DeterministicInstructionEstimator {
    #[inline]
    pub const fn canonical() -> Self { Self { profile_scale_bps: 10_000 } }

    #[inline]
    pub const fn for_profile(profile: AnvilHwProfile) -> Self {
        let profile_scale_bps = match profile {
            AnvilHwProfile::H0 => 14_000, AnvilHwProfile::H1 => 12_000,
            AnvilHwProfile::H2 => 10_800, AnvilHwProfile::H3 => 10_000,
            AnvilHwProfile::H4 => 9_000,  AnvilHwProfile::H5 => 8_500,
        };
        Self { profile_scale_bps }
    }

    #[inline]
    const fn scale_nj(self, base_nj: u64) -> u64 {
        ((base_nj as u128) * (self.profile_scale_bps as u128) / (BPS_SCALE as u128)) as u64
    }

    #[inline]
    const fn nj_to_mj_ceil(nj: u64) -> u64 {
        if nj == 0 { 0 } else { nj.saturating_add(999_999) / 1_000_000 }
    }

    pub const fn estimate_instruction_nanojoules(self, instr: &AnvilInstruction) -> u64 {
        let per_elem_nj: u64 = match instr.opcode {
            AnvilOpcode::OpDot4I8PackedTile => 120,
            AnvilOpcode::OpMatVecQ4KBlock => 240,
            AnvilOpcode::OpNquinSieveSetMatch => 350,
            AnvilOpcode::VecDotI32M31 => 420,
            AnvilOpcode::OpManifold10DProject => 800,
            AnvilOpcode::OpRayMarchStepField => 1_500,
            AnvilOpcode::OpAesGcmSealBlock => 50,
            AnvilOpcode::OpSha256HashBlock => 40,
        };
        self.scale_nj(per_elem_nj.saturating_mul(instr.element_count as u64))
    }

    #[inline] pub const fn estimate_instruction_millijoules(self, instr: &AnvilInstruction) -> u64 {
        Self::nj_to_mj_ceil(self.estimate_instruction_nanojoules(instr))
    }
    #[inline] pub const fn estimate_m31_tile_millijoules(self, rows: u32, cols: u32) -> u64 {
        Self::nj_to_mj_ceil(self.scale_nj((rows as u64).saturating_mul(cols as u64).saturating_mul(420)))
    }
    #[inline] pub const fn estimate_ml_dsa_verify_millijoules(self, sig_count: u32) -> u64 {
        Self::nj_to_mj_ceil(self.scale_nj((sig_count as u64).saturating_mul(675_000)))
    }
    #[inline] pub const fn estimate_stark_fold_millijoules(self, fold_count: u32) -> u64 {
        Self::nj_to_mj_ceil(self.scale_nj((fold_count as u64).saturating_mul(13_500_000)))
    }
    #[inline] pub const fn estimate_sls_walk_millijoules(self, steps: u32) -> u64 {
        Self::nj_to_mj_ceil(self.scale_nj((steps as u64).saturating_mul(155)))
    }
    #[inline] pub const fn estimate_lrat_check_millijoules(self, clause_count: u32) -> u64 {
        Self::nj_to_mj_ceil(self.scale_nj((clause_count as u64).saturating_mul(5_000)))
    }
    #[inline] pub const fn estimate_nvme_commit_millijoules(self, pages_4k: u32) -> u64 {
        Self::nj_to_mj_ceil(self.scale_nj((pages_4k as u64).saturating_mul(500_000)))
    }
    #[inline] pub const fn estimate_quic_carriage_millijoules(self, bytes: u64) -> u64 {
        let kib = bytes.saturating_add(1_023) / 1_024;
        Self::nj_to_mj_ceil(self.scale_nj(kib.saturating_mul(100_000)))
    }

    #[inline]
    pub const fn apply_exergy_recovery_mj(raw_millijoules: u64, exergy_recovered_bps: u16) -> u64 {
        let clamped = if exergy_recovered_bps > 10_000 { 10_000u128 } else { exergy_recovered_bps as u128 };
        ((raw_millijoules as u128) * ((BPS_SCALE as u128) - clamped) / (BPS_SCALE as u128)) as u64
    }

    /// Joule-normalized ASERT guild difficulty (`D_global * max(1, share_bps / 3500) * ref_mj / guild_mj`).
    pub const fn normalize_guild_asert_difficulty(
        &self,
        global_difficulty: u64,
        reference_ticket_mj: u64,
        guild_ticket_mj: u64,
        active_share_bps: u16,
    ) -> u64 {
        if global_difficulty == 0 || guild_ticket_mj == 0 { return global_difficulty; }
        let share_num = if active_share_bps > MAX_GUILD_CONSENSUS_CAP_BPS {
            active_share_bps as u128
        } else {
            MAX_GUILD_CONSENSUS_CAP_BPS as u128
        };
        let scaled = (global_difficulty as u128)
            .saturating_mul(share_num)
            .saturating_mul(reference_ticket_mj as u128)
            / ((MAX_GUILD_CONSENSUS_CAP_BPS as u128) * (guild_ticket_mj as u128));
        if scaled == 0 { 1 } else if scaled > (u64::MAX as u128) { u64::MAX } else { scaled as u64 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn telemetry_flags_and_scheduler_modes() {
        let cons = PowerTelemetrySample::new(6_500, 4_000, 42_000, TELEMETRY_FLAG_ON_BATTERY);
        assert_eq!(cons.scheduler_mode(), PowerSchedulerMode::BatteryConservation);
        let solar = PowerTelemetrySample::new(6_500, 45_000, 58_000, TELEMETRY_FLAG_ON_BATTERY | TELEMETRY_FLAG_SOLAR_SURPLUS);
        assert_eq!(solar.scheduler_mode(), PowerSchedulerMode::SolarAbsorption);
        let thermal = PowerTelemetrySample::new(10_000, 60_000, 64_000, TELEMETRY_FLAG_THERMAL_65C_DEMAND);
        assert_eq!(thermal.scheduler_mode(), PowerSchedulerMode::ThermalDemand);
    }

    #[test]
    fn deterministic_estimator_and_exergy_math() {
        let est = DeterministicInstructionEstimator::canonical();
        assert_eq!(est.estimate_m31_tile_millijoules(512, 512), 111);
        let instr = AnvilInstruction::new(AnvilOpcode::VecDotI32M31, 512 * 512);
        assert_eq!(est.estimate_instruction_millijoules(&instr), 111);
        assert_eq!(DeterministicInstructionEstimator::apply_exergy_recovery_mj(1_000, 6_500), 350);
        assert_eq!(est.normalize_guild_asert_difficulty(10_000, 100, 100, 1_000), 10_000);
        assert_eq!(est.normalize_guild_asert_difficulty(10_000, 100, 100, 7_000), 20_000);

        let mut tel = AnvilPowerTelemetry::new();
        let mut s = PowerTelemetrySample::new(9_000, 45_000, 60_000, TELEMETRY_FLAG_SOLAR_SURPLUS);
        s.exergy_recovered_bps = 6_000;
        assert_eq!(tel.record_sample(s, 2_000), 90_000);
        assert_eq!(tel.total_millijoules(), 90_000);
        assert_eq!(tel.net_exergy_millijoules(), 36_000);
        assert_eq!(tel.sample_count(), 1);
    }
}
