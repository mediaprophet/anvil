// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0 during active development, transitioning to finite-recoupment commercial licensing (https://github.com/mediaprophet/license — free for natural persons; preserving moral and material interests under UDHR Art. 27(2) and ICESCR Art. 15(1)(c)).

//! Hardware power telemetry, off-grid scheduler modes, and deterministic Compute-Joule estimation.

#![forbid(unsafe_code)]

#[cfg(feature = "std")]
#[path = "power_linux.rs"]
pub mod linux;

#[cfg(feature = "std")]
pub use linux::{
    read_hwmon_package_temp_mc, read_hwmon_power_mw, read_intel_rapl_energy_uj,
    read_intel_rapl_max_energy_range_uj, read_linux_power_sample,
};

use crate::hw_profile::AnvilHwProfile;
use crate::ir::{AnvilInstruction, AnvilOpcode};
use core::mem::{align_of, offset_of, size_of};

pub const TELEMETRY_FLAG_ON_BATTERY: u16 = 1 << 0;
pub const TELEMETRY_FLAG_SOLAR_SURPLUS: u16 = 1 << 1;
/// Indicates an attached thermal-storage loop targeting ~65 C; scheduler engages `ThermalDemand`
/// whenever tank temperature is below [`THERMAL_TARGET_MILLICELSIUS`] (`62_000` mC hysteresis floor).
pub const TELEMETRY_FLAG_THERMAL_65C_DEMAND: u16 = 1 << 2;
pub const BPS_SCALE: u64 = 10_000;
pub const BATTERY_CONSERVATION_THRESHOLD_BPS: u16 = 8_000;
pub const MAX_GUILD_CONSENSUS_CAP_BPS: u16 = 3_500;
pub const THERMAL_TARGET_MILLICELSIUS: i32 = 62_000;

/// Validation and arithmetic errors for power telemetry and ASERT energy normalization.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PowerError {
    InvalidExergyBps(u16),
    UnmatchedGridExergyForbidden,
    InvalidEnergySourceClass(u8),
    ZeroTicketEnergy,
    ArithmeticOverflow,
}

impl core::fmt::Display for PowerError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidExergyBps(bps) => write!(f, "exergy_recovered_bps {bps} exceeds 10000"),
            Self::UnmatchedGridExergyForbidden => {
                f.write_str("exergy recovery credit is forbidden on UnmatchedGridMix (0x04)")
            }
            Self::InvalidEnergySourceClass(cls) => write!(f, "unknown EnergySourceClass {cls:#04x}"),
            Self::ZeroTicketEnergy => f.write_str("reference and guild ticket energy must be non-zero"),
            Self::ArithmeticOverflow => f.write_str("integer overflow in energy calculation"),
        }
    }
}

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

/// Canonical off-grid / AERMP PoUW dispatch mode derived from [`PowerTelemetrySample`].
///
/// Discriminants are canonical across `anvil-core` and `qualia-pouw` re-exports:
/// `ConservationOnly = 0`, `ThermalDemand = 1`, `SolarAbsorption = 2`, `BalancedCivic = 3`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum PowerSchedulerMode {
    /// Battery SOC below 80.00% without verified solar surplus; suspend heavy compute.
    ConservationOnly = 0,
    /// Active thermal-storage demand with tank temperature below [`THERMAL_TARGET_MILLICELSIUS`].
    ThermalDemand = 1,
    /// Verified solar curtailment or surplus power available (`solar_surplus_milliwatts > 0`).
    SolarAbsorption = 2,
    /// Nominal balanced civic workload schedule.
    BalancedCivic = 3,
}

impl PowerSchedulerMode {
    #[inline]
    pub const fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::ConservationOnly),
            1 => Some(Self::ThermalDemand),
            2 => Some(Self::SolarAbsorption),
            3 => Some(Self::BalancedCivic),
            _ => None,
        }
    }

    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }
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
    assert!(offset_of!(PowerTelemetrySample, exergy_recovered_bps) == 12);
    assert!(offset_of!(PowerTelemetrySample, energy_source_class) == 14);
    assert!(offset_of!(PowerTelemetrySample, reserved_pad) == 15);
    assert!(offset_of!(PowerTelemetrySample, solar_surplus_milliwatts) == 16);
    assert!(offset_of!(PowerTelemetrySample, thermal_tank_temp_mc) == 20);
    assert!(offset_of!(PowerTelemetrySample, sample_timestamp_ms) == 24);
};

impl PowerTelemetrySample {
    #[inline]
    pub const fn new(
        battery_soc_bps: u16,
        instantaneous_milliwatts: u32,
        die_temp_mc: i32,
        flags: u16,
    ) -> Self {
        Self {
            instantaneous_milliwatts,
            die_temp_mc,
            battery_soc_bps,
            flags,
            exergy_recovered_bps: 0,
            energy_source_class: EnergySourceClass::UnmatchedGridMix as u8,
            reserved_pad: 0,
            solar_surplus_milliwatts: 0,
            thermal_tank_temp_mc: 0,
            sample_timestamp_ms: 0,
        }
    }

    #[inline] pub const fn has_flag(self, bit: u16) -> bool { (self.flags & bit) != 0 }
    #[inline] pub const fn on_battery(self) -> bool { self.has_flag(TELEMETRY_FLAG_ON_BATTERY) }
    #[inline] pub const fn solar_surplus(self) -> bool { self.has_flag(TELEMETRY_FLAG_SOLAR_SURPLUS) }
    #[inline] pub const fn thermal_65c_demand(self) -> bool { self.has_flag(TELEMETRY_FLAG_THERMAL_65C_DEMAND) }

    /// Derives canonical [`PowerSchedulerMode`] using pure integer predicates.
    ///
    /// - `SolarAbsorption` requires `TELEMETRY_FLAG_SOLAR_SURPLUS` AND
    ///   `solar_surplus_milliwatts > 0` (matching `qualia-pouw`).
    /// - `ThermalDemand` requires `TELEMETRY_FLAG_THERMAL_65C_DEMAND` AND
    ///   `thermal_tank_temp_mc < THERMAL_TARGET_MILLICELSIUS` (`62_000` mC).
    #[inline]
    pub const fn scheduler_mode(self) -> PowerSchedulerMode {
        let on_battery = self.on_battery();
        let solar_active = self.solar_surplus() && self.solar_surplus_milliwatts > 0;
        let thermal_active =
            self.thermal_65c_demand() && self.thermal_tank_temp_mc < THERMAL_TARGET_MILLICELSIUS;
        if on_battery && !solar_active && self.battery_soc_bps < BATTERY_CONSERVATION_THRESHOLD_BPS {
            PowerSchedulerMode::ConservationOnly
        } else if solar_active {
            PowerSchedulerMode::SolarAbsorption
        } else if thermal_active {
            PowerSchedulerMode::ThermalDemand
        } else {
            PowerSchedulerMode::BalancedCivic
        }
    }
}

/// Platform telemetry reader interface (implemented in `std`/OS crates for RAPL/hwmon/MPPT).
pub trait PowerTelemetrySource {
    fn sample_power(&self) -> PowerTelemetrySample;
}

/// Accumulates validated power samples into deterministic millijoule totals with exergy recovery.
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

    /// Seeds `latest` telemetry without integrating energy (`sample_count = 0`, `total_millijoules = 0`).
    #[inline]
    pub const fn from_sample(sample: PowerTelemetrySample) -> Self {
        Self {
            latest: sample,
            total_millijoules: 0,
            net_exergy_millijoules: 0,
            sample_count: 0,
        }
    }

    /// Validates and integrates `sample` over `elapsed_ms` (`mW * ms / 1000 = mJ`) using pure integer math.
    pub fn record_sample(
        &mut self,
        sample: PowerTelemetrySample,
        elapsed_ms: u64,
    ) -> Result<u64, PowerError> {
        let source = EnergySourceClass::from_u8(sample.energy_source_class)
            .ok_or(PowerError::InvalidEnergySourceClass(sample.energy_source_class))?;
        if sample.exergy_recovered_bps > BPS_SCALE as u16 {
            return Err(PowerError::InvalidExergyBps(sample.exergy_recovered_bps));
        }
        if source == EnergySourceClass::UnmatchedGridMix && sample.exergy_recovered_bps > 0 {
            return Err(PowerError::UnmatchedGridExergyForbidden);
        }
        let product = (sample.instantaneous_milliwatts as u128)
            .checked_mul(elapsed_ms as u128)
            .ok_or(PowerError::ArithmeticOverflow)?;
        let raw_mj = u64::try_from(product / 1_000).map_err(|_| PowerError::ArithmeticOverflow)?;
        let net_mj = DeterministicInstructionEstimator::apply_exergy_recovery_mj(
            raw_mj,
            sample.exergy_recovered_bps,
        );
        let new_total = self
            .total_millijoules
            .checked_add(raw_mj)
            .ok_or(PowerError::ArithmeticOverflow)?;
        let new_net = self
            .net_exergy_millijoules
            .checked_add(net_mj)
            .ok_or(PowerError::ArithmeticOverflow)?;
        self.latest = sample;
        self.total_millijoules = new_total;
        self.net_exergy_millijoules = new_net;
        self.sample_count = self.sample_count.saturating_add(1);
        Ok(raw_mj)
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

    /// Estimates an `M x N x K` Mersenne-31 GEMM tile (`m * n * k` MACs at `420 nJ` base per MAC).
    pub const fn estimate_m31_gemm_millijoules(
        self,
        m: u64,
        n: u64,
        k: u64,
    ) -> Result<u64, PowerError> {
        let mn = match (m as u128).checked_mul(n as u128) {
            Some(v) => v,
            None => return Err(PowerError::ArithmeticOverflow),
        };
        let macs = match mn.checked_mul(k as u128) {
            Some(v) => v,
            None => return Err(PowerError::ArithmeticOverflow),
        };
        let base_nj = match macs.checked_mul(420) {
            Some(v) => v,
            None => return Err(PowerError::ArithmeticOverflow),
        };
        let scaled_nj = match base_nj.checked_mul(self.profile_scale_bps as u128) {
            Some(v) => v / (BPS_SCALE as u128),
            None => return Err(PowerError::ArithmeticOverflow),
        };
        let mj = if scaled_nj == 0 {
            0
        } else {
            let q = scaled_nj / 1_000_000;
            if scaled_nj % 1_000_000 == 0 { q } else { q + 1 }
        };
        if mj > u64::MAX as u128 {
            return Err(PowerError::ArithmeticOverflow);
        }
        Ok(mj as u64)
    }

    /// Estimates a `rows * cols` M31 dot-product tile (`420 nJ` base per element).
    #[inline]
    pub const fn estimate_m31_dot_tile_millijoules(self, rows: u32, cols: u32) -> u64 {
        Self::nj_to_mj_ceil(self.scale_nj((rows as u64).saturating_mul(cols as u64).saturating_mul(420)))
    }

    /// Compatibility alias for [`Self::estimate_m31_dot_tile_millijoules`].
    /// For full `M x N x K` GEMM tiles (`m * n * k` MACs), call [`Self::estimate_m31_gemm_millijoules`].
    #[inline]
    pub const fn estimate_m31_tile_millijoules(self, rows: u32, cols: u32) -> u64 {
        self.estimate_m31_dot_tile_millijoules(rows, cols)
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

    /// Joule-normalized ASERT guild difficulty using ceiling integer division:
    /// `ceil(D_global * max(1, share_bps / 3500) * ref_mj / guild_mj)`.
    pub const fn normalize_guild_asert_difficulty(
        &self,
        global_difficulty: u128,
        reference_ticket_mj: u64,
        guild_ticket_mj: u64,
        active_share_bps: u16,
    ) -> Result<u128, PowerError> {
        if guild_ticket_mj == 0 || reference_ticket_mj == 0 {
            return Err(PowerError::ZeroTicketEnergy);
        }
        if global_difficulty == 0 {
            return Ok(0);
        }
        let share_num = if active_share_bps > MAX_GUILD_CONSENSUS_CAP_BPS {
            active_share_bps as u128
        } else {
            MAX_GUILD_CONSENSUS_CAP_BPS as u128
        };
        let den = (MAX_GUILD_CONSENSUS_CAP_BPS as u128) * (guild_ticket_mj as u128);
        let factor = share_num * (reference_ticket_mj as u128);
        let (hi, lo) = mul_u128_wide(global_difficulty, factor);
        if hi >= den { return Err(PowerError::ArithmeticOverflow); }
        let (mut rem, mut quot, mut i) = (hi, 0u128, 0u32);
        while i < 128 {
            let bit = (lo >> (127 - i)) & 1;
            let rem_carry = rem >> 127;
            rem = (rem << 1) | bit;
            quot <<= 1;
            if rem_carry != 0 || rem >= den {
                rem = rem.wrapping_sub(den);
                quot |= 1;
            }
            i += 1;
        }
        if rem == 0 { Ok(quot) } else {
            match quot.checked_add(1) { Some(v) => Ok(v), None => Err(PowerError::ArithmeticOverflow) }
        }
    }
}

const fn mul_u128_wide(a: u128, b: u128) -> (u128, u128) {
    let (a_lo, a_hi) = (a & 0xFFFF_FFFF_FFFF_FFFF, a >> 64);
    let (b_lo, b_hi) = (b & 0xFFFF_FFFF_FFFF_FFFF, b >> 64);
    let (p0, p1, p2, p3) = (a_lo * b_lo, a_lo * b_hi, a_hi * b_lo, a_hi * b_hi);
    let mid1 = p1 + (p0 >> 64);
    let (mid, carry1) = mid1.overflowing_add(p2);
    ((p3 + (mid >> 64) + ((carry1 as u128) << 64)), (p0 & 0xFFFF_FFFF_FFFF_FFFF) | (mid << 64))
}

#[cfg(test)]
#[path = "power_tests.rs"]
mod tests;
#[cfg(test)]
mod r5_tests {
    use super::*;
    #[test]
    fn ac_solar_requires_positive_mw_and_wide_asert_no_overflow() {
        let fake_ac = PowerTelemetrySample::new(10_000, 30_000, 45_000, TELEMETRY_FLAG_SOLAR_SURPLUS);
        assert_eq!(fake_ac.scheduler_mode(), PowerSchedulerMode::BalancedCivic);
        let mut real_ac = fake_ac; real_ac.solar_surplus_milliwatts = 1;
        assert_eq!(real_ac.scheduler_mode(), PowerSchedulerMode::SolarAbsorption);
        let est = DeterministicInstructionEstimator::canonical();
        assert_eq!(est.normalize_guild_asert_difficulty(u128::MAX, 1, 1, 3_500), Ok(u128::MAX));
        assert_eq!(est.normalize_guild_asert_difficulty(u128::MAX, 2, 1, 3_500), Err(PowerError::ArithmeticOverflow));
        assert!(est.normalize_guild_asert_difficulty(u128::MAX - 1, 2, 3, 3_500).is_ok());
        assert_eq!(est.normalize_guild_asert_difficulty(u128::MAX - 1, 3, 2, 3_500), Err(PowerError::ArithmeticOverflow));
    }
}
