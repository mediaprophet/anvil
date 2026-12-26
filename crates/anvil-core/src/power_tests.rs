// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0 during active development, transitioning to finite-recoupment commercial licensing (https://github.com/mediaprophet/license — free for natural persons; preserving moral and material interests under UDHR Art. 27(2) and ICESCR Art. 15(1)(c)).

use super::*;

#[test]
fn telemetry_flags_and_canonical_scheduler_modes() {
    assert_eq!(PowerSchedulerMode::ConservationOnly as u8, 0);
    assert_eq!(PowerSchedulerMode::ThermalDemand as u8, 1);
    assert_eq!(PowerSchedulerMode::SolarAbsorption as u8, 2);
    assert_eq!(PowerSchedulerMode::BalancedCivic as u8, 3);
    assert_eq!(THERMAL_TARGET_MILLICELSIUS, 62_000);

    let cons = PowerTelemetrySample::new(6_500, 4_000, 42_000, TELEMETRY_FLAG_ON_BATTERY);
    assert_eq!(cons.scheduler_mode(), PowerSchedulerMode::ConservationOnly);
    let unverified_solar = PowerTelemetrySample::new(
        6_500, 4_000, 42_000, TELEMETRY_FLAG_ON_BATTERY | TELEMETRY_FLAG_SOLAR_SURPLUS,
    );
    assert_eq!(unverified_solar.scheduler_mode(), PowerSchedulerMode::ConservationOnly);

    let mut solar = unverified_solar;
    solar.solar_surplus_milliwatts = 15_000;
    assert_eq!(solar.scheduler_mode(), PowerSchedulerMode::SolarAbsorption);

    let mut thermal_cold = PowerTelemetrySample::new(10_000, 60_000, 60_000, TELEMETRY_FLAG_THERMAL_65C_DEMAND);
    thermal_cold.thermal_tank_temp_mc = 61_999;
    assert_eq!(thermal_cold.scheduler_mode(), PowerSchedulerMode::ThermalDemand);
    thermal_cold.thermal_tank_temp_mc = 62_000;
    assert_eq!(thermal_cold.scheduler_mode(), PowerSchedulerMode::BalancedCivic);
}

#[test]
fn deterministic_estimator_exergy_validation_and_ceil_asert() {
    let est = DeterministicInstructionEstimator::canonical();
    assert_eq!(est.estimate_m31_dot_tile_millijoules(512, 512), 111);
    assert_eq!(est.estimate_m31_tile_millijoules(512, 512), 111);
    assert_eq!(est.estimate_m31_gemm_millijoules(16, 16, 16), Ok(2));
    assert_eq!(est.estimate_m31_gemm_millijoules(u64::MAX, u64::MAX, 2), Err(PowerError::ArithmeticOverflow));

    assert_eq!(est.normalize_guild_asert_difficulty(10_000, 100, 100, 1_000), Ok(10_000));
    assert_eq!(est.normalize_guild_asert_difficulty(10_000, 100, 100, 7_000), Ok(20_000));
    // Ceiling division: 100 * 3500 * 1 / (3500 * 3) = 33.33 -> 34.
    assert_eq!(est.normalize_guild_asert_difficulty(100, 1, 3, 1_000), Ok(34));
    assert_eq!(est.normalize_guild_asert_difficulty(100, 0, 10, 1_000), Err(PowerError::ZeroTicketEnergy));
    assert_eq!(est.normalize_guild_asert_difficulty(100, 10, 0, 1_000), Err(PowerError::ZeroTicketEnergy));

    let mut tel = AnvilPowerTelemetry::from_sample(PowerTelemetrySample::new(9_000, 1_000, 40_000, 0));
    assert_eq!((tel.sample_count(), tel.total_millijoules()), (0, 0));

    let mut bad_unmatched = PowerTelemetrySample::new(9_000, 45_000, 60_000, 0);
    bad_unmatched.exergy_recovered_bps = 100;
    assert_eq!(tel.record_sample(bad_unmatched, 1_000), Err(PowerError::UnmatchedGridExergyForbidden));

    let mut bad_bps = bad_unmatched;
    bad_bps.energy_source_class = EnergySourceClass::CurtailedOrOffGridSolar as u8;
    bad_bps.exergy_recovered_bps = 10_001;
    assert_eq!(tel.record_sample(bad_bps, 1_000), Err(PowerError::InvalidExergyBps(10_001)));

    let mut s = PowerTelemetrySample::new(9_000, 45_000, 60_000, TELEMETRY_FLAG_SOLAR_SURPLUS);
    s.energy_source_class = EnergySourceClass::CurtailedOrOffGridSolar as u8;
    s.exergy_recovered_bps = 6_000;
    assert_eq!(tel.record_sample(s, 2_000), Ok(90_000));
    assert_eq!((tel.total_millijoules(), tel.net_exergy_millijoules(), tel.sample_count()), (90_000, 36_000, 1));
}
