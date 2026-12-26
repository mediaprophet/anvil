// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0 during active development, transitioning to finite-recoupment commercial licensing (https://github.com/mediaprophet/license — free for natural persons; preserving moral and material interests under UDHR Art. 27(2) and ICESCR Art. 15(1)(c)).

//! Hardware capability ontology, 48-byte nquin wire, and GPU/NPU router.
//!
//! `anvil-core` is `#![no_std]` with zero external runtime dependencies.
//! QualiaDB owns CPU nquin execution. Anvil enables Etalon: adapter truth,
//! shader specialization hints, memory routes, and identifier fabric.

#![no_std]
#![forbid(unsafe_op_in_unsafe_fn)]
#![allow(clippy::missing_safety_doc)]

#[cfg(any(test, feature = "std"))]
extern crate std;

pub mod calibrate;
pub mod crypto_probe;
#[cfg(feature = "std")]
pub mod host_probe;
pub mod hw_profile;
pub mod id_fabric;
pub mod ir;
pub mod node_profile;
pub mod ontology;
pub mod p64_residency;
pub mod power;
pub mod q42_wire;
pub mod register;
pub mod simd;

pub use calibrate::{calibrate_cpu_tile, CalibrationSample};
pub use crypto_probe::{probe_cpu_vendor_stepping, probe_crypto, CryptoIsolationBits};
#[cfg(feature = "std")]
pub use host_probe::probe_live_profile;
pub use hw_profile::{
    AnvilHwProfile, MAX_POUW_WORKING_SET_BYTES, MAX_VERIFY_MICROSECONDS, STEP_CAP_COMPACT,
    STEP_CAP_EXTENDED, STEP_CAP_STANDARD,
};
pub use id_fabric::{
    verify_sanctuary_policy, AnvilContext, AttestationTier, IdentifierRecord, SanctuaryPolicy,
};
pub use ir::{
    AnvilDispatchTable, AnvilInstruction, AnvilOpcode, POLICY_DETERMINISTIC_FP, POLICY_SANCTUARY,
    POLICY_ZERO_COPY,
};
pub use node_profile::{
    AdvertisingDeny, NodeProfile64, NodeProfileError, NODE_PROFILE_BYTES, NODE_PROFILE_MAGIC,
    NODE_PROFILE_VERSION, PROFILE_HAS_GPU_UUID, PROFILE_HAS_IOMMU, PROFILE_HAS_VTX,
    PROFILE_PCI_IS_GPU, PROFILE_SANCTUARY_HW_READY,
};
pub use ontology::{lookup, seeded_ontology, BASELINE_COUNT};
pub use p64_residency::{
    hw_profile_max_hot_vram_bytes, hw_profile_max_warm_ram_bytes, lod_offsets_valid,
    plan_matryoshka_prefetch, AnvilP64ResidencyScheduler, HostResidencySlot,
    MatryoshkaPrefetchPlan, P64MemoryTier, P64ResidencyPhase, P64SlotKind, ResidencyError,
    ADAPTER_STACK_MAX_BYTES, FIELD_LEAF_MAX_BYTES, FIELD_PHASE_DEFAULT_UNIFIED_BUDGET_BYTES,
    FIELD_PHASE_MAX_UNIFIED_BUDGET_BYTES, GIB, LOD0_THRESHOLD_MM, LOD1_THRESHOLD_MM,
    LOD2_THRESHOLD_MM, MATRYOSHKA_LOOKAHEAD_MS, MIB, MICRO_MODEL_MAX_BYTES, SLOT_FLAG_ACTIVE,
    SLOT_FLAG_WARM_RETAINABLE,
};
#[cfg(feature = "std")]
pub use power::{
    read_hwmon_package_temp_mc, read_hwmon_power_mw, read_intel_rapl_energy_uj,
    read_intel_rapl_max_energy_range_uj, read_linux_power_sample,
};
pub use power::{
    AnvilPowerTelemetry, DeterministicInstructionEstimator, EnergySourceClass, PowerError,
    PowerSchedulerMode, PowerTelemetrySample, PowerTelemetrySource,
    BATTERY_CONSERVATION_THRESHOLD_BPS, BPS_SCALE, MAX_GUILD_CONSENSUS_CAP_BPS,
    TELEMETRY_FLAG_ON_BATTERY, TELEMETRY_FLAG_SOLAR_SURPLUS, TELEMETRY_FLAG_THERMAL_65C_DEMAND,
    THERMAL_TARGET_MILLICELSIUS,
};
pub use q42_wire::{
    fnv1a64, write_superblock, AnvilNquin, Q42Header, Q42ParseError, Q42_FLAG_MACHINE_STATE,
    Q42_FLAG_ONTOLOGY, Q42_FLAG_SANCTUARY, Q42_HEADER_BYTES, Q42_MAGIC, Q42_SCHEMA_VERSION,
};
pub use register::{
    CapabilityRegister, ComputeUnitDescriptor, MemoryRoute, SystemHardwareMap, CAP_ARM_I8MM,
    CAP_AVX2, CAP_AVX_VNNI, CAP_HW_RAY_TRACING, CAP_NEON_DOTPROD, CAP_VK_COOP_MATRIX,
    CAP_WASM_RELAXED_SIMD, CAP_WGSL_DP4A, CRYPTO_AES_NI, CRYPTO_SHA_NI, CRYPTO_VAES,
    DOMAIN_COMPUTE, DOMAIN_CRYPTO, DOMAIN_ID_FABRIC, DOMAIN_ISOLATION, DOMAIN_MEMORY,
    ISO_ARM_PAC_MTE, ISO_ARM_SMMU, ISO_INTEL_CET, ISO_VTD_IOMMU, ISO_VTX_EPT,
};
#[cfg(target_arch = "x86_64")]
pub use simd::dot_m31_avx2;
#[cfg(target_arch = "aarch64")]
pub use simd::dot_m31_neon;
pub use simd::{
    add_m31, dot_m31, dot_m31_scalar, execute_dot_u8_i8_host, execute_dot_u8_i8_tile, mul_m31,
    reduce_m31_u32, reduce_m31_u64, sub_m31, AnvilVectorEngine, ScalarEngine, M31,
};
