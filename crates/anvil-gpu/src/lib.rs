//! Etalon GPU handshake.
//!
//! Anvil-gpu does not pull wgpu/prism yet. It turns PCI ids + `deviceUUID`
//! into workgroup / SIMD / memory-route hints Etalon injects into Prism IR.
//! QualiaDB does not route shaders through this crate.

#![forbid(unsafe_op_in_unsafe_fn)]

pub mod adapter_probe;
pub mod specializer;

pub use adapter_probe::{bind_gpu_into_profile, etalon_bind_gpu, AdapterReport};
pub use anvil_core::{
    AnvilHardwareTier, AnvilHmcTierBudget, CommonsMaturityTier, HmcChunkSliceRequest,
    HmcStreamingTier, MaturityGateClaim, WavebandDomain, WavebandRangeDescriptor,
};
pub use specializer::{
    hints_for_pci, hmc_budget_for_gpu_tier, AnvilHwProfile, AnvilPipelineOverrides,
    AssuranceClass, ColabWorkerProfile, EmfSinkOverride, FidelityTier, SpecializerHints,
};
