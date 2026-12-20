//! Etalon GPU handshake.
//!
//! Anvil-gpu does not pull wgpu/prism yet. It turns PCI ids + `deviceUUID`
//! into workgroup / SIMD / memory-route hints Etalon injects into Prism IR.
//! QualiaDB does not route shaders through this crate.
//!
//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

#![forbid(unsafe_op_in_unsafe_fn)]

pub mod adapter_probe;
pub mod specializer;

pub use adapter_probe::{bind_gpu_into_profile, etalon_bind_gpu, AdapterReport};
pub use anvil_core::{
    digests_equal_ct, format_digest_hex, is_zero_digest, parse_digest_hex, parse_display_rig_yaml,
    schedule_split_frame_tiles, schedule_split_frame_tiles_vec, AnvilHardwareTier,
    AnvilHmcTierBudget, BezelCompensation, BurstJobKind, BurstOffloadError, BurstOffloadRequest,
    BurstOffloadTarget, ClockSyncLadder, ClusterSyncPolicy, CommonsMaturityTier,
    DerivedCacheReceipt, DisplayFrustumSpec, DisplayProjectionKind, DisplayRigError,
    DisplayRigTopology, DisplayTransferCurve, GpuAdapterSpec, HmcChunkSliceRequest,
    HmcStreamingTier, HostNodeSpec, MaturityGateClaim, MultiGpuStrategy, OffAxisFrustum,
    SplitFrameTileWeight, WarpEdgeBlend, WavebandDomain, WavebandRangeDescriptor,
    RECOMMENDED_OVERSCAN_MAX, RECOMMENDED_OVERSCAN_MIN,
};
pub use specializer::{
    hints_for_pci, hmc_budget_for_gpu_tier, AnvilHwProfile, AnvilPipelineOverrides,
    AssuranceClass, ColabWorkerProfile, EmfSinkOverride, FidelityTier, GiReflectionTier,
    OutputAdaptationMode, SpecializerHints, TierParityDescriptor, TierParityViolation,
};
