//! Hardware capability ontology, 48-byte nquin wire, and GPU/NPU router.
//!
//! `anvil-core` is `#![no_std]` with zero external runtime dependencies.
//! QualiaDB owns CPU nquin execution. Anvil enables Etalon: adapter truth,
//! shader specialization hints, memory routes, and identifier fabric.

#![no_std]
#![forbid(unsafe_op_in_unsafe_fn)]
#![allow(clippy::missing_safety_doc)]

#[cfg(any(test, feature = "alloc"))]
extern crate alloc;
#[cfg(any(test, feature = "std"))]
extern crate std;

pub mod burst_offload;
pub mod calibrate;
pub mod cluster_sync;
pub mod crypto_probe;
pub mod display_rig;
pub mod hmc_streaming;
#[cfg(feature = "std")]
pub mod host_probe;
pub mod id_fabric;
pub mod ir;
pub mod maturity_gate;
pub mod node_profile;
pub mod ontology;
pub mod q42_wire;
pub mod register;
pub mod simd;

#[cfg(feature = "alloc")]
pub use burst_offload::{format_digest_hex, parse_digest_hex};
pub use burst_offload::{
    digests_equal_ct, is_zero_digest, BurstJobKind, BurstOffloadError, BurstOffloadRequest,
    BurstOffloadTarget, DerivedCacheReceipt,
};
pub use calibrate::{calibrate_cpu_tile, CalibrationSample};
#[cfg(feature = "alloc")]
pub use cluster_sync::assign_tiles_work_stealing_vec;
pub use cluster_sync::{
    assign_tiles_work_stealing, reduce_gpu_to_host, reduce_host_to_coordinator,
    verify_seam_gate_lt_1_lsb, ClusterSyncError, ClusterSyncTelemetry, ExposureHistogramSummary,
    FrameSyncPacket, HeadlessTileAssignment, RigExposureLock, TilePoolWorker, FRAME_SYNC_MAGIC,
    FRAME_SYNC_PACKET_MAX_BYTES, FRAME_SYNC_VERSION, FRAME_SYNC_WIRE_BYTES,
    SEAM_GATE_MAX_DELTA_LINEAR,
};
pub use crypto_probe::{probe_cpu_vendor_stepping, probe_crypto, CryptoIsolationBits};
#[cfg(feature = "alloc")]
pub use display_rig::{
    parse_display_rig_yaml, schedule_split_frame_tiles_vec, DisplayFrustumSpec,
    DisplayProjectionKind, DisplayRigTopology, GpuAdapterSpec, HostNodeSpec,
};
pub use display_rig::{
    schedule_split_frame_tiles, BezelCompensation, ClockSyncLadder, ClusterSyncPolicy,
    DisplayRigError, DisplayTransferCurve, MultiGpuStrategy, OffAxisFrustum, SplitFrameTileWeight,
    WarpEdgeBlend, RECOMMENDED_OVERSCAN_MAX, RECOMMENDED_OVERSCAN_MIN,
};
pub use hmc_streaming::{
    filter_range_chunks, select_streaming_tier_for_distance, AnvilHardwareTier, AnvilHmcTierBudget,
    HmcChunkSliceRequest, HmcStreamingError, HmcStreamingTier, MeronymyScaleBand,
    HMC_PAGE_ALIGN_4096, QBDL_HEADER_BYTES,
};
#[cfg(feature = "std")]
pub use host_probe::probe_live_profile;
pub use id_fabric::{
    verify_sanctuary_policy, AnvilContext, AttestationTier, IdentifierRecord, SanctuaryPolicy,
};
pub use ir::{
    AnvilDispatchTable, AnvilInstruction, AnvilOpcode, POLICY_DETERMINISTIC_FP, POLICY_SANCTUARY,
    POLICY_ZERO_COPY,
};
pub use maturity_gate::{
    validate_maturity_claim, validate_waveband_range, CommonsMaturityTier, MaturityGateClaim,
    MaturityGateError, WavebandDomain, WavebandRangeDescriptor, WavebandRangeError,
};
pub use ontology::{lookup, seeded_ontology, BASELINE_COUNT};
pub use node_profile::{
    AdvertisingDeny, NodeProfile64, NodeProfileError, NODE_PROFILE_BYTES, NODE_PROFILE_MAGIC,
    NODE_PROFILE_VERSION, PROFILE_HAS_GPU_UUID, PROFILE_HAS_IOMMU, PROFILE_HAS_VTX,
    PROFILE_PCI_IS_GPU, PROFILE_SANCTUARY_HW_READY,
};
pub use q42_wire::{
    fnv1a64, write_superblock, AnvilNquin, Q42Header, Q42ParseError, Q42_FLAG_MACHINE_STATE,
    Q42_FLAG_ONTOLOGY, Q42_FLAG_SANCTUARY, Q42_HEADER_BYTES, Q42_MAGIC, Q42_SCHEMA_VERSION,
};
pub use register::{
    CapabilityRegister, ComputeUnitDescriptor, MemoryRoute, SystemHardwareMap, CAP_ARM_I8MM,
    CAP_AVX2, CAP_AVX_VNNI, CAP_HW_RAY_TRACING, CAP_NEON_DOTPROD, CAP_VK_COOP_MATRIX, CAP_WGSL_DP4A,
    CAP_WASM_RELAXED_SIMD, CRYPTO_AES_NI, CRYPTO_SHA_NI, CRYPTO_VAES, DOMAIN_COMPUTE, DOMAIN_CRYPTO,
    DOMAIN_ID_FABRIC, DOMAIN_ISOLATION, DOMAIN_MEMORY, ISO_ARM_PAC_MTE, ISO_ARM_SMMU, ISO_INTEL_CET,
    ISO_VTD_IOMMU, ISO_VTX_EPT,
};
pub use simd::{execute_dot_u8_i8_host, execute_dot_u8_i8_tile, AnvilVectorEngine, ScalarEngine};
