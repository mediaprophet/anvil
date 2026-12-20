//! Topology-agnostic `H6MultiDisplay` rig ontology, multi-GPU strategy policy,
//! deterministic `ema_gpu_ms` split-frame tile scheduling, and `display-rig.q42.yaml` parsing.
//!
//! Pure `#![no_std]` core primitives with optional `alloc` / `std` owned rig trees supporting
//! arbitrary `K >= 1` hosts, `G >= 1` GPUs per host, and `N >= 1` displays with zero hardcoded
//! scale ceilings. Everyday single-host direct-view desks (`K = 1, G = 1, N = 2..6`) run as a
//! zero-network, zero-warp fast path.
//!
//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

#[cfg(any(test, feature = "alloc"))]
mod topology;
#[cfg(any(test, feature = "alloc"))]
mod yaml;

#[cfg(any(test, feature = "alloc"))]
pub use topology::{
    schedule_split_frame_tiles_vec, DisplayFrustumSpec, DisplayProjectionKind, DisplayRigTopology,
    GpuAdapterSpec, HostNodeSpec,
};
#[cfg(any(test, feature = "alloc"))]
pub use yaml::parse_display_rig_yaml;

/// Recommended lower bound (5%) for warped/edge-blended multi-frustum overscan guard-band.
pub const RECOMMENDED_OVERSCAN_MIN: f32 = 0.05;
/// Recommended upper bound (10%) for warped/edge-blended multi-frustum overscan guard-band.
pub const RECOMMENDED_OVERSCAN_MAX: f32 = 0.10;

/// Fail-closed validation and parsing errors for `H6MultiDisplay` rig descriptors.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum DisplayRigError {
    NaiveAfrDisallowed,
    UnknownMultiGpuStrategy,
    UnknownClusterSyncPolicy,
    UnknownClockSyncLadder,
    UnknownTransferCurve,
    UnknownProjectionKind,
    UnknownHardwareTier,
    EmptyRigId,
    EmptyNodeId,
    EmptyAdapterId,
    EmptyDisplayId,
    DuplicateNodeId,
    DuplicateAdapterId,
    DuplicateDisplayId,
    EmptyHosts,
    EmptyGpus,
    EmptyDisplays,
    MissingNetworkEndpoint,
    MissingQecpPublicKey,
    LocalSwapGroupAcrossNetworkedHosts,
    PerDisplayAutoExposureDisallowed,
    InvalidDeadlineMs,
    InvalidVramMib,
    InvalidEmaGpuMs,
    InvalidResolution,
    InvalidRefreshHz,
    InvalidBezelCompensation,
    InvalidFrustum,
    InvalidProjectionGeometry,
    InvalidWarpBlend,
    InvalidPose,
    InvalidGuardBand,
    InvalidSplitFrameInput,
    InvalidTileWeight,
    OutputBufferTooSmall { required: usize, capacity: usize },
    MalformedYaml { line: usize },
    UnknownYamlKey { line: usize },
    InvalidYamlValue { line: usize },
}

/// Explicit intra-host multi-GPU execution strategy.
///
/// Naive Alternate-Frame Rendering (AFR) is intentionally omitted and rejected fail-closed
/// by [`Self::parse_tag`] because it corrupts temporal TAA/GTAO/DDGI history and adds latency.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum MultiGpuStrategy {
    /// Each GPU renders the display frustum(s) physically wired to its scanout outputs.
    #[default]
    PerDisplayAffinity = 0,
    /// Primary GPU renders and transfers surface via DMA-BUF / DXGI / external-memory to scanout GPU.
    CrossAdapterPresent = 1,
    /// Dynamically partitions a frustum into screen-space tiles weighted by measured `ema_gpu_ms`.
    SplitFrameTile = 2,
    /// Primary GPU presents while secondary GPU(s) asynchronously compute DDGI/DAG/SVT/path-trace.
    HeterogeneousOffload = 3,
}

impl MultiGpuStrategy {
    pub const fn as_canonical_tag(self) -> &'static str {
        match self {
            Self::PerDisplayAffinity => "per-display-affinity",
            Self::CrossAdapterPresent => "cross-adapter-present",
            Self::SplitFrameTile => "split-frame-tile",
            Self::HeterogeneousOffload => "heterogeneous-offload",
        }
    }

    /// Parse a multi-GPU strategy tag fail-closed, explicitly rejecting naive AFR requests.
    pub fn parse_tag(raw: &str) -> Result<Self, DisplayRigError> {
        let s = raw.trim();
        if matches_any_ascii_ci(
            s,
            &[
                "afr",
                "alternate_frame_rendering",
                "alternate-frame-rendering",
                "alternateframerendering",
                "naive_afr",
                "naive-afr",
            ],
        ) {
            return Err(DisplayRigError::NaiveAfrDisallowed);
        }
        if matches_any_ascii_ci(
            s,
            &["per-display-affinity", "per_display_affinity", "perdisplayaffinity"],
        ) {
            Ok(Self::PerDisplayAffinity)
        } else if matches_any_ascii_ci(
            s,
            &["cross-adapter-present", "cross_adapter_present", "crossadapterpresent"],
        ) {
            Ok(Self::CrossAdapterPresent)
        } else if matches_any_ascii_ci(
            s,
            &["split-frame-tile", "split_frame_tile", "splitframetile"],
        ) {
            Ok(Self::SplitFrameTile)
        } else if matches_any_ascii_ci(
            s,
            &["heterogeneous-offload", "heterogeneous_offload", "heterogeneousoffload"],
        ) {
            Ok(Self::HeterogeneousOffload)
        } else {
            Err(DisplayRigError::UnknownMultiGpuStrategy)
        }
    }
}

/// Fault-isolated cluster presentation and scheduling policy.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ClusterSyncPolicy {
    /// Wait up to `deadline_ms`; hold last coherent frame on drop so displays never tear.
    StrictGenlock = 0,
    /// Interactive multi-machine pacing where a lagging secondary host never stalls primary work.
    #[default]
    SoftPace = 1,
    /// Work-stealing headless tile pool reassigning tiles to surviving GPUs/hosts on disconnect.
    HeadlessTilePool = 2,
}

impl ClusterSyncPolicy {
    pub const fn as_canonical_tag(self) -> &'static str {
        match self {
            Self::StrictGenlock => "strict-genlock",
            Self::SoftPace => "soft-pace",
            Self::HeadlessTilePool => "headless-tile-pool",
        }
    }

    pub fn parse_tag(raw: &str) -> Result<Self, DisplayRigError> {
        let s = raw.trim();
        if matches_any_ascii_ci(s, &["strict-genlock", "strict_genlock", "strictgenlock"]) {
            Ok(Self::StrictGenlock)
        } else if matches_any_ascii_ci(s, &["soft-pace", "soft_pace", "softpace"]) {
            Ok(Self::SoftPace)
        } else if matches_any_ascii_ci(
            s,
            &["headless-tile-pool", "headless_tile_pool", "headlesstilepool"],
        ) {
            Ok(Self::HeadlessTilePool)
        } else {
            Err(DisplayRigError::UnknownClusterSyncPolicy)
        }
    }
}

/// Ordered clock and swap-barrier synchronization degradation ladder.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum ClockSyncLadder {
    /// In-process zero-network VSync / swap group (`K = 1` fast path).
    #[default]
    LocalSwapGroup = 0,
    /// Hardware genlock (`Quadro Sync` / `FirePro S400` / `SMPTE ST 2059`).
    HardwareGenlock = 1,
    /// IEEE-1588 Precision Time Protocol (`ptp4l`) software swap barrier.
    Ieee1588Ptp = 2,
    /// Commodity Ethernet LAN RTT-calibrated phase lock.
    SoftPaceLan = 3,
}

impl ClockSyncLadder {
    pub const fn as_canonical_tag(self) -> &'static str {
        match self {
            Self::LocalSwapGroup => "local-swap-group",
            Self::HardwareGenlock => "hardware-genlock",
            Self::Ieee1588Ptp => "ieee-1588-ptp",
            Self::SoftPaceLan => "soft-pace-lan",
        }
    }

    pub fn parse_tag(raw: &str) -> Result<Self, DisplayRigError> {
        let s = raw.trim();
        if matches_any_ascii_ci(s, &["local-swap-group", "local_swap_group", "localswapgroup"]) {
            Ok(Self::LocalSwapGroup)
        } else if matches_any_ascii_ci(
            s,
            &["hardware-genlock", "hardware_genlock", "hardwaregenlock"],
        ) {
            Ok(Self::HardwareGenlock)
        } else if matches_any_ascii_ci(
            s,
            &["ieee-1588-ptp", "ieee_1588_ptp", "ieee1588ptp", "ptp"],
        ) {
            Ok(Self::Ieee1588Ptp)
        } else if matches_any_ascii_ci(s, &["soft-pace-lan", "soft_pace_lan", "softpacelan"]) {
            Ok(Self::SoftPaceLan)
        } else {
            Err(DisplayRigError::UnknownClockSyncLadder)
        }
    }

    /// Select the strongest synchronization rung available for `host_count` hosts.
    pub const fn select_strongest(
        host_count: usize,
        hardware_genlock_available: bool,
        ptp_available: bool,
    ) -> Self {
        if host_count <= 1 {
            Self::LocalSwapGroup
        } else if hardware_genlock_available {
            Self::HardwareGenlock
        } else if ptp_available {
            Self::Ieee1588Ptp
        } else {
            Self::SoftPaceLan
        }
    }
}

/// Per-display electro-optical transfer curve declared in `display-rig.q42.yaml`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum DisplayTransferCurve {
    #[default]
    Srgb = 0,
    DciP3 = 1,
    Rec2020Pq = 2,
    Hlg = 3,
}

impl DisplayTransferCurve {
    pub const fn as_canonical_tag(self) -> &'static str {
        match self {
            Self::Srgb => "srgb",
            Self::DciP3 => "dci-p3",
            Self::Rec2020Pq => "rec2020-pq",
            Self::Hlg => "hlg",
        }
    }

    pub fn parse_tag(raw: &str) -> Result<Self, DisplayRigError> {
        let s = raw.trim();
        if s.eq_ignore_ascii_case("srgb") {
            Ok(Self::Srgb)
        } else if matches_any_ascii_ci(s, &["dci-p3", "dci_p3", "dcip3"]) {
            Ok(Self::DciP3)
        } else if matches_any_ascii_ci(s, &["rec2020-pq", "rec2020_pq", "rec2020pq", "st-2084-pq"])
        {
            Ok(Self::Rec2020Pq)
        } else if s.eq_ignore_ascii_case("hlg") {
            Ok(Self::Hlg)
        } else {
            Err(DisplayRigError::UnknownTransferCurve)
        }
    }
}

/// Physical and pixel bezel compensation for flat/curved direct-view monitor arrays and LED walls.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct BezelCompensation {
    pub left_mm: f32,
    pub right_mm: f32,
    pub top_mm: f32,
    pub bottom_mm: f32,
    pub left_px: u32,
    pub right_px: u32,
    pub top_px: u32,
    pub bottom_px: u32,
}

impl BezelCompensation {
    pub fn validate(&self) -> Result<(), DisplayRigError> {
        for mm in [self.left_mm, self.right_mm, self.top_mm, self.bottom_mm] {
            if !mm.is_finite() || mm < 0.0 {
                return Err(DisplayRigError::InvalidBezelCompensation);
            }
        }
        Ok(())
    }
}

/// Asymmetric off-axis camera frustum bounds in tangent space (`near_m`, `far_m` in meters).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct OffAxisFrustum {
    pub left_tan: f32,
    pub right_tan: f32,
    pub bottom_tan: f32,
    pub top_tan: f32,
    pub near_m: f32,
    pub far_m: f32,
}

impl OffAxisFrustum {
    pub const fn symmetric(half_x_tan: f32, half_y_tan: f32, near_m: f32, far_m: f32) -> Self {
        Self {
            left_tan: -half_x_tan,
            right_tan: half_x_tan,
            bottom_tan: -half_y_tan,
            top_tan: half_y_tan,
            near_m,
            far_m,
        }
    }

    pub fn validate(&self) -> Result<(), DisplayRigError> {
        let vals = [
            self.left_tan,
            self.right_tan,
            self.bottom_tan,
            self.top_tan,
            self.near_m,
            self.far_m,
        ];
        if vals.iter().any(|v| !v.is_finite())
            || self.right_tan <= self.left_tan
            || self.top_tan <= self.bottom_tan
            || self.near_m <= 0.0
            || self.far_m <= self.near_m
        {
            return Err(DisplayRigError::InvalidFrustum);
        }
        Ok(())
    }
}

/// Soft-edge photometric blend, black-level lift, and overscan guard-band for projected surfaces.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct WarpEdgeBlend {
    pub soft_edge_blend_gamma: f32,
    pub black_level_lift: f32,
    /// Fractional overscan guard-band around frustum edges (typically `0.05..=0.10`, i.e. 5–10%).
    pub overscan_guard_band: f32,
}

impl Default for WarpEdgeBlend {
    fn default() -> Self {
        Self {
            soft_edge_blend_gamma: 2.2,
            black_level_lift: 0.0,
            overscan_guard_band: RECOMMENDED_OVERSCAN_MIN,
        }
    }
}

impl WarpEdgeBlend {
    pub fn validate(&self) -> Result<(), DisplayRigError> {
        if !self.soft_edge_blend_gamma.is_finite()
            || self.soft_edge_blend_gamma <= 0.0
            || self.soft_edge_blend_gamma > 10.0
            || !self.black_level_lift.is_finite()
            || !(0.0..=0.25).contains(&self.black_level_lift)
            || !self.overscan_guard_band.is_finite()
            || !(0.0..=0.25).contains(&self.overscan_guard_band)
        {
            return Err(DisplayRigError::InvalidWarpBlend);
        }
        Ok(())
    }

    pub fn is_recommended_overscan(&self) -> bool {
        (RECOMMENDED_OVERSCAN_MIN..=RECOMMENDED_OVERSCAN_MAX).contains(&self.overscan_guard_band)
    }
}

/// Deterministic screen-space tile assignment weighted inversely by measured `ema_gpu_ms`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SplitFrameTileWeight {
    pub adapter_index: u32,
    pub ema_gpu_ms: f64,
    pub normalized_weight: f64,
    pub tile_origin_px: u32,
    pub tile_span_px: u32,
    pub guard_band_px: u32,
}

impl SplitFrameTileWeight {
    pub fn validate(&self) -> Result<(), DisplayRigError> {
        if !self.ema_gpu_ms.is_finite()
            || self.ema_gpu_ms <= 0.0
            || !self.normalized_weight.is_finite()
            || self.normalized_weight <= 0.0
            || self.normalized_weight > 1.0
            || self.tile_span_px == 0
        {
            return Err(DisplayRigError::InvalidTileWeight);
        }
        Ok(())
    }
}

/// Zero-heap deterministic split-frame tile scheduler weighting GPUs by `1.0 / ema_gpu_ms`.
///
/// Guarantees exact pixel conservation (`sum(tile_span_px) == total_span_px`), zero gaps,
/// zero panics, and fail-closed rejection of non-finite or non-positive `ema_gpu_ms`.
pub fn schedule_split_frame_tiles(
    adapter_indices: &[u32],
    ema_gpu_ms: &[f64],
    total_span_px: u32,
    guard_band_px: u32,
    out: &mut [SplitFrameTileWeight],
) -> Result<usize, DisplayRigError> {
    let n = adapter_indices.len();
    if n == 0 || n != ema_gpu_ms.len() {
        return Err(DisplayRigError::InvalidSplitFrameInput);
    }
    if out.len() < n {
        return Err(DisplayRigError::OutputBufferTooSmall { required: n, capacity: out.len() });
    }
    if total_span_px == 0 || (total_span_px as usize) < n {
        return Err(DisplayRigError::InvalidResolution);
    }
    if guard_band_px >= total_span_px {
        return Err(DisplayRigError::InvalidGuardBand);
    }

    let mut total_inv = 0.0_f64;
    for &ms in ema_gpu_ms {
        if !ms.is_finite() || ms <= 0.0 {
            return Err(DisplayRigError::InvalidEmaGpuMs);
        }
        let inv = 1.0 / ms;
        if !inv.is_finite() || inv <= 0.0 {
            return Err(DisplayRigError::InvalidEmaGpuMs);
        }
        total_inv += inv;
    }
    if !total_inv.is_finite() || total_inv <= 0.0 {
        return Err(DisplayRigError::InvalidEmaGpuMs);
    }

    let extra_total = total_span_px - (n as u32);
    let usable = extra_total as f64;
    let mut acc_weight = 0.0_f64;
    let mut prev_extra = 0_u32;
    let mut cursor = 0_u32;

    for i in 0..n {
        let weight = (1.0 / ema_gpu_ms[i]) / total_inv;
        if !weight.is_finite() || weight <= 0.0 {
            return Err(DisplayRigError::InvalidTileWeight);
        }
        acc_weight += weight;
        let next_extra = if i + 1 == n {
            extra_total
        } else {
            ((acc_weight * usable + 0.5) as u32).clamp(prev_extra, extra_total)
        };
        let span = 1 + (next_extra - prev_extra);
        let entry = SplitFrameTileWeight {
            adapter_index: adapter_indices[i],
            ema_gpu_ms: ema_gpu_ms[i],
            normalized_weight: weight,
            tile_origin_px: cursor,
            tile_span_px: span,
            guard_band_px,
        };
        entry.validate()?;
        out[i] = entry;
        cursor += span;
        prev_extra = next_extra;
    }
    Ok(n)
}

#[inline]
pub(crate) fn matches_any_ascii_ci(input: &str, candidates: &[&str]) -> bool {
    candidates.iter().any(|c| input.eq_ignore_ascii_case(c))
}
