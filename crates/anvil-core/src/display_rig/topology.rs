//! Owned arbitrary-scale `DisplayRigTopology` tree (`K >= 1` hosts -> `G >= 1` GPUs -> `N >= 1` displays).
//!
//! Pure `#![no_std]` + `alloc` with zero hardcoded limits on display, GPU, or host counts.
//!
//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

use alloc::{
    format,
    string::{String, ToString},
    vec,
    vec::Vec,
};

use super::{
    schedule_split_frame_tiles, BezelCompensation, ClockSyncLadder, ClusterSyncPolicy,
    DisplayRigError, DisplayTransferCurve, MultiGpuStrategy, OffAxisFrustum, SplitFrameTileWeight,
    WarpEdgeBlend,
};
use crate::hmc_streaming::AnvilHardwareTier;

/// Alloc-backed convenience wrapper around [`schedule_split_frame_tiles`] for arbitrary `G >= 1`.
pub fn schedule_split_frame_tiles_vec(
    adapters: &[(u32, f64)],
    total_span_px: u32,
    guard_band_px: u32,
) -> Result<Vec<SplitFrameTileWeight>, DisplayRigError> {
    let ids: Vec<u32> = adapters.iter().map(|(id, _)| *id).collect();
    let times: Vec<f64> = adapters.iter().map(|(_, ms)| *ms).collect();
    let dummy = SplitFrameTileWeight {
        adapter_index: 0,
        ema_gpu_ms: 1.0,
        normalized_weight: 1.0,
        tile_origin_px: 0,
        tile_span_px: 1,
        guard_band_px: 0,
    };
    let mut out = vec![dummy; adapters.len()];
    let count = schedule_split_frame_tiles(&ids, &times, total_span_px, guard_band_px, &mut out)?;
    out.truncate(count);
    Ok(out)
}

/// Optical projection geometry for a display frustum (`DirectViewMonitor` bypasses warp/blend).
#[derive(Clone, Debug, PartialEq)]
pub enum DisplayProjectionKind {
    DirectViewMonitor {
        bezel: BezelCompensation,
        frustum: OffAxisFrustum,
        lut_3d_id: Option<String>,
    },
    CylindricalProjection {
        frustum: OffAxisFrustum,
        radius_m: f32,
        arc_degrees: f32,
        warp_mesh_uri: Option<String>,
        warp_blend: WarpEdgeBlend,
        lut_3d_id: Option<String>,
    },
    SphericalDomeProjection {
        frustum: OffAxisFrustum,
        radius_m: f32,
        fov_degrees: f32,
        warp_mesh_uri: Option<String>,
        warp_blend: WarpEdgeBlend,
        lut_3d_id: Option<String>,
    },
    CaveWallProjection {
        frustum: OffAxisFrustum,
        wall_width_m: f32,
        wall_height_m: f32,
        warp_mesh_uri: Option<String>,
        warp_blend: WarpEdgeBlend,
        lut_3d_id: Option<String>,
    },
}

impl DisplayProjectionKind {
    pub fn bypasses_warp_and_blend(&self) -> bool {
        matches!(self, Self::DirectViewMonitor { .. })
    }

    pub fn overscan_guard_band(&self) -> f32 {
        match self {
            Self::DirectViewMonitor { .. } => 0.0,
            Self::CylindricalProjection { warp_blend, .. }
            | Self::SphericalDomeProjection { warp_blend, .. }
            | Self::CaveWallProjection { warp_blend, .. } => warp_blend.overscan_guard_band,
        }
    }

    pub fn lut_3d_id(&self) -> Option<&str> {
        match self {
            Self::DirectViewMonitor { lut_3d_id, .. }
            | Self::CylindricalProjection { lut_3d_id, .. }
            | Self::SphericalDomeProjection { lut_3d_id, .. }
            | Self::CaveWallProjection { lut_3d_id, .. } => lut_3d_id.as_deref(),
        }
    }

    pub fn warp_mesh_uri(&self) -> Option<&str> {
        match self {
            Self::DirectViewMonitor { .. } => None,
            Self::CylindricalProjection { warp_mesh_uri, .. }
            | Self::SphericalDomeProjection { warp_mesh_uri, .. }
            | Self::CaveWallProjection { warp_mesh_uri, .. } => warp_mesh_uri.as_deref(),
        }
    }

    pub fn validate(&self) -> Result<(), DisplayRigError> {
        match self {
            Self::DirectViewMonitor { bezel, frustum, .. } => {
                bezel.validate()?;
                frustum.validate()
            }
            Self::CylindricalProjection { frustum, radius_m, arc_degrees, warp_blend, .. } => {
                frustum.validate()?;
                warp_blend.validate()?;
                if !radius_m.is_finite()
                    || *radius_m <= 0.0
                    || !arc_degrees.is_finite()
                    || *arc_degrees <= 0.0
                    || *arc_degrees > 360.0
                {
                    return Err(DisplayRigError::InvalidProjectionGeometry);
                }
                Ok(())
            }
            Self::SphericalDomeProjection { frustum, radius_m, fov_degrees, warp_blend, .. } => {
                frustum.validate()?;
                warp_blend.validate()?;
                if !radius_m.is_finite()
                    || *radius_m <= 0.0
                    || !fov_degrees.is_finite()
                    || *fov_degrees <= 0.0
                    || *fov_degrees > 360.0
                {
                    return Err(DisplayRigError::InvalidProjectionGeometry);
                }
                Ok(())
            }
            Self::CaveWallProjection { frustum, wall_width_m, wall_height_m, warp_blend, .. } => {
                frustum.validate()?;
                warp_blend.validate()?;
                if !wall_width_m.is_finite()
                    || *wall_width_m <= 0.0
                    || !wall_height_m.is_finite()
                    || *wall_height_m <= 0.0
                {
                    return Err(DisplayRigError::InvalidProjectionGeometry);
                }
                Ok(())
            }
        }
    }
}

/// Physical display or projection frustum attached to a GPU adapter.
#[derive(Clone, Debug, PartialEq)]
pub struct DisplayFrustumSpec {
    pub display_id: String,
    pub width_px: u32,
    pub height_px: u32,
    pub refresh_hz: f32,
    pub transfer_curve: DisplayTransferCurve,
    pub projection: DisplayProjectionKind,
    pub origin_m: [f32; 3],
    pub orientation_quat: [f32; 4],
}

impl DisplayFrustumSpec {
    pub fn validate(&self) -> Result<(), DisplayRigError> {
        if self.display_id.trim().is_empty() {
            return Err(DisplayRigError::EmptyDisplayId);
        }
        if self.width_px == 0 || self.height_px == 0 {
            return Err(DisplayRigError::InvalidResolution);
        }
        if !self.refresh_hz.is_finite() || self.refresh_hz <= 0.0 {
            return Err(DisplayRigError::InvalidRefreshHz);
        }
        if self.origin_m.iter().any(|v| !v.is_finite())
            || self.orientation_quat.iter().any(|v| !v.is_finite())
        {
            return Err(DisplayRigError::InvalidPose);
        }
        let norm_sq: f32 = self.orientation_quat.iter().map(|v| v * v).sum();
        if !norm_sq.is_finite() || norm_sq <= 1e-12 {
            return Err(DisplayRigError::InvalidPose);
        }
        self.projection.validate()
    }
}

/// Adapter-scoped GPU inventory entry within a host node (`G >= 1` per host).
#[derive(Clone, Debug, PartialEq)]
pub struct GpuAdapterSpec {
    pub adapter_id: String,
    pub hardware_tier: AnvilHardwareTier,
    pub vram_mib: u32,
    pub strategy: MultiGpuStrategy,
    pub ema_gpu_ms: f64,
    pub displays: Vec<DisplayFrustumSpec>,
}

/// Host machine entry in a display rig (`K >= 1`; `K = 1` runs zero-network in-process).
#[derive(Clone, Debug, PartialEq)]
pub struct HostNodeSpec {
    pub node_id: String,
    pub endpoint: Option<String>,
    pub qecp_pubkey_hex: Option<String>,
    pub gpus: Vec<GpuAdapterSpec>,
}

/// Topology-agnostic `DisplayRigTopology -> K HostNodeSpec -> G GpuAdapterSpec -> N DisplayFrustumSpec`.
#[derive(Clone, Debug, PartialEq)]
pub struct DisplayRigTopology {
    pub rig_id: String,
    pub sync_policy: ClusterSyncPolicy,
    pub clock_sync: ClockSyncLadder,
    pub deadline_ms: f32,
    pub rig_locked_exposure: bool,
    pub hosts: Vec<HostNodeSpec>,
}

impl DisplayRigTopology {
    pub fn host_count(&self) -> usize {
        self.hosts.len()
    }

    pub fn total_gpu_count(&self) -> usize {
        self.hosts.iter().map(|h| h.gpus.len()).sum()
    }

    pub fn total_display_count(&self) -> usize {
        self.hosts.iter().flat_map(|h| &h.gpus).map(|g| g.displays.len()).sum()
    }

    /// True iff `K = 1` host running in-process zero-network local swap-group synchronization.
    pub fn is_single_host_fast_path(&self) -> bool {
        self.hosts.len() == 1 && self.clock_sync == ClockSyncLadder::LocalSwapGroup
    }

    /// True iff single-host fast path AND every display is a direct-view monitor (zero warp/blend).
    pub fn is_zero_warp_fast_path(&self) -> bool {
        self.is_single_host_fast_path()
            && self
                .hosts
                .iter()
                .flat_map(|h| &h.gpus)
                .flat_map(|g| &g.displays)
                .all(|d| d.projection.bypasses_warp_and_blend())
    }

    /// Construct an everyday `K = 1, G = 1, N >= 1` direct-view multi-monitor desk fast path.
    #[allow(clippy::too_many_arguments)]
    pub fn single_host_direct_monitors(
        rig_id: &str,
        adapter_id: &str,
        hardware_tier: AnvilHardwareTier,
        vram_mib: u32,
        display_count: usize,
        width_px: u32,
        height_px: u32,
        refresh_hz: f32,
    ) -> Result<Self, DisplayRigError> {
        let mut displays = Vec::with_capacity(display_count);
        for idx in 0..display_count {
            displays.push(DisplayFrustumSpec {
                display_id: format!("monitor-{idx}"),
                width_px,
                height_px,
                refresh_hz,
                transfer_curve: DisplayTransferCurve::Srgb,
                projection: DisplayProjectionKind::DirectViewMonitor {
                    bezel: BezelCompensation::default(),
                    frustum: OffAxisFrustum::symmetric(0.577, 0.325, 0.1, 10_000.0),
                    lut_3d_id: None,
                },
                origin_m: [idx as f32 * 0.6, 0.0, 0.0],
                orientation_quat: [0.0, 0.0, 0.0, 1.0],
            });
        }
        let rig = Self {
            rig_id: rig_id.to_string(),
            sync_policy: ClusterSyncPolicy::SoftPace,
            clock_sync: ClockSyncLadder::LocalSwapGroup,
            deadline_ms: 1000.0 / refresh_hz.max(1.0),
            rig_locked_exposure: true,
            hosts: vec![HostNodeSpec {
                node_id: "local-host-0".to_string(),
                endpoint: None,
                qecp_pubkey_hex: None,
                gpus: vec![GpuAdapterSpec {
                    adapter_id: adapter_id.to_string(),
                    hardware_tier,
                    vram_mib,
                    strategy: MultiGpuStrategy::PerDisplayAffinity,
                    ema_gpu_ms: 8.33,
                    displays,
                }],
            }],
        };
        rig.validate()?;
        Ok(rig)
    }

    /// Fail-closed validation enforcing `K >= 1`, `G >= 1` per host, `N >= 1` displays,
    /// uniqueness, mutual-QECP network attestation for `K > 1`, and rig-locked exposure for `N > 1`.
    pub fn validate(&self) -> Result<(), DisplayRigError> {
        if self.rig_id.trim().is_empty() {
            return Err(DisplayRigError::EmptyRigId);
        }
        if !self.deadline_ms.is_finite() || self.deadline_ms <= 0.0 {
            return Err(DisplayRigError::InvalidDeadlineMs);
        }
        if self.hosts.is_empty() {
            return Err(DisplayRigError::EmptyHosts);
        }
        let multi_host = self.hosts.len() > 1;
        if multi_host && self.clock_sync == ClockSyncLadder::LocalSwapGroup {
            return Err(DisplayRigError::LocalSwapGroupAcrossNetworkedHosts);
        }

        let mut seen_nodes: Vec<&str> = Vec::with_capacity(self.hosts.len());
        let mut seen_displays: Vec<&str> = Vec::new();

        for host in &self.hosts {
            let nid = host.node_id.trim();
            if nid.is_empty() {
                return Err(DisplayRigError::EmptyNodeId);
            }
            if seen_nodes.contains(&nid) {
                return Err(DisplayRigError::DuplicateNodeId);
            }
            seen_nodes.push(nid);
            if multi_host {
                if host.endpoint.as_deref().is_none_or(|e| e.trim().is_empty()) {
                    return Err(DisplayRigError::MissingNetworkEndpoint);
                }
                if host.qecp_pubkey_hex.as_deref().is_none_or(|k| k.trim().is_empty()) {
                    return Err(DisplayRigError::MissingQecpPublicKey);
                }
            }
            if host.gpus.is_empty() {
                return Err(DisplayRigError::EmptyGpus);
            }
            let mut seen_adapters: Vec<&str> = Vec::with_capacity(host.gpus.len());
            for gpu in &host.gpus {
                let aid = gpu.adapter_id.trim();
                if aid.is_empty() {
                    return Err(DisplayRigError::EmptyAdapterId);
                }
                if seen_adapters.contains(&aid) {
                    return Err(DisplayRigError::DuplicateAdapterId);
                }
                seen_adapters.push(aid);
                if gpu.vram_mib == 0 {
                    return Err(DisplayRigError::InvalidVramMib);
                }
                if !gpu.ema_gpu_ms.is_finite() || gpu.ema_gpu_ms <= 0.0 {
                    return Err(DisplayRigError::InvalidEmaGpuMs);
                }
                for disp in &gpu.displays {
                    disp.validate()?;
                    let did = disp.display_id.trim();
                    if seen_displays.contains(&did) {
                        return Err(DisplayRigError::DuplicateDisplayId);
                    }
                    seen_displays.push(did);
                }
            }
        }
        if seen_displays.is_empty() {
            return Err(DisplayRigError::EmptyDisplays);
        }
        if seen_displays.len() > 1 && !self.rig_locked_exposure {
            return Err(DisplayRigError::PerDisplayAutoExposureDisallowed);
        }
        Ok(())
    }
}
