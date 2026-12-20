//! `WP-SOTA-22` Multi-GPU & Networked Multi-Host Synchronization Protocol:
//! `FrameSyncPacket` (`<= 2 KiB`), 2-Stage Hierarchical Exposure Reduction (`GPU -> Host -> Coordinator`),
//! `HeadlessTilePool` work-stealing scheduler, `ClusterSyncTelemetry`, and `< 1 LSB` seam gate.
//!
//! Pure `#![no_std]` with optional `alloc` convenience wrappers and zero hardcoded limits on
//! host, GPU, display, or tile counts. Everyday `K = 1` multi-monitor desks bypass networking.
//!
//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

#[cfg(any(test, feature = "alloc"))]
use alloc::{vec, vec::Vec};

use crate::burst_offload::is_zero_digest;
use crate::display_rig::{ClockSyncLadder, ClusterSyncPolicy};

/// Fixed 4-byte wire magic for [`FrameSyncPacket`].
pub const FRAME_SYNC_MAGIC: [u8; 4] = *b"QFSP";
/// Current [`FrameSyncPacket`] wire version.
pub const FRAME_SYNC_VERSION: u16 = 1;
/// Hard control-plane ceiling (`2 KiB`) from Master Plan §5.3.1.
pub const FRAME_SYNC_PACKET_MAX_BYTES: usize = 2048;
/// Exact fixed binary size (bytes) of an encoded [`FrameSyncPacket`] (`134 B << 2048 B`).
pub const FRAME_SYNC_WIRE_BYTES: usize = 134;
/// Strict SOTA multi-frustum boundary gate (`<= 0.002` linear, strictly `< 1/255` = 1 LSB in 8-bit).
pub const SEAM_GATE_MAX_DELTA_LINEAR: f32 = 0.002;

const FLAG_QECP_AUTHENTICATED: u8 = 1 << 0;

/// Fail-closed validation, codec, reduction, and scheduling errors for cluster synchronization.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ClusterSyncError {
    InvalidMagic,
    UnsupportedVersion(u16),
    PacketTooLarge { actual: usize, max: usize },
    InvalidPacketLength { expected: usize, actual: usize },
    BufferTooSmall { required: usize, capacity: usize },
    ChecksumMismatch,
    UnknownSyncPolicy(u8),
    UnknownClockLadder(u8),
    InvalidFlags(u8),
    NonZeroReservedByte(u8),
    NonFiniteFloat,
    InvalidSunDirection,
    InvalidCameraMotor,
    ZeroMasterDigest,
    ZeroHostCount,
    ZeroDisplayCount,
    LocalSwapGroupAcrossNetworkedHosts,
    UnauthenticatedNetworkPacket,
    EmptyExposureInput,
    InvalidExposureSummary,
    SampleCountOverflow,
    ZeroTiles,
    NoOnlineWorkers,
    InvalidWorkerEmaMs,
    InvalidTelemetry,
}

/// Compact deterministic control-plane broadcast packet (`134 B <= 2 KiB`) locking frame time,
/// simulation tick, rig exposure, sun/wind state, PGA camera pose, and untouched Master SHA-256.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct FrameSyncPacket {
    pub version: u16,
    pub frame_index: u64,
    pub sim_time_ns: u64,
    pub ptp_epoch_ns: u64,
    pub rig_exposure_ev: f32,
    pub sun_direction: [f32; 3],
    pub wind_seed: u64,
    pub camera_pose_pga: [f32; 8],
    pub master_sha256: [u8; 32],
    pub sync_policy: ClusterSyncPolicy,
    pub clock_ladder: ClockSyncLadder,
    pub host_count: u32,
    pub display_count: u32,
    pub qecp_authenticated: bool,
    pub crc32c: u32,
}

impl FrameSyncPacket {
    /// Zero-network in-process fast-path predicate (`false` for `K = 1` standalone multi-monitor desks).
    pub const fn requires_network_broadcast(&self) -> bool {
        self.host_count > 1
    }

    /// Fail-closed semantic validation enforced prior to encoding and after decoding.
    pub fn validate(&self) -> Result<(), ClusterSyncError> {
        if self.version != FRAME_SYNC_VERSION { return Err(ClusterSyncError::UnsupportedVersion(self.version)); }
        if !self.rig_exposure_ev.is_finite()
            || self.sun_direction.iter().any(|v| !v.is_finite())
            || self.camera_pose_pga.iter().any(|v| !v.is_finite())
        {
            return Err(ClusterSyncError::NonFiniteFloat);
        }
        let sun_sq: f32 = self.sun_direction.iter().map(|v| v * v).sum();
        if !sun_sq.is_finite() || sun_sq <= 1e-12 { return Err(ClusterSyncError::InvalidSunDirection); }
        let rotor_sq: f32 = self.camera_pose_pga[..4].iter().map(|v| v * v).sum();
        if !rotor_sq.is_finite() || rotor_sq <= 1e-12 { return Err(ClusterSyncError::InvalidCameraMotor); }
        if is_zero_digest(&self.master_sha256) { return Err(ClusterSyncError::ZeroMasterDigest); }
        if self.host_count == 0 { return Err(ClusterSyncError::ZeroHostCount); }
        if self.display_count == 0 { return Err(ClusterSyncError::ZeroDisplayCount); }
        if self.host_count > 1 && self.clock_ladder == ClockSyncLadder::LocalSwapGroup {
            return Err(ClusterSyncError::LocalSwapGroupAcrossNetworkedHosts);
        }
        if self.host_count > 1 && !self.qecp_authenticated {
            return Err(ClusterSyncError::UnauthenticatedNetworkPacket);
        }
        Ok(())
    }

    /// Deterministically encode into `out` (`134` bytes with trailing CRC32C) without heap allocation.
    pub fn encode_bytes(&self, out: &mut [u8]) -> Result<usize, ClusterSyncError> {
        self.validate()?;
        if out.len() < FRAME_SYNC_WIRE_BYTES {
            return Err(ClusterSyncError::BufferTooSmall { required: FRAME_SYNC_WIRE_BYTES, capacity: out.len() });
        }
        out[0..4].copy_from_slice(&FRAME_SYNC_MAGIC);
        out[4..6].copy_from_slice(&self.version.to_le_bytes());
        out[6..14].copy_from_slice(&self.frame_index.to_le_bytes());
        out[14..22].copy_from_slice(&self.sim_time_ns.to_le_bytes());
        out[22..30].copy_from_slice(&self.ptp_epoch_ns.to_le_bytes());
        out[30..34].copy_from_slice(&self.rig_exposure_ev.to_le_bytes());
        write_f32_slice(&mut out[34..46], &self.sun_direction);
        out[46..54].copy_from_slice(&self.wind_seed.to_le_bytes());
        write_f32_slice(&mut out[54..86], &self.camera_pose_pga);
        out[86..118].copy_from_slice(&self.master_sha256);
        (out[118], out[119], out[120], out[121]) =
            (self.sync_policy as u8, self.clock_ladder as u8, u8::from(self.qecp_authenticated), 0);
        out[122..126].copy_from_slice(&self.host_count.to_le_bytes());
        out[126..130].copy_from_slice(&self.display_count.to_le_bytes());
        let crc = compute_crc32c(&out[..130]);
        out[130..134].copy_from_slice(&crc.to_le_bytes());
        Ok(FRAME_SYNC_WIRE_BYTES)
    }

    /// Fail-closed decoder validating length (`<= 2 KiB`, exact `134 B`), magic, CRC32C, and semantics.
    pub fn decode_bytes(bytes: &[u8]) -> Result<Self, ClusterSyncError> {
        if bytes.len() > FRAME_SYNC_PACKET_MAX_BYTES {
            return Err(ClusterSyncError::PacketTooLarge { actual: bytes.len(), max: FRAME_SYNC_PACKET_MAX_BYTES });
        }
        if bytes.len() != FRAME_SYNC_WIRE_BYTES {
            return Err(ClusterSyncError::InvalidPacketLength { expected: FRAME_SYNC_WIRE_BYTES, actual: bytes.len() });
        }
        if bytes[0..4] != FRAME_SYNC_MAGIC {
            return Err(ClusterSyncError::InvalidMagic);
        }
        let stored_crc = u32::from_le_bytes(read_u8x4(bytes, 130));
        if compute_crc32c(&bytes[..130]) != stored_crc {
            return Err(ClusterSyncError::ChecksumMismatch);
        }
        let sync_policy = match bytes[118] {
            0 => ClusterSyncPolicy::StrictGenlock,
            1 => ClusterSyncPolicy::SoftPace,
            2 => ClusterSyncPolicy::HeadlessTilePool,
            other => return Err(ClusterSyncError::UnknownSyncPolicy(other)),
        };
        let clock_ladder = match bytes[119] {
            0 => ClockSyncLadder::LocalSwapGroup,
            1 => ClockSyncLadder::HardwareGenlock,
            2 => ClockSyncLadder::Ieee1588Ptp,
            3 => ClockSyncLadder::SoftPaceLan,
            other => return Err(ClusterSyncError::UnknownClockLadder(other)),
        };
        if (bytes[120] & !FLAG_QECP_AUTHENTICATED) != 0 {
            return Err(ClusterSyncError::InvalidFlags(bytes[120]));
        }
        if bytes[121] != 0 {
            return Err(ClusterSyncError::NonZeroReservedByte(bytes[121]));
        }
        let mut master_sha256 = [0u8; 32];
        master_sha256.copy_from_slice(&bytes[86..118]);
        let pkt = Self {
            version: u16::from_le_bytes([bytes[4], bytes[5]]),
            frame_index: u64::from_le_bytes(read_u8x8(bytes, 6)),
            sim_time_ns: u64::from_le_bytes(read_u8x8(bytes, 14)),
            ptp_epoch_ns: u64::from_le_bytes(read_u8x8(bytes, 22)),
            rig_exposure_ev: f32::from_le_bytes(read_u8x4(bytes, 30)),
            sun_direction: read_f32_array::<3>(&bytes[34..46]),
            wind_seed: u64::from_le_bytes(read_u8x8(bytes, 46)),
            camera_pose_pga: read_f32_array::<8>(&bytes[54..86]),
            master_sha256,
            sync_policy,
            clock_ladder,
            host_count: u32::from_le_bytes(read_u8x4(bytes, 122)),
            display_count: u32::from_le_bytes(read_u8x4(bytes, 126)),
            qecp_authenticated: (bytes[120] & FLAG_QECP_AUTHENTICATED) != 0,
            crc32c: stored_crc,
        };
        pkt.validate()?;
        Ok(pkt)
    }
}

/// Associative per-GPU or per-host luminance histogram summary for 2-stage exposure locking.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ExposureHistogramSummary {
    pub log_luma_sum: f64,
    pub weight_sum: f64,
    pub min_log_luma: f32,
    pub max_log_luma: f32,
    pub sample_count: u64,
}

impl ExposureHistogramSummary {
    pub fn validate(&self) -> Result<(), ClusterSyncError> {
        let valid = self.log_luma_sum.is_finite()
            && self.weight_sum.is_finite()
            && self.weight_sum > 0.0
            && self.min_log_luma.is_finite()
            && self.max_log_luma.is_finite()
            && self.max_log_luma >= self.min_log_luma
            && self.sample_count > 0;
        if !valid {
            return Err(ClusterSyncError::InvalidExposureSummary);
        }
        Ok(())
    }
}

/// Rig-wide unified exposure lock broadcast by the Coordinator for `frame_id + 1`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct RigExposureLock {
    pub mean_log_luma: f64,
    pub rig_exposure_ev: f32,
    pub min_log_luma: f32,
    pub max_log_luma: f32,
    pub total_weight: f64,
    pub total_samples: u64,
}

/// Stage 1 associative reduction (`GPU -> Host`): merges arbitrary GPU summaries with Kahan summation.
pub fn reduce_gpu_to_host(gpu_summaries: &[ExposureHistogramSummary]) -> Result<ExposureHistogramSummary, ClusterSyncError> {
    if gpu_summaries.is_empty() {
        return Err(ClusterSyncError::EmptyExposureInput);
    }
    let (mut luma_sum, mut luma_c, mut weight_sum, mut weight_c) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut min_luma, mut max_luma, mut samples) = (f32::INFINITY, f32::NEG_INFINITY, 0_u64);
    for s in gpu_summaries {
        s.validate()?;
        kahan_add(&mut luma_sum, &mut luma_c, s.log_luma_sum);
        kahan_add(&mut weight_sum, &mut weight_c, s.weight_sum);
        min_luma = min_luma.min(s.min_log_luma);
        max_luma = max_luma.max(s.max_log_luma);
        samples = samples.checked_add(s.sample_count).ok_or(ClusterSyncError::SampleCountOverflow)?;
    }
    let merged = ExposureHistogramSummary {
        log_luma_sum: luma_sum,
        weight_sum,
        min_log_luma: min_luma,
        max_log_luma: max_luma,
        sample_count: samples,
    };
    merged.validate()?;
    Ok(merged)
}

/// Stage 2 associative reduction (`Host -> Coordinator`): locks one unified rig-wide exposure EV.
pub fn reduce_host_to_coordinator(host_summaries: &[ExposureHistogramSummary]) -> Result<RigExposureLock, ClusterSyncError> {
    let merged = reduce_gpu_to_host(host_summaries)?;
    let mean_log_luma = merged.log_luma_sum / merged.weight_sum;
    let rig_exposure_ev = (-mean_log_luma) as f32;
    if !mean_log_luma.is_finite() || !rig_exposure_ev.is_finite() {
        return Err(ClusterSyncError::NonFiniteFloat);
    }
    Ok(RigExposureLock {
        mean_log_luma,
        rig_exposure_ev,
        min_log_luma: merged.min_log_luma,
        max_log_luma: merged.max_log_luma,
        total_weight: merged.weight_sum,
        total_samples: merged.sample_count,
    })
}

/// Worker node/GPU slot in a fault-isolated [`ClusterSyncPolicy::HeadlessTilePool`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TilePoolWorker {
    pub host_index: u32,
    pub adapter_index: u32,
    pub ema_gpu_ms: f64,
    pub online: bool,
}

/// Deterministic tile assignment emitted by [`assign_tiles_work_stealing`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct HeadlessTileAssignment {
    pub tile_id: u32,
    pub host_index: u32,
    pub adapter_index: u32,
    pub reassigned_from_drop: bool,
}

/// Zero-heap deterministic work-stealing batch assigner weighted by `1.0 / ema_gpu_ms`.
///
/// Offline workers (`online == false`) are transparently bypassed so surviving GPUs/hosts steal
/// 100% of tiles with zero hardcoded tile, GPU, or host ceilings.
pub fn assign_tiles_work_stealing(
    tile_count: u32,
    workers: &[TilePoolWorker],
    out: &mut [HeadlessTileAssignment],
) -> Result<usize, ClusterSyncError> {
    if tile_count == 0 {
        return Err(ClusterSyncError::ZeroTiles);
    }
    let needed = tile_count as usize;
    if out.len() < needed {
        return Err(ClusterSyncError::BufferTooSmall { required: needed, capacity: out.len() });
    }
    let (mut online_count, mut any_dropped, mut total_inv) = (0usize, false, 0.0_f64);
    for w in workers {
        if !w.online {
            any_dropped = true;
            continue;
        }
        let inv = if w.ema_gpu_ms.is_finite() && w.ema_gpu_ms > 0.0 { 1.0 / w.ema_gpu_ms } else { 0.0 };
        if !inv.is_finite() || inv <= 0.0 {
            return Err(ClusterSyncError::InvalidWorkerEmaMs);
        }
        total_inv += inv;
        online_count += 1;
    }
    if online_count == 0 {
        return Err(ClusterSyncError::NoOnlineWorkers);
    }
    if !total_inv.is_finite() || total_inv <= 0.0 {
        return Err(ClusterSyncError::InvalidWorkerEmaMs);
    }
    let (mut seen_online, mut acc_weight, mut assigned) = (0usize, 0.0_f64, 0_u32);
    for w in workers.iter().filter(|w| w.online) {
        seen_online += 1;
        acc_weight += (1.0 / w.ema_gpu_ms) / total_inv;
        let target_end = if seen_online == online_count {
            tile_count
        } else {
            ((acc_weight * tile_count as f64 + 0.5) as u32).clamp(assigned, tile_count)
        };
        for tile_id in assigned..target_end {
            out[tile_id as usize] = HeadlessTileAssignment {
                tile_id,
                host_index: w.host_index,
                adapter_index: w.adapter_index,
                reassigned_from_drop: any_dropped,
            };
        }
        assigned = target_end;
    }
    Ok(needed)
}

#[cfg(any(test, feature = "alloc"))]
pub fn assign_tiles_work_stealing_vec(
    tile_count: u32,
    workers: &[TilePoolWorker],
) -> Result<Vec<HeadlessTileAssignment>, ClusterSyncError> {
    let dummy = HeadlessTileAssignment { tile_id: 0, host_index: 0, adapter_index: 0, reassigned_from_drop: false };
    let mut out = vec![dummy; tile_count as usize];
    let n = assign_tiles_work_stealing(tile_count, workers, &mut out)?;
    out.truncate(n);
    Ok(out)
}

/// Telemetry record mirrored into `render_pass_trace.json` for `H6MultiDisplay` cluster sync.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ClusterSyncTelemetry {
    pub host_count: u32,
    pub gpu_count: u32,
    pub display_count: u32,
    pub zero_net_fast_path: bool,
    pub sync_policy: ClusterSyncPolicy,
    pub clock_ladder: ClockSyncLadder,
    pub max_clock_skew_us: u32,
    pub frame_sync_bytes: u32,
    pub rig_exposure_ev: f32,
    pub max_seam_delta_lsb: f32,
    pub reassigned_tiles: u32,
}

impl ClusterSyncTelemetry {
    pub fn validate(&self) -> Result<(), ClusterSyncError> {
        let basic_ok = self.host_count > 0 && self.gpu_count > 0 && self.display_count > 0
            && (self.frame_sync_bytes as usize) <= FRAME_SYNC_PACKET_MAX_BYTES
            && self.rig_exposure_ev.is_finite()
            && self.max_seam_delta_lsb.is_finite()
            && self.max_seam_delta_lsb >= 0.0;
        let fast_ok = !self.zero_net_fast_path
            || (self.host_count == 1 && self.frame_sync_bytes == 0 && self.clock_ladder == ClockSyncLadder::LocalSwapGroup);
        let multi_ok = self.host_count <= 1
            || (!self.zero_net_fast_path && self.clock_ladder != ClockSyncLadder::LocalSwapGroup);
        if !(basic_ok && fast_ok && multi_ok) {
            return Err(ClusterSyncError::InvalidTelemetry);
        }
        Ok(())
    }

    pub fn passes_seam_gate(&self) -> bool {
        self.max_seam_delta_lsb.is_finite() && self.max_seam_delta_lsb >= 0.0 && self.max_seam_delta_lsb < 1.0
    }
}

/// Strict multi-frustum seam gate (`<= 0.002` linear and strictly `< 1 / 255` 8-bit LSB).
pub fn verify_seam_gate_lt_1_lsb(max_seam_delta_linear: f32) -> bool {
    max_seam_delta_linear.is_finite()
        && max_seam_delta_linear >= 0.0
        && max_seam_delta_linear <= SEAM_GATE_MAX_DELTA_LINEAR
        && max_seam_delta_linear < (1.0 / 255.0)
}

#[inline]
fn kahan_add(sum: &mut f64, comp: &mut f64, val: f64) {
    let y = val - *comp;
    let t = *sum + y;
    *comp = (t - *sum) - y;
    *sum = t;
}

fn write_f32_slice(dst: &mut [u8], vals: &[f32]) {
    for (i, v) in vals.iter().enumerate() { dst[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes()); }
}

fn read_f32_array<const N: usize>(src: &[u8]) -> [f32; N] {
    let mut out = [0.0_f32; N];
    for (i, slot) in out.iter_mut().enumerate() { *slot = f32::from_le_bytes(read_u8x4(src, i * 4)); }
    out
}

const fn compute_crc32c(bytes: &[u8]) -> u32 {
    let (mut crc, mut i) = (0xFFFF_FFFF_u32, 0);
    while i < bytes.len() {
        crc ^= bytes[i] as u32;
        let mut bit = 0;
        while bit < 8 {
            crc = (crc >> 1) ^ (0x82F6_3B78 & (crc & 1).wrapping_neg());
            bit += 1;
        }
        i += 1;
    }
    !crc
}

#[inline]
const fn read_u8x4(b: &[u8], o: usize) -> [u8; 4] { [b[o], b[o + 1], b[o + 2], b[o + 3]] }

#[inline]
const fn read_u8x8(b: &[u8], o: usize) -> [u8; 8] {
    [b[o], b[o + 1], b[o + 2], b[o + 3], b[o + 4], b[o + 5], b[o + 6], b[o + 7]]
}
