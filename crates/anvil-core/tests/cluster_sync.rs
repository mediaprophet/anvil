//! Integration tests for `WP-SOTA-22` `FrameSyncPacket`, 2-stage hierarchical exposure reduction,
//! `HeadlessTilePool` work-stealing fault tolerance, `ClusterSyncTelemetry`, and `< 1 LSB` seam gate.
//!
//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

use anvil_core::{
    assign_tiles_work_stealing, reduce_gpu_to_host, reduce_host_to_coordinator,
    verify_seam_gate_lt_1_lsb, ClockSyncLadder, ClusterSyncError, ClusterSyncPolicy,
    ClusterSyncTelemetry, ExposureHistogramSummary, FrameSyncPacket, HeadlessTileAssignment,
    TilePoolWorker, FRAME_SYNC_PACKET_MAX_BYTES, FRAME_SYNC_VERSION, FRAME_SYNC_WIRE_BYTES,
    SEAM_GATE_MAX_DELTA_LINEAR,
};

const MASTER_DIGEST: [u8; 32] = [0x42; 32];

fn sample_packet(host_count: u32, display_count: u32) -> FrameSyncPacket {
    FrameSyncPacket {
        version: FRAME_SYNC_VERSION,
        frame_index: 120_480,
        sim_time_ns: 2_008_000_000_000,
        ptp_epoch_ns: 1_766_221_914_000_000_000,
        rig_exposure_ev: -0.75,
        sun_direction: [0.35, 0.85, -0.39],
        wind_seed: 0xDEAD_BEEF_CAFE_0042,
        camera_pose_pga: [1.0, 0.0, 0.0, 0.0, 0.0, 1.5, 2.0, -4.0],
        master_sha256: MASTER_DIGEST,
        sync_policy: if host_count > 1 {
            ClusterSyncPolicy::StrictGenlock
        } else {
            ClusterSyncPolicy::SoftPace
        },
        clock_ladder: if host_count > 1 {
            ClockSyncLadder::Ieee1588Ptp
        } else {
            ClockSyncLadder::LocalSwapGroup
        },
        host_count,
        display_count,
        qecp_authenticated: host_count > 1,
        crc32c: 0,
    }
}

#[test]
fn frame_sync_packet_codec_round_trips_under_2kib_and_fails_closed() {
    assert!(FRAME_SYNC_WIRE_BYTES <= FRAME_SYNC_PACKET_MAX_BYTES);
    assert_eq!(FRAME_SYNC_PACKET_MAX_BYTES, 2048);

    // K=1 standalone multi-monitor desk uses zero-network fast path.
    let desk = sample_packet(1, 3);
    assert!(!desk.requires_network_broadcast());
    let mut buf = [0u8; 256];
    let n = desk.encode_bytes(&mut buf).expect("encode desk packet");
    assert_eq!(n, FRAME_SYNC_WIRE_BYTES);
    let decoded = FrameSyncPacket::decode_bytes(&buf[..n]).expect("decode desk packet");
    assert_eq!(decoded.frame_index, desk.frame_index);
    assert_eq!(decoded.camera_pose_pga, desk.camera_pose_pga);
    assert_eq!(decoded.master_sha256, MASTER_DIGEST);

    // K=25 networked full-dome requires network broadcast and mutual QECP authentication.
    let dome = sample_packet(25, 100);
    assert!(dome.requires_network_broadcast());
    let n_dome = dome.encode_bytes(&mut buf).expect("encode dome packet");
    let decoded_dome = FrameSyncPacket::decode_bytes(&buf[..n_dome]).expect("decode dome packet");
    assert_eq!(decoded_dome.host_count, 25);
    assert_eq!(decoded_dome.display_count, 100);
    assert!(decoded_dome.qecp_authenticated);

    // 1-bit tamper anywhere in wire packet fails CRC32C fail-closed.
    let mut tampered = buf;
    tampered[42] ^= 0x01;
    assert_eq!(
        FrameSyncPacket::decode_bytes(&tampered[..n_dome]),
        Err(ClusterSyncError::ChecksumMismatch)
    );

    // Bad magic fails closed.
    let mut bad_magic = buf;
    bad_magic[0] = b'X';
    assert_eq!(
        FrameSyncPacket::decode_bytes(&bad_magic[..n_dome]),
        Err(ClusterSyncError::InvalidMagic)
    );

    // Oversized buffer > 2 KiB fails closed.
    let huge = [0u8; FRAME_SYNC_PACKET_MAX_BYTES + 1];
    assert_eq!(
        FrameSyncPacket::decode_bytes(&huge),
        Err(ClusterSyncError::PacketTooLarge {
            actual: FRAME_SYNC_PACKET_MAX_BYTES + 1,
            max: FRAME_SYNC_PACKET_MAX_BYTES,
        })
    );

    // Semantic fail-closed guards: zero digest, NaN float, zero host/display, unauthenticated K>1, LocalSwapGroup K>1.
    let mut zero_digest = desk;
    zero_digest.master_sha256 = [0u8; 32];
    assert_eq!(zero_digest.encode_bytes(&mut buf), Err(ClusterSyncError::ZeroMasterDigest));

    let mut nan_ev = desk;
    nan_ev.rig_exposure_ev = f32::NAN;
    assert_eq!(nan_ev.encode_bytes(&mut buf), Err(ClusterSyncError::NonFiniteFloat));

    let mut zero_hosts = desk;
    zero_hosts.host_count = 0;
    assert_eq!(zero_hosts.encode_bytes(&mut buf), Err(ClusterSyncError::ZeroHostCount));

    let mut zero_displays = desk;
    zero_displays.display_count = 0;
    assert_eq!(zero_displays.encode_bytes(&mut buf), Err(ClusterSyncError::ZeroDisplayCount));

    let mut unauth_net = dome;
    unauth_net.qecp_authenticated = false;
    assert_eq!(
        unauth_net.encode_bytes(&mut buf),
        Err(ClusterSyncError::UnauthenticatedNetworkPacket)
    );

    let mut local_net = dome;
    local_net.clock_ladder = ClockSyncLadder::LocalSwapGroup;
    assert_eq!(
        local_net.encode_bytes(&mut buf),
        Err(ClusterSyncError::LocalSwapGroupAcrossNetworkedHosts)
    );
}

#[test]
fn two_stage_hierarchical_exposure_reduction_is_topology_invariant() {
    // Construct 100 heterogeneous frustum summaries (e.g., 25 hosts x 4 GPUs = 100 frustums).
    let mut all_100 = [ExposureHistogramSummary {
        log_luma_sum: 0.0,
        weight_sum: 1.0,
        min_log_luma: -4.0,
        max_log_luma: 4.0,
        sample_count: 1,
    }; 100];
    for (idx, slot) in all_100.iter_mut().enumerate() {
        let w = 1000.0 + (idx as f64) * 37.0;
        let mean_log = -2.0 + ((idx % 17) as f64) * 0.25;
        *slot = ExposureHistogramSummary {
            log_luma_sum: mean_log * w,
            weight_sum: w,
            min_log_luma: -6.0 + (idx % 5) as f32 * 0.5,
            max_log_luma: 3.0 + (idx % 7) as f32 * 0.5,
            sample_count: 256_000 + (idx as u64) * 1024,
        };
    }

    // Topology A: Single GPU on 1 host reducing all 100 tiles directly.
    let single_gpu_lock = reduce_host_to_coordinator(&all_100).expect("direct 100-tile lock");

    // Topology B: 1 host with 4 GPUs (25 tiles per GPU) -> Host -> Coordinator.
    let mut four_gpus = [all_100[0]; 4];
    for g in 0..4 {
        four_gpus[g] = reduce_gpu_to_host(&all_100[g * 25..(g + 1) * 25]).unwrap();
    }
    let host_4gpu = reduce_gpu_to_host(&four_gpus).unwrap();
    let lock_4gpu = reduce_host_to_coordinator(&[host_4gpu]).unwrap();

    // Topology C: 25 networked hosts x 4 GPUs/host -> 25 Host summaries -> Coordinator.
    let mut host_25 = [all_100[0]; 25];
    for h in 0..25 {
        host_25[h] = reduce_gpu_to_host(&all_100[h * 4..(h + 1) * 4]).unwrap();
    }
    let lock_25hosts = reduce_host_to_coordinator(&host_25).unwrap();

    assert_eq!(single_gpu_lock.rig_exposure_ev, lock_4gpu.rig_exposure_ev);
    assert_eq!(single_gpu_lock.rig_exposure_ev, lock_25hosts.rig_exposure_ev);
    assert!((single_gpu_lock.mean_log_luma - lock_25hosts.mean_log_luma).abs() < 1e-12);
    assert_eq!(single_gpu_lock.min_log_luma, lock_25hosts.min_log_luma);
    assert_eq!(single_gpu_lock.max_log_luma, lock_25hosts.max_log_luma);
    assert_eq!(single_gpu_lock.total_samples, lock_25hosts.total_samples);

    // Fail-closed on empty or malformed summaries.
    assert_eq!(reduce_gpu_to_host(&[]), Err(ClusterSyncError::EmptyExposureInput));
    let mut bad = all_100[0];
    bad.weight_sum = 0.0;
    assert_eq!(reduce_gpu_to_host(&[bad]), Err(ClusterSyncError::InvalidExposureSummary));
}

#[test]
fn headless_tile_pool_steals_tiles_on_worker_drop_and_telemetry_validates_seam_gate() {
    let workers_healthy = [
        TilePoolWorker { host_index: 0, adapter_index: 0, ema_gpu_ms: 4.0, online: true },
        TilePoolWorker { host_index: 0, adapter_index: 1, ema_gpu_ms: 12.0, online: true },
        TilePoolWorker { host_index: 1, adapter_index: 0, ema_gpu_ms: 6.0, online: true },
    ];
    let dummy = HeadlessTileAssignment {
        tile_id: 0,
        host_index: 0,
        adapter_index: 0,
        reassigned_from_drop: false,
    };
    let mut out = [dummy; 64];
    let count = assign_tiles_work_stealing(64, &workers_healthy, &mut out).expect("64 tiles");
    assert_eq!(count, 64);
    assert!(out.iter().all(|a| !a.reassigned_from_drop));
    let w0_tiles = out.iter().filter(|a| a.host_index == 0 && a.adapter_index == 0).count();
    let w1_tiles = out.iter().filter(|a| a.host_index == 0 && a.adapter_index == 1).count();
    assert!(w0_tiles > w1_tiles, "4ms worker must receive more tiles than 12ms worker");

    // Simulate worker (host 1, adapter 0) disconnecting: surviving workers steal all 64 tiles!
    let mut workers_degraded = workers_healthy;
    workers_degraded[2].online = false;
    let count_deg = assign_tiles_work_stealing(64, &workers_degraded, &mut out).expect("reassigned");
    assert_eq!(count_deg, 64);
    assert!(out.iter().all(|a| a.reassigned_from_drop && a.host_index == 0));
    for (idx, a) in out.iter().enumerate() {
        assert_eq!(a.tile_id, idx as u32);
    }

    // All workers offline fails closed.
    let all_offline = [TilePoolWorker { host_index: 0, adapter_index: 0, ema_gpu_ms: 5.0, online: false }];
    assert_eq!(
        assign_tiles_work_stealing(8, &all_offline, &mut out),
        Err(ClusterSyncError::NoOnlineWorkers)
    );

    // Telemetry validation & < 1 LSB seam gate.
    assert!(verify_seam_gate_lt_1_lsb(0.0));
    assert!(verify_seam_gate_lt_1_lsb(SEAM_GATE_MAX_DELTA_LINEAR));
    assert!(!verify_seam_gate_lt_1_lsb(0.0025));
    assert!(!verify_seam_gate_lt_1_lsb(1.0 / 255.0));
    assert!(!verify_seam_gate_lt_1_lsb(-0.0001));
    assert!(!verify_seam_gate_lt_1_lsb(f32::NAN));

    let desk_tel = ClusterSyncTelemetry {
        host_count: 1,
        gpu_count: 1,
        display_count: 3,
        zero_net_fast_path: true,
        sync_policy: ClusterSyncPolicy::SoftPace,
        clock_ladder: ClockSyncLadder::LocalSwapGroup,
        max_clock_skew_us: 0,
        frame_sync_bytes: 0,
        rig_exposure_ev: -0.5,
        max_seam_delta_lsb: 0.35,
        reassigned_tiles: 0,
    };
    assert!(desk_tel.validate().is_ok());
    assert!(desk_tel.passes_seam_gate());

    let mut invalid_multi = desk_tel;
    invalid_multi.host_count = 4;
    assert_eq!(invalid_multi.validate(), Err(ClusterSyncError::InvalidTelemetry));
}

#[cfg(feature = "alloc")]
#[test]
fn work_stealing_vec_scales_to_25_hosts_100_gpus_and_1024_tiles() {
    use anvil_core::assign_tiles_work_stealing_vec;

    let mut workers = Vec::with_capacity(100);
    for h in 0..25u32 {
        for g in 0..4u32 {
            workers.push(TilePoolWorker {
                host_index: h,
                adapter_index: g,
                ema_gpu_ms: 5.0 + ((h + g) % 4) as f64,
                online: h != 13, // Drop entire host 13 mid-frame!
            });
        }
    }
    let assigned = assign_tiles_work_stealing_vec(1024, &workers).expect("1024-tile pool");
    assert_eq!(assigned.len(), 1024);
    assert!(assigned.iter().all(|a| a.host_index != 13 && a.reassigned_from_drop));
}
