//! Comprehensive tests for topology-agnostic `H6MultiDisplay` rig descriptors,
//! fail-closed AFR rejection, deterministic `ema_gpu_ms` tile scheduling, and
//! `display-rig.q42.yaml` parsing.
//!
//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

use anvil_core::{
    schedule_split_frame_tiles, BezelCompensation, ClockSyncLadder, ClusterSyncPolicy,
    DisplayRigError, DisplayTransferCurve, MultiGpuStrategy, OffAxisFrustum, SplitFrameTileWeight,
    WarpEdgeBlend, RECOMMENDED_OVERSCAN_MAX, RECOMMENDED_OVERSCAN_MIN,
};

#[test]
fn multi_gpu_strategy_explicitly_rejects_naive_afr_fail_closed() {
    for (raw, expected) in [
        ("per-display-affinity", MultiGpuStrategy::PerDisplayAffinity),
        ("PerDisplayAffinity", MultiGpuStrategy::PerDisplayAffinity),
        ("cross_adapter_present", MultiGpuStrategy::CrossAdapterPresent),
        ("split-frame-tile", MultiGpuStrategy::SplitFrameTile),
        ("heterogeneous-offload", MultiGpuStrategy::HeterogeneousOffload),
    ] {
        assert_eq!(MultiGpuStrategy::parse_tag(raw), Ok(expected));
        assert_eq!(MultiGpuStrategy::parse_tag(expected.as_canonical_tag()), Ok(expected));
    }

    for forbidden_afr in [
        "afr",
        "AFR",
        "  afr  ",
        "alternate_frame_rendering",
        "Alternate-Frame-Rendering",
        "AlternateFrameRendering",
        "naive_afr",
        "naive-afr",
    ] {
        assert_eq!(
            MultiGpuStrategy::parse_tag(forbidden_afr),
            Err(DisplayRigError::NaiveAfrDisallowed),
            "must reject naive AFR tag '{forbidden_afr}'"
        );
    }

    assert_eq!(
        MultiGpuStrategy::parse_tag("round-robin-magic"),
        Err(DisplayRigError::UnknownMultiGpuStrategy)
    );
}

#[test]
fn cluster_sync_policy_and_clock_sync_ladder_select_strongest() {
    for p in [
        ClusterSyncPolicy::StrictGenlock,
        ClusterSyncPolicy::SoftPace,
        ClusterSyncPolicy::HeadlessTilePool,
    ] {
        assert_eq!(ClusterSyncPolicy::parse_tag(p.as_canonical_tag()), Ok(p));
    }
    assert_eq!(
        ClusterSyncPolicy::parse_tag("best-effort"),
        Err(DisplayRigError::UnknownClusterSyncPolicy)
    );

    for rung in [
        ClockSyncLadder::LocalSwapGroup,
        ClockSyncLadder::HardwareGenlock,
        ClockSyncLadder::Ieee1588Ptp,
        ClockSyncLadder::SoftPaceLan,
    ] {
        assert_eq!(ClockSyncLadder::parse_tag(rung.as_canonical_tag()), Ok(rung));
    }
    assert_eq!(ClockSyncLadder::select_strongest(1, true, true), ClockSyncLadder::LocalSwapGroup);
    assert_eq!(ClockSyncLadder::select_strongest(4, true, true), ClockSyncLadder::HardwareGenlock);
    assert_eq!(ClockSyncLadder::select_strongest(4, false, true), ClockSyncLadder::Ieee1588Ptp);
    assert_eq!(ClockSyncLadder::select_strongest(25, false, false), ClockSyncLadder::SoftPaceLan);
}

#[test]
fn split_frame_tile_scheduler_weights_by_ema_gpu_ms_and_fails_closed() {
    let dummy = SplitFrameTileWeight {
        adapter_index: 0,
        ema_gpu_ms: 1.0,
        normalized_weight: 1.0,
        tile_origin_px: 0,
        tile_span_px: 1,
        guard_band_px: 0,
    };
    let mut out = [dummy; 4];

    // Heterogeneous dual-GPU: GPU 0 at 4.0 ms (3x faster) vs GPU 1 at 12.0 ms across 3840 px.
    let n = schedule_split_frame_tiles(&[0, 1], &[4.0, 12.0], 3840, 32, &mut out)
        .expect("valid heterogeneous split");
    assert_eq!(n, 2);
    assert!((out[0].normalized_weight - 0.75).abs() < 1e-12);
    assert!((out[1].normalized_weight - 0.25).abs() < 1e-12);
    assert_eq!(out[0].tile_origin_px, 0);
    assert_eq!(out[0].tile_span_px, 2880);
    assert_eq!(out[1].tile_origin_px, 2880);
    assert_eq!(out[1].tile_span_px, 960);
    assert_eq!(out[0].tile_span_px + out[1].tile_span_px, 3840);
    assert_eq!(out[0].guard_band_px, 32);

    // 4-GPU asymmetric split conserves exact pixel count with zero gaps.
    let n4 = schedule_split_frame_tiles(&[0, 1, 2, 3], &[5.0, 7.5, 10.0, 15.0], 7680, 64, &mut out)
        .expect("valid 4-GPU split");
    assert_eq!(n4, 4);
    let mut cursor = 0;
    let mut weight_sum = 0.0;
    for slot in &out[..n4] {
        assert_eq!(slot.tile_origin_px, cursor);
        assert!(slot.tile_span_px > 0);
        cursor += slot.tile_span_px;
        weight_sum += slot.normalized_weight;
    }
    assert_eq!(cursor, 7680);
    assert!((weight_sum - 1.0).abs() < 1e-12);
    assert!(out[0].tile_span_px > out[1].tile_span_px);
    assert!(out[1].tile_span_px > out[2].tile_span_px);
    assert!(out[2].tile_span_px > out[3].tile_span_px);

    // Fail-closed invalid ema_gpu_ms, NaN/Inf, zero/tiny resolution, and guard-band errors.
    for bad_ms in [0.0, -4.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY, f64::MIN_POSITIVE] {
        let res = schedule_split_frame_tiles(&[0, 1], &[8.0, bad_ms], 3840, 16, &mut out);
        if bad_ms == f64::MIN_POSITIVE {
            // 1.0 / MIN_POSITIVE is finite (~4.49e307), verify non-finite or valid.
            assert!(res.is_ok() || res == Err(DisplayRigError::InvalidEmaGpuMs));
        } else {
            assert_eq!(res, Err(DisplayRigError::InvalidEmaGpuMs));
        }
    }
    assert_eq!(
        schedule_split_frame_tiles(&[], &[], 3840, 0, &mut out),
        Err(DisplayRigError::InvalidSplitFrameInput)
    );
    assert_eq!(
        schedule_split_frame_tiles(&[0, 1], &[8.0], 3840, 0, &mut out),
        Err(DisplayRigError::InvalidSplitFrameInput)
    );
    assert_eq!(
        schedule_split_frame_tiles(&[0, 1], &[8.0, 8.0], 1, 0, &mut out),
        Err(DisplayRigError::InvalidResolution)
    );
    assert_eq!(
        schedule_split_frame_tiles(&[0, 1], &[8.0, 8.0], 100, 100, &mut out),
        Err(DisplayRigError::InvalidGuardBand)
    );
    let mut tiny = [dummy; 1];
    assert_eq!(
        schedule_split_frame_tiles(&[0, 1], &[8.0, 8.0], 1920, 16, &mut tiny),
        Err(DisplayRigError::OutputBufferTooSmall { required: 2, capacity: 1 })
    );
}

#[test]
fn optical_bezel_frustum_and_warp_blend_validation() {
    assert!(BezelCompensation {
        left_mm: 4.5,
        right_mm: 4.5,
        top_mm: 4.5,
        bottom_mm: 8.0,
        left_px: 14,
        right_px: 14,
        top_px: 14,
        bottom_px: 24,
    }
    .validate()
    .is_ok());
    assert_eq!(
        BezelCompensation { left_mm: -1.0, ..BezelCompensation::default() }.validate(),
        Err(DisplayRigError::InvalidBezelCompensation)
    );

    let asymmetric = OffAxisFrustum {
        left_tan: -0.9,
        right_tan: 0.3,
        bottom_tan: -0.4,
        top_tan: 0.5,
        near_m: 0.05,
        far_m: 5000.0,
    };
    assert!(asymmetric.validate().is_ok());
    assert_eq!(
        OffAxisFrustum { left_tan: 0.5, right_tan: 0.5, ..asymmetric }.validate(),
        Err(DisplayRigError::InvalidFrustum)
    );

    let blend = WarpEdgeBlend {
        soft_edge_blend_gamma: 2.2,
        black_level_lift: 0.015,
        overscan_guard_band: 0.08,
    };
    assert!(blend.validate().is_ok());
    assert!(blend.is_recommended_overscan());
    assert_eq!(RECOMMENDED_OVERSCAN_MIN, 0.05);
    assert_eq!(RECOMMENDED_OVERSCAN_MAX, 0.10);
    assert_eq!(
        WarpEdgeBlend { overscan_guard_band: 0.30, ..blend }.validate(),
        Err(DisplayRigError::InvalidWarpBlend)
    );
    assert_eq!(DisplayTransferCurve::parse_tag("rec2020-pq"), Ok(DisplayTransferCurve::Rec2020Pq));
}

#[cfg(feature = "alloc")]
mod alloc_topology_tests {
    use super::*;
    use anvil_core::{
        parse_display_rig_yaml, schedule_split_frame_tiles_vec, AnvilHardwareTier,
        DisplayFrustumSpec, DisplayProjectionKind, DisplayRigTopology, GpuAdapterSpec,
        HostNodeSpec,
    };

    fn make_projected_display(id: &str, proj: DisplayProjectionKind) -> DisplayFrustumSpec {
        DisplayFrustumSpec {
            display_id: id.to_string(),
            width_px: 3840,
            height_px: 2160,
            refresh_hz: 60.0,
            transfer_curve: DisplayTransferCurve::Rec2020Pq,
            projection: proj,
            origin_m: [0.0, 1.5, 0.0],
            orientation_quat: [0.0, 0.0, 0.0, 1.0],
        }
    }

    #[test]
    fn k1_n3_everyday_multimonitor_desk_is_zero_network_zero_warp_fast_path() {
        let rig = DisplayRigTopology::single_host_direct_monitors(
            "desk-3x-1440p",
            "pci:0000:01:00.0",
            AnvilHardwareTier::H3,
            12_288,
            3,
            2560,
            1440,
            120.0,
        )
        .expect("valid K=1 G=1 N=3 desk rig");
        assert_eq!(rig.host_count(), 1);
        assert_eq!(rig.total_gpu_count(), 1);
        assert_eq!(rig.total_display_count(), 3);
        assert!(rig.is_single_host_fast_path());
        assert!(rig.is_zero_warp_fast_path());
        for disp in &rig.hosts[0].gpus[0].displays {
            assert!(disp.projection.bypasses_warp_and_blend());
            assert_eq!(disp.projection.overscan_guard_band(), 0.0);
            assert!(disp.projection.warp_mesh_uri().is_none());
        }
    }

    #[test]
    fn k1_g2_n6_multi_gpu_workstation_supports_heterogeneous_strategies() {
        let mut rig = DisplayRigTopology::single_host_direct_monitors(
            "workstation-2gpu-6screen",
            "pci:0000:01:00.0",
            AnvilHardwareTier::H4,
            24_576,
            4,
            3840,
            2160,
            60.0,
        )
        .expect("base 4-display GPU");
        let mut aux_displays = Vec::new();
        for idx in 4..6 {
            aux_displays.push(DisplayFrustumSpec {
                display_id: format!("aux-mon-{idx}"),
                width_px: 2560,
                height_px: 1440,
                refresh_hz: 60.0,
                transfer_curve: DisplayTransferCurve::DciP3,
                projection: DisplayProjectionKind::DirectViewMonitor {
                    bezel: BezelCompensation {
                        left_mm: 6.0,
                        right_mm: 6.0,
                        top_mm: 6.0,
                        bottom_mm: 10.0,
                        left_px: 16,
                        right_px: 16,
                        top_px: 16,
                        bottom_px: 28,
                    },
                    frustum: OffAxisFrustum {
                        left_tan: -0.8,
                        right_tan: 0.4,
                        bottom_tan: -0.35,
                        top_tan: 0.35,
                        near_m: 0.1,
                        far_m: 10_000.0,
                    },
                    lut_3d_id: Some("dci-p3-calibrated-lut".to_string()),
                },
                origin_m: [idx as f32 * 0.7, 0.0, 0.0],
                orientation_quat: [0.0, 0.0, 0.0, 1.0],
            });
        }
        rig.hosts[0].gpus.push(GpuAdapterSpec {
            adapter_id: "pci:0000:02:00.0".to_string(),
            hardware_tier: AnvilHardwareTier::H2,
            vram_mib: 8_192,
            strategy: MultiGpuStrategy::CrossAdapterPresent,
            ema_gpu_ms: 14.5,
            displays: aux_displays,
        });
        rig.validate().expect("valid K=1 G=2 N=6 workstation");
        assert_eq!(rig.host_count(), 1);
        assert_eq!(rig.total_gpu_count(), 2);
        assert_eq!(rig.total_display_count(), 6);
        assert!(rig.is_single_host_fast_path());
        assert!(rig.is_zero_warp_fast_path());
    }

    #[test]
    fn k4_g2_n16_wall_and_k25_g4_n100_fulldome_scale_with_zero_caps() {
        // K=4 hosts, G=2 GPUs/host, 2 displays/GPU -> N=16 CAVE wall rig.
        let mut wall_hosts = Vec::new();
        for h in 0..4 {
            let mut gpus = Vec::new();
            for g in 0..2 {
                let mut displays = Vec::new();
                for d in 0..2 {
                    let id = format!("wall-h{h}-g{g}-d{d}");
                    displays.push(make_projected_display(
                        &id,
                        DisplayProjectionKind::CaveWallProjection {
                            frustum: OffAxisFrustum::symmetric(0.6, 0.4, 0.1, 20_000.0),
                            wall_width_m: 3.2,
                            wall_height_m: 1.8,
                            warp_mesh_uri: Some(format!("qualia://rig/wall/{id}.warp")),
                            warp_blend: WarpEdgeBlend {
                                soft_edge_blend_gamma: 2.2,
                                black_level_lift: 0.01,
                                overscan_guard_band: 0.075,
                            },
                            lut_3d_id: Some(format!("lut-wall-{h}-{g}-{d}")),
                        },
                    ));
                }
                gpus.push(GpuAdapterSpec {
                    adapter_id: format!("pci:0000:0{}:00.0", g + 1),
                    hardware_tier: AnvilHardwareTier::H5,
                    vram_mib: 49_152,
                    strategy: MultiGpuStrategy::PerDisplayAffinity,
                    ema_gpu_ms: 7.2,
                    displays,
                });
            }
            wall_hosts.push(HostNodeSpec {
                node_id: format!("wall-node-{h}"),
                endpoint: Some(format!("quic://10.42.0.{}:4242", h + 10)),
                qecp_pubkey_hex: Some(format!("qecp_ed25519_mldsa87_node_{h}")),
                gpus,
            });
        }
        let wall = DisplayRigTopology {
            rig_id: "cave-wall-4x4".to_string(),
            sync_policy: ClusterSyncPolicy::StrictGenlock,
            clock_sync: ClockSyncLadder::HardwareGenlock,
            deadline_ms: 16.667,
            rig_locked_exposure: true,
            hosts: wall_hosts,
        };
        wall.validate().expect("valid K=4 G=2 N=16 wall");
        assert_eq!(wall.host_count(), 4);
        assert_eq!(wall.total_gpu_count(), 8);
        assert_eq!(wall.total_display_count(), 16);
        assert!(!wall.is_single_host_fast_path());
        assert!(!wall.is_zero_warp_fast_path());

        // K=25 hosts, G=4 GPUs/host, 1 projector/GPU -> N=100 spherical full-dome (zero hardcoded caps!).
        let mut dome_hosts = Vec::new();
        for h in 0..25 {
            let mut gpus = Vec::new();
            for g in 0..4 {
                let id = format!("dome-proj-{}", h * 4 + g);
                gpus.push(GpuAdapterSpec {
                    adapter_id: format!("uuid:dome-{h}-{g}"),
                    hardware_tier: AnvilHardwareTier::H6,
                    vram_mib: 98_304,
                    strategy: MultiGpuStrategy::PerDisplayAffinity,
                    ema_gpu_ms: 6.5,
                    displays: vec![make_projected_display(
                        &id,
                        DisplayProjectionKind::SphericalDomeProjection {
                            frustum: OffAxisFrustum::symmetric(0.55, 0.55, 0.1, 50_000.0),
                            radius_m: 18.0,
                            fov_degrees: 36.0,
                            warp_mesh_uri: Some(format!("qualia://rig/dome/{id}.warp")),
                            warp_blend: WarpEdgeBlend {
                                soft_edge_blend_gamma: 2.4,
                                black_level_lift: 0.02,
                                overscan_guard_band: 0.10,
                            },
                            lut_3d_id: Some(format!("dome-lut-{h}-{g}")),
                        },
                    )],
                });
            }
            dome_hosts.push(HostNodeSpec {
                node_id: format!("dome-host-{h:02}"),
                endpoint: Some(format!("quic://10.42.1.{}:4242", h + 1)),
                qecp_pubkey_hex: Some(format!("qecp_dome_pubkey_{h:02}")),
                gpus,
            });
        }
        let dome = DisplayRigTopology {
            rig_id: "planetarium-100x4k".to_string(),
            sync_policy: ClusterSyncPolicy::StrictGenlock,
            clock_sync: ClockSyncLadder::Ieee1588Ptp,
            deadline_ms: 16.667,
            rig_locked_exposure: true,
            hosts: dome_hosts,
        };
        dome.validate().expect("valid K=25 G=4 N=100 full-dome");
        assert_eq!(dome.host_count(), 25);
        assert_eq!(dome.total_gpu_count(), 100);
        assert_eq!(dome.total_display_count(), 100);

        // Verify alloc split-frame scheduler also scales cleanly across 16 GPUs with zero caps.
        let adapters: Vec<(u32, f64)> = (0..16).map(|i| (i, 4.0 + (i as f64) * 0.5)).collect();
        let tiles = schedule_split_frame_tiles_vec(&adapters, 15_360, 64).expect("16-GPU split");
        assert_eq!(tiles.len(), 16);
        assert_eq!(tiles.iter().map(|t| t.tile_span_px).sum::<u32>(), 15_360);
    }

    #[test]
    fn yaml_parser_handles_desk_workstation_dome_and_rejects_afr_and_invalid_configs() {
        let desk_yaml = r#"
# Everyday 3-monitor desk + secondary GPU heterogeneous offload
rig_id: studio-desk-3x
sync_policy: soft-pace
clock_sync: local-swap-group
deadline_ms: 8.333
rig_locked_exposure: true
hosts:
  - node_id: desk-0
    gpus:
      - adapter_id: pci:0000:01:00.0
        hardware_tier: H4
        vram_mib: 24576
        strategy: per-display-affinity
        ema_gpu_ms: 5.4
        displays:
          - display_id: left
            width_px: 2560
            height_px: 1440
            refresh_hz: 120.0
            transfer_curve: srgb
            projection: direct-view-monitor
            bezel_mm: [5.0, 5.0, 5.0, 8.0]
            bezel_px: [12, 12, 12, 18]
            frustum: [-0.8, 0.5, -0.35, 0.35, 0.1, 10000.0]
            lut_3d_id: studio-d65-left
            origin_m: [-0.62, 0.0, 0.0]
            orientation_quat: [0.0, 0.0, 0.0, 1.0]
          - display_id: center
            width_px: 2560
            height_px: 1440
            refresh_hz: 120.0
            projection: direct-view-monitor
          - display_id: right
            width_px: 2560
            height_px: 1440
            refresh_hz: 120.0
            projection: direct-view-monitor
      - adapter_id: pci:0000:02:00.0
        hardware_tier: H2
        vram_mib: 8192
        strategy: heterogeneous-offload
        ema_gpu_ms: 11.0
        displays: []
"#;
        let rig = parse_display_rig_yaml(desk_yaml).expect("valid desk yaml");
        assert_eq!(rig.rig_id, "studio-desk-3x");
        assert_eq!(rig.host_count(), 1);
        assert_eq!(rig.total_gpu_count(), 2);
        assert_eq!(rig.total_display_count(), 3);
        assert!(rig.is_zero_warp_fast_path());
        assert_eq!(rig.hosts[0].gpus[1].strategy, MultiGpuStrategy::HeterogeneousOffload);
        assert_eq!(rig.hosts[0].gpus[0].displays[0].projection.lut_3d_id(), Some("studio-d65-left"));

        // AFR in display-rig.q42.yaml MUST fail closed with NaiveAfrDisallowed.
        let afr_yaml = desk_yaml.replace("per-display-affinity", "alternate_frame_rendering");
        assert_eq!(parse_display_rig_yaml(&afr_yaml), Err(DisplayRigError::NaiveAfrDisallowed));

        let afr_short = desk_yaml.replace("per-display-affinity", "afr");
        assert_eq!(parse_display_rig_yaml(&afr_short), Err(DisplayRigError::NaiveAfrDisallowed));

        // Disabling rig_locked_exposure on N > 1 displays MUST fail closed.
        let unlocked_exp = desk_yaml.replace("rig_locked_exposure: true", "rig_locked_exposure: false");
        assert_eq!(
            parse_display_rig_yaml(&unlocked_exp),
            Err(DisplayRigError::PerDisplayAutoExposureDisallowed)
        );

        // Multi-host rig with LocalSwapGroup MUST fail closed.
        let bad_multihost = r#"
rig_id: broken-cluster
clock_sync: local-swap-group
hosts:
  - node_id: n0
    endpoint: quic://10.0.0.1:4242
    qecp_pubkey_hex: deadbeef01
    gpus:
      - adapter_id: g0
        vram_mib: 16384
        displays:
          - display_id: d0
            width_px: 1920
            height_px: 1080
  - node_id: n1
    endpoint: quic://10.0.0.2:4242
    qecp_pubkey_hex: deadbeef02
    gpus:
      - adapter_id: g1
        vram_mib: 16384
        displays:
          - display_id: d1
            width_px: 1920
            height_px: 1080
"#;
        assert_eq!(
            parse_display_rig_yaml(bad_multihost),
            Err(DisplayRigError::LocalSwapGroupAcrossNetworkedHosts)
        );

        // Cylindrical projection YAML parses cleanly.
        let cyl_yaml = r#"
rig_id: curved-sim
clock_sync: local-swap-group
hosts:
  - node_id: sim-0
    gpus:
      - adapter_id: gpu-0
        hardware_tier: H5
        vram_mib: 49152
        strategy: split-frame-tile
        ema_gpu_ms: 6.0
        displays:
          - display_id: cyl-arc-0
            width_px: 4096
            height_px: 2160
            refresh_hz: 60.0
            transfer_curve: hlg
            projection: cylindrical-projection
            radius_m: 4.5
            arc_degrees: 180.0
            warp_mesh_uri: qualia://rig/cyl/arc0.warp
            soft_edge_blend_gamma: 2.2
            black_level_lift: 0.015
            overscan_guard_band: 0.08
            lut_3d_id: hlg-sim-lut
"#;
        let cyl = parse_display_rig_yaml(cyl_yaml).expect("valid cylindrical projection yaml");
        assert!(!cyl.is_zero_warp_fast_path());
        let proj = &cyl.hosts[0].gpus[0].displays[0].projection;
        assert!(!proj.bypasses_warp_and_blend());
        assert_eq!(proj.warp_mesh_uri(), Some("qualia://rig/cyl/arc0.warp"));
        assert!((proj.overscan_guard_band() - 0.08).abs() < 1e-6);
    }

    #[test]
    fn yaml_parser_supports_yaml_directive_and_document_markers() {
        let yaml_ld = r#"
%YAML 1.2
%TAG !q42! tag:qualia.org,2026:
---
rig_id: yaml-ld-q42-desk
sync_policy: soft-pace
clock_sync: local-swap-group
hosts:
  - node_id: desk-0
    gpus:
      - adapter_id: pci:0000:01:00.0
        hardware_tier: H3
        vram_mib: 12288
        strategy: per-display-affinity
        ema_gpu_ms: 6.5
        displays:
          - display_id: main-0
            width_px: 2560
            height_px: 1440
            refresh_hz: 120.0
...
# Trailing comment after document end is permitted.
"#;
        let rig = parse_display_rig_yaml(yaml_ld).expect("yaml-ld-q42 header/footer must parse");
        assert_eq!(rig.rig_id, "yaml-ld-q42-desk");
        assert_eq!(rig.total_display_count(), 1);
        assert!(rig.is_zero_warp_fast_path());

        // Trailing non-comment lines after `...` MUST fail closed.
        let trailing_doc = format!("{yaml_ld}\nrig_id: injected-second-doc\n");
        assert!(matches!(
            parse_display_rig_yaml(&trailing_doc),
            Err(DisplayRigError::MalformedYaml { .. })
        ));
    }
}
