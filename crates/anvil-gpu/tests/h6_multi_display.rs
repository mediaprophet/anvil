//! Integration tests for `AnvilHwProfile::H6MultiDisplay`, `OutputAdaptationMode::Out07MultiFrustumDisplay`,
//! seam-safe multi-frustum pipeline overrides, and topology-agnostic rig specialization.
//!
//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

use anvil_gpu::{
    hmc_budget_for_gpu_tier, parse_display_rig_yaml, schedule_split_frame_tiles_vec,
    AnvilHardwareTier, AnvilHwProfile, AnvilPipelineOverrides, AssuranceClass, ClockSyncLadder,
    ClusterSyncPolicy, DisplayFrustumSpec, DisplayProjectionKind, DisplayRigError,
    DisplayRigTopology, DisplayTransferCurve, EmfSinkOverride, FidelityTier, GpuAdapterSpec,
    HmcStreamingTier, HostNodeSpec, MultiGpuStrategy, OffAxisFrustum, OutputAdaptationMode,
    WarpEdgeBlend,
};

#[test]
fn h0_to_h6_profile_tiers_budgets_and_output_adaptation_modes_align() {
    for (idx, profile, tier, out_mode) in [
        (0u8, AnvilHwProfile::H0WasmWebGl2, AnvilHardwareTier::H0, OutputAdaptationMode::Out06WebGl2Atlas),
        (1, AnvilHwProfile::H1MobileWebGpu, AnvilHardwareTier::H1, OutputAdaptationMode::Out01Rec2020Hdr),
        (2, AnvilHwProfile::H2DesktopIgpu, AnvilHardwareTier::H2, OutputAdaptationMode::Out01Rec2020Hdr),
        (3, AnvilHwProfile::H3DesktopDgpu, AnvilHardwareTier::H3, OutputAdaptationMode::Out01Rec2020Hdr),
        (4, AnvilHwProfile::H4WorkstationCoop, AnvilHardwareTier::H4, OutputAdaptationMode::Out01Rec2020Hdr),
        (5, AnvilHwProfile::H5ExhibitionCinema, AnvilHardwareTier::H5, OutputAdaptationMode::Out01Rec2020Hdr),
        (6, AnvilHwProfile::H6MultiDisplay, AnvilHardwareTier::H6, OutputAdaptationMode::Out07MultiFrustumDisplay),
    ] {
        assert_eq!(profile as u8, idx);
        assert_eq!(profile.to_hardware_tier(), tier);
        assert_eq!(AnvilHwProfile::from_hardware_tier(tier), profile);
        assert_eq!(profile.default_output_adaptation_mode(), out_mode);
        assert_eq!(
            profile.requires_seam_safe_multi_frustum(),
            profile == AnvilHwProfile::H6MultiDisplay
        );
    }

    // Discriminant alignment with etalon-render OUT-01..OUT-06 + new OUT-07 (6).
    for raw in 0u32..=6 {
        let mode = OutputAdaptationMode::from_u32(raw).expect("OUT-01..07 must parse");
        assert_eq!(mode.as_u32(), raw);
    }
    assert_eq!(OutputAdaptationMode::from_u32(6), Some(OutputAdaptationMode::Out07MultiFrustumDisplay));
    assert_eq!(OutputAdaptationMode::from_u32(7), None);

    // H6 streaming budget admits Tier0ReferenceMaster with 4096 MiB resident window.
    let h6_budget = hmc_budget_for_gpu_tier(AnvilHwProfile::H6MultiDisplay);
    assert_eq!(h6_budget.hardware_tier, AnvilHardwareTier::H6);
    assert_eq!(h6_budget.min_admitted_tier, HmcStreamingTier::Tier0ReferenceMaster);
    assert_eq!(h6_budget.max_resident_chunk_bytes, 4096 * 1024 * 1024);
}

#[test]
fn for_profile_h6_enforces_seam_safe_world_space_gi_and_out07_overrides() {
    let h6 = AnvilPipelineOverrides::for_profile(AnvilHwProfile::H6MultiDisplay);
    assert_eq!(h6.anvil_hw_profile, AnvilHwProfile::H6MultiDisplay);
    assert_eq!(h6.fidelity_tier, FidelityTier::F5CinemaReference);
    assert_eq!(h6.output_adaptation_mode, OutputAdaptationMode::Out07MultiFrustumDisplay);
    assert!(h6.enable_world_space_gi);
    assert!(h6.rig_locked_exposure);
    assert!(h6.disable_per_tile_ssr);
    assert!(h6.disable_per_tile_vignette);
    assert!(h6.multi_frustum_overscan_enabled);
    assert!(h6.sanctuary_vis_only_gate);

    // Preserve 18-constant legacy Prism bridge contract + 6-constant H6/OUT-07 extension.
    let core_kv = h6.key_value_pairs();
    assert_eq!(core_kv.len(), 18);
    assert_eq!(core_kv[0], ("ANVIL_HW_PROFILE", 6.0));

    let ext_kv = h6.multi_display_key_value_pairs();
    assert_eq!(ext_kv.len(), 6);
    assert_eq!(ext_kv[0], ("OUTPUT_ADAPTATION_MODE", 6.0));
    assert_eq!(ext_kv[1], ("ENABLE_WORLD_SPACE_GI", 1.0));
    assert_eq!(ext_kv[2], ("RIG_LOCKED_EXPOSURE", 1.0));
    assert_eq!(ext_kv[3], ("DISABLE_PER_TILE_SSR", 1.0));
    assert_eq!(ext_kv[4], ("DISABLE_PER_TILE_VIGNETTE", 1.0));
    assert_eq!(ext_kv[5], ("MULTI_FRUSTUM_OVERSCAN_ENABLED", 1.0));

    let wesl_core = format!("{}", h6.wesl_overrides_block());
    assert!(wesl_core.contains("override ANVIL_HW_PROFILE: u32 = 6u;"));
    let wesl_ext = format!("{}", h6.wesl_multi_display_overrides_block());
    assert!(wesl_ext.contains("override OUTPUT_ADAPTATION_MODE: u32 = 6u;"));
    assert!(wesl_ext.contains("override RIG_LOCKED_EXPOSURE: bool = true;"));
    assert!(wesl_ext.contains("override DISABLE_PER_TILE_SSR: bool = true;"));
    assert!(wesl_ext.contains("override DISABLE_PER_TILE_VIGNETTE: bool = true;"));

    // Single-screen H3 keeps per-tile SSR/vignette enabled and does not force OUT-07.
    let h3 = AnvilPipelineOverrides::for_profile(AnvilHwProfile::H3DesktopDgpu);
    assert_eq!(h3.output_adaptation_mode, OutputAdaptationMode::Out01Rec2020Hdr);
    assert!(!h3.rig_locked_exposure);
    assert!(!h3.disable_per_tile_ssr);
    assert!(!h3.disable_per_tile_vignette);
}

#[test]
fn specialize_k1_n3_desk_k1_g2_n6_workstation_k4_n16_wall_and_k25_n100_dome() {
    // 1) K=1, G=1, N=3 everyday multi-monitor desk: zero-warp fast path disables overscan while keeping seam-safe locks.
    let desk = DisplayRigTopology::single_host_direct_monitors(
        "everyday-desk-3x",
        "pci:0000:01:00.0",
        AnvilHardwareTier::H3,
        12_288,
        3,
        2560,
        1440,
        120.0,
    )
    .expect("valid desk rig");
    let desk_ov = AnvilPipelineOverrides::for_display_rig(
        &desk,
        AnvilHardwareTier::H3,
        AssuranceClass::A2Schema134Biophysical,
        EmfSinkOverride::Sink0TristimulusDisplayHdr,
    )
    .expect("specialize desk rig");
    assert_eq!(desk_ov.anvil_hw_profile, AnvilHwProfile::H6MultiDisplay);
    assert_eq!(desk_ov.output_adaptation_mode, OutputAdaptationMode::Out07MultiFrustumDisplay);
    assert!(desk_ov.enable_world_space_gi);
    assert!(desk_ov.rig_locked_exposure);
    assert!(desk_ov.disable_per_tile_ssr);
    assert!(desk_ov.disable_per_tile_vignette);
    assert!(!desk_ov.multi_frustum_overscan_enabled, "direct-view desk bypasses warp/overscan");
    assert_eq!(desk_ov.workgroup_size_x, 128);

    // 2) K=1, G=2, N=6 heterogeneous multi-GPU workstation (H4 primary + H2 auxiliary):
    // Per-GPU compute tiers specialize independently while seam-safe exposure/GI stay locked.
    let ws_yaml = r#"
rig_id: studio-ws-2gpu-6mon
sync_policy: soft-pace
clock_sync: local-swap-group
rig_locked_exposure: true
hosts:
  - node_id: ws-local
    gpus:
      - adapter_id: pci:0000:01:00.0
        hardware_tier: H4
        vram_mib: 24576
        strategy: per-display-affinity
        ema_gpu_ms: 4.5
        displays:
          - display_id: m0
            width_px: 3840
            height_px: 2160
          - display_id: m1
            width_px: 3840
            height_px: 2160
          - display_id: m2
            width_px: 3840
            height_px: 2160
          - display_id: m3
            width_px: 3840
            height_px: 2160
      - adapter_id: pci:0000:02:00.0
        hardware_tier: H2
        vram_mib: 8192
        strategy: cross-adapter-present
        ema_gpu_ms: 13.5
        displays:
          - display_id: m4
            width_px: 2560
            height_px: 1440
          - display_id: m5
            width_px: 2560
            height_px: 1440
"#;
    let ws = parse_display_rig_yaml(ws_yaml).expect("valid K=1 G=2 N=6 workstation");
    assert_eq!(ws.total_gpu_count(), 2);
    assert_eq!(ws.total_display_count(), 6);
    let primary_ov = AnvilPipelineOverrides::for_display_rig(
        &ws,
        ws.hosts[0].gpus[0].hardware_tier,
        AssuranceClass::A2Schema134Biophysical,
        EmfSinkOverride::Sink0TristimulusDisplayHdr,
    )
    .expect("primary H4 overrides");
    let aux_ov = AnvilPipelineOverrides::for_display_rig(
        &ws,
        ws.hosts[0].gpus[1].hardware_tier,
        AssuranceClass::A2Schema134Biophysical,
        EmfSinkOverride::Sink0TristimulusDisplayHdr,
    )
    .expect("aux H2 overrides");
    assert!(primary_ov.use_hw_rt && primary_ov.workgroup_size_x == 256);
    assert!(!aux_ov.use_hw_rt && aux_ov.workgroup_size_x == 64);
    assert!(primary_ov.rig_locked_exposure && aux_ov.rig_locked_exposure);
    assert!(primary_ov.disable_per_tile_ssr && aux_ov.disable_per_tile_ssr);
    assert!(primary_ov.enable_world_space_gi && aux_ov.enable_world_space_gi);

    // Split-frame ema_gpu_ms weighting for the same 2 GPUs (4.5 ms vs 13.5 ms -> 3:1).
    let tiles = schedule_split_frame_tiles_vec(&[(0, 4.5), (1, 13.5)], 3840, 32).expect("split");
    assert_eq!(tiles[0].tile_span_px, 2880);
    assert_eq!(tiles[1].tile_span_px, 960);

    // 3) K=25, G=4, N=100 spherical dome activates overscan guard-band and seam-safe OUT-07.
    let mut hosts = Vec::with_capacity(25);
    for h in 0..25 {
        let mut gpus = Vec::with_capacity(4);
        for g in 0..4 {
            gpus.push(GpuAdapterSpec {
                adapter_id: format!("dome-gpu-{h}-{g}"),
                hardware_tier: AnvilHardwareTier::H6,
                vram_mib: 98_304,
                strategy: MultiGpuStrategy::PerDisplayAffinity,
                ema_gpu_ms: 6.2,
                displays: vec![DisplayFrustumSpec {
                    display_id: format!("dome-p-{}", h * 4 + g),
                    width_px: 4096,
                    height_px: 2160,
                    refresh_hz: 60.0,
                    transfer_curve: DisplayTransferCurve::Rec2020Pq,
                    projection: DisplayProjectionKind::SphericalDomeProjection {
                        frustum: OffAxisFrustum::symmetric(0.5, 0.5, 0.1, 50_000.0),
                        radius_m: 15.0,
                        fov_degrees: 30.0,
                        warp_mesh_uri: Some(format!("qualia://dome/warp/{h}_{g}.bin")),
                        warp_blend: WarpEdgeBlend::default(),
                        lut_3d_id: Some("dome-rec2020-lut".to_string()),
                    },
                    origin_m: [0.0, 0.0, 0.0],
                    orientation_quat: [0.0, 0.0, 0.0, 1.0],
                }],
            });
        }
        hosts.push(HostNodeSpec {
            node_id: format!("dome-node-{h:02}"),
            endpoint: Some(format!("quic://10.99.0.{}:4242", h + 1)),
            qecp_pubkey_hex: Some(format!("qecp_key_{h:02}")),
            gpus,
        });
    }
    let dome = DisplayRigTopology {
        rig_id: "dome-100x4k".to_string(),
        sync_policy: ClusterSyncPolicy::StrictGenlock,
        clock_sync: ClockSyncLadder::HardwareGenlock,
        deadline_ms: 16.667,
        rig_locked_exposure: true,
        hosts,
    };
    let dome_ov = AnvilPipelineOverrides::for_display_rig(
        &dome,
        AnvilHardwareTier::H6,
        AssuranceClass::A4EvidentiaryKulisch,
        EmfSinkOverride::Sink0TristimulusDisplayHdr,
    )
    .expect("specialize 100-projector dome");
    assert!(dome_ov.multi_frustum_overscan_enabled);
    assert!(dome_ov.enable_kulisch_determinism);
    assert_eq!(dome_ov.output_adaptation_mode, OutputAdaptationMode::Out07MultiFrustumDisplay);

    // Invalid rig fails closed during specialization.
    let mut broken = desk.clone();
    broken.rig_locked_exposure = false;
    assert_eq!(
        AnvilPipelineOverrides::for_display_rig(
            &broken,
            AnvilHardwareTier::H3,
            AssuranceClass::A2Schema134Biophysical,
            EmfSinkOverride::Sink0TristimulusDisplayHdr,
        ),
        Err(DisplayRigError::PerDisplayAutoExposureDisallowed)
    );
}
