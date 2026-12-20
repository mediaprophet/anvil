//! `WP-SOTA-17` monotonic parity audit across all 7 Anvil profiles (`H0`..`H6MultiDisplay`).
//!
//! Verifies that one shared Etalon render graph degrades gracefully from `H6MultiDisplay` down to
//! `H0WasmWebGl2` with zero manual shader forks, strictly monotonic `.hmc` / SVT / shadow / GI /
//! LOD budgets, and seam-safe `H6MultiDisplay` world-space shading.
//!
//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

use anvil_gpu::{
    AnvilHwProfile, AnvilPipelineOverrides, GiReflectionTier, HmcStreamingTier,
    OutputAdaptationMode, TierParityViolation,
};

#[test]
fn h0_to_h6_monotonic_parity_audit_passes_all_seven_profiles() {
    let matrix = AnvilPipelineOverrides::verify_monotonic_tier_progression()
        .expect("canonical H0..H6MultiDisplay matrix must be strictly monotonic and seam-safe");
    assert_eq!(matrix.len(), 7);
    assert_eq!(matrix, AnvilPipelineOverrides::all_tier_profiles());

    // Exact Master Plan §4 anchor checks:
    // H0 WebGL2 phone: <= 4px LOD error, 512px SVT, Tier2 min .hmc tier, 2 CSM cascades.
    let h0 = matrix[0];
    assert_eq!(h0.profile, AnvilHwProfile::H0WasmWebGl2);
    assert_eq!(h0.max_lod_screen_error_px, 4.0);
    assert_eq!(h0.max_svt_tile_dim_px, 512);
    assert_eq!(h0.hmc_budget.min_admitted_tier, HmcStreamingTier::Tier2MidRangeDetail);
    assert_eq!(h0.shadow_cascade_count, 2);
    assert_eq!(h0.gi_reflection_tier, GiReflectionTier::ProbeShCubemap);
    assert_eq!(h0.overrides.output_adaptation_mode, OutputAdaptationMode::Out06WebGl2Atlas);

    // H3 discrete desktop: <= 1px LOD error, 4096px SVT, Tier1 min .hmc tier, 4 CSM @ 4096px, DDGI+SSR+GTAO.
    let h3 = matrix[3];
    assert_eq!(h3.profile, AnvilHwProfile::H3DesktopDgpu);
    assert_eq!(h3.max_lod_screen_error_px, 1.0);
    assert_eq!(h3.max_svt_tile_dim_px, 4_096);
    assert_eq!(h3.hmc_budget.min_admitted_tier, HmcStreamingTier::Tier1HeroNearField);
    assert_eq!(h3.shadow_cascade_count, 4);
    assert_eq!(h3.shadow_map_res_px, 4_096);
    assert_eq!(h3.gi_reflection_tier, GiReflectionTier::DdgiFullSsrGtao);

    // H5 cinema: <= 0.5px LOD error, 16384px SVT, Tier0 reference master, hardware RAY_QUERY.
    let h5 = matrix[5];
    assert_eq!(h5.profile, AnvilHwProfile::H5ExhibitionCinema);
    assert_eq!(h5.max_lod_screen_error_px, 0.5);
    assert_eq!(h5.max_svt_tile_dim_px, 16_384);
    assert_eq!(h5.hmc_budget.min_admitted_tier, HmcStreamingTier::Tier0ReferenceMaster);
    assert!(h5.requires_hw_ray_query);
    assert_eq!(h5.gi_reflection_tier, GiReflectionTier::SpectralPathTracedGi);

    // H6MultiDisplay: <= 0.5px LOD error, 16384px SVT, Tier0 master, seam-safe world-space shading + OUT-07.
    let h6 = matrix[6];
    assert_eq!(h6.profile, AnvilHwProfile::H6MultiDisplay);
    assert_eq!(h6.max_lod_screen_error_px, 0.5);
    assert_eq!(h6.max_svt_tile_dim_px, 16_384);
    assert_eq!(h6.hmc_budget.min_admitted_tier, HmcStreamingTier::Tier0ReferenceMaster);
    assert_eq!(h6.gi_reflection_tier, GiReflectionTier::WorldSpaceSeamSafeRtGi);
    assert!(h6.overrides.enable_world_space_gi);
    assert!(h6.overrides.rig_locked_exposure);
    assert!(h6.overrides.disable_per_tile_ssr);
    assert!(h6.overrides.disable_per_tile_vignette);
    assert_eq!(h6.overrides.output_adaptation_mode, OutputAdaptationMode::Out07MultiFrustumDisplay);

    // Every tier emits the canonical 18-constant Prism override vector + 6-constant multi-display vector.
    for desc in &matrix {
        assert_eq!(desc.overrides.key_value_pairs().len(), 18);
        assert_eq!(desc.overrides.multi_display_key_value_pairs().len(), 6);
        assert!(desc.overrides.sanctuary_vis_only_gate);
    }
}

#[test]
fn parity_audit_fails_closed_on_any_tier_regression_or_h6_seam_violation() {
    let base = AnvilPipelineOverrides::all_tier_profiles();

    // Truncated tier matrix rejected.
    assert_eq!(
        AnvilPipelineOverrides::verify_parity_slice(&base[..6]),
        Err(TierParityViolation::IncompleteTierMatrix { expected: 7, actual: 6 })
    );

    // Regressed SVT tile dimension (H3 < H2) rejected.
    let mut bad_svt = base;
    bad_svt[3].max_svt_tile_dim_px = 1_024;
    assert_eq!(
        AnvilPipelineOverrides::verify_parity_slice(&bad_svt),
        Err(TierParityViolation::SvtTileBudgetRegression {
            prev: AnvilHwProfile::H2DesktopIgpu,
            next: AnvilHwProfile::H3DesktopDgpu,
        })
    );

    // Regressed LOD screen error (H5 looser than H4) rejected.
    let mut bad_lod = base;
    bad_lod[5].max_lod_screen_error_px = 2.0;
    assert_eq!(
        AnvilPipelineOverrides::verify_parity_slice(&bad_lod),
        Err(TierParityViolation::LodScreenErrorRegression {
            prev: AnvilHwProfile::H4WorkstationCoop,
            next: AnvilHwProfile::H5ExhibitionCinema,
        })
    );

    // Regressed .hmc streaming budget (H5 dropping Tier0 back to Tier2) rejected.
    let mut bad_hmc = base;
    bad_hmc[5].hmc_budget.min_admitted_tier = HmcStreamingTier::Tier2MidRangeDetail;
    assert_eq!(
        AnvilPipelineOverrides::verify_parity_slice(&bad_hmc),
        Err(TierParityViolation::HmcBudgetRegression {
            prev: AnvilHwProfile::H4WorkstationCoop,
            next: AnvilHwProfile::H5ExhibitionCinema,
        })
    );

    // Regressed shadow cascade count rejected.
    let mut bad_shadow = base;
    bad_shadow[2].shadow_cascade_count = 2;
    assert_eq!(
        AnvilPipelineOverrides::verify_parity_slice(&bad_shadow),
        Err(TierParityViolation::ShadowBudgetRegression {
            prev: AnvilHwProfile::H1MobileWebGpu,
            next: AnvilHwProfile::H2DesktopIgpu,
        })
    );

    // Regressed GI/reflection tier rejected.
    let mut bad_gi = base;
    bad_gi[4].gi_reflection_tier = GiReflectionTier::ProbeShCubemap;
    assert_eq!(
        AnvilPipelineOverrides::verify_parity_slice(&bad_gi),
        Err(TierParityViolation::GiReflectionRegression {
            prev: AnvilHwProfile::H3DesktopDgpu,
            next: AnvilHwProfile::H4WorkstationCoop,
        })
    );

    // H6MultiDisplay with per-tile SSR re-enabled OR rig_locked_exposure disabled OR wrong OUT mode rejected.
    for mutate in [
        (|o: &mut AnvilPipelineOverrides| o.disable_per_tile_ssr = false) as fn(&mut AnvilPipelineOverrides),
        |o| o.disable_per_tile_vignette = false,
        |o| o.rig_locked_exposure = false,
        |o| o.enable_world_space_gi = false,
        |o| o.output_adaptation_mode = OutputAdaptationMode::Out01Rec2020Hdr,
    ] {
        let mut bad_h6 = base;
        mutate(&mut bad_h6[6].overrides);
        assert_eq!(
            AnvilPipelineOverrides::verify_parity_slice(&bad_h6),
            Err(TierParityViolation::H6SeamSafetyViolation)
        );
    }

    // Disabling sanctuary_vis_only_gate on any tier fails closed.
    let mut bad_gate = base;
    bad_gate[1].overrides.sanctuary_vis_only_gate = false;
    assert_eq!(
        AnvilPipelineOverrides::verify_parity_slice(&bad_gate),
        Err(TierParityViolation::SanctuaryVisOnlyGateDisabled {
            profile: AnvilHwProfile::H1MobileWebGpu,
        })
    );

    // Mismatched overrides.anvil_hw_profile vs desc.profile fails closed.
    let mut bad_override_profile = base;
    bad_override_profile[4].overrides.anvil_hw_profile = AnvilHwProfile::H2DesktopIgpu;
    assert_eq!(
        AnvilPipelineOverrides::verify_parity_slice(&bad_override_profile),
        Err(TierParityViolation::OverrideProfileMismatch {
            expected: AnvilHwProfile::H4WorkstationCoop,
            actual: AnvilHwProfile::H2DesktopIgpu,
        })
    );
}
