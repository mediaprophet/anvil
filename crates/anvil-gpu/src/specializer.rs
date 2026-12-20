//! Prism/WGSL override constants derived from the Anvil hardware ontology.
//!
//! Etalon mutates `prism::Module` pipeline-overridable constants with these
//! values before pipeline creation (or lowers them via `process_overrides` for
//! WebGL2 `GLSL ES 3.00`). Zero `wgpu`/`prism` crate dependency.
//!
//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

use anvil_core::{
    lookup, AnvilHardwareTier, AnvilHmcTierBudget, DisplayRigError, DisplayRigTopology,
    MemoryRoute, CAP_HW_RAY_TRACING, CAP_VK_COOP_MATRIX, CAP_WGSL_DP4A,
};

/// Output adaptation pipeline mode (`OUT-01`..`OUT-07`), discriminant-aligned with `etalon-render`.
#[repr(u32)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum OutputAdaptationMode {
    /// `OUT-01`: Linear `CIE XYZ -> Rec.2020` + ST-2084 PQ / HLG / AgX / ACES / PBR-Neutral + IGN dither.
    #[default]
    Out01Rec2020Hdr = 0,
    /// `OUT-02`: Equidistant / orthographic fulldome fisheye ray-projection remap.
    Out02FulldomeFisheye = 1,
    /// `OUT-03`: Multi-view plenoptic quilt / SLM angular-spectrum phase light-field tile synthesis.
    Out03PlenopticQuilt = 2,
    /// `OUT-04`: Radial foveated XR gaze-centered warp + lateral chromatic dispersion pre-compensation.
    Out04FoveatedXr = 3,
    /// `OUT-05`: Real temporal ITU-R BT.1702 Harding `< 3.0 Hz` luminance & saturated-red flash regulator.
    Out05HardingTemporal = 4,
    /// `OUT-06`: WebGL2 1-TU Morton 2x2 packed EMF compat atlas sampling path.
    Out06WebGl2Atlas = 5,
    /// `OUT-07`: Topology-agnostic multi-frustum display adaptation (bezel compensation, off-axis frustums,
    /// optional warp mesh + soft-edge blend + black-level lift, per-display 3D LUT, overscan guard-band).
    Out07MultiFrustumDisplay = 6,
}

impl OutputAdaptationMode {
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    pub const fn from_u32(value: u32) -> Option<Self> {
        match value {
            0 => Some(Self::Out01Rec2020Hdr),
            1 => Some(Self::Out02FulldomeFisheye),
            2 => Some(Self::Out03PlenopticQuilt),
            3 => Some(Self::Out04FoveatedXr),
            4 => Some(Self::Out05HardingTemporal),
            5 => Some(Self::Out06WebGl2Atlas),
            6 => Some(Self::Out07MultiFrustumDisplay),
            _ => None,
        }
    }

    pub const fn as_canonical_tag(self) -> &'static str {
        match self {
            Self::Out01Rec2020Hdr => "OUT-01-Rec2020Hdr",
            Self::Out02FulldomeFisheye => "OUT-02-FulldomeFisheye",
            Self::Out03PlenopticQuilt => "OUT-03-PlenopticQuilt",
            Self::Out04FoveatedXr => "OUT-04-FoveatedXr",
            Self::Out05HardingTemporal => "OUT-05-HardingTemporal",
            Self::Out06WebGl2Atlas => "OUT-06-WebGl2Atlas",
            Self::Out07MultiFrustumDisplay => "OUT-07-MultiFrustumDisplay",
        }
    }
}

/// Canonical Anvil hardware specialization tiers (`H0`..`H6`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AnvilHwProfile {
    /// Browser WASM + Mobile/Desktop WebGL2 (`GLSL ES 3.00`, `<= 14` TU, `<= 16 KiB` UBO).
    H0WasmWebGl2 = 0,
    /// Mobile / Tablet WebGPU (tile-based deferred rasterizer, `<= 31` raymarch steps).
    H1MobileWebGpu = 1,
    /// Integrated / Unified-Memory Desktop GPU (`Xe-LP`, Apple M-series, AMD APU).
    H2DesktopIgpu = 2,
    /// Mainstream Discrete Desktop GPU (`PCIe DMA`, `dp4a`, hardware `RAY_QUERY` optional).
    H3DesktopDgpu = 3,
    /// Workstation / Colab `Profile A1` (`NVIDIA L4` 24 GB, cooperative matrices + `RAY_QUERY`).
    H4WorkstationCoop = 4,
    /// Exhibition Cinema / Colab `Profile A2` (`A100`/`H100` 80 GB, multi-view / full Stokes `.emf`).
    H5ExhibitionCinema = 5,
    /// Topology-agnostic multi-display, multi-GPU, and networked multi-host presentation (`K >= 1, G >= 1, N >= 1`).
    H6MultiDisplay = 6,
}

impl AnvilHwProfile {
    pub const fn to_hardware_tier(self) -> AnvilHardwareTier {
        match self {
            Self::H0WasmWebGl2 => AnvilHardwareTier::H0,
            Self::H1MobileWebGpu => AnvilHardwareTier::H1,
            Self::H2DesktopIgpu => AnvilHardwareTier::H2,
            Self::H3DesktopDgpu => AnvilHardwareTier::H3,
            Self::H4WorkstationCoop => AnvilHardwareTier::H4,
            Self::H5ExhibitionCinema => AnvilHardwareTier::H5,
            Self::H6MultiDisplay => AnvilHardwareTier::H6,
        }
    }

    pub const fn from_hardware_tier(tier: AnvilHardwareTier) -> Self {
        match tier {
            AnvilHardwareTier::H0 => Self::H0WasmWebGl2,
            AnvilHardwareTier::H1 => Self::H1MobileWebGpu,
            AnvilHardwareTier::H2 => Self::H2DesktopIgpu,
            AnvilHardwareTier::H3 => Self::H3DesktopDgpu,
            AnvilHardwareTier::H4 => Self::H4WorkstationCoop,
            AnvilHardwareTier::H5 => Self::H5ExhibitionCinema,
            AnvilHardwareTier::H6 => Self::H6MultiDisplay,
        }
    }

    /// Derive the 5-tier progressive `.hmc` Chronicle streaming budget for this GPU profile.
    pub const fn hmc_streaming_budget(self) -> AnvilHmcTierBudget {
        AnvilHmcTierBudget::for_hardware_tier(self.to_hardware_tier())
    }

    pub const fn default_fidelity_tier(self) -> FidelityTier {
        match self {
            Self::H0WasmWebGl2 => FidelityTier::F1MobileInteractive,
            Self::H1MobileWebGpu => FidelityTier::F2BalancedRealtime,
            Self::H2DesktopIgpu => FidelityTier::F2BalancedRealtime,
            Self::H3DesktopDgpu => FidelityTier::F3Production16,
            Self::H4WorkstationCoop => FidelityTier::F4BroadcastHdr,
            Self::H5ExhibitionCinema | Self::H6MultiDisplay => FidelityTier::F5CinemaReference,
        }
    }

    pub const fn default_max_volumetric_steps(self) -> u32 {
        match self {
            Self::H0WasmWebGl2 => 24,
            Self::H1MobileWebGpu => 31,
            Self::H2DesktopIgpu => 48,
            Self::H3DesktopDgpu => 64,
            Self::H4WorkstationCoop => 96,
            Self::H5ExhibitionCinema | Self::H6MultiDisplay => 128,
        }
    }

    pub const fn default_workgroup_size_x(self) -> u16 {
        match self {
            Self::H0WasmWebGl2 | Self::H1MobileWebGpu | Self::H2DesktopIgpu => 64,
            Self::H3DesktopDgpu => 128,
            Self::H4WorkstationCoop | Self::H5ExhibitionCinema | Self::H6MultiDisplay => 256,
        }
    }

    pub const fn default_output_adaptation_mode(self) -> OutputAdaptationMode {
        match self {
            Self::H0WasmWebGl2 => OutputAdaptationMode::Out06WebGl2Atlas,
            Self::H1MobileWebGpu
            | Self::H2DesktopIgpu
            | Self::H3DesktopDgpu
            | Self::H4WorkstationCoop
            | Self::H5ExhibitionCinema => OutputAdaptationMode::Out01Rec2020Hdr,
            Self::H6MultiDisplay => OutputAdaptationMode::Out07MultiFrustumDisplay,
        }
    }

    pub const fn requires_seam_safe_multi_frustum(self) -> bool {
        matches!(self, Self::H6MultiDisplay)
    }

    /// Ordered canonical list of all 7 Anvil hardware specialization profiles (`H0`..`H6MultiDisplay`).
    pub const ALL: [Self; 7] = [
        Self::H0WasmWebGl2,
        Self::H1MobileWebGpu,
        Self::H2DesktopIgpu,
        Self::H3DesktopDgpu,
        Self::H4WorkstationCoop,
        Self::H5ExhibitionCinema,
        Self::H6MultiDisplay,
    ];

    /// Maximum Sparse Virtual Texturing (SVT) tile pyramid dimension (pixels) admitted on this tier.
    pub const fn max_svt_tile_dim_px(self) -> u32 {
        match self {
            Self::H0WasmWebGl2 => 512,
            Self::H1MobileWebGpu => 1_024,
            Self::H2DesktopIgpu => 2_048,
            Self::H3DesktopDgpu => 4_096,
            Self::H4WorkstationCoop => 8_192,
            Self::H5ExhibitionCinema | Self::H6MultiDisplay => 16_384,
        }
    }

    /// Maximum meshlet screen-space geometric error threshold (pixels) from `H0` (`<= 4px`) to `H5`/`H6` (`<= 0.5px`).
    pub const fn max_lod_screen_error_px(self) -> f32 {
        match self {
            Self::H0WasmWebGl2 | Self::H1MobileWebGpu => 4.0,
            Self::H2DesktopIgpu => 2.0,
            Self::H3DesktopDgpu => 1.0,
            Self::H4WorkstationCoop => 0.75,
            Self::H5ExhibitionCinema | Self::H6MultiDisplay => 0.5,
        }
    }

    /// Directional sun shadow cascade count (CSM) admitted on this tier.
    pub const fn shadow_cascade_count(self) -> u8 {
        match self {
            Self::H0WasmWebGl2 => 2,
            Self::H1MobileWebGpu => 3,
            Self::H2DesktopIgpu
            | Self::H3DesktopDgpu
            | Self::H4WorkstationCoop
            | Self::H5ExhibitionCinema
            | Self::H6MultiDisplay => 4,
        }
    }

    /// Per-cascade shadow map resolution (pixels) admitted on this tier.
    pub const fn shadow_map_res_px(self) -> u32 {
        match self {
            Self::H0WasmWebGl2 | Self::H1MobileWebGpu => 1_024,
            Self::H2DesktopIgpu => 2_048,
            Self::H3DesktopDgpu
            | Self::H4WorkstationCoop
            | Self::H5ExhibitionCinema
            | Self::H6MultiDisplay => 4_096,
        }
    }

    /// Global illumination and reflection ladder rung active on this tier.
    pub const fn gi_reflection_tier(self) -> GiReflectionTier {
        match self {
            Self::H0WasmWebGl2 => GiReflectionTier::ProbeShCubemap,
            Self::H1MobileWebGpu => GiReflectionTier::ProbeShSsao,
            Self::H2DesktopIgpu => GiReflectionTier::DdgiHalfSsr,
            Self::H3DesktopDgpu => GiReflectionTier::DdgiFullSsrGtao,
            Self::H4WorkstationCoop => GiReflectionTier::HwRtSurfelGi,
            Self::H5ExhibitionCinema => GiReflectionTier::SpectralPathTracedGi,
            Self::H6MultiDisplay => GiReflectionTier::WorldSpaceSeamSafeRtGi,
        }
    }

    /// Complete deterministic parity descriptor combining overrides, `.hmc` budget, and quality thresholds.
    pub const fn parity_descriptor(self) -> TierParityDescriptor {
        let overrides = AnvilPipelineOverrides::for_profile(self);
        TierParityDescriptor {
            profile: self,
            overrides,
            hmc_budget: self.hmc_streaming_budget(),
            max_svt_tile_dim_px: self.max_svt_tile_dim_px(),
            max_lod_screen_error_px: self.max_lod_screen_error_px(),
            shadow_cascade_count: self.shadow_cascade_count(),
            shadow_map_res_px: self.shadow_map_res_px(),
            gi_reflection_tier: self.gi_reflection_tier(),
            requires_hw_ray_query: overrides.use_hw_rt,
        }
    }
}

/// Monotonic Global Illumination & Reflections quality ladder (`H0`..`H6MultiDisplay`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum GiReflectionTier {
    /// `H0`: SH irradiance + 64² sky cubemap + baked AO.
    ProbeShCubemap = 0,
    /// `H1`: SH probe grid + prefiltered cubemap + half-res SSAO.
    ProbeShSsao = 1,
    /// `H2`: 3D DDGI probe volume + half-res SSR + half-res GTAO.
    DdgiHalfSsr = 2,
    /// `H3`: DDGI / Radiance Cascades + full-res SSR + temporal GTAO + bent normals.
    DdgiFullSsrGtao = 3,
    /// `H4`: Hardware `RAY_QUERY` RT reflections/shadows + RT Surfel GI + GTAO.
    HwRtSurfelGi = 4,
    /// `H5`: Multi-bounce spectral path-traced GI + SVGF + RT soft area shadows.
    SpectralPathTracedGi = 5,
    /// `H6MultiDisplay`: World-space DDGI / RT Surfel GI + RT reflections/cubemap (per-tile SSR disabled).
    WorldSpaceSeamSafeRtGi = 6,
}

/// Complete single-tier specialization & budget snapshot audited by [`AnvilPipelineOverrides::verify_monotonic_tier_progression`].
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TierParityDescriptor {
    pub profile: AnvilHwProfile,
    pub overrides: AnvilPipelineOverrides,
    pub hmc_budget: AnvilHmcTierBudget,
    pub max_svt_tile_dim_px: u32,
    pub max_lod_screen_error_px: f32,
    pub shadow_cascade_count: u8,
    pub shadow_map_res_px: u32,
    pub gi_reflection_tier: GiReflectionTier,
    pub requires_hw_ray_query: bool,
}

/// Fail-closed audit violations if any tier regresses across `H0`..`H6MultiDisplay`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TierParityViolation {
    IncompleteTierMatrix { expected: usize, actual: usize },
    ProfileOrderRegression { prev: AnvilHwProfile, next: AnvilHwProfile },
    FidelityRegression { prev: AnvilHwProfile, next: AnvilHwProfile },
    HmcBudgetRegression { prev: AnvilHwProfile, next: AnvilHwProfile },
    SvtTileBudgetRegression { prev: AnvilHwProfile, next: AnvilHwProfile },
    LodScreenErrorRegression { prev: AnvilHwProfile, next: AnvilHwProfile },
    ShadowBudgetRegression { prev: AnvilHwProfile, next: AnvilHwProfile },
    GiReflectionRegression { prev: AnvilHwProfile, next: AnvilHwProfile },
    VolumetricStepsRegression { prev: AnvilHwProfile, next: AnvilHwProfile },
    WorkgroupSizeRegression { prev: AnvilHwProfile, next: AnvilHwProfile },
    H6SeamSafetyViolation,
    SanctuaryVisOnlyGateDisabled { profile: AnvilHwProfile },
    OverrideProfileMismatch { expected: AnvilHwProfile, actual: AnvilHwProfile },
}

/// Convenience helper mapping any [`AnvilHwProfile`] to its 5-tier `.hmc` Chronicle streaming budget.
pub const fn hmc_budget_for_gpu_tier(profile: AnvilHwProfile) -> AnvilHmcTierBudget {
    profile.hmc_streaming_budget()
}

/// Visual & physical fidelity tier (`F0`..`F5`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum FidelityTier {
    F0WireframeCompat = 0,
    F1MobileInteractive = 1,
    F2BalancedRealtime = 2,
    F3Production16 = 3,
    F4BroadcastHdr = 4,
    F5CinemaReference = 5,
}

/// Mathematical, biophysical, and evidentiary assurance class (`A0`..`A4`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum AssuranceClass {
    /// Interactive artistic preview without formal provenance constraints.
    A0PreviewUnverified = 0,
    /// Frame-deterministic real-time simulation.
    A1RealtimeDeterministic = 1,
    /// Schema 134 multi-band `.emf` biophysical admission (blocks `VIS_ONLY` false-color leaks).
    A2Schema134Biophysical = 2,
    /// Clinical / medical LPS or duty-of-care (`< 3.0 Hz` Harding) fiduciary assurance.
    A3FiduciaryClinical = 3,
    /// Cross-vendor bit-exact Kulisch superaccumulator (`SEN-14`) evidentiary assurance.
    A4EvidentiaryKulisch = 4,
}

/// `.emf` 3-tier output boundary-collapse sink selector (`EMF_OUTPUT_SINK_MODE`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum EmfSinkOverride {
    /// `Sink 0`: 3-channel tristimulus (`Rgba16Float` / `RGBM8`) display/cinema output.
    Sink0TristimulusDisplayHdr = 0,
    /// `Sink 1`: `[UV, PAR, NIR, Thermal_LWIR]` scalar `W/m^2` ecological/physics agent integrals.
    Sink1EcologicalBandIntegrals = 1,
    /// `Sink 2`: Opt-in offline scientific N-band `.emf` cube export (blocked on `H0`).
    Sink2OfflineHyperspectralCube = 2,
}

/// Synth Colab Wave `v3.0` remote burst hardware worker profiles.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ColabWorkerProfile {
    /// `Profile A1`: NVIDIA `L4` (24 GB VRAM) — Story video I2V/FLF2V, 3D synth, Previs path-trace.
    ProfileA1L4Video = 0,
    /// `Profile A2`: NVIDIA `A100` / `H100` (80 GB VRAM) — Multi-shot cinema master & Deep EXR.
    ProfileA2A100H100Master = 1,
    /// `Profile B`: High-RAM CPU (`>= 50 GB`) — Large `.q42` ontology & document ingestion.
    ProfileBHighRamQ42 = 2,
    /// `Profile C`: TPU `v5e` / `v6e` — JAX/Flax scientific batch simulation.
    ProfileCTpuJax = 3,
}

impl ColabWorkerProfile {
    pub const fn to_hw_profile(self) -> AnvilHwProfile {
        match self {
            Self::ProfileA1L4Video => AnvilHwProfile::H4WorkstationCoop,
            Self::ProfileA2A100H100Master => AnvilHwProfile::H5ExhibitionCinema,
            Self::ProfileBHighRamQ42 => AnvilHwProfile::H3DesktopDgpu,
            Self::ProfileCTpuJax => AnvilHwProfile::H4WorkstationCoop,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SpecializerHints {
    pub workgroup_size: u16,
    pub simd_width: u16,
    pub use_dp4a: bool,
    pub use_coop_matrix: bool,
    pub use_hw_rt: bool,
    pub memory_route: MemoryRoute,
}

impl SpecializerHints {
    pub const fn fallback() -> Self {
        Self {
            workgroup_size: 64,
            simd_width: 16,
            use_dp4a: false,
            use_coop_matrix: false,
            use_hw_rt: false,
            memory_route: MemoryRoute::CpuCacheCoherent,
        }
    }

    /// WGSL snippet Etalon can splice as override defaults.
    pub fn wgsl_overrides(self) -> impl core::fmt::Display {
        WgslOverrides(self)
    }
}

struct WgslOverrides(SpecializerHints);

impl core::fmt::Display for WgslOverrides {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        writeln!(f, "override WORKGROUP_SIZE: u32 = {};", self.0.workgroup_size)?;
        writeln!(f, "override SIMD_WIDTH: u32 = {};", self.0.simd_width)?;
        writeln!(f, "override USE_DP4A: bool = {};", self.0.use_dp4a)?;
        writeln!(f, "override USE_COOP_MATRIX: bool = {};", self.0.use_coop_matrix)?;
        writeln!(f, "override USE_HW_RT: bool = {};", self.0.use_hw_rt)
    }
}

pub fn hints_for_pci(vendor_id: u16, device_id: u16) -> SpecializerHints {
    let Some(unit) = lookup(vendor_id, device_id) else {
        return SpecializerHints::fallback();
    };
    SpecializerHints {
        workgroup_size: unit.workgroup_size,
        simd_width: if unit.subgroup_max == 0 {
            16
        } else {
            unit.subgroup_max as u16
        },
        use_dp4a: unit.instruction_mask & CAP_WGSL_DP4A != 0,
        use_coop_matrix: unit.instruction_mask & CAP_VK_COOP_MATRIX != 0,
        use_hw_rt: unit.instruction_mask & CAP_HW_RAY_TRACING != 0,
        memory_route: unit.memory_route,
    }
}

/// Complete 18-constant `etalon::anvil::overrides` vector plus `H6MultiDisplay` seam-safe flags.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct AnvilPipelineOverrides {
    pub anvil_hw_profile: AnvilHwProfile,
    pub fidelity_tier: FidelityTier,
    pub assurance_class: AssuranceClass,
    pub workgroup_size_x: u16,
    pub workgroup_size_y: u16,
    pub simd_subgroup_width: u16,
    pub use_dp4a: bool,
    pub use_coop_matrix: bool,
    pub use_hw_rt: bool,
    pub enable_spectral_stokes_emf: bool,
    pub enable_kulisch_determinism: bool,
    pub sanctuary_vis_only_gate: bool,
    pub max_volumetric_steps: u32,
    pub render_lens_mode: u32,
    pub color_output_encoding: u32,
    pub emf_output_sink_mode: EmfSinkOverride,
    pub output_adaptation_mode: OutputAdaptationMode,
    pub enable_world_space_gi: bool,
    pub rig_locked_exposure: bool,
    pub disable_per_tile_ssr: bool,
    pub disable_per_tile_vignette: bool,
    pub multi_frustum_overscan_enabled: bool,
}

impl AnvilPipelineOverrides {
    /// Construct canonical pipeline specialization constants for any `AnvilHwProfile` (`H0`..`H6`).
    ///
    /// For [`AnvilHwProfile::H6MultiDisplay`], locks seam-safe world-space GI, rig-locked
    /// exposure, disabled per-tile SSR and vignette, and [`OutputAdaptationMode::Out07MultiFrustumDisplay`].
    pub const fn for_profile(profile: AnvilHwProfile) -> Self {
        let is_h6 = matches!(profile, AnvilHwProfile::H6MultiDisplay);
        let has_dp4a = (profile as u8) >= (AnvilHwProfile::H2DesktopIgpu as u8);
        let has_rt_coop = (profile as u8) >= (AnvilHwProfile::H4WorkstationCoop as u8);
        let simd_width = if (profile as u8) >= (AnvilHwProfile::H3DesktopDgpu as u8) {
            32
        } else {
            16
        };
        Self {
            anvil_hw_profile: profile,
            fidelity_tier: profile.default_fidelity_tier(),
            assurance_class: AssuranceClass::A2Schema134Biophysical,
            workgroup_size_x: profile.default_workgroup_size_x(),
            workgroup_size_y: 1,
            simd_subgroup_width: simd_width,
            use_dp4a: has_dp4a,
            use_coop_matrix: has_rt_coop,
            use_hw_rt: has_rt_coop,
            enable_spectral_stokes_emf: (profile as u8) >= (AnvilHwProfile::H3DesktopDgpu as u8),
            enable_kulisch_determinism: false,
            sanctuary_vis_only_gate: true,
            max_volumetric_steps: profile.default_max_volumetric_steps(),
            render_lens_mode: 0,
            color_output_encoding: 0,
            emf_output_sink_mode: EmfSinkOverride::Sink0TristimulusDisplayHdr,
            output_adaptation_mode: profile.default_output_adaptation_mode(),
            enable_world_space_gi: (profile as u8) >= (AnvilHwProfile::H2DesktopIgpu as u8),
            rig_locked_exposure: is_h6,
            disable_per_tile_ssr: is_h6,
            disable_per_tile_vignette: is_h6,
            multi_frustum_overscan_enabled: is_h6,
        }
    }

    /// Specialize an `H6MultiDisplay` adapter pipeline from a validated [`DisplayRigTopology`].
    ///
    /// Preserves per-GPU compute tier scaling (`gpu_tier`) for heterogeneous rigs while locking
    /// seam-safe world-space GI, rig-locked exposure, disabled per-tile SSR/vignette, and
    /// zero-warp bypass (`multi_frustum_overscan_enabled == false`) on direct-view desk fast paths.
    pub fn for_display_rig(
        rig: &DisplayRigTopology,
        gpu_tier: AnvilHardwareTier,
        assurance: AssuranceClass,
        sink: EmfSinkOverride,
    ) -> Result<Self, DisplayRigError> {
        rig.validate()?;
        let adapter_profile = AnvilHwProfile::from_hardware_tier(gpu_tier);
        let multi_display = rig.total_display_count() > 1;
        let kulisch = matches!(
            assurance,
            AssuranceClass::A3FiduciaryClinical | AssuranceClass::A4EvidentiaryKulisch
        );
        let safe_sink = if matches!(adapter_profile, AnvilHwProfile::H0WasmWebGl2)
            && matches!(sink, EmfSinkOverride::Sink2OfflineHyperspectralCube)
        {
            EmfSinkOverride::Sink0TristimulusDisplayHdr
        } else {
            sink
        };
        Ok(Self {
            anvil_hw_profile: AnvilHwProfile::H6MultiDisplay,
            fidelity_tier: adapter_profile.default_fidelity_tier(),
            assurance_class: assurance,
            workgroup_size_x: adapter_profile.default_workgroup_size_x(),
            workgroup_size_y: 1,
            simd_subgroup_width: if adapter_profile >= AnvilHwProfile::H3DesktopDgpu {
                32
            } else {
                16
            },
            use_dp4a: adapter_profile >= AnvilHwProfile::H2DesktopIgpu,
            use_coop_matrix: adapter_profile >= AnvilHwProfile::H4WorkstationCoop,
            use_hw_rt: adapter_profile >= AnvilHwProfile::H4WorkstationCoop,
            enable_spectral_stokes_emf: adapter_profile >= AnvilHwProfile::H3DesktopDgpu,
            enable_kulisch_determinism: kulisch,
            sanctuary_vis_only_gate: true,
            max_volumetric_steps: adapter_profile.default_max_volumetric_steps(),
            render_lens_mode: 0,
            color_output_encoding: 0,
            emf_output_sink_mode: safe_sink,
            output_adaptation_mode: OutputAdaptationMode::Out07MultiFrustumDisplay,
            enable_world_space_gi: true,
            rig_locked_exposure: rig.rig_locked_exposure || multi_display,
            disable_per_tile_ssr: multi_display,
            disable_per_tile_vignette: multi_display,
            multi_frustum_overscan_enabled: !rig.is_zero_warp_fast_path(),
        })
    }

    /// Construct pipeline specialization constants from PCI vendor/device IDs and assurance policy.
    pub fn from_pci(
        vendor_id: u16,
        device_id: u16,
        assurance: AssuranceClass,
        sink: EmfSinkOverride,
    ) -> Self {
        let hints = hints_for_pci(vendor_id, device_id);
        let profile = match (hints.memory_route, hints.use_coop_matrix, hints.use_hw_rt) {
            (MemoryRoute::UnifiedZeroCopyHost, _, false) => AnvilHwProfile::H2DesktopIgpu,
            (_, true, true) if hints.workgroup_size >= 256 => AnvilHwProfile::H4WorkstationCoop,
            (MemoryRoute::DiscretePcieDma, _, _) => AnvilHwProfile::H3DesktopDgpu,
            _ => AnvilHwProfile::H2DesktopIgpu,
        };
        let kulisch = matches!(
            assurance,
            AssuranceClass::A3FiduciaryClinical | AssuranceClass::A4EvidentiaryKulisch
        );
        Self {
            anvil_hw_profile: profile,
            fidelity_tier: profile.default_fidelity_tier(),
            assurance_class: assurance,
            workgroup_size_x: hints.workgroup_size.max(64),
            workgroup_size_y: 1,
            simd_subgroup_width: hints.simd_width.max(8),
            use_dp4a: hints.use_dp4a,
            use_coop_matrix: hints.use_coop_matrix,
            use_hw_rt: hints.use_hw_rt,
            enable_spectral_stokes_emf: profile >= AnvilHwProfile::H3DesktopDgpu,
            enable_kulisch_determinism: kulisch,
            sanctuary_vis_only_gate: true,
            max_volumetric_steps: profile.default_max_volumetric_steps(),
            render_lens_mode: 0,
            color_output_encoding: 0,
            emf_output_sink_mode: sink,
            output_adaptation_mode: profile.default_output_adaptation_mode(),
            enable_world_space_gi: profile >= AnvilHwProfile::H2DesktopIgpu,
            rig_locked_exposure: false,
            disable_per_tile_ssr: false,
            disable_per_tile_vignette: false,
            multi_frustum_overscan_enabled: false,
        }
    }

    /// Construct `Anvil H0` specialization constants for Mobile/Browser WebGL2 (`GLSL ES 3.00`).
    pub const fn for_mobile_webgl2_h0(
        ext_color_buffer_half_float: bool,
        requested_sink: EmfSinkOverride,
    ) -> Self {
        // Never emit dense multi-band Sink 2 scientific VRAM dumps on H0 mobile phones.
        let safe_sink = match requested_sink {
            EmfSinkOverride::Sink2OfflineHyperspectralCube => {
                EmfSinkOverride::Sink0TristimulusDisplayHdr
            }
            other => other,
        };
        Self {
            anvil_hw_profile: AnvilHwProfile::H0WasmWebGl2,
            fidelity_tier: FidelityTier::F1MobileInteractive,
            assurance_class: AssuranceClass::A2Schema134Biophysical,
            workgroup_size_x: 64,
            workgroup_size_y: 1,
            simd_subgroup_width: 16,
            use_dp4a: false,
            use_coop_matrix: false,
            use_hw_rt: false,
            enable_spectral_stokes_emf: false,
            enable_kulisch_determinism: false,
            sanctuary_vis_only_gate: true,
            max_volumetric_steps: 24,
            render_lens_mode: 0,
            color_output_encoding: if ext_color_buffer_half_float { 0 } else { 2 },
            emf_output_sink_mode: safe_sink,
            output_adaptation_mode: OutputAdaptationMode::Out06WebGl2Atlas,
            enable_world_space_gi: false,
            rig_locked_exposure: false,
            disable_per_tile_ssr: false,
            disable_per_tile_vignette: false,
            multi_frustum_overscan_enabled: false,
        }
    }

    /// Construct specialization constants for a Colab Wave `v3.0` remote burst worker.
    pub const fn for_colab_worker(
        worker: ColabWorkerProfile,
        assurance: AssuranceClass,
        sink: EmfSinkOverride,
    ) -> Self {
        let profile = worker.to_hw_profile();
        let has_rt_coop = matches!(
            worker,
            ColabWorkerProfile::ProfileA1L4Video | ColabWorkerProfile::ProfileA2A100H100Master
        );
        let kulisch = matches!(
            assurance,
            AssuranceClass::A3FiduciaryClinical | AssuranceClass::A4EvidentiaryKulisch
        );
        Self {
            anvil_hw_profile: profile,
            fidelity_tier: profile.default_fidelity_tier(),
            assurance_class: assurance,
            workgroup_size_x: profile.default_workgroup_size_x(),
            workgroup_size_y: 1,
            simd_subgroup_width: 32,
            use_dp4a: true,
            use_coop_matrix: has_rt_coop,
            use_hw_rt: has_rt_coop,
            enable_spectral_stokes_emf: true,
            enable_kulisch_determinism: kulisch,
            sanctuary_vis_only_gate: true,
            max_volumetric_steps: profile.default_max_volumetric_steps(),
            render_lens_mode: 0,
            color_output_encoding: 0,
            emf_output_sink_mode: sink,
            output_adaptation_mode: profile.default_output_adaptation_mode(),
            enable_world_space_gi: true,
            rig_locked_exposure: false,
            disable_per_tile_ssr: false,
            disable_per_tile_vignette: false,
            multi_frustum_overscan_enabled: false,
        }
    }

    /// Zero-heap fixed array of 18 canonical `(override_name, f64)` pairs directly consumable by `prism::back::PipelineConstants`.
    pub const fn key_value_pairs(self) -> [(&'static str, f64); 18] {
        const fn bool_f64(flag: bool) -> f64 {
            if flag { 1.0 } else { 0.0 }
        }
        [
            ("ANVIL_HW_PROFILE", self.anvil_hw_profile as u8 as f64),
            ("FIDELITY_TIER", self.fidelity_tier as u8 as f64),
            ("ASSURANCE_CLASS", self.assurance_class as u8 as f64),
            ("WORKGROUP_SIZE", self.workgroup_size_x as f64),
            ("WORKGROUP_SIZE_X", self.workgroup_size_x as f64),
            ("WORKGROUP_SIZE_Y", self.workgroup_size_y as f64),
            ("SIMD_WIDTH", self.simd_subgroup_width as f64),
            ("SIMD_SUBGROUP_WIDTH", self.simd_subgroup_width as f64),
            ("USE_DP4A", bool_f64(self.use_dp4a)),
            ("USE_COOP_MATRIX", bool_f64(self.use_coop_matrix)),
            ("USE_HW_RT", bool_f64(self.use_hw_rt)),
            ("ENABLE_SPECTRAL_STOKES_EMF", bool_f64(self.enable_spectral_stokes_emf)),
            ("ENABLE_KULISCH_DETERMINISM", bool_f64(self.enable_kulisch_determinism)),
            ("SANCTUARY_VIS_ONLY_GATE", bool_f64(self.sanctuary_vis_only_gate)),
            ("MAX_VOLUMETRIC_STEPS", self.max_volumetric_steps as f64),
            ("RENDER_LENS_MODE", self.render_lens_mode as f64),
            ("COLOR_OUTPUT_ENCODING", self.color_output_encoding as f64),
            ("EMF_OUTPUT_SINK_MODE", self.emf_output_sink_mode as u8 as f64),
        ]
    }

    /// Zero-heap fixed array of 6 `H6MultiDisplay` & `OUT-07` seam-safe specialization constants.
    pub const fn multi_display_key_value_pairs(self) -> [(&'static str, f64); 6] {
        const fn bool_f64(flag: bool) -> f64 {
            if flag { 1.0 } else { 0.0 }
        }
        [
            ("OUTPUT_ADAPTATION_MODE", self.output_adaptation_mode as u32 as f64),
            ("ENABLE_WORLD_SPACE_GI", bool_f64(self.enable_world_space_gi)),
            ("RIG_LOCKED_EXPOSURE", bool_f64(self.rig_locked_exposure)),
            ("DISABLE_PER_TILE_SSR", bool_f64(self.disable_per_tile_ssr)),
            ("DISABLE_PER_TILE_VIGNETTE", bool_f64(self.disable_per_tile_vignette)),
            ("MULTI_FRUSTUM_OVERSCAN_ENABLED", bool_f64(self.multi_frustum_overscan_enabled)),
        ]
    }

    /// Expose the 5-tier progressive `.hmc` Chronicle streaming budget alongside shader overrides.
    pub const fn hmc_streaming_budget(self) -> AnvilHmcTierBudget {
        self.anvil_hw_profile.hmc_streaming_budget()
    }

    /// Format as a complete `etalon::anvil::overrides` WESL/WGSL block.
    pub fn wesl_overrides_block(self) -> impl core::fmt::Display {
        WeslAnvilOverridesDisplay(self)
    }

    /// Format the `H6MultiDisplay` / `OUT-07` seam-safe WESL/WGSL override extension block.
    pub fn wesl_multi_display_overrides_block(self) -> impl core::fmt::Display {
        WeslMultiDisplayOverridesDisplay(self)
    }

    /// Return the complete ordered 7-tier specialization & budget matrix (`H0`..`H6MultiDisplay`).
    pub const fn all_tier_profiles() -> [TierParityDescriptor; 7] {
        [
            AnvilHwProfile::H0WasmWebGl2.parity_descriptor(),
            AnvilHwProfile::H1MobileWebGpu.parity_descriptor(),
            AnvilHwProfile::H2DesktopIgpu.parity_descriptor(),
            AnvilHwProfile::H3DesktopDgpu.parity_descriptor(),
            AnvilHwProfile::H4WorkstationCoop.parity_descriptor(),
            AnvilHwProfile::H5ExhibitionCinema.parity_descriptor(),
            AnvilHwProfile::H6MultiDisplay.parity_descriptor(),
        ]
    }

    /// Fail-closed audit proving mathematically monotonic graceful degradation across
    /// all 7 tiers (`H0`..`H6MultiDisplay`) without manual shader forks, plus `H6MultiDisplay`
    /// seam-safe world-space shading invariants.
    pub fn verify_monotonic_tier_progression() -> Result<[TierParityDescriptor; 7], TierParityViolation>
    {
        let matrix = Self::all_tier_profiles();
        Self::verify_parity_slice(&matrix)?;
        Ok(matrix)
    }

    /// Verify monotonic tier progression and `H6MultiDisplay` seam-safety over a 7-tier slice.
    pub fn verify_parity_slice(tiers: &[TierParityDescriptor]) -> Result<(), TierParityViolation> {
        if tiers.len() != AnvilHwProfile::ALL.len() {
            return Err(TierParityViolation::IncompleteTierMatrix {
                expected: AnvilHwProfile::ALL.len(),
                actual: tiers.len(),
            });
        }
        for (idx, desc) in tiers.iter().enumerate() {
            if desc.overrides.anvil_hw_profile != desc.profile {
                return Err(TierParityViolation::OverrideProfileMismatch {
                    expected: desc.profile,
                    actual: desc.overrides.anvil_hw_profile,
                });
            }
            if !desc.overrides.sanctuary_vis_only_gate {
                return Err(TierParityViolation::SanctuaryVisOnlyGateDisabled {
                    profile: desc.profile,
                });
            }
            if !desc.max_lod_screen_error_px.is_finite() || desc.max_lod_screen_error_px <= 0.0 {
                return Err(TierParityViolation::LodScreenErrorRegression {
                    prev: desc.profile,
                    next: desc.profile,
                });
            }
            if desc.profile == AnvilHwProfile::H6MultiDisplay {
                let o = desc.overrides;
                if !o.enable_world_space_gi
                    || !o.rig_locked_exposure
                    || !o.disable_per_tile_ssr
                    || !o.disable_per_tile_vignette
                    || o.output_adaptation_mode != OutputAdaptationMode::Out07MultiFrustumDisplay
                {
                    return Err(TierParityViolation::H6SeamSafetyViolation);
                }
            }
            if idx == 0 {
                continue;
            }
            let prev = &tiers[idx - 1];
            if (desc.profile as u8) <= (prev.profile as u8) {
                return Err(TierParityViolation::ProfileOrderRegression {
                    prev: prev.profile,
                    next: desc.profile,
                });
            }
            if desc.overrides.fidelity_tier < prev.overrides.fidelity_tier {
                return Err(TierParityViolation::FidelityRegression {
                    prev: prev.profile,
                    next: desc.profile,
                });
            }
            if desc.hmc_budget.min_admitted_tier.as_u8() > prev.hmc_budget.min_admitted_tier.as_u8()
                || desc.hmc_budget.max_resident_chunk_bytes < prev.hmc_budget.max_resident_chunk_bytes
                || desc.hmc_budget.max_header_index_bytes < prev.hmc_budget.max_header_index_bytes
                || desc.hmc_budget.micro_lens_min_scale_m > prev.hmc_budget.micro_lens_min_scale_m
                || desc.hmc_budget.micro_lens_max_scale_m < prev.hmc_budget.micro_lens_max_scale_m
            {
                return Err(TierParityViolation::HmcBudgetRegression {
                    prev: prev.profile,
                    next: desc.profile,
                });
            }
            if desc.max_svt_tile_dim_px < prev.max_svt_tile_dim_px {
                return Err(TierParityViolation::SvtTileBudgetRegression {
                    prev: prev.profile,
                    next: desc.profile,
                });
            }
            if desc.max_lod_screen_error_px > prev.max_lod_screen_error_px {
                return Err(TierParityViolation::LodScreenErrorRegression {
                    prev: prev.profile,
                    next: desc.profile,
                });
            }
            if desc.shadow_cascade_count < prev.shadow_cascade_count
                || desc.shadow_map_res_px < prev.shadow_map_res_px
            {
                return Err(TierParityViolation::ShadowBudgetRegression {
                    prev: prev.profile,
                    next: desc.profile,
                });
            }
            if desc.gi_reflection_tier < prev.gi_reflection_tier {
                return Err(TierParityViolation::GiReflectionRegression {
                    prev: prev.profile,
                    next: desc.profile,
                });
            }
            if desc.overrides.max_volumetric_steps < prev.overrides.max_volumetric_steps {
                return Err(TierParityViolation::VolumetricStepsRegression {
                    prev: prev.profile,
                    next: desc.profile,
                });
            }
            if desc.overrides.workgroup_size_x < prev.overrides.workgroup_size_x {
                return Err(TierParityViolation::WorkgroupSizeRegression {
                    prev: prev.profile,
                    next: desc.profile,
                });
            }
        }
        Ok(())
    }
}

struct WeslAnvilOverridesDisplay(AnvilPipelineOverrides);

impl core::fmt::Display for WeslAnvilOverridesDisplay {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let o = self.0;
        writeln!(f, "override ANVIL_HW_PROFILE: u32 = {}u;", o.anvil_hw_profile as u8)?;
        writeln!(f, "override FIDELITY_TIER: u32 = {}u;", o.fidelity_tier as u8)?;
        writeln!(f, "override ASSURANCE_CLASS: u32 = {}u;", o.assurance_class as u8)?;
        writeln!(f, "override WORKGROUP_SIZE: u32 = {}u;", o.workgroup_size_x)?;
        writeln!(f, "override WORKGROUP_SIZE_X: u32 = {}u;", o.workgroup_size_x)?;
        writeln!(f, "override WORKGROUP_SIZE_Y: u32 = {}u;", o.workgroup_size_y)?;
        writeln!(f, "override SIMD_WIDTH: u32 = {}u;", o.simd_subgroup_width)?;
        writeln!(f, "override SIMD_SUBGROUP_WIDTH: u32 = {}u;", o.simd_subgroup_width)?;
        writeln!(f, "override USE_DP4A: bool = {};", o.use_dp4a)?;
        writeln!(f, "override USE_COOP_MATRIX: bool = {};", o.use_coop_matrix)?;
        writeln!(f, "override USE_HW_RT: bool = {};", o.use_hw_rt)?;
        writeln!(f, "override ENABLE_SPECTRAL_STOKES_EMF: bool = {};", o.enable_spectral_stokes_emf)?;
        writeln!(f, "override ENABLE_KULISCH_DETERMINISM: bool = {};", o.enable_kulisch_determinism)?;
        writeln!(f, "override SANCTUARY_VIS_ONLY_GATE: bool = {};", o.sanctuary_vis_only_gate)?;
        writeln!(f, "override MAX_VOLUMETRIC_STEPS: u32 = {}u;", o.max_volumetric_steps)?;
        writeln!(f, "override RENDER_LENS_MODE: u32 = {}u;", o.render_lens_mode)?;
        writeln!(f, "override COLOR_OUTPUT_ENCODING: u32 = {}u;", o.color_output_encoding)?;
        writeln!(f, "override EMF_OUTPUT_SINK_MODE: u32 = {}u;", o.emf_output_sink_mode as u8)
    }
}

struct WeslMultiDisplayOverridesDisplay(AnvilPipelineOverrides);

impl core::fmt::Display for WeslMultiDisplayOverridesDisplay {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let o = self.0;
        writeln!(f, "override OUTPUT_ADAPTATION_MODE: u32 = {}u;", o.output_adaptation_mode as u32)?;
        writeln!(f, "override ENABLE_WORLD_SPACE_GI: bool = {};", o.enable_world_space_gi)?;
        writeln!(f, "override RIG_LOCKED_EXPOSURE: bool = {};", o.rig_locked_exposure)?;
        writeln!(f, "override DISABLE_PER_TILE_SSR: bool = {};", o.disable_per_tile_ssr)?;
        writeln!(f, "override DISABLE_PER_TILE_VIGNETTE: bool = {};", o.disable_per_tile_vignette)?;
        writeln!(
            f,
            "override MULTI_FRUSTUM_OVERSCAN_ENABLED: bool = {};",
            o.multi_frustum_overscan_enabled
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anvil_core::HmcStreamingTier;

    #[test]
    fn xe_lp_vs_ampere_workgroups() {
        let igpu = hints_for_pci(0x8086, 0xA788);
        assert_eq!(igpu.workgroup_size, 64);
        assert!(igpu.use_dp4a);
        assert!(!igpu.use_hw_rt);
        assert_eq!(igpu.memory_route, MemoryRoute::UnifiedZeroCopyHost);

        let dgpu = hints_for_pci(0x10DE, 0x2531);
        assert_eq!(dgpu.workgroup_size, 256);
        assert!(dgpu.use_hw_rt);
        assert!(dgpu.use_coop_matrix);
        assert_eq!(dgpu.memory_route, MemoryRoute::DiscretePcieDma);
    }

    #[test]
    fn h0_to_h5_and_colab_pipeline_overrides_preserve_sanctuary_and_sink_bounds() {
        let h0 = AnvilPipelineOverrides::for_mobile_webgl2_h0(
            false,
            EmfSinkOverride::Sink2OfflineHyperspectralCube,
        );
        assert_eq!(h0.anvil_hw_profile, AnvilHwProfile::H0WasmWebGl2);
        assert_eq!(h0.max_volumetric_steps, 24);
        assert_eq!(h0.color_output_encoding, 2); // RGBM8 fallback
        assert_eq!(
            h0.emf_output_sink_mode,
            EmfSinkOverride::Sink0TristimulusDisplayHdr,
            "H0 mobile WebGL2 must clamp Sink 2 hyperspectral VRAM dumps back to Sink 0"
        );
        assert!(h0.sanctuary_vis_only_gate);
        assert_eq!(
            h0.hmc_streaming_budget().min_admitted_tier,
            HmcStreamingTier::Tier2MidRangeDetail
        );
        assert!(!h0.hmc_streaming_budget().admits_tier(HmcStreamingTier::Tier0ReferenceMaster));

        let ampere = AnvilPipelineOverrides::from_pci(
            0x10DE,
            0x2531,
            AssuranceClass::A4EvidentiaryKulisch,
            EmfSinkOverride::Sink1EcologicalBandIntegrals,
        );
        assert_eq!(ampere.anvil_hw_profile, AnvilHwProfile::H4WorkstationCoop);
        assert!(ampere.enable_kulisch_determinism);
        assert!(ampere.enable_spectral_stokes_emf);
        assert_eq!(ampere.key_value_pairs().len(), 18);
        assert_eq!(
            ampere.hmc_streaming_budget().min_admitted_tier,
            HmcStreamingTier::Tier1HeroNearField
        );

        let colab_a2 = AnvilPipelineOverrides::for_colab_worker(
            ColabWorkerProfile::ProfileA2A100H100Master,
            AssuranceClass::A2Schema134Biophysical,
            EmfSinkOverride::Sink0TristimulusDisplayHdr,
        );
        assert_eq!(colab_a2.anvil_hw_profile, AnvilHwProfile::H5ExhibitionCinema);
        assert_eq!(colab_a2.fidelity_tier, FidelityTier::F5CinemaReference);
        assert_eq!(
            hmc_budget_for_gpu_tier(colab_a2.anvil_hw_profile).min_admitted_tier,
            HmcStreamingTier::Tier0ReferenceMaster
        );
        let snippet = format!("{}", colab_a2.wesl_overrides_block());
        assert!(snippet.contains("override ANVIL_HW_PROFILE: u32 = 5u;"));
        assert!(snippet.contains("override SANCTUARY_VIS_ONLY_GATE: bool = true;"));
    }
}
