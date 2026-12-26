// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0 during active development, transitioning to finite-recoupment commercial licensing (https://github.com/mediaprophet/license — free for natural persons; preserving moral and material interests under UDHR Art. 27(2) and ICESCR Art. 15(1)(c)).

//! Hardware execution profiles (`H0`..=`H5`), step caps, and PoUW L3 fairness ceilings.

#![forbid(unsafe_code)]

use crate::node_profile::NodeProfile64;
use crate::register::{
    CapabilityRegister, CAP_ARM_I8MM, CAP_AVX2, CAP_AVX_VNNI, CAP_HW_RAY_TRACING,
    CAP_NEON_DOTPROD, CAP_WASM_RELAXED_SIMD, CAP_WGSL_DP4A,
};

/// 16 MiB L3-cache fairness ceiling for consensus-granting PoUW working sets.
pub const MAX_POUW_WORKING_SET_BYTES: u32 = 16_777_216;

/// Single-core verification budget ceiling in microseconds (`3.5 ms`).
pub const MAX_VERIFY_MICROSECONDS: u32 = 3_500;

/// Compact step cap for `H0` and `H1` baseline hardware profiles.
pub const STEP_CAP_COMPACT: u32 = 24;

/// Standard step cap for `H2` and `H3` commodity SIMD hardware profiles.
pub const STEP_CAP_STANDARD: u32 = 64;

/// Extended step cap for `H4` and `H5` high-throughput hardware profiles.
pub const STEP_CAP_EXTENDED: u32 = 128;

/// Hardware capability tier used by Etalon and QualiaDB PoUW schedulers.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AnvilHwProfile {
    /// Scalar or constrained Wasm32 baseline (`step_cap = 24`).
    H0 = 0,
    /// 128-bit baseline SIMD (ARMv8 NEON / Wasm relaxed SIMD / WGSL dp4a, `step_cap = 24`).
    H1 = 1,
    /// Enhanced 128-bit SIMD (NEON dotprod / SSE4.2-class, `step_cap = 64`).
    H2 = 2,
    /// 256-bit commodity vector unit (x86_64 AVX2, `step_cap = 64`).
    H3 = 3,
    /// High-throughput vector + neural/iGPU zero-copy unit (AVX-VNNI / ARM i8mm, `step_cap = 128`).
    H4 = 4,
    /// Workstation/server profile with IOMMU + hardware ray-tracing / discrete GPU (`step_cap = 128`).
    H5 = 5,
}

impl AnvilHwProfile {
    #[inline]
    pub const fn from_u8(value: u8) -> Option<Self> {
        match value {
            0 => Some(Self::H0),
            1 => Some(Self::H1),
            2 => Some(Self::H2),
            3 => Some(Self::H3),
            4 => Some(Self::H4),
            5 => Some(Self::H5),
            _ => None,
        }
    }

    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// Bounded iteration / ray-march / SLS trajectory step cap (`24` / `64` / `128`).
    #[inline]
    pub const fn step_cap(self) -> u32 {
        match self {
            Self::H0 | Self::H1 => STEP_CAP_COMPACT,
            Self::H2 | Self::H3 => STEP_CAP_STANDARD,
            Self::H4 | Self::H5 => STEP_CAP_EXTENDED,
        }
    }

    /// Nominal SIMD lane width in bits for this profile tier.
    #[inline]
    pub const fn simd_width_bits(self) -> u16 {
        match self {
            Self::H0 => 64,
            Self::H1 | Self::H2 => 128,
            Self::H3 | Self::H4 | Self::H5 => 256,
        }
    }

    /// Clamps a requested step count to this profile's bounded [`Self::step_cap`].
    #[inline]
    pub const fn clamp_steps(self, requested: u32) -> u32 {
        let cap = self.step_cap();
        if requested > cap {
            cap
        } else {
            requested
        }
    }

    /// Returns the recommended L2/L3 PoUW tile footprint in bytes (always `<= 16 MiB`).
    #[inline]
    pub const fn recommended_tile_bytes(self) -> u32 {
        match self {
            Self::H0 | Self::H1 => 2_097_152,
            Self::H2 | Self::H3 => 4_194_304,
            Self::H4 => 8_388_608,
            Self::H5 => MAX_POUW_WORKING_SET_BYTES,
        }
    }

    /// Checks whether `bytes` satisfies the `16 MiB` L3 cache fairness ceiling.
    #[inline]
    pub const fn working_set_within_ceiling(bytes: u32) -> bool {
        bytes <= MAX_POUW_WORKING_SET_BYTES
    }

    /// Checks whether single-core verification time satisfies the `3,500 us` ceiling.
    #[inline]
    pub const fn verify_within_budget(microseconds: u32) -> bool {
        microseconds <= MAX_VERIFY_MICROSECONDS
    }

    /// Derives [`AnvilHwProfile`] deterministically from probed capabilities.
    pub const fn from_capabilities(
        caps: CapabilityRegister,
        has_igpu: bool,
        has_dgpu: bool,
    ) -> Self {
        if (caps.compute & CAP_HW_RAY_TRACING != 0)
            || (has_dgpu && caps.has_iommu() && (caps.compute & (CAP_AVX2 | CAP_NEON_DOTPROD) != 0))
        {
            return Self::H5;
        }
        if (caps.compute & (CAP_AVX_VNNI | CAP_ARM_I8MM) != 0)
            || (has_igpu
                && (caps.compute & (CAP_AVX2 | CAP_NEON_DOTPROD) != 0)
                && (caps.compute & CAP_WGSL_DP4A != 0))
        {
            return Self::H4;
        }
        if caps.compute & CAP_AVX2 != 0 {
            return Self::H3;
        }
        if caps.compute & CAP_NEON_DOTPROD != 0 {
            return Self::H2;
        }
        if (caps.compute & (CAP_WGSL_DP4A | CAP_WASM_RELAXED_SIMD) != 0)
            || cfg!(target_arch = "aarch64")
        {
            return Self::H1;
        }
        Self::H0
    }

    /// Derives [`AnvilHwProfile`] conservatively from a persisted 64-byte [`NodeProfile64`].
    ///
    /// Note: `NodeProfile64` v1 carries neither an explicit iGPU-vs-dGPU flag nor dedicated VRAM
    /// size. `PROFILE_HAS_GPU_UUID` indicates only that a driver/Vulkan `deviceUUID` is bound
    /// (true for integrated and discrete GPUs alike), and `PROFILE_PCI_IS_GPU` indicates only a
    /// display PCI pair. Consequently this method treats `PROFILE_PCI_IS_GPU` as at most `has_igpu`
    /// and never infers `has_dgpu` from `PROFILE_HAS_GPU_UUID` alone (`CAP_HW_RAY_TRACING` still
    /// promotes to `H5`). Callers with probed adapter topology and dedicated VRAM size should use
    /// [`Self::from_node_profile_with_gpu`].
    pub const fn from_node_profile(profile: NodeProfile64) -> Self {
        let has_igpu = profile.has_flag(crate::node_profile::PROFILE_PCI_IS_GPU);
        Self::from_node_profile_with_gpu(profile, has_igpu, false, 0)
    }

    /// Derives [`AnvilHwProfile`] from a persisted [`NodeProfile64`] plus explicit adapter
    /// topology (`has_igpu`, `has_dgpu`) and dedicated VRAM capacity (`dedicated_vram_bytes`).
    ///
    /// A `has_dgpu` claim requires at least `MIN_DGPU_DEDICATED_VRAM_BYTES` (`512 MiB`) of
    /// dedicated VRAM before promoting to `H5`; otherwise it degrades conservatively to `has_igpu`
    /// when a GPU is present.
    pub const fn from_node_profile_with_gpu(
        profile: NodeProfile64,
        has_igpu: bool,
        has_dgpu: bool,
        dedicated_vram_bytes: u64,
    ) -> Self {
        const MIN_DGPU_DEDICATED_VRAM_BYTES: u64 = 512 * 1024 * 1024;
        let caps = CapabilityRegister {
            compute: profile.compute,
            crypto: profile.crypto,
            entropy: profile.entropy,
            isolation: profile.isolation,
        };
        let verified_dgpu = has_dgpu && dedicated_vram_bytes >= MIN_DGPU_DEDICATED_VRAM_BYTES;
        let effective_igpu = has_igpu || (has_dgpu && !verified_dgpu);
        Self::from_capabilities(caps, effective_igpu, verified_dgpu)
    }

    /// Probes the local host in `#![no_std]` mode and returns its hardware profile.
    pub fn detect_host() -> Self {
        let ctx = crate::id_fabric::AnvilContext::probe_host();
        Self::from_capabilities(ctx.capabilities, false, false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::node_profile::{PROFILE_HAS_GPU_UUID, PROFILE_HAS_IOMMU, PROFILE_PCI_IS_GPU};
    use crate::register::ISO_VTD_IOMMU;

    #[test]
    fn step_caps_and_ceilings_match_spec() {
        assert_eq!(MAX_POUW_WORKING_SET_BYTES, 16 * 1024 * 1024);
        assert_eq!(MAX_VERIFY_MICROSECONDS, 3_500);
        assert_eq!(AnvilHwProfile::H0.step_cap(), 24);
        assert_eq!(AnvilHwProfile::H1.step_cap(), 24);
        assert_eq!(AnvilHwProfile::H2.step_cap(), 64);
        assert_eq!(AnvilHwProfile::H3.step_cap(), 64);
        assert_eq!(AnvilHwProfile::H4.step_cap(), 128);
        assert_eq!(AnvilHwProfile::H5.step_cap(), 128);
        assert_eq!(AnvilHwProfile::H0.clamp_steps(200), 24);
        assert_eq!(AnvilHwProfile::H3.clamp_steps(40), 40);
        assert_eq!(AnvilHwProfile::H5.clamp_steps(200), 128);
    }

    #[test]
    fn round_trip_and_capability_classification() {
        for raw in 0..=5u8 {
            let p = AnvilHwProfile::from_u8(raw).expect("valid H0..=H5");
            assert_eq!(p.as_u8(), raw);
            assert!(AnvilHwProfile::working_set_within_ceiling(p.recommended_tile_bytes()));
        }
        assert!(AnvilHwProfile::from_u8(6).is_none());

        let mut caps = CapabilityRegister::empty();
        caps.compute = CAP_AVX2;
        assert_eq!(AnvilHwProfile::from_capabilities(caps, false, false), AnvilHwProfile::H3);

        caps.compute |= CAP_AVX_VNNI;
        assert_eq!(AnvilHwProfile::from_capabilities(caps, false, false), AnvilHwProfile::H4);

        caps.isolation = ISO_VTD_IOMMU;
        assert_eq!(AnvilHwProfile::from_capabilities(caps, false, true), AnvilHwProfile::H5);
    }

    #[test]
    fn node_profile_does_not_conflate_uuid_with_discrete_gpu() {
        let mut p = NodeProfile64::empty();
        p.compute = CAP_AVX2 | CAP_WGSL_DP4A;
        p.isolation = ISO_VTD_IOMMU;
        p.flags = PROFILE_PCI_IS_GPU | PROFILE_HAS_GPU_UUID | PROFILE_HAS_IOMMU;

        // UUID bound on an iGPU must stay H4, never falsely promoted to H5.
        assert_eq!(AnvilHwProfile::from_node_profile(p), AnvilHwProfile::H4);
        // Claiming dGPU without dedicated VRAM degrades conservatively to H4.
        assert_eq!(
            AnvilHwProfile::from_node_profile_with_gpu(p, false, true, 0),
            AnvilHwProfile::H4
        );
        // Explicit dGPU with >= 512 MiB dedicated VRAM and IOMMU classifies as H5.
        assert_eq!(
            AnvilHwProfile::from_node_profile_with_gpu(p, false, true, 8 * 1024 * 1024 * 1024),
            AnvilHwProfile::H5
        );
        // Hardware ray tracing bit directly promotes to H5.
        p.compute |= CAP_HW_RAY_TRACING;
        assert_eq!(AnvilHwProfile::from_node_profile(p), AnvilHwProfile::H5);
    }
}
