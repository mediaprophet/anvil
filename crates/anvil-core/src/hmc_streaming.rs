//! 5-tier progressive `.hmc` Chronicle streaming policy (`QBDL` v1 + `qhmc:OntologicalIndex`),
//! 4 KiB page-aligned byte-range chunk validation, and Assistive Micro Lens scale budgets.
//!
//! Pure `#![no_std]` with zero heap allocation so mobile, WASM, and embedded runtimes
//! enforce identical fail-closed byte-range ceilings before reading Chronicle parcels.
//!
//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

use crate::node_profile::{NodeProfile64, PROFILE_PCI_IS_GPU};
use crate::register::{CAP_HW_RAY_TRACING, CAP_VK_COOP_MATRIX, CAP_WGSL_DP4A};

/// Canonical 4 KiB page alignment required under `BUNDLE_FLAG_PAGE_ALIGN_4096`.
pub const HMC_PAGE_ALIGN_4096: u64 = 4096;

/// Fixed `QBDL` v1 front header size (bytes) holding `(index_offset, index_length)`.
pub const QBDL_HEADER_BYTES: u64 = 64;

/// 5-tier progressive `.hmc` Chronicle streaming levels (`tier: 0..=4`) matching
/// `qhmc:OntologicalIndex.tier_chunk_table`. Lower numeric values are finer detail.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HmcStreamingTier {
    /// `tier = 0`: Lossless archival reference master (`H5`–`H6` cinema / studio nodes).
    Tier0ReferenceMaster = 0,
    /// `tier = 1`: Hero near-field geometry, materials, and multi-band fields (`H2`–`H6`).
    Tier1HeroNearField = 1,
    /// `tier = 2`: Mid-range structural and surface detail (`H0`–`H6`).
    Tier2MidRangeDetail = 2,
    /// `tier = 3`: Far-field proxy parcel (`H0`–`H6`).
    Tier3FarFieldProxy = 3,
    /// `tier = 4`: Distant horizon proxy parcel (`H0`–`H6`).
    Tier4DistantHorizonProxy = 4,
}

impl HmcStreamingTier {
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Tier0ReferenceMaster),
            1 => Some(Self::Tier1HeroNearField),
            2 => Some(Self::Tier2MidRangeDetail),
            3 => Some(Self::Tier3FarFieldProxy),
            4 => Some(Self::Tier4DistantHorizonProxy),
            _ => None,
        }
    }

    pub const fn as_canonical_label(self) -> &'static str {
        match self {
            Self::Tier0ReferenceMaster => "tier-0-reference-master",
            Self::Tier1HeroNearField => "tier-1-hero-near-field",
            Self::Tier2MidRangeDetail => "tier-2-mid-range-detail",
            Self::Tier3FarFieldProxy => "tier-3-far-field-proxy",
            Self::Tier4DistantHorizonProxy => "tier-4-distant-horizon-proxy",
        }
    }
}

/// Canonical Anvil hardware capability tiers (`H0`–`H6`) used to derive `.hmc` streaming budgets.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AnvilHardwareTier {
    H0 = 0,
    H1 = 1,
    H2 = 2,
    H3 = 3,
    H4 = 4,
    H5 = 5,
    H6 = 6,
}

impl AnvilHardwareTier {
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::H0),
            1 => Some(Self::H1),
            2 => Some(Self::H2),
            3 => Some(Self::H3),
            4 => Some(Self::H4),
            5 => Some(Self::H5),
            6 => Some(Self::H6),
            _ => None,
        }
    }

    pub const fn as_canonical_tag(self) -> &'static str {
        match self {
            Self::H0 => "H0",
            Self::H1 => "H1",
            Self::H2 => "H2",
            Self::H3 => "H3",
            Self::H4 => "H4",
            Self::H5 => "H5",
            Self::H6 => "H6",
        }
    }

    /// Derive hardware tier (`H0`–`H6`) deterministically from a probed [`NodeProfile64`]
    /// and reported VRAM capacity in MiB.
    pub const fn from_node_profile(profile: NodeProfile64, vram_mib: u32) -> Self {
        let has_gpu = profile.has_flag(PROFILE_PCI_IS_GPU);
        let has_coop = (profile.compute & CAP_VK_COOP_MATRIX) != 0;
        let has_rt = (profile.compute & CAP_HW_RAY_TRACING) != 0;
        let has_dp4a = (profile.compute & CAP_WGSL_DP4A) != 0;

        if has_gpu && has_coop && has_rt && vram_mib >= 98_304 {
            Self::H6
        } else if has_gpu && has_coop && has_rt && vram_mib >= 49_152 {
            Self::H5
        } else if has_gpu && (has_coop || has_rt) && vram_mib >= 16_384 {
            Self::H4
        } else if has_gpu && vram_mib >= 6_144 {
            Self::H3
        } else if has_gpu && (has_dp4a || vram_mib >= 2_048) {
            Self::H2
        } else if vram_mib >= 1_024 {
            Self::H1
        } else {
            Self::H0
        }
    }
}

/// Byte-range fetch descriptor for one progressive Chronicle tier segment.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct HmcChunkSliceRequest {
    pub tier: HmcStreamingTier,
    pub byte_offset: u64,
    pub byte_length: u64,
}

impl HmcChunkSliceRequest {
    pub const fn new(tier: HmcStreamingTier, byte_offset: u64, byte_length: u64) -> Self {
        Self {
            tier,
            byte_offset,
            byte_length,
        }
    }

    /// Validates 4 KiB page alignment required by `QBDL` `BUNDLE_FLAG_PAGE_ALIGN_4096`.
    pub const fn page_aligned_4096(self) -> bool {
        self.byte_offset % HMC_PAGE_ALIGN_4096 == 0
    }

    /// Checked exclusive end offset of this byte-range slice.
    pub const fn byte_end(self) -> Option<u64> {
        self.byte_offset.checked_add(self.byte_length)
    }
}

/// Physical scale interval (`[scale_min_m, scale_max_m]`) carried on `qhmc:OntologicalIndex`
/// `meronymy_links` (`hasStructuralPart`, `hostsMicroOrganism`, `hasCellularSample`).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct MeronymyScaleBand {
    pub scale_min_m: f64,
    pub scale_max_m: f64,
}

impl MeronymyScaleBand {
    pub const fn new(scale_min_m: f64, scale_max_m: f64) -> Self {
        Self {
            scale_min_m,
            scale_max_m,
        }
    }

    pub fn is_valid(self) -> bool {
        self.scale_min_m.is_finite()
            && self.scale_max_m.is_finite()
            && self.scale_min_m > 0.0
            && self.scale_max_m >= self.scale_min_m
    }

    pub fn intersects(self, min_m: f64, max_m: f64) -> bool {
        if !self.is_valid() || !min_m.is_finite() || !max_m.is_finite() || min_m > max_m {
            return false;
        }
        self.scale_max_m >= min_m && self.scale_min_m <= max_m
    }
}

/// Fail-closed errors returned when validating progressive `.hmc` byte-range fetches.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum HmcStreamingError {
    EmptyChunk,
    UnalignedChunkOffset {
        byte_offset: u64,
    },
    ByteRangeOverflow,
    TierNotAdmittedByBudget {
        requested: HmcStreamingTier,
        min_admitted: HmcStreamingTier,
    },
    ResidentBudgetExceeded {
        required_bytes: u64,
        budget_bytes: u64,
    },
    HeaderIndexBudgetExceeded {
        required_bytes: u64,
        budget_bytes: u64,
    },
    OutputBufferTooSmall {
        required: usize,
        capacity: usize,
    },
}

/// Hardware-derived 5-tier progressive `.hmc` streaming & Assistive Micro Lens budget.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct AnvilHmcTierBudget {
    pub hardware_tier: AnvilHardwareTier,
    /// Finest (lowest numeric) tier admitted on this device; `H0` never pulls `Tier0ReferenceMaster`.
    pub min_admitted_tier: HmcStreamingTier,
    /// Strict byte-range cap for reading the 64 B `QBDL` header + index footer + `manifest/ontological_index.cborld`.
    pub max_header_index_bytes: u64,
    /// Maximum cumulative chunk bytes allowed resident in a streaming window.
    pub max_resident_chunk_bytes: u64,
    /// Finest Assistive Micro Lens scale admitted (meters, e.g. `1e-3` -> `1e-6` -> `1e-9`).
    pub micro_lens_min_scale_m: f64,
    /// Coarsest macro scale admitted (meters, e.g. `1e2`..`1e6`).
    pub micro_lens_max_scale_m: f64,
}

impl AnvilHmcTierBudget {
    /// Deterministic `.hmc` streaming budget for any Anvil hardware tier (`H0`–`H6`).
    pub const fn for_hardware_tier(tier: AnvilHardwareTier) -> Self {
        const KIB: u64 = 1024;
        const MIB: u64 = 1024 * 1024;
        match tier {
            AnvilHardwareTier::H0 => Self {
                hardware_tier: tier,
                min_admitted_tier: HmcStreamingTier::Tier2MidRangeDetail,
                max_header_index_bytes: 256 * KIB,
                max_resident_chunk_bytes: 16 * MIB,
                micro_lens_min_scale_m: 1e-3,
                micro_lens_max_scale_m: 1e2,
            },
            AnvilHardwareTier::H1 => Self {
                hardware_tier: tier,
                min_admitted_tier: HmcStreamingTier::Tier2MidRangeDetail,
                max_header_index_bytes: 512 * KIB,
                max_resident_chunk_bytes: 32 * MIB,
                micro_lens_min_scale_m: 1e-3,
                micro_lens_max_scale_m: 1e3,
            },
            AnvilHardwareTier::H2 => Self {
                hardware_tier: tier,
                min_admitted_tier: HmcStreamingTier::Tier1HeroNearField,
                max_header_index_bytes: MIB,
                max_resident_chunk_bytes: 64 * MIB,
                micro_lens_min_scale_m: 1e-4,
                micro_lens_max_scale_m: 5e3,
            },
            AnvilHardwareTier::H3 => Self {
                hardware_tier: tier,
                min_admitted_tier: HmcStreamingTier::Tier1HeroNearField,
                max_header_index_bytes: 2 * MIB,
                max_resident_chunk_bytes: 256 * MIB,
                micro_lens_min_scale_m: 1e-6,
                micro_lens_max_scale_m: 1e4,
            },
            AnvilHardwareTier::H4 => Self {
                hardware_tier: tier,
                min_admitted_tier: HmcStreamingTier::Tier1HeroNearField,
                max_header_index_bytes: 4 * MIB,
                max_resident_chunk_bytes: 512 * MIB,
                micro_lens_min_scale_m: 1e-6,
                micro_lens_max_scale_m: 1e5,
            },
            AnvilHardwareTier::H5 => Self {
                hardware_tier: tier,
                min_admitted_tier: HmcStreamingTier::Tier0ReferenceMaster,
                max_header_index_bytes: 8 * MIB,
                max_resident_chunk_bytes: 2048 * MIB,
                micro_lens_min_scale_m: 1e-9,
                micro_lens_max_scale_m: 1e6,
            },
            AnvilHardwareTier::H6 => Self {
                hardware_tier: tier,
                min_admitted_tier: HmcStreamingTier::Tier0ReferenceMaster,
                max_header_index_bytes: 16 * MIB,
                max_resident_chunk_bytes: 4096 * MIB,
                micro_lens_min_scale_m: 1e-9,
                micro_lens_max_scale_m: 1e6,
            },
        }
    }

    /// Alias for [`Self::for_hardware_tier`] matching GPU hardware tier (`H0`–`H6`) dispatch.
    pub const fn for_gpu_tier(tier: AnvilHardwareTier) -> Self {
        Self::for_hardware_tier(tier)
    }

    /// Derive streaming budget directly from a probed [`NodeProfile64`] and VRAM MiB.
    pub const fn from_node_profile(profile: NodeProfile64, vram_mib: u32) -> Self {
        Self::for_hardware_tier(AnvilHardwareTier::from_node_profile(profile, vram_mib))
    }

    /// Returns `true` iff `tier` is at or coarser than `min_admitted_tier`.
    pub const fn admits_tier(&self, tier: HmcStreamingTier) -> bool {
        tier.as_u8() >= self.min_admitted_tier.as_u8()
    }

    /// Fail-closed check ensuring header + index footer + `manifest/ontological_index.cborld`
    /// never exceed `max_header_index_bytes` (prevents pulling full `.hmc` parcels into RAM).
    pub const fn validate_header_index_bytes(
        &self,
        index_and_manifest_bytes: u64,
    ) -> Result<(), HmcStreamingError> {
        let Some(total) = QBDL_HEADER_BYTES.checked_add(index_and_manifest_bytes) else {
            return Err(HmcStreamingError::ByteRangeOverflow);
        };
        if total > self.max_header_index_bytes {
            return Err(HmcStreamingError::HeaderIndexBudgetExceeded {
                required_bytes: total,
                budget_bytes: self.max_header_index_bytes,
            });
        }
        Ok(())
    }

    /// Returns `true` iff a `meronymy_links` scale band overlaps this device's Assistive Micro Lens window.
    pub fn admits_meronymy_band(&self, band: MeronymyScaleBand) -> bool {
        band.intersects(self.micro_lens_min_scale_m, self.micro_lens_max_scale_m)
    }
}

/// Deterministically select the `.hmc` progressive tier for `(distance_m, object_radius_m)`
/// under `budget`, respecting Assistive Micro Lens uplift while never breaching `budget.min_admitted_tier`.
pub fn select_streaming_tier_for_distance(
    distance_m: f64,
    object_radius_m: f64,
    micro_lens_active: bool,
    budget: &AnvilHmcTierBudget,
) -> HmcStreamingTier {
    if !distance_m.is_finite() || distance_m < 0.0 || !object_radius_m.is_finite() || object_radius_m <= 0.0 {
        return HmcStreamingTier::Tier4DistantHorizonProxy;
    }
    let ratio = distance_m / object_radius_m;
    let desired = if micro_lens_active {
        if ratio <= 2.0 {
            HmcStreamingTier::Tier0ReferenceMaster
        } else if ratio <= 12.0 {
            HmcStreamingTier::Tier1HeroNearField
        } else {
            HmcStreamingTier::Tier2MidRangeDetail
        }
    } else if ratio <= 1.5 {
        HmcStreamingTier::Tier0ReferenceMaster
    } else if ratio <= 6.0 {
        HmcStreamingTier::Tier1HeroNearField
    } else if ratio <= 24.0 {
        HmcStreamingTier::Tier2MidRangeDetail
    } else if ratio <= 100.0 {
        HmcStreamingTier::Tier3FarFieldProxy
    } else {
        HmcStreamingTier::Tier4DistantHorizonProxy
    };

    if desired.as_u8() < budget.min_admitted_tier.as_u8() {
        budget.min_admitted_tier
    } else {
        desired
    }
}

/// Fail-closed zero-heap byte-range chunk filter.
/// Validates 4 KiB page alignment and checked bounds on EVERY candidate chunk, rejects
/// disallowed `target_tier` requests, enforces cumulative `max_resident_chunk_bytes`, and
/// writes admitted chunks for `target_tier` into `out`.
pub fn filter_range_chunks(
    chunks: &[HmcChunkSliceRequest],
    target_tier: HmcStreamingTier,
    budget: &AnvilHmcTierBudget,
    out: &mut [HmcChunkSliceRequest],
) -> Result<usize, HmcStreamingError> {
    if !budget.admits_tier(target_tier) {
        return Err(HmcStreamingError::TierNotAdmittedByBudget {
            requested: target_tier,
            min_admitted: budget.min_admitted_tier,
        });
    }

    let mut cumulative_bytes: u64 = 0;
    let mut written: usize = 0;

    for &chunk in chunks {
        if chunk.byte_length == 0 {
            return Err(HmcStreamingError::EmptyChunk);
        }
        if !chunk.page_aligned_4096() {
            return Err(HmcStreamingError::UnalignedChunkOffset {
                byte_offset: chunk.byte_offset,
            });
        }
        if chunk.byte_end().is_none() {
            return Err(HmcStreamingError::ByteRangeOverflow);
        }
        if chunk.tier != target_tier {
            continue;
        }
        cumulative_bytes = cumulative_bytes
            .checked_add(chunk.byte_length)
            .ok_or(HmcStreamingError::ByteRangeOverflow)?;
        if cumulative_bytes > budget.max_resident_chunk_bytes {
            return Err(HmcStreamingError::ResidentBudgetExceeded {
                required_bytes: cumulative_bytes,
                budget_bytes: budget.max_resident_chunk_bytes,
            });
        }
        if written >= out.len() {
            return Err(HmcStreamingError::OutputBufferTooSmall {
                required: written + 1,
                capacity: out.len(),
            });
        }
        out[written] = chunk;
        written += 1;
    }

    Ok(written)
}
