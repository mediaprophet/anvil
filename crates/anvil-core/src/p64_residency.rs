// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0 during active development, transitioning to finite-recoupment commercial licensing (https://github.com/mediaprophet/license — free for natural persons; preserving moral and material interests under UDHR Art. 27(2) and ICESCR Art. 15(1)(c)).

//! Deterministic P64 multi-tier residency scheduler coupled to [`NodeProfile64`] and [`AnvilHwProfile`].

#![forbid(unsafe_code)]

use crate::hw_profile::AnvilHwProfile;
use crate::node_profile::NodeProfile64;
use core::mem::{align_of, offset_of, size_of};

pub const MIB: u64 = 1024 * 1024;
pub const GIB: u64 = 1024 * MIB;
pub const MATRYOSHKA_LOOKAHEAD_MS: u64 = 2_500;
pub const FIELD_PHASE_DEFAULT_UNIFIED_BUDGET_BYTES: u64 = 6 * GIB;
pub const FIELD_PHASE_MAX_UNIFIED_BUDGET_BYTES: u64 = 8 * GIB;
pub const FIELD_LEAF_MAX_BYTES: u64 = 20 * MIB;
pub const ADAPTER_STACK_MAX_BYTES: u64 = 512 * MIB;
pub const MICRO_MODEL_MAX_BYTES: u64 = 300 * MIB;
pub const LOD0_THRESHOLD_MM: u32 = 10_000;
pub const LOD1_THRESHOLD_MM: u32 = 30_000;
pub const LOD2_THRESHOLD_MM: u32 = 80_000;
pub const SLOT_FLAG_ACTIVE: u8 = 1 << 0;
pub const SLOT_FLAG_WARM_RETAINABLE: u8 = 1 << 1;

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum P64MemoryTier { ColdNvmeMmap = 0, WarmHostRamMmap = 1, HotDeviceVram = 2 }

impl P64MemoryTier {
    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v { 0 => Some(Self::ColdNvmeMmap), 1 => Some(Self::WarmHostRamMmap), 2 => Some(Self::HotDeviceVram), _ => None }
    }
    #[inline] pub const fn as_u8(self) -> u8 { self as u8 }
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum P64ResidencyPhase { AuthoringAndDeepResearch = 1, Live10dSimulation = 2, FieldCaptureAndMobile = 3 }

impl P64ResidencyPhase {
    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v { 1 => Some(Self::AuthoringAndDeepResearch), 2 => Some(Self::Live10dSimulation), 3 => Some(Self::FieldCaptureAndMobile), _ => None }
    }
    #[inline] pub const fn as_u8(self) -> u8 { self as u8 }
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum P64SlotKind { AuthoringHostLarge = 1, CompactFieldHost = 2, AdapterStack = 3, BehaviouralMicroModel = 4, NgramShard = 5 }

impl P64SlotKind {
    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::AuthoringHostLarge), 2 => Some(Self::CompactFieldHost),
            3 => Some(Self::AdapterStack), 4 => Some(Self::BehaviouralMicroModel),
            5 => Some(Self::NgramShard), _ => None,
        }
    }
    #[inline] pub const fn as_u8(self) -> u8 { self as u8 }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ResidencyError {
    SlotTableFull, DuplicateSlotId, SlotNotFound(u64), MultipleLargeHostsForbidden,
    LargeHostForbiddenInLiveSim, LargeHostForbiddenInFieldPhase,
    NgramShardMustBeColdNvme, FieldLeafCapExceeded, AdapterStackCapExceeded, MicroModelCapExceeded,
    ZeroByteSlot, InvalidLodOffsets, InvalidLodTier(u8),
    InvalidTierMove { from: P64MemoryTier, to: P64MemoryTier },
    BudgetExceeded { tier: P64MemoryTier, required_bytes: u64, available_bytes: u64 },
    InvalidPhaseTransition { from: P64ResidencyPhase, to: P64ResidencyPhase },
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct HostResidencySlot {
    pub slot_id: u64,
    pub byte_len: u64,
    pub lod_offsets: [u64; 4],
    pub kind: u8,
    pub tier: u8,
    pub current_lod: u8,
    pub target_lod: u8,
    pub flags: u8,
    pub last_phase: u8,
    pub _pad: [u8; 2],
    pub _reserved: u64,
}

const _: () = {
    assert!(size_of::<HostResidencySlot>() == 64);
    assert!(align_of::<HostResidencySlot>() == 8);
    assert!(offset_of!(HostResidencySlot, slot_id) == 0);
    assert!(offset_of!(HostResidencySlot, byte_len) == 8);
    assert!(offset_of!(HostResidencySlot, lod_offsets) == 16);
    assert!(offset_of!(HostResidencySlot, kind) == 48);
    assert!(offset_of!(HostResidencySlot, tier) == 49);
    assert!(offset_of!(HostResidencySlot, current_lod) == 50);
    assert!(offset_of!(HostResidencySlot, target_lod) == 51);
    assert!(offset_of!(HostResidencySlot, flags) == 52);
    assert!(offset_of!(HostResidencySlot, last_phase) == 53);
    assert!(offset_of!(HostResidencySlot, _reserved) == 56);
};

impl HostResidencySlot {
    pub const fn empty() -> Self {
        Self { slot_id: 0, byte_len: 0, lod_offsets: [0; 4], kind: 0, tier: 0, current_lod: 3, target_lod: 3, flags: 0, last_phase: 0, _pad: [0; 2], _reserved: 0 }
    }
    #[inline] pub const fn is_active(&self) -> bool { self.flags & SLOT_FLAG_ACTIVE != 0 }
    #[inline] pub const fn slot_kind(&self) -> Option<P64SlotKind> { P64SlotKind::from_u8(self.kind) }
    #[inline] pub const fn memory_tier(&self) -> Option<P64MemoryTier> { P64MemoryTier::from_u8(self.tier) }
}

/// Prefetch slice for Matryoshka `LoD 3..0` monotonic offsets `[end_lod3, end_lod2, end_lod1, end_lod0]`.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct MatryoshkaPrefetchPlan {
    pub start_offset: u64,
    pub slice_len: u64,
    pub projected_distance_mm: u32,
    pub lookahead_ms: u32,
    pub recommended_lod: u8,
    pub requires_nvme_prefetch: u8,
    pub _pad: [u8; 6],
}

const _: () = {
    assert!(size_of::<MatryoshkaPrefetchPlan>() == 32);
    assert!(align_of::<MatryoshkaPrefetchPlan>() == 8);
    assert!(offset_of!(MatryoshkaPrefetchPlan, start_offset) == 0);
    assert!(offset_of!(MatryoshkaPrefetchPlan, slice_len) == 8);
    assert!(offset_of!(MatryoshkaPrefetchPlan, projected_distance_mm) == 16);
    assert!(offset_of!(MatryoshkaPrefetchPlan, lookahead_ms) == 20);
    assert!(offset_of!(MatryoshkaPrefetchPlan, recommended_lod) == 24);
    assert!(offset_of!(MatryoshkaPrefetchPlan, requires_nvme_prefetch) == 25);
};

#[inline] const fn min_u64(a: u64, b: u64) -> u64 { if a < b { a } else { b } }

/// Upper bound on hot device VRAM residency budget admitted for `profile`.
#[inline]
pub const fn hw_profile_max_hot_vram_bytes(profile: AnvilHwProfile) -> u64 {
    match profile {
        AnvilHwProfile::H0 => 4 * GIB,
        AnvilHwProfile::H1 => 8 * GIB,
        AnvilHwProfile::H2 => 12 * GIB,
        AnvilHwProfile::H3 => 16 * GIB,
        AnvilHwProfile::H4 => 32 * GIB,
        AnvilHwProfile::H5 => 128 * GIB,
    }
}

/// Upper bound on warm host RAM residency budget admitted for `profile`.
#[inline]
pub const fn hw_profile_max_warm_ram_bytes(profile: AnvilHwProfile) -> u64 {
    match profile {
        AnvilHwProfile::H0 => 8 * GIB,
        AnvilHwProfile::H1 => 16 * GIB,
        AnvilHwProfile::H2 => 32 * GIB,
        AnvilHwProfile::H3 => 64 * GIB,
        AnvilHwProfile::H4 => 128 * GIB,
        AnvilHwProfile::H5 => 512 * GIB,
    }
}

/// Checks non-empty monotonic non-decreasing `LoD 3..0` offsets bounded by `byte_len`.
///
/// Rejects `[0, 0, 0, 0]` and `byte_len == 0`.
#[inline]
pub const fn lod_offsets_valid(lod_offsets: &[u64; 4], byte_len: u64) -> bool {
    byte_len > 0 && lod_offsets[3] > 0 && lod_offsets[0] <= lod_offsets[1]
        && lod_offsets[1] <= lod_offsets[2] && lod_offsets[2] <= lod_offsets[3]
        && lod_offsets[3] <= byte_len
}

/// Pure integer `T-2.5s` (`2_500 ms`) lookahead planner across Matryoshka `LoD 3 -> 0`.
///
/// Validates `current_lod <= 3` and `lod_offsets_valid(lod_offsets, byte_len)`, and returns
/// the contiguous byte range covering all missing tiers `recommended_lod..current_lod`
/// on multi-step jumps (e.g., LoD 3 -> LoD 0 spans `lod_offsets[0]..lod_offsets[3]`).
pub const fn plan_matryoshka_prefetch(
    current_lod: u8,
    distance_mm: u32,
    closing_speed_mm_per_s: u32,
    lod_offsets: &[u64; 4],
    byte_len: u64,
) -> Result<MatryoshkaPrefetchPlan, ResidencyError> {
    if current_lod > 3 { return Err(ResidencyError::InvalidLodTier(current_lod)); }
    if !lod_offsets_valid(lod_offsets, byte_len) { return Err(ResidencyError::InvalidLodOffsets); }
    let travel_mm = (closing_speed_mm_per_s as u64).saturating_mul(MATRYOSHKA_LOOKAHEAD_MS) / 1_000;
    let projected = distance_mm.saturating_sub(min_u64(travel_mm, u32::MAX as u64) as u32);
    let recommended_lod = if projected <= LOD0_THRESHOLD_MM { 0u8 }
        else if projected <= LOD1_THRESHOLD_MM { 1u8 }
        else if projected <= LOD2_THRESHOLD_MM { 2u8 }
        else { 3u8 };
    let (start_offset, slice_len, requires_nvme_prefetch) = if recommended_lod < current_lod {
        let start = lod_offsets[(3 - current_lod) as usize];
        let end = lod_offsets[(3 - recommended_lod) as usize];
        let len = end.saturating_sub(start);
        (start, len, if len > 0 { 1u8 } else { 0u8 })
    } else {
        (0u64, 0u64, 0u8)
    };
    Ok(MatryoshkaPrefetchPlan {
        start_offset, slice_len, projected_distance_mm: projected,
        lookahead_ms: MATRYOSHKA_LOOKAHEAD_MS as u32, recommended_lod,
        requires_nvme_prefetch, _pad: [0; 6],
    })
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct AnvilP64ResidencyScheduler<const MAX_SLOTS: usize = 32> {
    phase: P64ResidencyPhase,
    hw_profile: AnvilHwProfile,
    node_fingerprint: u64,
    hot_vram_budget_bytes: u64,
    warm_ram_budget_bytes: u64,
    cold_nvme_budget_bytes: u64,
    slots: [HostResidencySlot; MAX_SLOTS],
    slot_count: usize,
}

impl<const MAX_SLOTS: usize> AnvilP64ResidencyScheduler<MAX_SLOTS> {
    /// Constructs a residency scheduler clamped to `hw_profile` VRAM/RAM ceilings and, in
    /// [`P64ResidencyPhase::FieldCaptureAndMobile`], to [`FIELD_PHASE_MAX_UNIFIED_BUDGET_BYTES`].
    pub const fn new(
        node_profile: NodeProfile64, phase: P64ResidencyPhase,
        hot_vram_budget_bytes: u64, warm_ram_budget_bytes: u64, cold_nvme_budget_bytes: u64,
    ) -> Self {
        let hw_profile = AnvilHwProfile::from_node_profile(node_profile);
        let prof_vram = hw_profile_max_hot_vram_bytes(hw_profile);
        let prof_ram = hw_profile_max_warm_ram_bytes(hw_profile);
        let (hot_cap, warm_cap) = match phase {
            P64ResidencyPhase::FieldCaptureAndMobile => {
                let h = min_u64(hot_vram_budget_bytes, min_u64(prof_vram, FIELD_PHASE_MAX_UNIFIED_BUDGET_BYTES));
                let rem = FIELD_PHASE_MAX_UNIFIED_BUDGET_BYTES.saturating_sub(h);
                let w = min_u64(warm_ram_budget_bytes, min_u64(prof_ram, rem));
                (h, w)
            }
            _ => (min_u64(hot_vram_budget_bytes, prof_vram), min_u64(warm_ram_budget_bytes, prof_ram)),
        };
        Self {
            phase, hw_profile, node_fingerprint: node_profile.hardware_fingerprint,
            hot_vram_budget_bytes: hot_cap, warm_ram_budget_bytes: warm_cap, cold_nvme_budget_bytes,
            slots: [HostResidencySlot::empty(); MAX_SLOTS], slot_count: 0,
        }
    }

    pub const fn for_field_mobile(node_profile: NodeProfile64, unified_bytes: u64, cold_nvme_bytes: u64) -> Self {
        Self::new(node_profile, P64ResidencyPhase::FieldCaptureAndMobile, unified_bytes, 0, cold_nvme_bytes)
    }

    #[inline] pub const fn phase(&self) -> P64ResidencyPhase { self.phase }
    #[inline] pub const fn hw_profile(&self) -> AnvilHwProfile { self.hw_profile }
    #[inline] pub const fn node_fingerprint(&self) -> u64 { self.node_fingerprint }
    #[inline] pub const fn slot_count(&self) -> usize { self.slot_count }
    #[inline] pub fn slots(&self) -> &[HostResidencySlot] { &self.slots[..self.slot_count] }

    #[inline]
    pub const fn tier_budget(&self, tier: P64MemoryTier) -> u64 {
        match tier {
            P64MemoryTier::ColdNvmeMmap => self.cold_nvme_budget_bytes,
            P64MemoryTier::WarmHostRamMmap => self.warm_ram_budget_bytes,
            P64MemoryTier::HotDeviceVram => self.hot_vram_budget_bytes,
        }
    }

    pub fn used_bytes_in_tier(&self, tier: P64MemoryTier) -> u64 {
        let target = tier.as_u8();
        self.slots[..self.slot_count].iter().filter(|s| s.is_active() && s.tier == target).fold(0u64, |acc, s| acc.saturating_add(s.byte_len))
    }

    /// Returns free bytes in `tier`, matching the exact budget checked by [`Self::mount_slot`].
    pub fn available_bytes_in_tier(&self, tier: P64MemoryTier) -> u64 {
        if self.phase == P64ResidencyPhase::FieldCaptureAndMobile && tier != P64MemoryTier::ColdNvmeMmap {
            let used = self.used_bytes_in_tier(P64MemoryTier::HotDeviceVram)
                .saturating_add(self.used_bytes_in_tier(P64MemoryTier::WarmHostRamMmap));
            let unified = min_u64(self.hot_vram_budget_bytes.saturating_add(self.warm_ram_budget_bytes), FIELD_PHASE_MAX_UNIFIED_BUDGET_BYTES);
            return unified.saturating_sub(used);
        }
        self.tier_budget(tier).saturating_sub(self.used_bytes_in_tier(tier))
    }

    pub fn get_slot(&self, slot_id: u64) -> Option<&HostResidencySlot> {
        self.slots[..self.slot_count].iter().find(|s| s.is_active() && s.slot_id == slot_id)
    }

    pub fn mount_slot(
        &mut self, slot_id: u64, kind: P64SlotKind, desired_tier: P64MemoryTier,
        byte_len: u64, lod_offsets: [u64; 4],
    ) -> Result<P64MemoryTier, ResidencyError> {
        if byte_len == 0 { return Err(ResidencyError::ZeroByteSlot); }
        if !lod_offsets_valid(&lod_offsets, byte_len) { return Err(ResidencyError::InvalidLodOffsets); }
        if self.slot_count >= MAX_SLOTS { return Err(ResidencyError::SlotTableFull); }
        if self.get_slot(slot_id).is_some() { return Err(ResidencyError::DuplicateSlotId); }
        if kind == P64SlotKind::NgramShard && desired_tier != P64MemoryTier::ColdNvmeMmap {
            return Err(ResidencyError::NgramShardMustBeColdNvme);
        }
        match self.phase {
            P64ResidencyPhase::AuthoringAndDeepResearch => {
                if kind == P64SlotKind::AuthoringHostLarge && desired_tier == P64MemoryTier::HotDeviceVram
                    && self.slots[..self.slot_count].iter().any(|s| s.is_active() && s.kind == P64SlotKind::AuthoringHostLarge.as_u8() && s.tier == P64MemoryTier::HotDeviceVram.as_u8())
                {
                    return Err(ResidencyError::MultipleLargeHostsForbidden);
                }
                if kind == P64SlotKind::AdapterStack && byte_len > ADAPTER_STACK_MAX_BYTES {
                    return Err(ResidencyError::AdapterStackCapExceeded);
                }
                if kind == P64SlotKind::BehaviouralMicroModel && byte_len > MICRO_MODEL_MAX_BYTES {
                    return Err(ResidencyError::MicroModelCapExceeded);
                }
            }
            P64ResidencyPhase::Live10dSimulation => {
                if kind == P64SlotKind::AuthoringHostLarge && desired_tier == P64MemoryTier::HotDeviceVram {
                    return Err(ResidencyError::LargeHostForbiddenInLiveSim);
                }
                if kind == P64SlotKind::AdapterStack && byte_len > ADAPTER_STACK_MAX_BYTES {
                    return Err(ResidencyError::AdapterStackCapExceeded);
                }
                if kind == P64SlotKind::BehaviouralMicroModel && byte_len > MICRO_MODEL_MAX_BYTES {
                    return Err(ResidencyError::MicroModelCapExceeded);
                }
            }
            P64ResidencyPhase::FieldCaptureAndMobile => {
                if kind == P64SlotKind::AuthoringHostLarge { return Err(ResidencyError::LargeHostForbiddenInFieldPhase); }
                if matches!(kind, P64SlotKind::AdapterStack | P64SlotKind::BehaviouralMicroModel) && byte_len > FIELD_LEAF_MAX_BYTES {
                    return Err(ResidencyError::FieldLeafCapExceeded);
                }
            }
        }
        let available = self.available_bytes_in_tier(desired_tier);
        if byte_len > available {
            return Err(ResidencyError::BudgetExceeded { tier: desired_tier, required_bytes: byte_len, available_bytes: available });
        }
        self.slots[self.slot_count] = HostResidencySlot {
            slot_id, byte_len, lod_offsets, kind: kind.as_u8(), tier: desired_tier.as_u8(),
            current_lod: 3, target_lod: 3, flags: SLOT_FLAG_ACTIVE,
            last_phase: self.phase.as_u8(), _pad: [0; 2], _reserved: 0,
        };
        self.slot_count += 1;
        Ok(desired_tier)
    }

    /// Removes an active slot and compacts the table so `MAX_SLOTS` never wedges permanently.
    pub fn unmount_slot(&mut self, slot_id: u64) -> Result<HostResidencySlot, ResidencyError> {
        let Some(idx) = self.slots[..self.slot_count].iter().position(|s| s.is_active() && s.slot_id == slot_id) else {
            return Err(ResidencyError::SlotNotFound(slot_id));
        };
        let removed = self.slots[idx];
        let last = self.slot_count - 1;
        if idx != last { self.slots[idx] = self.slots[last]; }
        self.slots[last] = HostResidencySlot::empty();
        self.slot_count = last;
        Ok(removed)
    }

    /// Demotes an active slot to a colder (or equal) memory tier if destination budget permits.
    pub fn evict_slot(&mut self, slot_id: u64, dest_tier: P64MemoryTier) -> Result<P64MemoryTier, ResidencyError> {
        let Some(idx) = self.slots[..self.slot_count].iter().position(|s| s.is_active() && s.slot_id == slot_id) else {
            return Err(ResidencyError::SlotNotFound(slot_id));
        };
        let cur_tier = P64MemoryTier::from_u8(self.slots[idx].tier).unwrap_or(P64MemoryTier::ColdNvmeMmap);
        if dest_tier == cur_tier { return Ok(dest_tier); }
        if dest_tier.as_u8() > cur_tier.as_u8() {
            return Err(ResidencyError::InvalidTierMove { from: cur_tier, to: dest_tier });
        }
        if self.slots[idx].kind == P64SlotKind::NgramShard.as_u8() && dest_tier != P64MemoryTier::ColdNvmeMmap {
            return Err(ResidencyError::NgramShardMustBeColdNvme);
        }
        let byte_len = self.slots[idx].byte_len;
        let same_unified = self.phase == P64ResidencyPhase::FieldCaptureAndMobile
            && cur_tier != P64MemoryTier::ColdNvmeMmap && dest_tier != P64MemoryTier::ColdNvmeMmap;
        if !same_unified {
            let available = self.available_bytes_in_tier(dest_tier);
            if byte_len > available {
                return Err(ResidencyError::BudgetExceeded { tier: dest_tier, required_bytes: byte_len, available_bytes: available });
            }
        }
        let slot = &mut self.slots[idx];
        slot.tier = dest_tier.as_u8();
        slot.last_phase = self.phase.as_u8();
        if dest_tier == P64MemoryTier::WarmHostRamMmap { slot.flags |= SLOT_FLAG_WARM_RETAINABLE; }
        else { slot.flags &= !SLOT_FLAG_WARM_RETAINABLE; }
        Ok(dest_tier)
    }

    /// Atomically evicts `AuthoringHostLarge` slots from Hot VRAM into Warm RAM or Cold NVMe.
    pub fn transition_to_live_simulation(&mut self, retain_warm_ram: bool) -> Result<usize, ResidencyError> {
        if self.phase != P64ResidencyPhase::AuthoringAndDeepResearch {
            return Err(ResidencyError::InvalidPhaseTransition { from: self.phase, to: P64ResidencyPhase::Live10dSimulation });
        }
        let dest = if retain_warm_ram { P64MemoryTier::WarmHostRamMmap } else { P64MemoryTier::ColdNvmeMmap };
        let large_u8 = P64SlotKind::AuthoringHostLarge.as_u8();
        let hot_u8 = P64MemoryTier::HotDeviceVram.as_u8();
        let evict_bytes = self.slots[..self.slot_count].iter()
            .filter(|s| s.is_active() && s.kind == large_u8 && s.tier == hot_u8)
            .fold(0u64, |acc, s| acc.saturating_add(s.byte_len));
        let available = self.available_bytes_in_tier(dest);
        if evict_bytes > available {
            return Err(ResidencyError::BudgetExceeded { tier: dest, required_bytes: evict_bytes, available_bytes: available });
        }
        let mut evicted = 0usize;
        for slot in &mut self.slots[..self.slot_count] {
            if slot.is_active() && slot.kind == large_u8 && slot.tier == hot_u8 {
                slot.tier = dest.as_u8();
                slot.last_phase = P64ResidencyPhase::Live10dSimulation.as_u8();
                if retain_warm_ram { slot.flags |= SLOT_FLAG_WARM_RETAINABLE; } else { slot.flags &= !SLOT_FLAG_WARM_RETAINABLE; }
                evicted += 1;
            }
        }
        self.phase = P64ResidencyPhase::Live10dSimulation;
        Ok(evicted)
    }

    /// Transitions from Authoring or Live10dSimulation into `FieldCaptureAndMobile`, atomically
    /// demoting large hosts and oversized leaf models to Cold NVMe.
    pub fn transition_to_field_mobile(&mut self, unified_budget_bytes: u64) -> Result<usize, ResidencyError> {
        if self.phase == P64ResidencyPhase::FieldCaptureAndMobile {
            return Err(ResidencyError::InvalidPhaseTransition { from: self.phase, to: P64ResidencyPhase::FieldCaptureAndMobile });
        }
        let capped = min_u64(unified_budget_bytes, min_u64(FIELD_PHASE_MAX_UNIFIED_BUDGET_BYTES, hw_profile_max_hot_vram_bytes(self.hw_profile)));
        let cold_u8 = P64MemoryTier::ColdNvmeMmap.as_u8();
        let (mut demote_bytes, mut retained) = (0u64, 0u64);
        for slot in &self.slots[..self.slot_count] {
            if !slot.is_active() || slot.tier == cold_u8 { continue; }
            if slot_must_evict_for_field(slot) { demote_bytes = demote_bytes.saturating_add(slot.byte_len); } else { retained = retained.saturating_add(slot.byte_len); }
        }
        let cold_avail = self.cold_nvme_budget_bytes.saturating_sub(self.used_bytes_in_tier(P64MemoryTier::ColdNvmeMmap));
        if demote_bytes > cold_avail { return Err(ResidencyError::BudgetExceeded { tier: P64MemoryTier::ColdNvmeMmap, required_bytes: demote_bytes, available_bytes: cold_avail }); }
        if retained > capped { return Err(ResidencyError::BudgetExceeded { tier: P64MemoryTier::HotDeviceVram, required_bytes: retained, available_bytes: capped }); }
        let mut demoted = 0usize;
        for slot in &mut self.slots[..self.slot_count] {
            if slot.is_active() && slot.tier != cold_u8 && slot_must_evict_for_field(slot) {
                slot.tier = cold_u8; slot.flags &= !SLOT_FLAG_WARM_RETAINABLE;
                slot.last_phase = P64ResidencyPhase::FieldCaptureAndMobile.as_u8(); demoted += 1;
            }
        }
        self.hot_vram_budget_bytes = capped; self.warm_ram_budget_bytes = 0; self.phase = P64ResidencyPhase::FieldCaptureAndMobile;
        Ok(demoted)
    }

    /// Transitions back to `AuthoringAndDeepResearch` with budgets clamped to `hw_profile` ceilings.
    pub fn transition_to_authoring(&mut self, hot_vram_budget_bytes: u64, warm_ram_budget_bytes: u64) -> Result<(), ResidencyError> {
        if self.phase == P64ResidencyPhase::AuthoringAndDeepResearch {
            return Err(ResidencyError::InvalidPhaseTransition { from: self.phase, to: P64ResidencyPhase::AuthoringAndDeepResearch });
        }
        let hot_cap = min_u64(hot_vram_budget_bytes, hw_profile_max_hot_vram_bytes(self.hw_profile));
        let warm_cap = min_u64(warm_ram_budget_bytes, hw_profile_max_warm_ram_bytes(self.hw_profile));
        let hot_used = self.used_bytes_in_tier(P64MemoryTier::HotDeviceVram);
        let warm_used = self.used_bytes_in_tier(P64MemoryTier::WarmHostRamMmap);
        if hot_used > hot_cap { return Err(ResidencyError::BudgetExceeded { tier: P64MemoryTier::HotDeviceVram, required_bytes: hot_used, available_bytes: hot_cap }); }
        if warm_used > warm_cap { return Err(ResidencyError::BudgetExceeded { tier: P64MemoryTier::WarmHostRamMmap, required_bytes: warm_used, available_bytes: warm_cap }); }
        self.hot_vram_budget_bytes = hot_cap; self.warm_ram_budget_bytes = warm_cap; self.phase = P64ResidencyPhase::AuthoringAndDeepResearch;
        Ok(())
    }

    #[inline]
    pub const fn plan_matryoshka_prefetch(current_lod: u8, distance_mm: u32, closing_speed_mm_per_s: u32, lod_offsets: &[u64; 4], byte_len: u64) -> Result<MatryoshkaPrefetchPlan, ResidencyError> {
        plan_matryoshka_prefetch(current_lod, distance_mm, closing_speed_mm_per_s, lod_offsets, byte_len)
    }
}

#[inline]
const fn slot_must_evict_for_field(slot: &HostResidencySlot) -> bool {
    let is_large = slot.kind == P64SlotKind::AuthoringHostLarge.as_u8();
    let is_leaf = slot.kind == P64SlotKind::AdapterStack.as_u8() || slot.kind == P64SlotKind::BehaviouralMicroModel.as_u8();
    is_large || (is_leaf && slot.byte_len > FIELD_LEAF_MAX_BYTES)
}

#[cfg(test)]
#[path = "p64_residency_tests.rs"]
mod tests;
