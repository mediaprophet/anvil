// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0 during active development, transitioning to finite-recoupment commercial licensing (https://github.com/mediaprophet/license — free for natural persons; preserving moral and material interests under UDHR Art. 27(2) and ICESCR Art. 15(1)(c)).

//! Deterministic P64 multi-tier residency scheduler coupled to [`NodeProfile64`] and [`AnvilHwProfile`].

#![forbid(unsafe_code)]

use crate::hw_profile::AnvilHwProfile;
use crate::node_profile::NodeProfile64;

pub const MIB: u64 = 1024 * 1024;
pub const GIB: u64 = 1024 * MIB;
pub const MATRYOSHKA_LOOKAHEAD_MS: u64 = 2_500;
pub const FIELD_PHASE_DEFAULT_UNIFIED_BUDGET_BYTES: u64 = 6 * GIB;
pub const FIELD_PHASE_MAX_UNIFIED_BUDGET_BYTES: u64 = 8 * GIB;
pub const FIELD_LEAF_MAX_BYTES: u64 = 20 * MIB;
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
    SlotTableFull, DuplicateSlotId, MultipleLargeHostsForbidden,
    LargeHostForbiddenInLiveSim, LargeHostForbiddenInFieldPhase,
    NgramShardMustBeColdNvme, FieldLeafCapExceeded, MicroModelCapExceeded,
    ZeroByteSlot, InvalidLodOffsets,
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
    assert!(core::mem::size_of::<HostResidencySlot>() == 64);
    assert!(core::mem::align_of::<HostResidencySlot>() == 8);
    assert!(core::mem::offset_of!(HostResidencySlot, slot_id) == 0);
    assert!(core::mem::offset_of!(HostResidencySlot, byte_len) == 8);
    assert!(core::mem::offset_of!(HostResidencySlot, lod_offsets) == 16);
    assert!(core::mem::offset_of!(HostResidencySlot, kind) == 48);
    assert!(core::mem::offset_of!(HostResidencySlot, tier) == 49);
    assert!(core::mem::offset_of!(HostResidencySlot, current_lod) == 50);
    assert!(core::mem::offset_of!(HostResidencySlot, target_lod) == 51);
    assert!(core::mem::offset_of!(HostResidencySlot, flags) == 52);
    assert!(core::mem::offset_of!(HostResidencySlot, last_phase) == 53);
    assert!(core::mem::offset_of!(HostResidencySlot, _reserved) == 56);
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
    assert!(core::mem::size_of::<MatryoshkaPrefetchPlan>() == 32);
    assert!(core::mem::align_of::<MatryoshkaPrefetchPlan>() == 8);
    assert!(core::mem::offset_of!(MatryoshkaPrefetchPlan, start_offset) == 0);
    assert!(core::mem::offset_of!(MatryoshkaPrefetchPlan, slice_len) == 8);
    assert!(core::mem::offset_of!(MatryoshkaPrefetchPlan, projected_distance_mm) == 16);
    assert!(core::mem::offset_of!(MatryoshkaPrefetchPlan, lookahead_ms) == 20);
    assert!(core::mem::offset_of!(MatryoshkaPrefetchPlan, recommended_lod) == 24);
    assert!(core::mem::offset_of!(MatryoshkaPrefetchPlan, requires_nvme_prefetch) == 25);
};

#[inline] const fn min_u64(a: u64, b: u64) -> u64 { if a < b { a } else { b } }

/// Checks monotonic non-decreasing `LoD 3..0` offsets bounded by `byte_len`.
#[inline]
pub const fn lod_offsets_valid(lod_offsets: &[u64; 4], byte_len: u64) -> bool {
    lod_offsets[0] <= lod_offsets[1] && lod_offsets[1] <= lod_offsets[2]
        && lod_offsets[2] <= lod_offsets[3] && lod_offsets[3] <= byte_len
}

/// Pure integer `T-2.5s` (`2_500 ms`) lookahead planner across Matryoshka `LoD 3 -> 0`.
pub const fn plan_matryoshka_prefetch(
    distance_mm: u32,
    closing_speed_mm_per_s: u32,
    lod_offsets: &[u64; 4],
) -> MatryoshkaPrefetchPlan {
    let travel_mm = (closing_speed_mm_per_s as u64).saturating_mul(MATRYOSHKA_LOOKAHEAD_MS) / 1_000;
    let projected = distance_mm.saturating_sub(min_u64(travel_mm, u32::MAX as u64) as u32);
    let (recommended_lod, start_offset, end_offset) = if projected <= LOD0_THRESHOLD_MM {
        (0u8, lod_offsets[2], lod_offsets[3])
    } else if projected <= LOD1_THRESHOLD_MM {
        (1u8, lod_offsets[1], lod_offsets[2])
    } else if projected <= LOD2_THRESHOLD_MM {
        (2u8, lod_offsets[0], lod_offsets[1])
    } else {
        (3u8, 0u64, lod_offsets[0])
    };
    let slice_len = end_offset.saturating_sub(start_offset);
    let requires_nvme_prefetch = if recommended_lod < 3 && slice_len > 0 { 1 } else { 0 };
    MatryoshkaPrefetchPlan {
        start_offset, slice_len, projected_distance_mm: projected,
        lookahead_ms: MATRYOSHKA_LOOKAHEAD_MS as u32, recommended_lod,
        requires_nvme_prefetch, _pad: [0; 6],
    }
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
    pub const fn new(
        node_profile: NodeProfile64, phase: P64ResidencyPhase,
        hot_vram_budget_bytes: u64, warm_ram_budget_bytes: u64, cold_nvme_budget_bytes: u64,
    ) -> Self {
        let empty = HostResidencySlot::empty();
        Self {
            phase, hw_profile: AnvilHwProfile::from_node_profile(node_profile),
            node_fingerprint: node_profile.hardware_fingerprint,
            hot_vram_budget_bytes, warm_ram_budget_bytes, cold_nvme_budget_bytes,
            slots: [empty; MAX_SLOTS], slot_count: 0,
        }
    }

    pub const fn for_field_mobile(node_profile: NodeProfile64, unified_bytes: u64, cold_nvme_bytes: u64) -> Self {
        Self::new(node_profile, P64ResidencyPhase::FieldCaptureAndMobile, min_u64(unified_bytes, FIELD_PHASE_MAX_UNIFIED_BUDGET_BYTES), 0, cold_nvme_bytes)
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

    pub fn available_bytes_in_tier(&self, tier: P64MemoryTier) -> u64 {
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
                if kind == P64SlotKind::BehaviouralMicroModel && byte_len > MICRO_MODEL_MAX_BYTES {
                    return Err(ResidencyError::MicroModelCapExceeded);
                }
            }
            P64ResidencyPhase::Live10dSimulation => {
                if kind == P64SlotKind::AuthoringHostLarge && desired_tier == P64MemoryTier::HotDeviceVram {
                    return Err(ResidencyError::LargeHostForbiddenInLiveSim);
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
        let (used, budget) = if self.phase == P64ResidencyPhase::FieldCaptureAndMobile && desired_tier != P64MemoryTier::ColdNvmeMmap {
            let u = self.used_bytes_in_tier(P64MemoryTier::HotDeviceVram).saturating_add(self.used_bytes_in_tier(P64MemoryTier::WarmHostRamMmap));
            let b = min_u64(self.hot_vram_budget_bytes.saturating_add(self.warm_ram_budget_bytes), FIELD_PHASE_MAX_UNIFIED_BUDGET_BYTES);
            (u, b)
        } else {
            (self.used_bytes_in_tier(desired_tier), self.tier_budget(desired_tier))
        };
        let available = budget.saturating_sub(used);
        if byte_len > available {
            return Err(ResidencyError::BudgetExceeded { tier: desired_tier, required_bytes: byte_len, available_bytes: available });
        }
        let lod = if lod_offsets[3] > 0 { 3 } else { 0 };
        self.slots[self.slot_count] = HostResidencySlot {
            slot_id, byte_len, lod_offsets, kind: kind.as_u8(), tier: desired_tier.as_u8(),
            current_lod: lod, target_lod: lod, flags: SLOT_FLAG_ACTIVE,
            last_phase: self.phase.as_u8(), _pad: [0; 2], _reserved: 0,
        };
        self.slot_count += 1;
        Ok(desired_tier)
    }

    /// Atomically evicts `AuthoringHostLarge` slots from Hot VRAM into Warm RAM or Cold NVMe.
    pub fn transition_to_live_simulation(&mut self, retain_warm_ram: bool) -> Result<usize, ResidencyError> {
        if self.phase != P64ResidencyPhase::AuthoringAndDeepResearch {
            return Err(ResidencyError::InvalidPhaseTransition {
                from: self.phase,
                to: P64ResidencyPhase::Live10dSimulation,
            });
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

    #[inline]
    pub const fn plan_matryoshka_prefetch(distance_mm: u32, closing_speed_mm_per_s: u32, lod_offsets: &[u64; 4]) -> MatryoshkaPrefetchPlan {
        plan_matryoshka_prefetch(distance_mm, closing_speed_mm_per_s, lod_offsets)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phase1_rejects_dual_large_hosts_and_keeps_ngram_cold() {
        let mut s: AnvilP64ResidencyScheduler<8> = AnvilP64ResidencyScheduler::new(NodeProfile64::empty(), P64ResidencyPhase::AuthoringAndDeepResearch, 64 * GIB, 32 * GIB, 128 * GIB);
        assert_eq!(s.mount_slot(1, P64SlotKind::AuthoringHostLarge, P64MemoryTier::HotDeviceVram, 20 * GIB, [0; 4]), Ok(P64MemoryTier::HotDeviceVram));
        assert_eq!(s.mount_slot(2, P64SlotKind::AuthoringHostLarge, P64MemoryTier::HotDeviceVram, 16 * GIB, [0; 4]), Err(ResidencyError::MultipleLargeHostsForbidden));
        assert_eq!(s.mount_slot(3, P64SlotKind::NgramShard, P64MemoryTier::HotDeviceVram, 12 * GIB, [0; 4]), Err(ResidencyError::NgramShardMustBeColdNvme));
        assert_eq!(s.mount_slot(3, P64SlotKind::NgramShard, P64MemoryTier::ColdNvmeMmap, 12 * GIB, [0; 4]), Ok(P64MemoryTier::ColdNvmeMmap));
        assert_eq!(s.mount_slot(4, P64SlotKind::AdapterStack, P64MemoryTier::HotDeviceVram, 128 * MIB, [0; 4]), Ok(P64MemoryTier::HotDeviceVram));
    }

    #[test]
    fn phase2_evicts_large_host_with_and_without_warm_ram() {
        let mut warm: AnvilP64ResidencyScheduler<8> = AnvilP64ResidencyScheduler::new(NodeProfile64::empty(), P64ResidencyPhase::AuthoringAndDeepResearch, 24 * GIB, 24 * GIB, 64 * GIB);
        warm.mount_slot(1, P64SlotKind::AuthoringHostLarge, P64MemoryTier::HotDeviceVram, 20 * GIB, [0; 4]).unwrap();
        assert_eq!(warm.transition_to_live_simulation(true), Ok(1));
        assert_eq!(warm.get_slot(1).unwrap().memory_tier(), Some(P64MemoryTier::WarmHostRamMmap));
        assert_eq!(warm.used_bytes_in_tier(P64MemoryTier::HotDeviceVram), 0);
        assert_eq!(warm.mount_slot(2, P64SlotKind::BehaviouralMicroModel, P64MemoryTier::HotDeviceVram, 64 * MIB, [4 * MIB, 16 * MIB, 32 * MIB, 64 * MIB]), Ok(P64MemoryTier::HotDeviceVram));
        assert_eq!(warm.mount_slot(3, P64SlotKind::AuthoringHostLarge, P64MemoryTier::HotDeviceVram, 16 * GIB, [0; 4]), Err(ResidencyError::LargeHostForbiddenInLiveSim));
        let mut cold: AnvilP64ResidencyScheduler<8> = AnvilP64ResidencyScheduler::new(NodeProfile64::empty(), P64ResidencyPhase::AuthoringAndDeepResearch, 24 * GIB, 0, 64 * GIB);
        cold.mount_slot(1, P64SlotKind::AuthoringHostLarge, P64MemoryTier::HotDeviceVram, 20 * GIB, [0; 4]).unwrap();
        assert!(matches!(cold.transition_to_live_simulation(true), Err(ResidencyError::BudgetExceeded { tier: P64MemoryTier::WarmHostRamMmap, .. })));
        assert_eq!(cold.transition_to_live_simulation(false), Ok(1));
        assert_eq!(cold.get_slot(1).unwrap().memory_tier(), Some(P64MemoryTier::ColdNvmeMmap));
    }

    #[test]
    fn matryoshka_prefetch_transitions_at_two_point_five_seconds() {
        let offsets = [4 * MIB, 16 * MIB, 64 * MIB, 128 * MIB];
        let far = plan_matryoshka_prefetch(95_000, 2_000, &offsets);
        assert_eq!((far.recommended_lod, far.projected_distance_mm, far.requires_nvme_prefetch), (3, 90_000, 0));
        let mid = plan_matryoshka_prefetch(85_000, 4_000, &offsets);
        assert_eq!((mid.recommended_lod, mid.start_offset, mid.slice_len, mid.requires_nvme_prefetch), (2, 4 * MIB, 12 * MIB, 1));
        let near = plan_matryoshka_prefetch(35_000, 4_000, &offsets);
        assert_eq!((near.recommended_lod, near.start_offset, near.slice_len, near.requires_nvme_prefetch), (1, 16 * MIB, 48 * MIB, 1));
        let close = plan_matryoshka_prefetch(15_000, 3_000, &offsets);
        assert_eq!((close.recommended_lod, close.start_offset, close.slice_len, close.requires_nvme_prefetch, close.lookahead_ms), (0, 64 * MIB, 64 * MIB, 1, 2_500));
    }

    #[test]
    fn phase3_enforces_field_mobile_caps() {
        let mut s: AnvilP64ResidencyScheduler<8> = AnvilP64ResidencyScheduler::for_field_mobile(NodeProfile64::empty(), FIELD_PHASE_DEFAULT_UNIFIED_BUDGET_BYTES, 32 * GIB);
        assert_eq!(s.mount_slot(1, P64SlotKind::AuthoringHostLarge, P64MemoryTier::HotDeviceVram, 16 * GIB, [0; 4]), Err(ResidencyError::LargeHostForbiddenInFieldPhase));
        assert_eq!(s.mount_slot(2, P64SlotKind::CompactFieldHost, P64MemoryTier::HotDeviceVram, 3 * GIB, [0; 4]), Ok(P64MemoryTier::HotDeviceVram));
        assert_eq!(s.mount_slot(3, P64SlotKind::AdapterStack, P64MemoryTier::HotDeviceVram, 12 * MIB, [0; 4]), Ok(P64MemoryTier::HotDeviceVram));
        assert_eq!(s.mount_slot(4, P64SlotKind::BehaviouralMicroModel, P64MemoryTier::HotDeviceVram, 24 * MIB, [0; 4]), Err(ResidencyError::FieldLeafCapExceeded));
        assert!(matches!(s.mount_slot(5, P64SlotKind::CompactFieldHost, P64MemoryTier::HotDeviceVram, 4 * GIB, [0; 4]), Err(ResidencyError::BudgetExceeded { .. })));
    }

    #[test]
    fn phase1_enforces_micro_model_cap_and_rejects_invalid_transitions() {
        let mut p1: AnvilP64ResidencyScheduler<8> = AnvilP64ResidencyScheduler::new(NodeProfile64::empty(), P64ResidencyPhase::AuthoringAndDeepResearch, 64 * GIB, 32 * GIB, 128 * GIB);
        assert_eq!(p1.mount_slot(1, P64SlotKind::BehaviouralMicroModel, P64MemoryTier::HotDeviceVram, MICRO_MODEL_MAX_BYTES + 1, [0; 4]), Err(ResidencyError::MicroModelCapExceeded));
        assert_eq!(p1.mount_slot(2, P64SlotKind::BehaviouralMicroModel, P64MemoryTier::ColdNvmeMmap, MICRO_MODEL_MAX_BYTES + 1, [0; 4]), Err(ResidencyError::MicroModelCapExceeded));
        assert_eq!(p1.mount_slot(3, P64SlotKind::BehaviouralMicroModel, P64MemoryTier::HotDeviceVram, MICRO_MODEL_MAX_BYTES, [0; 4]), Ok(P64MemoryTier::HotDeviceVram));
        assert_eq!(p1.transition_to_live_simulation(true), Ok(0));
        assert_eq!(p1.transition_to_live_simulation(false), Err(ResidencyError::InvalidPhaseTransition { from: P64ResidencyPhase::Live10dSimulation, to: P64ResidencyPhase::Live10dSimulation }));

        let mut p3: AnvilP64ResidencyScheduler<8> = AnvilP64ResidencyScheduler::for_field_mobile(NodeProfile64::empty(), FIELD_PHASE_DEFAULT_UNIFIED_BUDGET_BYTES, 32 * GIB);
        assert_eq!(p3.transition_to_live_simulation(true), Err(ResidencyError::InvalidPhaseTransition { from: P64ResidencyPhase::FieldCaptureAndMobile, to: P64ResidencyPhase::Live10dSimulation }));
        assert_eq!(p3.transition_to_live_simulation(false), Err(ResidencyError::InvalidPhaseTransition { from: P64ResidencyPhase::FieldCaptureAndMobile, to: P64ResidencyPhase::Live10dSimulation }));
        assert_eq!(p3.phase(), P64ResidencyPhase::FieldCaptureAndMobile);
    }
}
