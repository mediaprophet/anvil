// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0 during active development, transitioning to finite-recoupment commercial licensing (https://github.com/mediaprophet/license — free for natural persons; preserving moral and material interests under UDHR Art. 27(2) and ICESCR Art. 15(1)(c)).

use super::*;
use crate::register::CAP_HW_RAY_TRACING;

fn h5_profile() -> NodeProfile64 {
    let mut p = NodeProfile64::empty();
    p.compute = CAP_HW_RAY_TRACING;
    p
}

fn uniform_offsets(byte_len: u64) -> [u64; 4] {
    [byte_len / 4, byte_len / 2, (byte_len / 4) * 3, byte_len]
}

#[test]
fn hw_profile_bounds_clamp_budgets_and_adapter_caps() {
    let mut h0: AnvilP64ResidencyScheduler<8> = AnvilP64ResidencyScheduler::new(
        NodeProfile64::empty(),
        P64ResidencyPhase::AuthoringAndDeepResearch,
        64 * GIB,
        64 * GIB,
        128 * GIB,
    );
    assert_eq!(h0.hw_profile(), AnvilHwProfile::H0);
    assert_eq!(h0.tier_budget(P64MemoryTier::HotDeviceVram), 4 * GIB);
    assert_eq!(h0.tier_budget(P64MemoryTier::WarmHostRamMmap), 8 * GIB);
    assert!(matches!(
        h0.mount_slot(1, P64SlotKind::AuthoringHostLarge, P64MemoryTier::HotDeviceVram, 20 * GIB, uniform_offsets(20 * GIB)),
        Err(ResidencyError::BudgetExceeded { tier: P64MemoryTier::HotDeviceVram, available_bytes, .. }) if available_bytes == 4 * GIB
    ));
    assert_eq!(
        h0.mount_slot(2, P64SlotKind::AdapterStack, P64MemoryTier::HotDeviceVram, ADAPTER_STACK_MAX_BYTES + 1, uniform_offsets(ADAPTER_STACK_MAX_BYTES + 1)),
        Err(ResidencyError::AdapterStackCapExceeded)
    );
}

#[test]
fn phase1_rejects_dual_large_hosts_zero_offsets_and_keeps_ngram_cold() {
    let mut s: AnvilP64ResidencyScheduler<8> = AnvilP64ResidencyScheduler::new(
        h5_profile(), P64ResidencyPhase::AuthoringAndDeepResearch, 64 * GIB, 32 * GIB, 128 * GIB,
    );
    assert_eq!(
        s.mount_slot(99, P64SlotKind::AdapterStack, P64MemoryTier::HotDeviceVram, 16 * MIB, [0; 4]),
        Err(ResidencyError::InvalidLodOffsets)
    );
    assert!(!lod_offsets_valid(&[0; 4], 16 * MIB));
    assert_eq!(s.mount_slot(1, P64SlotKind::AuthoringHostLarge, P64MemoryTier::HotDeviceVram, 20 * GIB, uniform_offsets(20 * GIB)), Ok(P64MemoryTier::HotDeviceVram));
    assert_eq!(s.mount_slot(2, P64SlotKind::AuthoringHostLarge, P64MemoryTier::HotDeviceVram, 16 * GIB, uniform_offsets(16 * GIB)), Err(ResidencyError::MultipleLargeHostsForbidden));
    assert_eq!(s.mount_slot(3, P64SlotKind::NgramShard, P64MemoryTier::HotDeviceVram, 12 * GIB, uniform_offsets(12 * GIB)), Err(ResidencyError::NgramShardMustBeColdNvme));
    assert_eq!(s.mount_slot(3, P64SlotKind::NgramShard, P64MemoryTier::ColdNvmeMmap, 12 * GIB, uniform_offsets(12 * GIB)), Ok(P64MemoryTier::ColdNvmeMmap));
    assert_eq!(s.mount_slot(4, P64SlotKind::AdapterStack, P64MemoryTier::HotDeviceVram, 128 * MIB, uniform_offsets(128 * MIB)), Ok(P64MemoryTier::HotDeviceVram));
}

#[test]
fn phase2_evicts_large_host_and_enforces_adapter_cap() {
    let mut warm: AnvilP64ResidencyScheduler<8> = AnvilP64ResidencyScheduler::new(
        h5_profile(), P64ResidencyPhase::AuthoringAndDeepResearch, 24 * GIB, 24 * GIB, 64 * GIB,
    );
    warm.mount_slot(1, P64SlotKind::AuthoringHostLarge, P64MemoryTier::HotDeviceVram, 20 * GIB, uniform_offsets(20 * GIB)).unwrap();
    assert_eq!(warm.transition_to_live_simulation(true), Ok(1));
    assert_eq!(warm.get_slot(1).unwrap().memory_tier(), Some(P64MemoryTier::WarmHostRamMmap));
    assert_eq!(warm.used_bytes_in_tier(P64MemoryTier::HotDeviceVram), 0);
    assert_eq!(warm.mount_slot(2, P64SlotKind::BehaviouralMicroModel, P64MemoryTier::HotDeviceVram, 64 * MIB, [4 * MIB, 16 * MIB, 32 * MIB, 64 * MIB]), Ok(P64MemoryTier::HotDeviceVram));
    assert_eq!(warm.mount_slot(3, P64SlotKind::AuthoringHostLarge, P64MemoryTier::HotDeviceVram, 16 * GIB, uniform_offsets(16 * GIB)), Err(ResidencyError::LargeHostForbiddenInLiveSim));
    assert_eq!(warm.mount_slot(4, P64SlotKind::AdapterStack, P64MemoryTier::HotDeviceVram, ADAPTER_STACK_MAX_BYTES + 1, uniform_offsets(ADAPTER_STACK_MAX_BYTES + 1)), Err(ResidencyError::AdapterStackCapExceeded));

    let mut cold: AnvilP64ResidencyScheduler<8> = AnvilP64ResidencyScheduler::new(
        h5_profile(), P64ResidencyPhase::AuthoringAndDeepResearch, 24 * GIB, 0, 64 * GIB,
    );
    cold.mount_slot(1, P64SlotKind::AuthoringHostLarge, P64MemoryTier::HotDeviceVram, 20 * GIB, uniform_offsets(20 * GIB)).unwrap();
    assert!(matches!(cold.transition_to_live_simulation(true), Err(ResidencyError::BudgetExceeded { tier: P64MemoryTier::WarmHostRamMmap, .. })));
    assert_eq!(cold.transition_to_live_simulation(false), Ok(1));
    assert_eq!(cold.get_slot(1).unwrap().memory_tier(), Some(P64MemoryTier::ColdNvmeMmap));
}

#[test]
fn matryoshka_prefetch_validates_and_covers_multi_step_jumps() {
    let offsets = [4 * MIB, 16 * MIB, 64 * MIB, 128 * MIB];
    assert_eq!(plan_matryoshka_prefetch(3, 15_000, 3_000, &[0; 4], 128 * MIB), Err(ResidencyError::InvalidLodOffsets));
    assert_eq!(plan_matryoshka_prefetch(4, 15_000, 3_000, &offsets, 128 * MIB), Err(ResidencyError::InvalidLodTier(4)));
    assert_eq!(plan_matryoshka_prefetch(3, 15_000, 3_000, &offsets, 64 * MIB), Err(ResidencyError::InvalidLodOffsets));

    let far = plan_matryoshka_prefetch(3, 95_000, 2_000, &offsets, 128 * MIB).unwrap();
    assert_eq!((far.recommended_lod, far.projected_distance_mm, far.slice_len, far.requires_nvme_prefetch), (3, 90_000, 0, 0));

    let jump_3_to_0 = plan_matryoshka_prefetch(3, 15_000, 3_000, &offsets, 128 * MIB).unwrap();
    assert_eq!((jump_3_to_0.recommended_lod, jump_3_to_0.start_offset, jump_3_to_0.slice_len, jump_3_to_0.requires_nvme_prefetch), (0, 4 * MIB, 124 * MIB, 1));

    let jump_2_to_0 = plan_matryoshka_prefetch(2, 15_000, 3_000, &offsets, 128 * MIB).unwrap();
    assert_eq!((jump_2_to_0.recommended_lod, jump_2_to_0.start_offset, jump_2_to_0.slice_len, jump_2_to_0.requires_nvme_prefetch), (0, 16 * MIB, 112 * MIB, 1));

    let stay_finer = plan_matryoshka_prefetch(1, 95_000, 0, &offsets, 128 * MIB).unwrap();
    assert_eq!((stay_finer.recommended_lod, stay_finer.slice_len, stay_finer.requires_nvme_prefetch), (3, 0, 0));
}

#[test]
fn phase3_unifies_available_bytes_and_supports_full_lifecycle() {
    let mut s: AnvilP64ResidencyScheduler<2> = AnvilP64ResidencyScheduler::new(
        h5_profile(), P64ResidencyPhase::FieldCaptureAndMobile, 5 * GIB, 5 * GIB, 64 * GIB,
    );
    // Clamped to 8 GiB unified pool (5 GiB hot + 3 GiB warm).
    assert_eq!(s.tier_budget(P64MemoryTier::HotDeviceVram) + s.tier_budget(P64MemoryTier::WarmHostRamMmap), FIELD_PHASE_MAX_UNIFIED_BUDGET_BYTES);
    assert_eq!(s.available_bytes_in_tier(P64MemoryTier::HotDeviceVram), s.available_bytes_in_tier(P64MemoryTier::WarmHostRamMmap));
    assert_eq!(s.mount_slot(1, P64SlotKind::CompactFieldHost, P64MemoryTier::HotDeviceVram, 3 * GIB, uniform_offsets(3 * GIB)), Ok(P64MemoryTier::HotDeviceVram));
    assert_eq!(s.available_bytes_in_tier(P64MemoryTier::WarmHostRamMmap), 5 * GIB);
    assert_eq!(s.mount_slot(2, P64SlotKind::AdapterStack, P64MemoryTier::WarmHostRamMmap, 12 * MIB, uniform_offsets(12 * MIB)), Ok(P64MemoryTier::WarmHostRamMmap));
    assert_eq!(s.mount_slot(3, P64SlotKind::AdapterStack, P64MemoryTier::HotDeviceVram, 4 * MIB, uniform_offsets(4 * MIB)), Err(ResidencyError::SlotTableFull));

    // Evict and unmount prevent table wedging.
    assert_eq!(s.evict_slot(1, P64MemoryTier::WarmHostRamMmap), Ok(P64MemoryTier::WarmHostRamMmap));
    assert_eq!(s.evict_slot(1, P64MemoryTier::HotDeviceVram), Err(ResidencyError::InvalidTierMove { from: P64MemoryTier::WarmHostRamMmap, to: P64MemoryTier::HotDeviceVram }));
    let removed = s.unmount_slot(2).unwrap();
    assert_eq!(removed.slot_id, 2);
    assert_eq!(s.slot_count(), 1);
    assert_eq!(s.unmount_slot(2), Err(ResidencyError::SlotNotFound(2)));
    assert_eq!(s.mount_slot(3, P64SlotKind::AdapterStack, P64MemoryTier::HotDeviceVram, 4 * MIB, uniform_offsets(4 * MIB)), Ok(P64MemoryTier::HotDeviceVram));

    // Transition back to authoring, mount large host + oversized adapter, then transition to field mobile.
    assert_eq!(s.transition_to_authoring(32 * GIB, 32 * GIB), Ok(()));
    s.unmount_slot(1).unwrap();
    s.unmount_slot(3).unwrap();
    s.mount_slot(10, P64SlotKind::AuthoringHostLarge, P64MemoryTier::HotDeviceVram, 16 * GIB, uniform_offsets(16 * GIB)).unwrap();
    s.mount_slot(11, P64SlotKind::AdapterStack, P64MemoryTier::HotDeviceVram, 64 * MIB, uniform_offsets(64 * MIB)).unwrap();
    assert_eq!(s.transition_to_field_mobile(6 * GIB), Ok(2));
    assert_eq!(s.phase(), P64ResidencyPhase::FieldCaptureAndMobile);
    assert_eq!(s.get_slot(10).unwrap().memory_tier(), Some(P64MemoryTier::ColdNvmeMmap));
    assert_eq!(s.get_slot(11).unwrap().memory_tier(), Some(P64MemoryTier::ColdNvmeMmap));
    assert_eq!(s.transition_to_field_mobile(6 * GIB), Err(ResidencyError::InvalidPhaseTransition { from: P64ResidencyPhase::FieldCaptureAndMobile, to: P64ResidencyPhase::FieldCaptureAndMobile }));
}

#[test]
fn enforces_micro_model_field_leaf_caps_and_invalid_live_transitions() {
    let mut p1: AnvilP64ResidencyScheduler<8> = AnvilP64ResidencyScheduler::new(
        h5_profile(), P64ResidencyPhase::AuthoringAndDeepResearch, 64 * GIB, 32 * GIB, 128 * GIB,
    );
    assert_eq!(
        p1.mount_slot(1, P64SlotKind::BehaviouralMicroModel, P64MemoryTier::HotDeviceVram, MICRO_MODEL_MAX_BYTES + 1, uniform_offsets(MICRO_MODEL_MAX_BYTES + 1)),
        Err(ResidencyError::MicroModelCapExceeded)
    );
    assert_eq!(
        p1.mount_slot(2, P64SlotKind::BehaviouralMicroModel, P64MemoryTier::ColdNvmeMmap, MICRO_MODEL_MAX_BYTES + 1, uniform_offsets(MICRO_MODEL_MAX_BYTES + 1)),
        Err(ResidencyError::MicroModelCapExceeded)
    );
    assert_eq!(
        p1.mount_slot(3, P64SlotKind::BehaviouralMicroModel, P64MemoryTier::HotDeviceVram, MICRO_MODEL_MAX_BYTES, uniform_offsets(MICRO_MODEL_MAX_BYTES)),
        Ok(P64MemoryTier::HotDeviceVram)
    );
    assert_eq!(p1.transition_to_live_simulation(true), Ok(0));
    assert_eq!(
        p1.transition_to_live_simulation(false),
        Err(ResidencyError::InvalidPhaseTransition { from: P64ResidencyPhase::Live10dSimulation, to: P64ResidencyPhase::Live10dSimulation })
    );

    let mut p3: AnvilP64ResidencyScheduler<8> = AnvilP64ResidencyScheduler::for_field_mobile(
        NodeProfile64::empty(), FIELD_PHASE_DEFAULT_UNIFIED_BUDGET_BYTES, 32 * GIB,
    );
    assert_eq!(
        p3.mount_slot(1, P64SlotKind::AuthoringHostLarge, P64MemoryTier::HotDeviceVram, 1 * GIB, uniform_offsets(1 * GIB)),
        Err(ResidencyError::LargeHostForbiddenInFieldPhase)
    );
    assert_eq!(
        p3.mount_slot(2, P64SlotKind::BehaviouralMicroModel, P64MemoryTier::HotDeviceVram, FIELD_LEAF_MAX_BYTES + 1, uniform_offsets(FIELD_LEAF_MAX_BYTES + 1)),
        Err(ResidencyError::FieldLeafCapExceeded)
    );
    assert_eq!(
        p3.transition_to_live_simulation(true),
        Err(ResidencyError::InvalidPhaseTransition { from: P64ResidencyPhase::FieldCaptureAndMobile, to: P64ResidencyPhase::Live10dSimulation })
    );
}
