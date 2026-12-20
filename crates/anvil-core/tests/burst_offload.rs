//! Integration tests for `WP-SOTA-20` read-only phone-to-workstation / Colab burst offload contracts.
//!
//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

use anvil_core::{
    digests_equal_ct, is_zero_digest, AnvilHardwareTier, BurstJobKind, BurstOffloadError,
    BurstOffloadRequest, BurstOffloadTarget, DerivedCacheReceipt,
};

const MASTER_DIGEST: [u8; 32] = [0x42; 32];
const DERIVED_DIGEST: [u8; 32] = [0xA5; 32];

fn phone_to_colab_a2_request() -> BurstOffloadRequest {
    BurstOffloadRequest {
        requester_tier: AnvilHardwareTier::H0,
        target_tier: AnvilHardwareTier::H5,
        target: BurstOffloadTarget::ColabUltraA2,
        job_kind: BurstJobKind::SpectralExrMaster,
        master_sha256: MASTER_DIGEST,
        read_only_master: true,
        max_output_bytes: 256 * 1024 * 1024,
    }
}

#[test]
fn burst_targets_and_job_kinds_parse_and_round_trip() {
    for target in [
        BurstOffloadTarget::QdnfLanPeer,
        BurstOffloadTarget::ColabUltraA1,
        BurstOffloadTarget::ColabUltraA2,
        BurstOffloadTarget::LocalWorkstation,
    ] {
        assert_eq!(BurstOffloadTarget::parse_tag(target.as_canonical_tag()), Ok(target));
    }
    assert_eq!(
        BurstOffloadTarget::parse_tag("unknown-cluster"),
        Err(BurstOffloadError::UnknownOffloadTarget)
    );

    for job in [
        BurstJobKind::ProofRenderH4H5,
        BurstJobKind::ProceduralDagBake,
        BurstJobKind::MeshletCageBake,
        BurstJobKind::SpectralExrMaster,
    ] {
        assert_eq!(BurstJobKind::parse_tag(job.as_canonical_tag()), Ok(job));
    }
    assert_eq!(
        BurstJobKind::parse_tag("write-master-in-place"),
        Err(BurstOffloadError::UnknownJobKind)
    );
}

#[test]
fn burst_request_validates_mobile_uplift_and_fails_closed_on_mutations_or_invalid_tiers() {
    let valid = phone_to_colab_a2_request();
    assert!(valid.validate().is_ok());
    assert!(valid.is_mobile_burst_uplift());

    // H1 mobile -> Colab A1 H4 ProofRenderH4H5 is valid.
    let a1_req = BurstOffloadRequest {
        requester_tier: AnvilHardwareTier::H1,
        target_tier: AnvilHardwareTier::H4,
        target: BurstOffloadTarget::ColabUltraA1,
        job_kind: BurstJobKind::ProofRenderH4H5,
        master_sha256: MASTER_DIGEST,
        read_only_master: true,
        max_output_bytes: 64 * 1024 * 1024,
    };
    assert!(a1_req.validate().is_ok());
    assert!(a1_req.is_mobile_burst_uplift());

    // H0 phone -> QDNF LAN peer H3 ProceduralDagBake is valid.
    let lan_req = BurstOffloadRequest {
        requester_tier: AnvilHardwareTier::H0,
        target_tier: AnvilHardwareTier::H3,
        target: BurstOffloadTarget::QdnfLanPeer,
        job_kind: BurstJobKind::ProceduralDagBake,
        master_sha256: MASTER_DIGEST,
        read_only_master: true,
        max_output_bytes: 32 * 1024 * 1024,
    };
    assert!(lan_req.validate().is_ok());

    // read_only_master == false MUST fail closed.
    let mut mutable = valid;
    mutable.read_only_master = false;
    assert_eq!(mutable.validate(), Err(BurstOffloadError::MasterMutationDisallowed));

    // All-zero master SHA-256 MUST fail closed.
    let mut zero_master = valid;
    zero_master.master_sha256 = [0u8; 32];
    assert!(is_zero_digest(&zero_master.master_sha256));
    assert_eq!(zero_master.validate(), Err(BurstOffloadError::ZeroMasterDigest));

    // target_tier <= requester_tier MUST fail closed.
    let mut same_tier = valid;
    same_tier.requester_tier = AnvilHardwareTier::H5;
    same_tier.target_tier = AnvilHardwareTier::H5;
    assert_eq!(
        same_tier.validate(),
        Err(BurstOffloadError::TargetTierNotHigherThanRequester {
            requester: AnvilHardwareTier::H5,
            target: AnvilHardwareTier::H5,
        })
    );

    // Job requiring H5 cannot run on H4 target.
    let mut under_tiered = valid;
    under_tiered.target = BurstOffloadTarget::ColabUltraA1;
    under_tiered.target_tier = AnvilHardwareTier::H4;
    assert_eq!(
        under_tiered.validate(),
        Err(BurstOffloadError::TargetTierInsufficientForJob {
            target: AnvilHardwareTier::H4,
            required_min: AnvilHardwareTier::H5,
        })
    );

    // ColabUltraA1 caps at H4; requesting H5 on A1 fails closed.
    let mut over_cap = valid;
    over_cap.target = BurstOffloadTarget::ColabUltraA1;
    over_cap.target_tier = AnvilHardwareTier::H5;
    assert_eq!(
        over_cap.validate(),
        Err(BurstOffloadError::TargetTierExceedsTargetCapability {
            target: AnvilHardwareTier::H5,
            max_supported: AnvilHardwareTier::H4,
        })
    );

    // Zero output budget fails closed.
    let mut zero_out = valid;
    zero_out.max_output_bytes = 0;
    assert_eq!(zero_out.validate(), Err(BurstOffloadError::ZeroMaxOutputBytes));
}

#[test]
fn derived_cache_receipt_verifies_provenance_and_fails_closed_on_tampering() {
    let req = phone_to_colab_a2_request();
    let valid_receipt = DerivedCacheReceipt {
        source_master_sha256: MASTER_DIGEST,
        derived_artifact_sha256: DERIVED_DIGEST,
        qecp_signature_present: true,
        target_tier: AnvilHardwareTier::H5,
        read_only_master_preserved: true,
    };
    assert!(valid_receipt.verify_against_request(&req).is_ok());
    assert!(digests_equal_ct(&valid_receipt.source_master_sha256, &req.master_sha256));

    // Digest mismatch against untouched source Master MUST fail closed.
    let mut bad_master = valid_receipt;
    bad_master.source_master_sha256[31] ^= 0x01;
    assert_eq!(
        bad_master.verify_against_request(&req),
        Err(BurstOffloadError::MasterDigestMismatch)
    );

    // Zero derived artifact digest MUST fail closed.
    let mut zero_derived = valid_receipt;
    zero_derived.derived_artifact_sha256 = [0u8; 32];
    assert_eq!(
        zero_derived.verify_against_request(&req),
        Err(BurstOffloadError::ZeroDerivedArtifactDigest)
    );

    // Missing QECP signature MUST fail closed.
    let mut unsigned = valid_receipt;
    unsigned.qecp_signature_present = false;
    assert_eq!(
        unsigned.verify_against_request(&req),
        Err(BurstOffloadError::MissingQecpSignature)
    );

    // read_only_master_preserved == false MUST fail closed.
    let mut mutated = valid_receipt;
    mutated.read_only_master_preserved = false;
    assert_eq!(
        mutated.verify_against_request(&req),
        Err(BurstOffloadError::MasterMutationDisallowed)
    );

    // Target tier drift between request and receipt MUST fail closed.
    let mut tier_drift = valid_receipt;
    tier_drift.target_tier = AnvilHardwareTier::H4;
    assert_eq!(
        tier_drift.verify_against_request(&req),
        Err(BurstOffloadError::ReceiptTargetTierMismatch {
            expected: AnvilHardwareTier::H5,
            actual: AnvilHardwareTier::H4,
        })
    );
}

#[cfg(feature = "alloc")]
#[test]
fn hex_digest_helpers_round_trip_and_reject_malformed_hex() {
    use anvil_core::{format_digest_hex, parse_digest_hex};

    let hex = format_digest_hex(&MASTER_DIGEST);
    assert_eq!(hex.len(), 64);
    assert_eq!(parse_digest_hex(&hex), Ok(MASTER_DIGEST));
    assert_eq!(parse_digest_hex("deadbeef"), Err(BurstOffloadError::InvalidHexDigest));
    let mut bad_char = hex.clone();
    bad_char.pop();
    bad_char.push('z');
    assert_eq!(parse_digest_hex(&bad_char), Err(BurstOffloadError::InvalidHexDigest));
}
