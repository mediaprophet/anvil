//! Phone-to-Workstation / Colab read-only burst offload contract (`WP-SOTA-20`).
//!
//! Pure `#![no_std]` with optional `alloc` hex helpers so `H0`/`H1` mobile clients,
//! `QDNF` LAN peers, and Colab `A1`/`A2` burst workers enforce identical fail-closed
//! read-only Master immutability and `QECP` (`Ed25519 + ML-DSA-87`) provenance rules.
//!
//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

#[cfg(any(test, feature = "alloc"))]
use alloc::string::String;

use crate::display_rig::matches_any_ascii_ci;
use crate::hmc_streaming::AnvilHardwareTier;

/// Authorized remote or local compute peer for read-only burst rendering and baking.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum BurstOffloadTarget {
    /// Local-network `QDNF` / CAS peer workstation.
    QdnfLanPeer = 0,
    /// Colab Ultra `Profile A1` (`NVIDIA L4` 24 GB VRAM).
    ColabUltraA1 = 1,
    /// Colab Ultra `Profile A2` (`NVIDIA A100`/`H100` 80 GB VRAM).
    ColabUltraA2 = 2,
    /// Directly attached or tethered local desktop workstation.
    LocalWorkstation = 3,
}

impl BurstOffloadTarget {
    pub const fn as_canonical_tag(self) -> &'static str {
        match self {
            Self::QdnfLanPeer => "qdnf-lan-peer",
            Self::ColabUltraA1 => "colab-ultra-a1",
            Self::ColabUltraA2 => "colab-ultra-a2",
            Self::LocalWorkstation => "local-workstation",
        }
    }

    pub fn parse_tag(raw: &str) -> Result<Self, BurstOffloadError> {
        let s = raw.trim();
        if matches_any_ascii_ci(s, &["qdnf-lan-peer", "qdnf_lan_peer", "qdnflanpeer"]) {
            Ok(Self::QdnfLanPeer)
        } else if matches_any_ascii_ci(s, &["colab-ultra-a1", "colab_ultra_a1", "colabultraa1"]) {
            Ok(Self::ColabUltraA1)
        } else if matches_any_ascii_ci(s, &["colab-ultra-a2", "colab_ultra_a2", "colabultraa2"]) {
            Ok(Self::ColabUltraA2)
        } else if matches_any_ascii_ci(
            s,
            &["local-workstation", "local_workstation", "localworkstation"],
        ) {
            Ok(Self::LocalWorkstation)
        } else {
            Err(BurstOffloadError::UnknownOffloadTarget)
        }
    }

    /// Highest [`AnvilHardwareTier`] this burst target can supply.
    pub const fn max_supported_tier(self) -> AnvilHardwareTier {
        match self {
            Self::ColabUltraA1 => AnvilHardwareTier::H4,
            Self::ColabUltraA2 => AnvilHardwareTier::H5,
            Self::QdnfLanPeer | Self::LocalWorkstation => AnvilHardwareTier::H6,
        }
    }
}

/// Read-only burst job class dispatched without mutating the source `.hmc` Master.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum BurstJobKind {
    /// Interactive-to-cinema `H4`/`H5` still or proof-frame verification render.
    ProofRenderH4H5 = 0,
    /// High-resolution procedural Material DAG tile cook.
    ProceduralDagBake = 1,
    /// Watertight meshlet cluster DAG & cage bake.
    MeshletCageBake = 2,
    /// Full multi-band spectral EXR reference master render.
    SpectralExrMaster = 3,
}

impl BurstJobKind {
    pub const fn as_canonical_tag(self) -> &'static str {
        match self {
            Self::ProofRenderH4H5 => "proof-render-h4-h5",
            Self::ProceduralDagBake => "procedural-dag-bake",
            Self::MeshletCageBake => "meshlet-cage-bake",
            Self::SpectralExrMaster => "spectral-exr-master",
        }
    }

    pub fn parse_tag(raw: &str) -> Result<Self, BurstOffloadError> {
        let s = raw.trim();
        if matches_any_ascii_ci(
            s,
            &["proof-render-h4-h5", "proof_render_h4_h5", "proofrenderh4h5"],
        ) {
            Ok(Self::ProofRenderH4H5)
        } else if matches_any_ascii_ci(
            s,
            &["procedural-dag-bake", "procedural_dag_bake", "proceduraldagbake"],
        ) {
            Ok(Self::ProceduralDagBake)
        } else if matches_any_ascii_ci(
            s,
            &["meshlet-cage-bake", "meshlet_cage_bake", "meshletcagebake"],
        ) {
            Ok(Self::MeshletCageBake)
        } else if matches_any_ascii_ci(
            s,
            &["spectral-exr-master", "spectral_exr_master", "spectralexrmaster"],
        ) {
            Ok(Self::SpectralExrMaster)
        } else {
            Err(BurstOffloadError::UnknownJobKind)
        }
    }

    /// Minimum hardware tier required to execute this burst job faithfully.
    pub const fn min_target_tier(self) -> AnvilHardwareTier {
        match self {
            Self::ProceduralDagBake | Self::MeshletCageBake => AnvilHardwareTier::H3,
            Self::ProofRenderH4H5 => AnvilHardwareTier::H4,
            Self::SpectralExrMaster => AnvilHardwareTier::H5,
        }
    }
}

/// Fail-closed validation errors for read-only burst offload requests and derived cache receipts.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BurstOffloadError {
    UnknownOffloadTarget,
    UnknownJobKind,
    MasterMutationDisallowed,
    ZeroMasterDigest,
    ZeroDerivedArtifactDigest,
    TargetTierNotHigherThanRequester {
        requester: AnvilHardwareTier,
        target: AnvilHardwareTier,
    },
    TargetTierInsufficientForJob {
        target: AnvilHardwareTier,
        required_min: AnvilHardwareTier,
    },
    TargetTierExceedsTargetCapability {
        target: AnvilHardwareTier,
        max_supported: AnvilHardwareTier,
    },
    ZeroMaxOutputBytes,
    MasterDigestMismatch,
    ReceiptTargetTierMismatch {
        expected: AnvilHardwareTier,
        actual: AnvilHardwareTier,
    },
    MissingQecpSignature,
    InvalidHexDigest,
}

/// Read-only burst offload request dispatched from a lower-tier client (`H0`/`H1`+) to a higher-tier peer.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct BurstOffloadRequest {
    pub requester_tier: AnvilHardwareTier,
    pub target_tier: AnvilHardwareTier,
    pub target: BurstOffloadTarget,
    pub job_kind: BurstJobKind,
    /// Immutable SHA-256 digest of the untouched source `.hmc` Master.
    pub master_sha256: [u8; 32],
    /// Must always be `true`; remote/local burst peers never hold write leases on the Master.
    pub read_only_master: bool,
    /// Hard upper bound (bytes) on returned derived cache parcels.
    pub max_output_bytes: u64,
}

impl BurstOffloadRequest {
    /// Fail-closed validation enforcing read-only Master leases, non-zero SHA-256 digest,
    /// strictly higher `target_tier > requester_tier`, job/target tier compatibility, and positive output budget.
    pub const fn validate(&self) -> Result<(), BurstOffloadError> {
        if !self.read_only_master {
            return Err(BurstOffloadError::MasterMutationDisallowed);
        }
        if is_zero_digest(&self.master_sha256) {
            return Err(BurstOffloadError::ZeroMasterDigest);
        }
        if (self.target_tier as u8) <= (self.requester_tier as u8) {
            return Err(BurstOffloadError::TargetTierNotHigherThanRequester {
                requester: self.requester_tier,
                target: self.target_tier,
            });
        }
        let required_min = self.job_kind.min_target_tier();
        if (self.target_tier as u8) < (required_min as u8) {
            return Err(BurstOffloadError::TargetTierInsufficientForJob {
                target: self.target_tier,
                required_min,
            });
        }
        let max_supported = self.target.max_supported_tier();
        if (self.target_tier as u8) > (max_supported as u8) {
            return Err(BurstOffloadError::TargetTierExceedsTargetCapability {
                target: self.target_tier,
                max_supported,
            });
        }
        if self.max_output_bytes == 0 {
            return Err(BurstOffloadError::ZeroMaxOutputBytes);
        }
        Ok(())
    }

    /// True when a phone/mobile tier (`H0`/`H1`) offloads to an `H4`–`H6` workstation/Colab burst peer.
    pub const fn is_mobile_burst_uplift(&self) -> bool {
        (self.requester_tier as u8) <= (AnvilHardwareTier::H1 as u8)
            && (self.target_tier as u8) >= (AnvilHardwareTier::H4 as u8)
    }
}

/// Cryptographic provenance receipt returned alongside a derived burst cache artifact.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DerivedCacheReceipt {
    /// Untouched source `.hmc` Master SHA-256 digest attested by the burst worker.
    pub source_master_sha256: [u8; 32],
    /// SHA-256 digest of the returned derived cache parcel (preview still, DAG tile, cage, or EXR).
    pub derived_artifact_sha256: [u8; 32],
    /// Whether a verified `QECP` (`Ed25519 + ML-DSA-87`) hybrid provenance signature is attached.
    pub qecp_signature_present: bool,
    /// Hardware tier on which the burst worker executed the job.
    pub target_tier: AnvilHardwareTier,
    /// Attestation that the source `.hmc` Master remained strictly read-only and bit-identical.
    pub read_only_master_preserved: bool,
}

impl DerivedCacheReceipt {
    /// Fail-closed verification binding this receipt to `request`.
    ///
    /// Rejects invalid requests, `read_only_master_preserved == false`, missing `QECP` signature,
    /// zero digests, `source_master_sha256 != request.master_sha256`, or target tier drift.
    pub const fn verify_against_request(
        &self,
        request: &BurstOffloadRequest,
    ) -> Result<(), BurstOffloadError> {
        if let Err(err) = request.validate() {
            return Err(err);
        }
        if !self.read_only_master_preserved {
            return Err(BurstOffloadError::MasterMutationDisallowed);
        }
        if !self.qecp_signature_present {
            return Err(BurstOffloadError::MissingQecpSignature);
        }
        if is_zero_digest(&self.source_master_sha256) {
            return Err(BurstOffloadError::ZeroMasterDigest);
        }
        if !digests_equal_ct(&self.source_master_sha256, &request.master_sha256) {
            return Err(BurstOffloadError::MasterDigestMismatch);
        }
        if is_zero_digest(&self.derived_artifact_sha256) {
            return Err(BurstOffloadError::ZeroDerivedArtifactDigest);
        }
        if (self.target_tier as u8) != (request.target_tier as u8) {
            return Err(BurstOffloadError::ReceiptTargetTierMismatch {
                expected: request.target_tier,
                actual: self.target_tier,
            });
        }
        Ok(())
    }
}

/// Returns `true` iff every byte in `digest` is zero.
pub const fn is_zero_digest(digest: &[u8; 32]) -> bool {
    let mut acc = 0u8;
    let mut i = 0;
    while i < 32 {
        acc |= digest[i];
        i += 1;
    }
    acc == 0
}

/// Constant-time-style full-width byte equality across 32-byte SHA-256 digests.
pub const fn digests_equal_ct(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    let mut i = 0;
    while i < 32 {
        diff |= a[i] ^ b[i];
        i += 1;
    }
    diff == 0
}

/// Format a 32-byte SHA-256 digest as lowercase 64-character hexadecimal (`alloc`).
#[cfg(any(test, feature = "alloc"))]
pub fn format_digest_hex(digest: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &byte in digest {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}

/// Parse a 64-character hexadecimal SHA-256 digest fail-closed (`alloc`).
#[cfg(any(test, feature = "alloc"))]
pub fn parse_digest_hex(hex: &str) -> Result<[u8; 32], BurstOffloadError> {
    let bytes = hex.trim().as_bytes();
    if bytes.len() != 64 {
        return Err(BurstOffloadError::InvalidHexDigest);
    }
    let mut out = [0u8; 32];
    for (idx, chunk) in bytes.chunks_exact(2).enumerate() {
        let hi = hex_nibble(chunk[0]).ok_or(BurstOffloadError::InvalidHexDigest)?;
        let lo = hex_nibble(chunk[1]).ok_or(BurstOffloadError::InvalidHexDigest)?;
        out[idx] = (hi << 4) | lo;
    }
    Ok(out)
}

#[cfg(any(test, feature = "alloc"))]
const fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}
