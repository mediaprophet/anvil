//! Mandatory `M0`–`M3` `CommonsMaturityTier` fail-closed admission gate and full-spectrum
//! non-clamped `WavebandDomain` validation aligned with `qhmc:OntologicalIndex` (v1.9 / v1.3).
//!
//! Pure `#![no_std]` with zero external dependencies.
//!
//! Copyright (c) 2026 Timothy Charles Holborn. CC BY-NC-ND 4.0.

/// Mandatory Commons Maturity Tier (`M0`–`M3`) matching frozen CBOR-LD field `"maturity_tier"`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CommonsMaturityTier {
    /// `"M0"`: Provisional sketch seeded by an automated agent.
    M0AgentSeededProvisionalSketch = 0,
    /// `"M1"`: Structurally and cohort-parameterized Characterized Form.
    M1StructurallyAndCohortParameterized = 1,
    /// `"M2"`: Physics- and phenomenon-coupled model (requires non-agent attestation and non-HEX spectra).
    M2PhysicsAndPhenomenonCoupled = 2,
    /// `"M3"`: Specialist- and community-attested reference benchmark.
    M3SpecialistAndCommunityAttestedBenchmark = 3,
}

impl CommonsMaturityTier {
    pub const fn as_canonical_tag(self) -> &'static str {
        match self {
            Self::M0AgentSeededProvisionalSketch => "M0",
            Self::M1StructurallyAndCohortParameterized => "M1",
            Self::M2PhysicsAndPhenomenonCoupled => "M2",
            Self::M3SpecialistAndCommunityAttestedBenchmark => "M3",
        }
    }

    pub fn from_canonical_tag(tag: &str) -> Option<Self> {
        match tag {
            "M0" => Some(Self::M0AgentSeededProvisionalSketch),
            "M1" => Some(Self::M1StructurallyAndCohortParameterized),
            "M2" => Some(Self::M2PhysicsAndPhenomenonCoupled),
            "M3" => Some(Self::M3SpecialistAndCommunityAttestedBenchmark),
            _ => None,
        }
    }
}

/// Admission claim evaluated fail-closed by [`validate_maturity_claim`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct MaturityGateClaim {
    pub tier: CommonsMaturityTier,
    pub attested_solely_by_probabilistic_agent: bool,
    pub uses_legacy_hex_color_fallback: bool,
}

/// Fail-closed violations rejecting invalid `M2`/`M3` maturity claims.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MaturityGateError {
    ProbabilisticAgentOnlyDisallowed { tier: CommonsMaturityTier },
    LegacyHexColorFallbackDisallowed { tier: CommonsMaturityTier },
}

/// Fail-closed `M0`–`M3` admission gate aligned with `qprod:HumanAttestationAndMaturityShape`.
/// Rejects `tier >= M2` whenever attested solely by a probabilistic agent OR backed by
/// legacy HEX color fallback instead of calibrated waveband spectra.
pub const fn validate_maturity_claim(claim: &MaturityGateClaim) -> Result<(), MaturityGateError> {
    if (claim.tier as u8) >= (CommonsMaturityTier::M2PhysicsAndPhenomenonCoupled as u8) {
        if claim.attested_solely_by_probabilistic_agent {
            return Err(MaturityGateError::ProbabilisticAgentOnlyDisallowed { tier: claim.tier });
        }
        if claim.uses_legacy_hex_color_fallback {
            return Err(MaturityGateError::LegacyHexColorFallbackDisallowed { tier: claim.tier });
        }
    }
    Ok(())
}

/// Full-spectrum wave domain matching frozen CBOR-LD field `"wave_domain"`.
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum WavebandDomain {
    /// Electromagnetic radiation across arbitrary Hz intervals (RF, LWIR, NIR, visible, UV, X-ray).
    ElectromagneticEmf = 0,
    /// Mechanical / acoustic wave propagation across arbitrary Hz intervals (seismic, infrasound, audible, ultrasound).
    MechanicalAcousticQac = 1,
}

impl WavebandDomain {
    pub const fn as_canonical_tag(self) -> &'static str {
        match self {
            Self::ElectromagneticEmf => "electromagnetic-emf",
            Self::MechanicalAcousticQac => "mechanical-acoustic-qac",
        }
    }

    pub fn from_canonical_tag(tag: &str) -> Option<Self> {
        match tag {
            "electromagnetic-emf" => Some(Self::ElectromagneticEmf),
            "mechanical-acoustic-qac" => Some(Self::MechanicalAcousticQac),
            _ => None,
        }
    }
}

/// Non-clamped arbitrary frequency-interval descriptor (`[min_freq_hz, max_freq_hz]`).
/// Explicitly admits UV, LWIR, RF, infrasound, seismic, and ultrasound outside human ranges.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct WavebandRangeDescriptor {
    pub domain: WavebandDomain,
    pub min_freq_hz: f64,
    pub max_freq_hz: f64,
}

impl WavebandRangeDescriptor {
    pub const fn new(domain: WavebandDomain, min_freq_hz: f64, max_freq_hz: f64) -> Self {
        Self {
            domain,
            min_freq_hz,
            max_freq_hz,
        }
    }
}

/// Fail-closed validation errors for [`WavebandRangeDescriptor`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum WavebandRangeError {
    NonFiniteFrequency,
    NegativeFrequency,
    InvertedInterval,
}

/// Validate an arbitrary non-clamped physical waveband interval (`0.0 <= min <= max`, finite).
pub fn validate_waveband_range(desc: &WavebandRangeDescriptor) -> Result<(), WavebandRangeError> {
    if !desc.min_freq_hz.is_finite() || !desc.max_freq_hz.is_finite() {
        return Err(WavebandRangeError::NonFiniteFrequency);
    }
    if desc.min_freq_hz < 0.0 || desc.max_freq_hz < 0.0 {
        return Err(WavebandRangeError::NegativeFrequency);
    }
    if desc.max_freq_hz < desc.min_freq_hz {
        return Err(WavebandRangeError::InvertedInterval);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hmc_streaming::{
        filter_range_chunks, select_streaming_tier_for_distance, AnvilHardwareTier,
        AnvilHmcTierBudget, HmcChunkSliceRequest, HmcStreamingError, HmcStreamingTier,
        MeronymyScaleBand, HMC_PAGE_ALIGN_4096,
    };
    use crate::node_profile::{NodeProfile64, PROFILE_PCI_IS_GPU};
    use crate::register::{CAP_HW_RAY_TRACING, CAP_VK_COOP_MATRIX};

    #[test]
    fn maturity_gate_fails_closed_for_m2_m3_and_admits_valid_claims() {
        for (tier, tag) in [
            (CommonsMaturityTier::M0AgentSeededProvisionalSketch, "M0"),
            (CommonsMaturityTier::M1StructurallyAndCohortParameterized, "M1"),
            (CommonsMaturityTier::M2PhysicsAndPhenomenonCoupled, "M2"),
            (CommonsMaturityTier::M3SpecialistAndCommunityAttestedBenchmark, "M3"),
        ] {
            assert_eq!(tier.as_canonical_tag(), tag);
            assert_eq!(CommonsMaturityTier::from_canonical_tag(tag), Some(tier));
        }
        assert_eq!(CommonsMaturityTier::from_canonical_tag("M4"), None);

        // M0 and M1 permit provisional agent seeding and temporary fallback.
        for tier in [
            CommonsMaturityTier::M0AgentSeededProvisionalSketch,
            CommonsMaturityTier::M1StructurallyAndCohortParameterized,
        ] {
            assert!(validate_maturity_claim(&MaturityGateClaim {
                tier,
                attested_solely_by_probabilistic_agent: true,
                uses_legacy_hex_color_fallback: true,
            })
            .is_ok());
        }

        // M2 and M3 MUST fail closed on probabilistic-agent-only OR legacy HEX color fallback.
        for tier in [
            CommonsMaturityTier::M2PhysicsAndPhenomenonCoupled,
            CommonsMaturityTier::M3SpecialistAndCommunityAttestedBenchmark,
        ] {
            assert_eq!(
                validate_maturity_claim(&MaturityGateClaim {
                    tier,
                    attested_solely_by_probabilistic_agent: true,
                    uses_legacy_hex_color_fallback: false,
                }),
                Err(MaturityGateError::ProbabilisticAgentOnlyDisallowed { tier })
            );
            assert_eq!(
                validate_maturity_claim(&MaturityGateClaim {
                    tier,
                    attested_solely_by_probabilistic_agent: false,
                    uses_legacy_hex_color_fallback: true,
                }),
                Err(MaturityGateError::LegacyHexColorFallbackDisallowed { tier })
            );
            assert!(validate_maturity_claim(&MaturityGateClaim {
                tier,
                attested_solely_by_probabilistic_agent: false,
                uses_legacy_hex_color_fallback: false,
            })
            .is_ok());
        }
    }

    #[test]
    fn waveband_domain_admits_non_human_full_spectrum_and_rejects_invalid_intervals() {
        assert_eq!(WavebandDomain::ElectromagneticEmf.as_canonical_tag(), "electromagnetic-emf");
        assert_eq!(
            WavebandDomain::MechanicalAcousticQac.as_canonical_tag(),
            "mechanical-acoustic-qac"
        );
        assert_eq!(
            WavebandDomain::from_canonical_tag("electromagnetic-emf"),
            Some(WavebandDomain::ElectromagneticEmf)
        );
        assert_eq!(
            WavebandDomain::from_canonical_tag("mechanical-acoustic-qac"),
            Some(WavebandDomain::MechanicalAcousticQac)
        );
        assert_eq!(WavebandDomain::from_canonical_tag("visible-only"), None);

        // Explicitly admit UV, LWIR, RF, infrasound, seismic, and ultrasound outside human ranges.
        for valid in [
            WavebandRangeDescriptor::new(WavebandDomain::ElectromagneticEmf, 3e3, 3e11),     // RF
            WavebandRangeDescriptor::new(WavebandDomain::ElectromagneticEmf, 2e13, 1e14),    // Thermal LWIR
            WavebandRangeDescriptor::new(WavebandDomain::ElectromagneticEmf, 7.9e14, 3e16),  // UV
            WavebandRangeDescriptor::new(WavebandDomain::MechanicalAcousticQac, 0.001, 20.0), // Seismic / infrasound
            WavebandRangeDescriptor::new(WavebandDomain::MechanicalAcousticQac, 20_000.0, 1e7), // Ultrasound
        ] {
            assert!(validate_waveband_range(&valid).is_ok());
        }

        assert_eq!(
            validate_waveband_range(&WavebandRangeDescriptor::new(
                WavebandDomain::ElectromagneticEmf,
                f64::NAN,
                100.0,
            )),
            Err(WavebandRangeError::NonFiniteFrequency)
        );
        assert_eq!(
            validate_waveband_range(&WavebandRangeDescriptor::new(
                WavebandDomain::MechanicalAcousticQac,
                -1.0,
                50.0,
            )),
            Err(WavebandRangeError::NegativeFrequency)
        );
        assert_eq!(
            validate_waveband_range(&WavebandRangeDescriptor::new(
                WavebandDomain::ElectromagneticEmf,
                500.0,
                100.0,
            )),
            Err(WavebandRangeError::InvertedInterval)
        );
    }

    #[test]
    fn hmc_streaming_budget_enforces_tier_clamp_alignment_and_micro_lens_uplift() {
        let h0 = AnvilHmcTierBudget::for_hardware_tier(AnvilHardwareTier::H0);
        let h3 = AnvilHmcTierBudget::for_hardware_tier(AnvilHardwareTier::H3);
        let h5 = AnvilHmcTierBudget::for_hardware_tier(AnvilHardwareTier::H5);

        // H0 phone never pulls Tier0ReferenceMaster even with Micro Lens active at 0.5 m.
        assert_eq!(
            select_streaming_tier_for_distance(0.5, 1.0, true, &h0),
            HmcStreamingTier::Tier2MidRangeDetail
        );
        assert_eq!(
            select_streaming_tier_for_distance(0.5, 1.0, true, &h3),
            HmcStreamingTier::Tier1HeroNearField
        );
        assert_eq!(
            select_streaming_tier_for_distance(0.5, 1.0, true, &h5),
            HmcStreamingTier::Tier0ReferenceMaster
        );

        // Assistive Micro Lens meronymy scale bands (10^2 m -> 10^-3 m -> 10^-6 m).
        let insect_band = MeronymyScaleBand::new(1e-3, 1e-2);
        let cellular_band = MeronymyScaleBand::new(1e-6, 1e-5);
        assert!(h0.admits_meronymy_band(insect_band));
        assert!(!h0.admits_meronymy_band(cellular_band));
        assert!(h3.admits_meronymy_band(cellular_band));
        assert!(h5.admits_meronymy_band(cellular_band));

        // Header + index budget cap fails closed before reading full parcels.
        assert!(h0.validate_header_index_bytes(64 * 1024).is_ok());
        assert!(matches!(
            h0.validate_header_index_bytes(512 * 1024),
            Err(HmcStreamingError::HeaderIndexBudgetExceeded { .. })
        ));

        // Fail-closed chunk filtering: alignment, tier admission, and resident budget.
        let valid_chunks = [
            HmcChunkSliceRequest::new(HmcStreamingTier::Tier2MidRangeDetail, HMC_PAGE_ALIGN_4096, 8192),
            HmcChunkSliceRequest::new(HmcStreamingTier::Tier3FarFieldProxy, 3 * HMC_PAGE_ALIGN_4096, 4096),
        ];
        let mut out = [HmcChunkSliceRequest::new(HmcStreamingTier::Tier4DistantHorizonProxy, 0, 0); 4];
        let count = filter_range_chunks(&valid_chunks, HmcStreamingTier::Tier2MidRangeDetail, &h0, &mut out)
            .expect("valid aligned Tier2 chunk");
        assert_eq!(count, 1);
        assert_eq!(out[0], valid_chunks[0]);

        // Disallowed Tier0 on H0 fails closed.
        assert!(matches!(
            filter_range_chunks(&valid_chunks, HmcStreamingTier::Tier0ReferenceMaster, &h0, &mut out),
            Err(HmcStreamingError::TierNotAdmittedByBudget { .. })
        ));

        // Unaligned chunk fails closed.
        let unaligned = [HmcChunkSliceRequest::new(HmcStreamingTier::Tier2MidRangeDetail, 4097, 4096)];
        assert_eq!(
            filter_range_chunks(&unaligned, HmcStreamingTier::Tier2MidRangeDetail, &h0, &mut out),
            Err(HmcStreamingError::UnalignedChunkOffset { byte_offset: 4097 })
        );

        // Over-budget chunk fails closed.
        let huge = [HmcChunkSliceRequest::new(
            HmcStreamingTier::Tier2MidRangeDetail,
            HMC_PAGE_ALIGN_4096,
            h0.max_resident_chunk_bytes + 4096,
        )];
        assert!(matches!(
            filter_range_chunks(&huge, HmcStreamingTier::Tier2MidRangeDetail, &h0, &mut out),
            Err(HmcStreamingError::ResidentBudgetExceeded { .. })
        ));

        // NodeProfile64 derivation produces H5 for an 80 GB RT+Coop GPU.
        let mut np = NodeProfile64::empty();
        np.flags = PROFILE_PCI_IS_GPU;
        np.compute = CAP_VK_COOP_MATRIX | CAP_HW_RAY_TRACING;
        let derived = AnvilHmcTierBudget::from_node_profile(np, 81_920);
        assert_eq!(derived.hardware_tier, AnvilHardwareTier::H5);
        assert_eq!(derived.min_admitted_tier, HmcStreamingTier::Tier0ReferenceMaster);
    }
}
