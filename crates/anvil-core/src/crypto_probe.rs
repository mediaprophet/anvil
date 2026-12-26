// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0 during active development, transitioning to finite-recoupment commercial licensing (https://github.com/mediaprophet/license — free for natural persons; preserving moral and material interests under UDHR Art. 27(2) and ICESCR Art. 15(1)(c)).

//! Hardware cryptography, entropy, and isolation probes.
//!
//! These bits are facts for QualiaDB's vault / Sanctuary manager. Anvil does
//! not decide Human Agency policy.

use crate::register::CapabilityRegister;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
use crate::register::{
    CRYPTO_AES_NI, CRYPTO_SHA_NI, CRYPTO_VAES, CRYPTO_VPCLMULQDQ, ENTROPY_RDRAND, ENTROPY_RDSEED,
    ISO_INTEL_CET, ISO_VTX_EPT,
};

/// Crypto / entropy / isolation bitmask triple returned by [`probe_crypto`].
pub type CryptoIsolationBits = CapabilityRegister;

/// PCI-style vendor id for the CPU vendor string, plus CPUID leaf-1 EAX.
/// `(0, 0)` on non-`x86`/`x86_64` targets.
pub fn probe_cpu_vendor_stepping() -> (u16, u32) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        probe_cpu_vendor_stepping_x86()
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        (0, 0)
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[allow(unused_unsafe)]
fn probe_cpu_vendor_stepping_x86() -> (u16, u32) {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::__cpuid_count;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::__cpuid_count;

    // SAFETY: CPUID leaf 0 is supported on all x86/x86_64 targets targeted by anvil-core.
    let leaf0 = unsafe { __cpuid_count(0, 0) };
    let mut brand = [0u8; 12];
    brand[0..4].copy_from_slice(&leaf0.ebx.to_le_bytes());
    brand[4..8].copy_from_slice(&leaf0.edx.to_le_bytes());
    brand[8..12].copy_from_slice(&leaf0.ecx.to_le_bytes());
    let vendor = match &brand {
        b"GenuineIntel" => 0x8086,
        b"AuthenticAMD" => 0x1022,
        _ => 0,
    };
    if leaf0.eax < 1 {
        return (vendor, 0);
    }
    // SAFETY: `leaf0.eax >= 1` guarantees CPUID leaf 1 exists.
    let leaf1 = unsafe { __cpuid_count(1, 0) };
    (vendor, leaf1.eax)
}

pub fn probe_crypto() -> CryptoIsolationBits {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        probe_x86()
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        CapabilityRegister::empty()
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[allow(unused_unsafe)]
fn probe_x86() -> CapabilityRegister {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::__cpuid_count;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::__cpuid_count;

    let mut bits = CapabilityRegister::empty();
    // SAFETY: CPUID leaf 0 is supported on all x86/x86_64 targets targeted by anvil-core.
    let max_leaf = unsafe { __cpuid_count(0, 0) }.eax;
    if max_leaf < 1 {
        return bits;
    }
    // SAFETY: `max_leaf >= 1` guarantees CPUID leaf 1 exists.
    let leaf1 = unsafe { __cpuid_count(1, 0) };
    // ECX bit 5 VT-x, bit 25 AES-NI, bit 30 RDRAND
    if leaf1.ecx & (1 << 5) != 0 {
        bits.isolation |= ISO_VTX_EPT;
    }
    if leaf1.ecx & (1 << 25) != 0 {
        bits.crypto |= CRYPTO_AES_NI;
    }
    if leaf1.ecx & (1 << 30) != 0 {
        bits.entropy |= ENTROPY_RDRAND;
    }

    if max_leaf < 7 {
        return bits;
    }
    // SAFETY: `max_leaf >= 7` guarantees CPUID leaf 7 subleaf 0 exists.
    let leaf7 = unsafe { __cpuid_count(7, 0) };
    // EBX bit 18 RDSEED, bit 29 SHA
    if leaf7.ebx & (1 << 18) != 0 {
        bits.entropy |= ENTROPY_RDSEED;
    }
    if leaf7.ebx & (1 << 29) != 0 {
        bits.crypto |= CRYPTO_SHA_NI;
    }
    // ECX bit 9 VAES, bit 10 VPCLMULQDQ, bit 7 CET_SS
    if leaf7.ecx & (1 << 9) != 0 {
        bits.crypto |= CRYPTO_VAES;
    }
    if leaf7.ecx & (1 << 10) != 0 {
        bits.crypto |= CRYPTO_VPCLMULQDQ;
    }
    if leaf7.ecx & (1 << 7) != 0 {
        bits.isolation |= ISO_INTEL_CET;
    }
    bits
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probe_returns_struct() {
        let bits = probe_crypto();
        let _ = bits.crypto | bits.entropy | bits.isolation;
    }
}
