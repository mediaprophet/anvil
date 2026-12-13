//! Browser bootstrap facts for Webizen Studio / Poet.
//!
//! No wasm-bindgen dependency. Host JS fills [`WasmProbe`] after
//! `WebAssembly.validate`, `navigator.gpu.requestAdapter`, and
//! `navigator.ml.createContext`.

#![no_std]

use anvil_core::{AnvilContext, AttestationTier, CAP_WASM_RELAXED_SIMD, CAP_WGSL_DP4A};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct WasmProbe {
    pub simd128: bool,
    pub relaxed_simd: bool,
    pub webgpu: bool,
    pub webgl2: bool,
    pub ext_color_buffer_half_float: bool,
    pub webnn_npu: bool,
    /// Bucketed `adapter.info` is Tier 4 only.
    pub adapter_bucket: [u8; 16],
}

impl WasmProbe {
    pub const fn empty() -> Self {
        Self {
            simd128: false,
            relaxed_simd: false,
            webgpu: false,
            webgl2: false,
            ext_color_buffer_half_float: false,
            webnn_npu: false,
            adapter_bucket: [0; 16],
        }
    }

    /// Resolve the Anvil hardware profile ordinal (`1` = `H1MobileWebGpu`, `0` = `H0WasmWebGl2`).
    pub const fn resolved_hw_profile_tier(self) -> u8 {
        if self.webgpu {
            1
        } else {
            0
        }
    }

    /// Conservative mobile WebGL2 combined texture-unit ceiling (`14`, leaving 2 units reserved).
    pub const fn max_webgl2_texture_units(self) -> u8 {
        14
    }

    pub fn apply(self, ctx: &mut AnvilContext) {
        if self.relaxed_simd {
            ctx.capabilities.compute |= CAP_WASM_RELAXED_SIMD;
        }
        if self.webgpu {
            ctx.capabilities.compute |= CAP_WGSL_DP4A;
        }
        // Bucketed adapter.info is Tier 4. Never raise attestation from it.
        let _ = self.adapter_bucket;
        let _ = self.simd128;
        let _ = self.webgl2;
        let _ = self.ext_color_buffer_half_float;
        let _ = self.webnn_npu;
        let _ = AttestationTier::EphemeralHint;
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;

    #[test]
    fn bucketed_adapter_stays_ephemeral() {
        let mut ctx = AnvilContext::empty();
        let mut probe = WasmProbe::empty();
        probe.webgpu = true;
        probe.adapter_bucket = [0x55; 16];
        probe.apply(&mut ctx);
        assert_eq!(ctx.attestation_tier, AttestationTier::EphemeralHint);
        assert_eq!(ctx.capabilities.compute & CAP_WGSL_DP4A, CAP_WGSL_DP4A);
        assert_eq!(probe.resolved_hw_profile_tier(), 1);
    }

    #[test]
    fn mobile_webgl2_probe_resolves_to_h0_with_14_tu_cap() {
        let mut probe = WasmProbe::empty();
        probe.webgl2 = true;
        probe.ext_color_buffer_half_float = false;
        assert_eq!(probe.resolved_hw_profile_tier(), 0);
        assert_eq!(probe.max_webgl2_texture_units(), 14);
    }
}
