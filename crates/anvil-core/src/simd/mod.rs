// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0 during active development, transitioning to finite-recoupment commercial licensing (https://github.com/mediaprophet/license — free for natural persons; preserving moral and material interests under UDHR Art. 27(2) and ICESCR Art. 15(1)(c)).

//! Compile-time SIMD lowering for Etalon CPU-fallback tiles and calibration.
//!
//! QualiaDB owns nquin sieve execution. These kernels fill GPU/calibrator
//! fallback slots; they are not the QualiaDB CPU graph path.

pub mod m31;
pub mod scalar;
#[cfg(target_arch = "x86_64")]
pub mod x86;

#[cfg(target_arch = "x86_64")]
pub use m31::dot_m31_avx2;
#[cfg(target_arch = "aarch64")]
pub use m31::dot_m31_neon;
pub use m31::{
    add_m31, dot_m31, dot_m31_scalar, mul_m31, reduce_m31_u32, reduce_m31_u64, sub_m31, M31,
};
pub use scalar::ScalarEngine;

/// Vector engine monomorphized at compile time. Inner loops have no dyn dispatch.
pub trait AnvilVectorEngine {
    type VecU8x32: Copy;
    type VecI8x32: Copy;
    type VecI32x8: Copy;

    unsafe fn zero_i32x8() -> Self::VecI32x8;
    unsafe fn load_u8x32(ptr: *const u8) -> Self::VecU8x32;
    unsafe fn load_i8x32(ptr: *const i8) -> Self::VecI8x32;
    unsafe fn dp4a_accumulate(
        acc: Self::VecI32x8,
        a: Self::VecU8x32,
        b: Self::VecI8x32,
    ) -> Self::VecI32x8;
    unsafe fn reduce_sum_i32x8(v: Self::VecI32x8) -> i32;
}

/// Generic tile written once; monomorphized per engine.
#[inline(always)]
pub unsafe fn execute_dot_u8_i8_tile<E: AnvilVectorEngine>(
    u8_ptr: *const u8,
    i8_ptr: *const i8,
    blocks_32b: usize,
) -> i32 {
    // SAFETY: Caller guarantees `u8_ptr` and `i8_ptr` are valid for `blocks_32b * 32` readable bytes.
    let mut acc = unsafe { E::zero_i32x8() };
    let mut i = 0;
    while i < blocks_32b {
        // SAFETY: `i < blocks_32b`, so `add(i * 32)` stays within the caller-guaranteed buffers.
        let a = unsafe { E::load_u8x32(u8_ptr.add(i * 32)) };
        // SAFETY: `i < blocks_32b`, so `add(i * 32)` stays within the caller-guaranteed buffers.
        let b = unsafe { E::load_i8x32(i8_ptr.add(i * 32)) };
        // SAFETY: Vector operands come from valid loads on the selected engine `E`.
        acc = unsafe { E::dp4a_accumulate(acc, a, b) };
        i += 1;
    }
    // SAFETY: `acc` was produced by engine `E` and is valid to horizontally reduce.
    unsafe { E::reduce_sum_i32x8(acc) }
}

/// Runtime pick of the host tile. Used by Etalon CPU fallback and calibrator.
pub unsafe fn execute_dot_u8_i8_host(
    u8_ptr: *const u8,
    i8_ptr: *const i8,
    blocks_32b: usize,
) -> i32 {
    #[cfg(target_arch = "x86_64")]
    {
        if x86::detect_avx2() {
            // SAFETY: `detect_avx2()` verified AVX2 support; caller guarantees valid buffer spans.
            return unsafe { x86::dot_u8_i8_avx2(u8_ptr, i8_ptr, blocks_32b) };
        }
    }
    // SAFETY: Caller guarantees `u8_ptr` and `i8_ptr` are valid for `blocks_32b * 32` bytes.
    unsafe { execute_dot_u8_i8_tile::<ScalarEngine>(u8_ptr, i8_ptr, blocks_32b) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_dot_matches_naive() {
        let a = [0x55u8; 32];
        let b = [1i8; 32];
        // SAFETY: Both arrays have length 32, matching `blocks_32b = 1`.
        let got = unsafe { execute_dot_u8_i8_tile::<ScalarEngine>(a.as_ptr(), b.as_ptr(), 1) };
        let naive: i32 = a.iter().zip(b.iter()).map(|(x, y)| (*x as i32) * (*y as i32)).sum();
        assert_eq!(got, naive);
    }
}
