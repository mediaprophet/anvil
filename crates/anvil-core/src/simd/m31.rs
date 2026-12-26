// Copyright (c) 2026 Timothy Charles Holborn. Licensed under CC BY-NC-ND 4.0 during active development, transitioning to finite-recoupment commercial licensing (https://github.com/mediaprophet/license — free for natural persons; preserving moral and material interests under UDHR Art. 27(2) and ICESCR Art. 15(1)(c)).

//! Mersenne-31 (`M31 = 2^31 - 1`) finite-field arithmetic and bit-identical SIMD dot products.

pub const M31: u32 = (1u32 << 31) - 1;
const M31_U64: u64 = M31 as u64;

#[inline(always)]
pub const fn reduce_m31_u32(x: u32) -> u32 {
    let mut r = (x & M31) + (x >> 31);
    if r >= M31 { r -= M31; }
    r
}

#[inline(always)]
pub const fn reduce_m31_u64(x: u64) -> u32 {
    let s1 = (x & M31_U64) + (x >> 31);
    let s2 = ((s1 & M31_U64) + (s1 >> 31)) as u32;
    let mut r = (s2 & M31) + (s2 >> 31);
    if r >= M31 { r -= M31; }
    r
}

#[inline(always)]
pub const fn add_m31(a: u32, b: u32) -> u32 {
    reduce_m31_u64((reduce_m31_u32(a) as u64) + (reduce_m31_u32(b) as u64))
}

#[inline(always)]
pub const fn sub_m31(a: u32, b: u32) -> u32 {
    let ar = reduce_m31_u32(a);
    let br = reduce_m31_u32(b);
    if ar >= br { ar - br } else { M31 - br + ar }
}

#[inline(always)]
pub const fn mul_m31(a: u32, b: u32) -> u32 {
    reduce_m31_u64((reduce_m31_u32(a) as u64) * (reduce_m31_u32(b) as u64))
}

/// Portable scalar `M31` dot product using `chunks_exact(8)` + `.remainder()`.
pub fn dot_m31_scalar(a: &[u32], b: &[u32]) -> u32 {
    assert_eq!(a.len(), b.len(), "M31 dot product slice lengths must match");
    let mut acc: u64 = 0;
    let mut chunks_a = a.chunks_exact(8);
    let mut chunks_b = b.chunks_exact(8);
    for (ca, cb) in chunks_a.by_ref().zip(chunks_b.by_ref()) {
        let mut chunk_sum: u64 = 0;
        let mut i = 0;
        while i < 8 {
            let av = ((ca[i] & M31) + (ca[i] >> 31)) as u64;
            let bv = ((cb[i] & M31) + (cb[i] >> 31)) as u64;
            let prod = av * bv;
            chunk_sum += (prod & M31_U64) + (prod >> 31);
            i += 1;
        }
        acc = reduce_m31_u64(acc + chunk_sum) as u64;
    }
    for (&av_raw, &bv_raw) in chunks_a.remainder().iter().zip(chunks_b.remainder().iter()) {
        let av = ((av_raw & M31) + (av_raw >> 31)) as u64;
        let bv = ((bv_raw & M31) + (bv_raw >> 31)) as u64;
        acc = reduce_m31_u64(acc + (av * bv)) as u64;
    }
    reduce_m31_u64(acc)
}

/// `x86_64` AVX2 `M31` dot product, bit-identical to [`dot_m31_scalar`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn dot_m31_avx2(a: &[u32], b: &[u32]) -> u32 {
    use core::arch::x86_64::{
        __m256i, _mm256_add_epi32, _mm256_add_epi64, _mm256_and_si256, _mm256_loadu_si256,
        _mm256_mul_epu32, _mm256_set1_epi32, _mm256_set1_epi64x, _mm256_setzero_si256,
        _mm256_srli_epi32, _mm256_srli_epi64, _mm256_storeu_si256,
    };

    assert_eq!(a.len(), b.len(), "M31 dot product slice lengths must match");
    let mut chunks_a = a.chunks_exact(8);
    let mut chunks_b = b.chunks_exact(8);
    let mut acc: u64 = 0;

    // SAFETY: Caller verified AVX2; `chunks_exact(8)` yields valid 32-byte slices for unaligned loads.
    unsafe {
        let m31_32 = _mm256_set1_epi32(M31 as i32);
        let m31_64 = _mm256_set1_epi64x(M31 as i64);
        let mut vec_acc = _mm256_setzero_si256();
        let mut chunk_counter: usize = 0;

        for (ca, cb) in chunks_a.by_ref().zip(chunks_b.by_ref()) {
            let va = _mm256_loadu_si256(ca.as_ptr() as *const __m256i);
            let vb = _mm256_loadu_si256(cb.as_ptr() as *const __m256i);
            let va_mod = _mm256_add_epi32(_mm256_and_si256(va, m31_32), _mm256_srli_epi32(va, 31));
            let vb_mod = _mm256_add_epi32(_mm256_and_si256(vb, m31_32), _mm256_srli_epi32(vb, 31));

            let prod_even = _mm256_mul_epu32(va_mod, vb_mod);
            let prod_odd = _mm256_mul_epu32(_mm256_srli_epi64(va_mod, 32), _mm256_srli_epi64(vb_mod, 32));
            let fold_even = _mm256_add_epi64(_mm256_and_si256(prod_even, m31_64), _mm256_srli_epi64(prod_even, 31));
            let fold_odd = _mm256_add_epi64(_mm256_and_si256(prod_odd, m31_64), _mm256_srli_epi64(prod_odd, 31));
            vec_acc = _mm256_add_epi64(vec_acc, _mm256_add_epi64(fold_even, fold_odd));

            chunk_counter += 1;
            if chunk_counter == (1 << 20) {
                let mut lanes = [0u64; 4];
                _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, vec_acc);
                for lane in lanes {
                    acc = reduce_m31_u64(acc + (reduce_m31_u64(lane) as u64)) as u64;
                }
                vec_acc = _mm256_setzero_si256();
                chunk_counter = 0;
            }
        }

        let mut lanes = [0u64; 4];
        _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, vec_acc);
        for lane in lanes {
            acc = reduce_m31_u64(acc + (reduce_m31_u64(lane) as u64)) as u64;
        }
    }

    for (&av_raw, &bv_raw) in chunks_a.remainder().iter().zip(chunks_b.remainder().iter()) {
        let av = ((av_raw & M31) + (av_raw >> 31)) as u64;
        let bv = ((bv_raw & M31) + (bv_raw >> 31)) as u64;
        acc = reduce_m31_u64(acc + (av * bv)) as u64;
    }
    reduce_m31_u64(acc)
}

/// `aarch64` NEON `M31` dot product, bit-identical to [`dot_m31_scalar`].
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
pub unsafe fn dot_m31_neon(a: &[u32], b: &[u32]) -> u32 {
    use core::arch::aarch64::{
        vaddq_u32, vaddq_u64, vandq_u32, vandq_u64, vdupq_n_u32, vdupq_n_u64, vget_high_u32,
        vget_low_u32, vld1q_u32, vmull_u32, vshrq_n_u32, vshrq_n_u64, vst1q_u64,
    };

    assert_eq!(a.len(), b.len(), "M31 dot product slice lengths must match");
    let mut chunks_a = a.chunks_exact(4);
    let mut chunks_b = b.chunks_exact(4);
    let mut acc: u64 = 0;

    // SAFETY: Caller verified NEON; `chunks_exact(4)` yields valid 16-byte slices for `vld1q_u32`.
    unsafe {
        let m31_32 = vdupq_n_u32(M31);
        let m31_64 = vdupq_n_u64(M31_U64);
        let mut vec_acc = vdupq_n_u64(0);
        let mut chunk_counter: usize = 0;

        for (ca, cb) in chunks_a.by_ref().zip(chunks_b.by_ref()) {
            let va = vld1q_u32(ca.as_ptr());
            let vb = vld1q_u32(cb.as_ptr());
            let va_mod = vaddq_u32(vandq_u32(va, m31_32), vshrq_n_u32::<31>(va));
            let vb_mod = vaddq_u32(vandq_u32(vb, m31_32), vshrq_n_u32::<31>(vb));

            let prod_lo = vmull_u32(vget_low_u32(va_mod), vget_low_u32(vb_mod));
            let prod_hi = vmull_u32(vget_high_u32(va_mod), vget_high_u32(vb_mod));
            let fold_lo = vaddq_u64(vandq_u64(prod_lo, m31_64), vshrq_n_u64::<31>(prod_lo));
            let fold_hi = vaddq_u64(vandq_u64(prod_hi, m31_64), vshrq_n_u64::<31>(prod_hi));
            vec_acc = vaddq_u64(vec_acc, vaddq_u64(fold_lo, fold_hi));

            chunk_counter += 1;
            if chunk_counter == (1 << 20) {
                let mut lanes = [0u64; 2];
                vst1q_u64(lanes.as_mut_ptr(), vec_acc);
                for lane in lanes {
                    acc = reduce_m31_u64(acc + (reduce_m31_u64(lane) as u64)) as u64;
                }
                vec_acc = vdupq_n_u64(0);
                chunk_counter = 0;
            }
        }

        let mut lanes = [0u64; 2];
        vst1q_u64(lanes.as_mut_ptr(), vec_acc);
        for lane in lanes {
            acc = reduce_m31_u64(acc + (reduce_m31_u64(lane) as u64)) as u64;
        }
    }

    for (&av_raw, &bv_raw) in chunks_a.remainder().iter().zip(chunks_b.remainder().iter()) {
        let av = ((av_raw & M31) + (av_raw >> 31)) as u64;
        let bv = ((bv_raw & M31) + (bv_raw >> 31)) as u64;
        acc = reduce_m31_u64(acc + (av * bv)) as u64;
    }
    reduce_m31_u64(acc)
}

/// Dispatches the host's fastest bit-identical `M31` dot product implementation.
pub fn dot_m31(a: &[u32], b: &[u32]) -> u32 {
    #[cfg(target_arch = "x86_64")]
    {
        if super::x86::detect_avx2() {
            // SAFETY: `detect_avx2()` verified CPUID AVX2 support on this x86_64 host.
            return unsafe { dot_m31_avx2(a, b) };
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // SAFETY: `target_feature = "neon"` is enabled at compile time on this aarch64 target.
        return unsafe { dot_m31_neon(a, b) };
    }
    #[allow(unreachable_code)]
    dot_m31_scalar(a, b)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_m31_dot(a: &[u32], b: &[u32]) -> u32 {
        let mut acc: u128 = 0;
        for (&x, &y) in a.iter().zip(b.iter()) {
            acc += (x as u128) * (y as u128);
        }
        (acc % (M31 as u128)) as u32
    }

    #[test]
    fn scalar_matches_u128_reference_across_edge_cases() {
        assert_eq!(dot_m31_scalar(&[], &[]), 0);
        let a_edge = [0u32, 1, M31 - 1, M31, M31 + 1, u32::MAX, 0x1234_5678, 0x7FFF_FFFE, 42, 99, 7];
        let b_edge = [u32::MAX, M31, M31 - 1, 1, 2, u32::MAX, 0x7654_3210, 0x7FFF_FFFE, 13, 17, 3];
        for len in 0..=a_edge.len() {
            let expected = naive_m31_dot(&a_edge[..len], &b_edge[..len]);
            assert_eq!(dot_m31_scalar(&a_edge[..len], &b_edge[..len]), expected);
            assert_eq!(dot_m31(&a_edge[..len], &b_edge[..len]), expected);
        }
    }

    #[test]
    fn simd_matches_scalar_on_512_tile_and_remainders() {
        let mut a = [0u32; 519];
        let mut b = [0u32; 519];
        let mut state = 0x9E37_79B9u32;
        for i in 0..519 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            a[i] = state;
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            b[i] = state;
        }
        a[0] = M31;
        b[0] = u32::MAX;
        a[518] = u32::MAX;
        b[518] = M31 - 1;

        for len in [0usize, 1, 3, 4, 7, 8, 9, 15, 16, 17, 64, 512, 519] {
            let expected = dot_m31_scalar(&a[..len], &b[..len]);
            assert_eq!(expected, naive_m31_dot(&a[..len], &b[..len]));
            assert_eq!(dot_m31(&a[..len], &b[..len]), expected);

            #[cfg(target_arch = "x86_64")]
            if super::super::x86::detect_avx2() {
                // SAFETY: `detect_avx2()` confirmed AVX2 support in this test.
                assert_eq!(unsafe { dot_m31_avx2(&a[..len], &b[..len]) }, expected);
            }
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            {
                // SAFETY: `target_feature = "neon"` is enabled for this aarch64 test target.
                assert_eq!(unsafe { dot_m31_neon(&a[..len], &b[..len]) }, expected);
            }
        }
    }
}
