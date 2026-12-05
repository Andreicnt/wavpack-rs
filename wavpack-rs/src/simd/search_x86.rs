// x86-64 SSE4.1 / AVX2 kernels for the filter search of the extra modes (extra1.c,
// extra2.c), whose inner loops are x86-64 assembly in WavPack 5.8.1 (pack_x64.S:
// log2buffer_x64, pack_decorr_mono_pass_cont_x64).
// Copyright (c) 1998 - 2015 Conifer Software. All Rights Reserved.
// Copyright (c) 1998 - 2025 David Bryant. All Rights Reserved.
// Distributed under the BSD Software License (BSD-3-Clause); see
// the LICENSE file for the full license text.
// Rust port and further development: Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic). Licensed under the same BSD-3-Clause terms.

//! `log2buffer()` with 4 (SSE4.1) or 8 (AVX2) values per step.
//!
//! The log of one value `x` is `wp_log2(|x|)`: with `a = |x| + (|x| >> 9)`, `dbits` = the
//! number of significant bits of `a` and `idx` = the 8 bits that follow its leading one
//! (zero-padded), it is `(dbits << 8) + LOG2_TABLE[idx]`. Both come out of one exact
//! integer-to-float conversion: the IEEE-754 single of a value below 2^24 has the biased
//! exponent `dbits + 126` in bits 23..30 and `idx` in mantissa bits 15..22. Values of 2^24 and
//! above are shifted right by 8 first (same leading bits, `dbits` 8 smaller; the shifted
//! value has at least 17 bits, so `idx` is unchanged). `a == 0` (only for `x == 0`) has log 0.
//! The table lookup is an AVX2 gather or four scalar loads (SSE4.1).
//!
//! The limit semantics are those of the scalar `utils::log2buffer()`: the result is
//! `u32::MAX` if `limit != 0` and some non-zero value has a log `>= limit` (signed), and the
//! wrapping sum of all logs otherwise. Which value hits the limit first does not matter for
//! the result, so the kernels check after each chunk of values and stop early as the scalar
//! code does.

use crate::utils::{LOG2_TABLE, LOG2_TABLE_I32};
use std::arch::x86_64::*;

/// Values per early-exit check.
const CHUNK: usize = 256;

/// The scalar code for the tail: (wrapping sum, limit reached).
#[inline(always)]
fn tail(samples: &[i32], limit: i32) -> (u32, bool) {
    let mut sum = 0u32;
    let mut over = false;
    for &s in samples {
        let a = s.wrapping_abs() as u32;
        let a = a.wrapping_add(a >> 9);
        let dbits = 32 - a.leading_zeros();
        let idx = if dbits <= 9 { (a << (9 - dbits)) & 0xff } else { (a >> (dbits - 9)) & 0xff };
        let v = ((dbits << 8) + LOG2_TABLE[idx as usize] as u32) as i32;
        sum = sum.wrapping_add(v as u32);
        over |= a != 0 && v >= limit;
    }
    (sum, over && limit != 0)
}

/// SSE4.1 `log2buffer()`. Falls back to the scalar code if the CPU lacks SSE4.1.
pub fn log2buffer_sse41(samples: &[i32], limit: i32) -> u32 {
    if !is_x86_feature_detected!("sse4.1") {
        return crate::utils::log2buffer(samples, limit);
    }
    // SAFETY: SSE4.1 support was just checked; the kernel reads memory through slices only.
    unsafe { log2buffer_sse41_k(samples, limit) }
}

/// AVX2 `log2buffer()`. Falls back to the scalar code if the CPU lacks AVX2.
pub fn log2buffer_avx2(samples: &[i32], limit: i32) -> u32 {
    if !is_x86_feature_detected!("avx2") {
        return crate::utils::log2buffer(samples, limit);
    }
    // SAFETY: AVX2 support was just checked; the kernel reads memory through slices only,
    // and its gathers index a 256-entry table with indices masked to 0..=255.
    unsafe { log2buffer_avx2_k(samples, limit) }
}

/// Logs of four values (`wp_log2(|x|)` per lane, 0 for 0).
///
/// # Safety
/// The CPU must support SSE4.1.
#[inline]
#[target_feature(enable = "sse4.1")]
pub(crate) unsafe fn log2_4(x: __m128i) -> __m128i {
    let abs = _mm_abs_epi32(x);
    let a = _mm_add_epi32(abs, _mm_srli_epi32::<9>(abs));
    let hi = _mm_xor_si128(_mm_cmpeq_epi32(_mm_srli_epi32::<24>(a), _mm_setzero_si128()), _mm_set1_epi32(-1));
    let y = _mm_blendv_epi8(a, _mm_srli_epi32::<8>(a), hi);
    let ei = _mm_srli_epi32::<15>(_mm_castps_si128(_mm_cvtepi32_ps(y)));
    let idx = _mm_and_si128(ei, _mm_set1_epi32(0xff));
    let t = _mm_set_epi32(
        LOG2_TABLE_I32[_mm_extract_epi32::<3>(idx) as usize & 0xff],
        LOG2_TABLE_I32[_mm_extract_epi32::<2>(idx) as usize & 0xff],
        LOG2_TABLE_I32[_mm_extract_epi32::<1>(idx) as usize & 0xff],
        LOG2_TABLE_I32[_mm_cvtsi128_si32(idx) as usize & 0xff],
    );
    // (exponent << 8) - (126 << 8) = dbits << 8 (of y); + 8 << 8 for the shifted values
    let v = _mm_add_epi32(_mm_sub_epi32(ei, idx), _mm_add_epi32(t, _mm_and_si128(hi, _mm_set1_epi32(8 << 8))));
    let v = _mm_sub_epi32(v, _mm_set1_epi32(126 << 8));
    _mm_andnot_si128(_mm_cmpeq_epi32(a, _mm_setzero_si128()), v)
}

/// Logs of eight values (`wp_log2(|x|)` per lane, 0 for 0).
///
/// # Safety
/// The CPU must support AVX2.
#[inline]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn log2_8(x: __m256i) -> __m256i {
    let abs = _mm256_abs_epi32(x);
    let a = _mm256_add_epi32(abs, _mm256_srli_epi32::<9>(abs));
    let hi = _mm256_xor_si256(_mm256_cmpeq_epi32(_mm256_srli_epi32::<24>(a), _mm256_setzero_si256()), _mm256_set1_epi32(-1));
    let y = _mm256_srlv_epi32(a, _mm256_and_si256(hi, _mm256_set1_epi32(8)));
    let ei = _mm256_srli_epi32::<15>(_mm256_castps_si256(_mm256_cvtepi32_ps(y)));
    let idx = _mm256_and_si256(ei, _mm256_set1_epi32(0xff));
    // indices are 0..=255, within the 256-entry table
    let t = _mm256_i32gather_epi32::<4>(LOG2_TABLE_I32.as_ptr(), idx);
    let v = _mm256_add_epi32(_mm256_sub_epi32(ei, idx), _mm256_add_epi32(t, _mm256_and_si256(hi, _mm256_set1_epi32(8 << 8))));
    let v = _mm256_sub_epi32(v, _mm256_set1_epi32(126 << 8));
    _mm256_andnot_si256(_mm256_cmpeq_epi32(a, _mm256_setzero_si256()), v)
}

/// Lanes of `v` that reach the limit, for non-zero `x`: `v >= limit && x != 0`.
///
/// # Safety
/// The CPU must support SSE4.1.
#[inline]
#[target_feature(enable = "sse4.1")]
pub(crate) unsafe fn over_4(v: __m128i, x: __m128i, lim: __m128i) -> __m128i {
    let zero = _mm_setzero_si128();
    _mm_andnot_si128(_mm_or_si128(_mm_cmpgt_epi32(lim, v), _mm_cmpeq_epi32(x, zero)), _mm_set1_epi32(-1))
}

/// As [`over_4`], eight lanes.
///
/// # Safety
/// The CPU must support AVX2.
#[inline]
#[target_feature(enable = "avx2")]
pub(crate) unsafe fn over_8(v: __m256i, x: __m256i, lim: __m256i) -> __m256i {
    let zero = _mm256_setzero_si256();
    _mm256_andnot_si256(_mm256_or_si256(_mm256_cmpgt_epi32(lim, v), _mm256_cmpeq_epi32(x, zero)), _mm256_set1_epi32(-1))
}

/// Horizontal wrapping sum of four lanes.
///
/// # Safety
/// The CPU must support SSE4.1.
#[inline]
#[target_feature(enable = "sse4.1")]
pub(crate) unsafe fn hsum_4(v: __m128i) -> u32 {
    let s = _mm_add_epi32(v, _mm_shuffle_epi32::<0b01_00_11_10>(v));
    let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b10_11_00_01>(s));
    _mm_cvtsi128_si32(s) as u32
}

/// # Safety
/// The CPU must support SSE4.1.
#[target_feature(enable = "sse4.1")]
unsafe fn log2buffer_sse41_k(samples: &[i32], limit: i32) -> u32 {
    let lim = _mm_set1_epi32(limit);
    let mut sum = 0u32;
    let mut chunks = samples.chunks_exact(CHUNK);
    for c in chunks.by_ref() {
        let mut acc = _mm_setzero_si128();
        let mut over = _mm_setzero_si128();
        for q in c.chunks_exact(4) {
            // SAFETY (load): `q` has exactly 4 elements = 16 bytes; unaligned load
            let x = _mm_loadu_si128(q.as_ptr() as *const __m128i);
            let v = log2_4(x);
            acc = _mm_add_epi32(acc, v);
            over = _mm_or_si128(over, over_4(v, x, lim));
        }
        if limit != 0 && _mm_testz_si128(over, over) == 0 {
            return u32::MAX;
        }
        sum = sum.wrapping_add(hsum_4(acc));
    }
    let rest = chunks.remainder();
    let mut quads = rest.chunks_exact(4);
    let mut acc = _mm_setzero_si128();
    let mut over = _mm_setzero_si128();
    for q in quads.by_ref() {
        // SAFETY (load): `q` has exactly 4 elements = 16 bytes; unaligned load
        let x = _mm_loadu_si128(q.as_ptr() as *const __m128i);
        let v = log2_4(x);
        acc = _mm_add_epi32(acc, v);
        over = _mm_or_si128(over, over_4(v, x, lim));
    }
    let (t, t_over) = tail(quads.remainder(), limit);
    if limit != 0 && (_mm_testz_si128(over, over) == 0 || t_over) {
        return u32::MAX;
    }
    sum.wrapping_add(hsum_4(acc)).wrapping_add(t)
}

/// # Safety
/// The CPU must support AVX2.
#[target_feature(enable = "avx2")]
unsafe fn log2buffer_avx2_k(samples: &[i32], limit: i32) -> u32 {
    let lim = _mm256_set1_epi32(limit);
    let mut sum = 0u32;
    let fold = |acc: __m256i| hsum_4(_mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256::<1>(acc)));
    let mut chunks = samples.chunks_exact(CHUNK);
    for c in chunks.by_ref() {
        let mut acc = _mm256_setzero_si256();
        let mut over = _mm256_setzero_si256();
        for q in c.chunks_exact(8) {
            // SAFETY (load): `q` has exactly 8 elements = 32 bytes; unaligned load
            let x = _mm256_loadu_si256(q.as_ptr() as *const __m256i);
            let v = log2_8(x);
            acc = _mm256_add_epi32(acc, v);
            over = _mm256_or_si256(over, over_8(v, x, lim));
        }
        if limit != 0 && _mm256_testz_si256(over, over) == 0 {
            return u32::MAX;
        }
        sum = sum.wrapping_add(fold(acc));
    }
    let rest = chunks.remainder();
    let mut octs = rest.chunks_exact(8);
    let mut acc = _mm256_setzero_si256();
    let mut over = _mm256_setzero_si256();
    for q in octs.by_ref() {
        // SAFETY (load): `q` has exactly 8 elements = 32 bytes; unaligned load
        let x = _mm256_loadu_si256(q.as_ptr() as *const __m256i);
        let v = log2_8(x);
        acc = _mm256_add_epi32(acc, v);
        over = _mm256_or_si256(over, over_8(v, x, lim));
    }
    let (t, t_over) = tail(octs.remainder(), limit);
    if limit != 0 && (_mm256_testz_si256(over, over) == 0 || t_over) {
        return u32::MAX;
    }
    sum.wrapping_add(fold(acc)).wrapping_add(t)
}
