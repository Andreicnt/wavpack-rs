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

use crate::utils::{DecorrPass, LOG2_TABLE, LOG2_TABLE_I32};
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

// ------------------------------------------------------------------------------------------
// batched candidate passes (`crate::search`)
// ------------------------------------------------------------------------------------------

use crate::search::{Body, Lanes, KIND_17, KIND_18M, KIND_18S, MAX_LANES};

/// AVX2 kernel of the batched search (8 lanes per register, all of a batch's registers per
/// sample). Returns false if the CPU lacks AVX2.
pub fn search_body_avx2(l: &mut Lanes, b: &mut Body) -> bool {
    if !is_x86_feature_detected!("avx2") {
        return false;
    }
    b.check(l);
    let mono = b.stride == 1;
    // SAFETY: AVX2 support was just checked. The kernel reads and writes memory only through
    // bounds-checked slices of exactly the vector length (and the log2 table gathers of
    // `log2_8`, with indices masked to the table size); `Body::check` guarantees the lane
    // offsets the permutes rely on.
    unsafe {
        match (l.row() / 8, mono) {
            (1, true) => body8::<1, true>(l, b),
            (2, true) => body8::<2, true>(l, b),
            (3, true) => body8::<3, true>(l, b),
            (4, true) => body8::<4, true>(l, b),
            (1, false) => body8::<1, false>(l, b),
            (2, false) => body8::<2, false>(l, b),
            (3, false) => body8::<3, false>(l, b),
            (4, false) => body8::<4, false>(l, b),
            _ => return false,
        }
    }
    true
}

/// SSE4.1 kernel of the batched search (4 lanes per register). Returns false if the CPU
/// lacks SSE4.1.
pub fn search_body_sse41(l: &mut Lanes, b: &mut Body) -> bool {
    if !is_x86_feature_detected!("sse4.1") {
        return false;
    }
    b.check(l);
    let mono = b.stride == 1;
    // SAFETY: SSE4.1 support was just checked; the lane inputs are read with bounds-checked
    // indexing, vector loads and stores through slices of exactly the vector length.
    unsafe {
        match (l.count.div_ceil(4), mono) {
            (1, true) => body4::<1, true>(l, b),
            (2, true) => body4::<2, true>(l, b),
            (3, true) => body4::<3, true>(l, b),
            (4, true) => body4::<4, true>(l, b),
            (1, false) => body4::<1, false>(l, b),
            (2, false) => body4::<2, false>(l, b),
            (3, false) => body4::<3, false>(l, b),
            (4, false) => body4::<4, false>(l, b),
            (5, false) => body4::<5, false>(l, b),
            (6, false) => body4::<6, false>(l, b),
            (7, false) => body4::<7, false>(l, b),
            (8, false) => body4::<8, false>(l, b),
            _ => return false,
        }
    }
    true
}

/// 8 lanes of an `[i32; MAX_LANES]` array, starting at lane `8 * g`.
///
/// # Safety
/// The CPU must support AVX2.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn ld8(a: &[i32; MAX_LANES], g: usize) -> __m256i {
    _mm256_loadu_si256(a[g * 8..g * 8 + 8].as_ptr() as *const __m256i)
}

/// # Safety
/// The CPU must support AVX2.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn st8(a: &mut [i32; MAX_LANES], g: usize, v: __m256i) {
    _mm256_storeu_si256(a[g * 8..g * 8 + 8].as_mut_ptr() as *mut __m256i, v)
}

/// `apply_weight(w, sam)` per 32-bit lane: exact 64-bit products of the even lanes and of the
/// odd lanes (shifted down), `(p + 512) >> 10` taken from bits 10..41 of each.
///
/// # Safety
/// The CPU must support AVX2.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn apply_weight8(w: __m256i, sam: __m256i) -> __m256i {
    let r = _mm256_set1_epi64x(512);
    let even = _mm256_srli_epi64::<10>(_mm256_add_epi64(_mm256_mul_epi32(w, sam), r));
    let odd = _mm256_mul_epi32(_mm256_srli_epi64::<32>(w), _mm256_srli_epi64::<32>(sam));
    let odd = _mm256_slli_epi64::<22>(_mm256_add_epi64(odd, r));
    _mm256_blend_epi32::<0b1010_1010>(even, odd)
}

/// Per-register constants of the AVX2 kernel.
#[derive(Clone, Copy)]
struct Group8 {
    xoff: __m256i,
    aoff: __m256i,
    boff: __m256i,
    delta: __m256i,
    m17: __m256i,
    m18m: __m256i,
    m18s: __m256i,
    clip: __m256i,
    /// stereo: lanes whose `a` is in the window's older half / in the current pair
    lo: __m256i,
    cur: __m256i,
    has_b: bool,
    has_clip: bool,
    has_lo: bool,
    has_cur: bool,
}

/// # Safety
/// The CPU must support AVX2; `Body::check` must hold (see `search_body_avx2`).
#[target_feature(enable = "avx2")]
unsafe fn body8<const G: usize, const MONO: bool>(l: &mut Lanes, b: &mut Body) {
    let z = _mm256_setzero_si256();
    let mut gs = [Group8 {
        xoff: z,
        aoff: z,
        boff: z,
        delta: z,
        m17: z,
        m18m: z,
        m18s: z,
        clip: z,
        lo: z,
        cur: z,
        has_b: false,
        has_clip: false,
        has_lo: false,
        has_cur: false,
    }; G];
    let (mut w, mut sum, mut lsum, mut over) = ([z; G], [z; G], [z; G], [z; G]);
    let lsum0 = l.lsum.map(|v| v as i32);
    for (g, c) in gs.iter_mut().enumerate() {
        let kind = ld8(&l.kind, g);
        c.xoff = ld8(&l.xoff, g);
        // The lane inputs are picked with permutes from a window of the previous 8 samples
        // (mono) or 8 pairs (stereo: two registers, offsets -16..-9 and -8..-1) and the
        // current sample / pair; the permute index is the offset modulo 8.
        let aoff = ld8(&l.aoff, g);
        c.aoff = _mm256_and_si256(_mm256_add_epi32(aoff, _mm256_set1_epi32(16)), _mm256_set1_epi32(7));
        c.boff = _mm256_and_si256(_mm256_add_epi32(ld8(&l.boff, g), _mm256_set1_epi32(16)), _mm256_set1_epi32(7));
        c.lo = _mm256_cmpgt_epi32(_mm256_set1_epi32(-8), aoff);
        c.cur = _mm256_cmpgt_epi32(aoff, _mm256_set1_epi32(-1));
        c.has_lo = l.aoff[g * 8..g * 8 + 8].iter().any(|&o| o < -8);
        c.has_cur = l.aoff[g * 8..g * 8 + 8].iter().any(|&o| o >= 0);
        c.delta = ld8(&l.delta, g);
        c.m17 = _mm256_cmpeq_epi32(kind, _mm256_set1_epi32(KIND_17));
        c.m18m = _mm256_cmpeq_epi32(kind, _mm256_set1_epi32(KIND_18M));
        c.m18s = _mm256_cmpeq_epi32(kind, _mm256_set1_epi32(KIND_18S));
        c.clip = ld8(&l.clip, g);
        c.has_b = l.kind[g * 8..g * 8 + 8].iter().any(|&k| k != 0);
        c.has_clip = l.clip[g * 8..g * 8 + 8].iter().any(|&k| k != 0);
        w[g] = ld8(&l.w, g);
        sum[g] = ld8(&l.sum, g);
        lsum[g] = ld8(&lsum0, g);
        over[g] = ld8(&l.over, g);
    }
    let lim = _mm256_set1_epi32(b.limit);
    let row = l.row();
    let (do_sum, do_log) = (b.sum, b.log);
    let seq = b.seq;
    let stride = b.stride;
    for i in b.from..b.to {
        let base = i * stride;
        // the window (mono: 8 samples back, the current one, the one 2 back; stereo: the
        // pairs 8..5 and 4..1 back, the current pair in every lane pair)
        let win = _mm256_loadu_si256(seq[base - 8..base].as_ptr() as *const __m256i);
        let (win0, cur, xm, bm) = if MONO {
            (z, z, _mm256_set1_epi32(seq[base]), _mm256_set1_epi32(seq[base - 2]))
        } else {
            let pair = (seq[base] as u32 as i64) | ((seq[base + 1] as u32 as i64) << 32);
            (_mm256_loadu_si256(seq[base - 16..base - 8].as_ptr() as *const __m256i), _mm256_set1_epi64x(pair), z, z)
        };
        for g in 0..G {
            let c = &gs[g];
            let x = if MONO { xm } else { _mm256_permutevar8x32_epi32(cur, c.xoff) };
            let mut a = _mm256_permutevar8x32_epi32(win, c.aoff);
            if !MONO && c.has_lo {
                a = _mm256_blendv_epi8(a, _mm256_permutevar8x32_epi32(win0, c.aoff), c.lo);
            }
            if !MONO && c.has_cur {
                a = _mm256_blendv_epi8(a, _mm256_permutevar8x32_epi32(cur, c.aoff), c.cur);
            }
            let sam = if c.has_b {
                let bb = if MONO { bm } else { _mm256_permutevar8x32_epi32(win, c.boff) };
                let s17 = _mm256_sub_epi32(_mm256_add_epi32(a, a), bb);
                let s18m = _mm256_srai_epi32::<1>(_mm256_sub_epi32(_mm256_add_epi32(a, _mm256_add_epi32(a, a)), bb));
                let s18s = _mm256_add_epi32(a, _mm256_srai_epi32::<1>(_mm256_sub_epi32(a, bb)));
                let s = _mm256_blendv_epi8(a, s17, c.m17);
                let s = _mm256_blendv_epi8(s, s18m, c.m18m);
                _mm256_blendv_epi8(s, s18s, c.m18s)
            } else {
                a
            };
            let r = _mm256_sub_epi32(x, apply_weight8(w[g], sam));
            // update_weight() / update_weight_clip(), only where sam != 0 && r != 0
            let skip = _mm256_or_si256(_mm256_cmpeq_epi32(sam, z), _mm256_cmpeq_epi32(r, z));
            let s = _mm256_srai_epi32::<31>(_mm256_xor_si256(sam, r));
            let d = _mm256_sub_epi32(_mm256_xor_si256(c.delta, s), s);
            let wp = _mm256_add_epi32(w[g], _mm256_andnot_si256(skip, d));
            w[g] = if c.has_clip {
                let wc = _mm256_add_epi32(_mm256_xor_si256(w[g], s), _mm256_sub_epi32(c.delta, s));
                let wc = _mm256_min_epi32(wc, _mm256_set1_epi32(1024));
                let wc = _mm256_sub_epi32(_mm256_xor_si256(wc, s), s);
                let wc = _mm256_blendv_epi8(wc, w[g], skip);
                _mm256_blendv_epi8(wp, wc, c.clip)
            } else {
                wp
            };
            if do_sum {
                sum[g] = _mm256_add_epi32(sum[g], w[g]);
            }
            if do_log {
                let v = log2_8(r);
                lsum[g] = _mm256_add_epi32(lsum[g], v);
                over[g] = _mm256_or_si256(over[g], over_8(v, r, lim));
            }
            if let Some(st) = b.store.as_deref_mut() {
                let o = i * row + g * 8;
                _mm256_storeu_si256(st[o..o + 8].as_mut_ptr() as *mut __m256i, r);
            }
        }
    }
    let mut ls = [0i32; MAX_LANES];
    for g in 0..G {
        st8(&mut l.w, g, w[g]);
        st8(&mut l.sum, g, sum[g]);
        st8(&mut ls, g, lsum[g]);
        st8(&mut l.over, g, over[g]);
    }
    for (d, s) in l.lsum.iter_mut().zip(ls).take(G * 8) {
        *d = s as u32;
    }
}

/// `apply_weight(w, sam)` per 32-bit lane (SSE4.1; see [`apply_weight8`]).
///
/// # Safety
/// The CPU must support SSE4.1.
#[inline]
#[target_feature(enable = "sse4.1")]
unsafe fn apply_weight4(w: __m128i, sam: __m128i) -> __m128i {
    let r = _mm_set1_epi64x(512);
    let even = _mm_srli_epi64::<10>(_mm_add_epi64(_mm_mul_epi32(w, sam), r));
    let odd = _mm_mul_epi32(_mm_srli_epi64::<32>(w), _mm_srli_epi64::<32>(sam));
    let odd = _mm_slli_epi64::<22>(_mm_add_epi64(odd, r));
    _mm_blend_epi16::<0b1100_1100>(even, odd)
}

/// 4 lanes of an `[i32; MAX_LANES]` array, starting at lane `4 * g`.
///
/// # Safety
/// The CPU must support SSE4.1.
#[inline]
#[target_feature(enable = "sse4.1")]
unsafe fn ld4(a: &[i32; MAX_LANES], g: usize) -> __m128i {
    _mm_loadu_si128(a[g * 4..g * 4 + 4].as_ptr() as *const __m128i)
}

/// # Safety
/// The CPU must support SSE4.1.
#[inline]
#[target_feature(enable = "sse4.1")]
unsafe fn st4(a: &mut [i32; MAX_LANES], g: usize, v: __m128i) {
    _mm_storeu_si128(a[g * 4..g * 4 + 4].as_mut_ptr() as *mut __m128i, v)
}

/// # Safety
/// The CPU must support SSE4.1; `Body::check` must hold (see `search_body_sse41`).
#[target_feature(enable = "sse4.1")]
unsafe fn body4<const G: usize, const MONO: bool>(l: &mut Lanes, b: &mut Body) {
    let z = _mm_setzero_si128();
    let (mut w, mut sum, mut lsum, mut over) = ([z; G], [z; G], [z; G], [z; G]);
    let (mut delta, mut m17, mut m18m, mut m18s, mut clip) = ([z; G], [z; G], [z; G], [z; G], [z; G]);
    let mut has_b = [false; G];
    let mut has_clip = [false; G];
    let (mut xo, mut ao, mut bo) = ([[0isize; 4]; G], [[0isize; 4]; G], [[0isize; 4]; G]);
    let lsum0 = l.lsum.map(|v| v as i32);
    for g in 0..G {
        let kind = ld4(&l.kind, g);
        delta[g] = ld4(&l.delta, g);
        m17[g] = _mm_cmpeq_epi32(kind, _mm_set1_epi32(KIND_17));
        m18m[g] = _mm_cmpeq_epi32(kind, _mm_set1_epi32(KIND_18M));
        m18s[g] = _mm_cmpeq_epi32(kind, _mm_set1_epi32(KIND_18S));
        clip[g] = ld4(&l.clip, g);
        has_b[g] = l.kind[g * 4..g * 4 + 4].iter().any(|&k| k != 0);
        has_clip[g] = l.clip[g * 4..g * 4 + 4].iter().any(|&k| k != 0);
        for j in 0..4 {
            xo[g][j] = l.xoff[g * 4 + j] as isize;
            ao[g][j] = l.aoff[g * 4 + j] as isize;
            bo[g][j] = l.boff[g * 4 + j] as isize;
        }
        w[g] = ld4(&l.w, g);
        sum[g] = ld4(&l.sum, g);
        lsum[g] = ld4(&lsum0, g);
        over[g] = ld4(&l.over, g);
    }
    let lim = _mm_set1_epi32(b.limit);
    let row = l.row();
    let (do_sum, do_log) = (b.sum, b.log);
    let seq = b.seq;
    let stride = b.stride;
    for i in b.from..b.to {
        let base = (i * stride) as isize;
        let at = |o: isize| seq[(base + o) as usize];
        let (xm, bm) = if MONO { (_mm_set1_epi32(at(0)), _mm_set1_epi32(at(-2))) } else { (z, z) };
        for g in 0..G {
            let gat = |o: &[isize; 4]| _mm_set_epi32(at(o[3]), at(o[2]), at(o[1]), at(o[0]));
            let x = if MONO { xm } else { gat(&xo[g]) };
            let a = gat(&ao[g]);
            let sam = if has_b[g] {
                let bb = if MONO { bm } else { gat(&bo[g]) };
                let s17 = _mm_sub_epi32(_mm_add_epi32(a, a), bb);
                let s18m = _mm_srai_epi32::<1>(_mm_sub_epi32(_mm_add_epi32(a, _mm_add_epi32(a, a)), bb));
                let s18s = _mm_add_epi32(a, _mm_srai_epi32::<1>(_mm_sub_epi32(a, bb)));
                let s = _mm_blendv_epi8(a, s17, m17[g]);
                let s = _mm_blendv_epi8(s, s18m, m18m[g]);
                _mm_blendv_epi8(s, s18s, m18s[g])
            } else {
                a
            };
            let r = _mm_sub_epi32(x, apply_weight4(w[g], sam));
            let skip = _mm_or_si128(_mm_cmpeq_epi32(sam, z), _mm_cmpeq_epi32(r, z));
            let s = _mm_srai_epi32::<31>(_mm_xor_si128(sam, r));
            let d = _mm_sub_epi32(_mm_xor_si128(delta[g], s), s);
            let wp = _mm_add_epi32(w[g], _mm_andnot_si128(skip, d));
            w[g] = if has_clip[g] {
                let wc = _mm_add_epi32(_mm_xor_si128(w[g], s), _mm_sub_epi32(delta[g], s));
                let wc = _mm_min_epi32(wc, _mm_set1_epi32(1024));
                let wc = _mm_sub_epi32(_mm_xor_si128(wc, s), s);
                let wc = _mm_blendv_epi8(wc, w[g], skip);
                _mm_blendv_epi8(wp, wc, clip[g])
            } else {
                wp
            };
            if do_sum {
                sum[g] = _mm_add_epi32(sum[g], w[g]);
            }
            if do_log {
                let v = log2_4(r);
                lsum[g] = _mm_add_epi32(lsum[g], v);
                over[g] = _mm_or_si128(over[g], over_4(v, r, lim));
            }
            if let Some(st) = b.store.as_deref_mut() {
                let o = i * row + g * 4;
                _mm_storeu_si128(st[o..o + 4].as_mut_ptr() as *mut __m128i, r);
            }
        }
    }
    let mut ls = [0i32; MAX_LANES];
    for g in 0..G {
        st4(&mut l.w, g, w[g]);
        st4(&mut l.sum, g, sum[g]);
        st4(&mut ls, g, lsum[g]);
        st4(&mut l.over, g, over[g]);
    }
    for (d, s) in l.lsum.iter_mut().zip(ls).take(G * 4) {
        *d = s as u32;
    }
}

// ------------------------------------------------------------------------------------------
// a chain of mono passes, one pass per lane (`extra::chain`)
// ------------------------------------------------------------------------------------------

/// Runs the mono passes `passes` (at most 16; terms 1..=8, 17, 18; history in the C ring
/// layout of a pass that starts here) over `buf` in place, one after the other, like
/// `crate::decorr::decorr_mono_buffer` (only the output; the passes' final state is not
/// kept). Returns false (doing nothing) if the CPU lacks AVX2 or the passes do not fit.
///
/// Every pass is one lane; a pass's prediction source `sam` is one of its own earlier inputs,
/// so the lanes' inputs go to a 16-row ring from which `sam` is gathered.
pub fn mono_chain_avx2(buf: &mut [i32], passes: &[DecorrPass]) -> bool {
    if passes.is_empty() || passes.len() > 16 || !passes.iter().all(|p| matches!(p.term, 1..=8 | 17 | 18)) {
        return false;
    }
    if !is_x86_feature_detected!("avx2") {
        return false;
    }
    // SAFETY: AVX2 support was just checked. The kernel's gathers read a local 16-row ring
    // with indices masked to its size; `buf` is accessed by bounds-checked indexing.
    unsafe {
        if passes.len() <= 8 {
            mono_chain8::<1>(buf, passes)
        } else {
            mono_chain8::<2>(buf, passes)
        }
    }
    true
}

/// The chain kernel, skewed: at step `u`, lane (pass) `j` works on sample `u - j`, so its
/// input is lane `j - 1`'s output of the previous step (a lane shift of the previous
/// outputs) and only the weight update chains are left on the critical path. The first `K - 1` steps take the not yet started lanes' inputs from
/// their starting history (and leave their weights alone); after the last sample, lanes run
/// on garbage that is never used.
///
/// # Safety
/// The CPU must support AVX2; `passes` as checked by `mono_chain_avx2` (`8 * V` lanes).
#[target_feature(enable = "avx2")]
unsafe fn mono_chain8<const V: usize>(buf: &mut [i32], passes: &[DecorrPass]) {
    const ROWS: usize = 16;
    let width = 8 * V;
    let k = passes.len();
    let len = buf.len();
    // the ring of the lanes' inputs by step; rows of steps -8..-1 and the prologue rows hold
    // each lane's starting history (`hist(j, q)`: its input at sample q < 0)
    let mut ring = [0i32; ROWS * 16];
    let mut pro = [0i32; 16 * 16];
    let (mut w, mut delta, mut tau, mut kind) = ([0i32; 16], [0i32; 16], [1i32; 16], [0i32; 16]);
    let hist = |p: &DecorrPass, q: i32| -> i32 {
        match p.term {
            17 | 18 if q >= -2 => p.samples_a[(-1 - q) as usize],
            t @ 1..=8 if q >= -t => p.samples_a[(q + t) as usize],
            _ => 0,
        }
    };
    for (j, p) in passes.iter().enumerate() {
        w[j] = p.weight_a;
        delta[j] = p.delta;
        match p.term {
            17 | 18 => kind[j] = p.term,
            t => tau[j] = t,
        }
        for u in -8..k as i32 - 1 {
            let q = u - j as i32;
            if q < 0 {
                let v = hist(p, q);
                if u < 0 {
                    ring[(u + ROWS as i32) as usize * width + j] = v;
                } else {
                    pro[u as usize * 16 + j] = v;
                }
            }
        }
    }
    let z = _mm256_setzero_si256();
    let lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let shift_in = _mm256_setr_epi32(0, 0, 1, 2, 3, 4, 5, 6);
    let seven = _mm256_set1_epi32(7);
    let mask = _mm256_set1_epi32((ROWS * width - 1) as i32);
    let (mut wv, mut dv, mut cv, mut m17, mut m18, mut lane_no) = ([z; V], [z; V], [z; V], [z; V], [z; V], [z; V]);
    let mut has = [false; V];
    for v in 0..V {
        let ld = |a: &[i32; 16]| _mm256_loadu_si256(a[v * 8..v * 8 + 8].as_ptr() as *const __m256i);
        wv[v] = ld(&w);
        dv[v] = ld(&delta);
        lane_no[v] = _mm256_add_epi32(lanes, _mm256_set1_epi32((v * 8) as i32));
        // ring index of `sam`: ((u - tau) mod ROWS) * width + lane = (u * width + c) & mask
        cv[v] = _mm256_add_epi32(_mm256_mullo_epi32(ld(&tau), _mm256_set1_epi32(-(width as i32))), lane_no[v]);
        let kd = ld(&kind);
        m17[v] = _mm256_cmpeq_epi32(kd, _mm256_set1_epi32(17));
        m18[v] = _mm256_cmpeq_epi32(kd, _mm256_set1_epi32(18));
        has[v] = kind[v * 8..v * 8 + 8].iter().any(|&k| k != 0);
    }
    let out_v = (k - 1) / 8;
    let out_lane = _mm256_set1_epi32(((k - 1) % 8) as i32);
    let mut res = [z; V];
    for u in 0..len + k - 1 {
        // this step's lane inputs: the new sample, then the previous step's outputs
        let x0 = _mm256_set1_epi32(if u < len { buf[u] } else { 0 });
        let mut xin = [z; V];
        xin[0] = _mm256_blend_epi32::<1>(_mm256_permutevar8x32_epi32(res[0], shift_in), x0);
        if V == 2 {
            xin[1] = _mm256_blend_epi32::<1>(_mm256_permutevar8x32_epi32(res[1], shift_in), _mm256_permutevar8x32_epi32(res[0], seven));
        }
        let prologue = u + 1 < k;
        let step = _mm256_set1_epi32(u as i32);
        if prologue {
            // lanes not started yet (lane > u): inputs from the starting history
            for v in 0..V {
                let h = _mm256_loadu_si256(pro[u * 16 + v * 8..u * 16 + v * 8 + 8].as_ptr() as *const __m256i);
                xin[v] = _mm256_blendv_epi8(xin[v], h, _mm256_cmpgt_epi32(lane_no[v], step));
            }
        }
        let row = (u % ROWS) * width;
        let prev = ((u + ROWS - 1) % ROWS) * width;
        let prev2 = ((u + ROWS - 2) % ROWS) * width;
        let base = _mm256_set1_epi32((u * width) as i32);
        for v in 0..V {
            let idx = _mm256_and_si256(_mm256_add_epi32(base, cv[v]), mask);
            let a = _mm256_i32gather_epi32::<4>(ring.as_ptr(), idx);
            let sam = if has[v] {
                let a1 = _mm256_loadu_si256(ring[prev + v * 8..prev + v * 8 + 8].as_ptr() as *const __m256i);
                let b1 = _mm256_loadu_si256(ring[prev2 + v * 8..prev2 + v * 8 + 8].as_ptr() as *const __m256i);
                let s17 = _mm256_sub_epi32(_mm256_add_epi32(a1, a1), b1);
                let s18 = _mm256_srai_epi32::<1>(_mm256_sub_epi32(_mm256_add_epi32(a1, _mm256_add_epi32(a1, a1)), b1));
                _mm256_blendv_epi8(_mm256_blendv_epi8(a, s17, m17[v]), s18, m18[v])
            } else {
                a
            };
            _mm256_storeu_si256(ring[row + v * 8..row + v * 8 + 8].as_mut_ptr() as *mut __m256i, xin[v]);
            let r = _mm256_sub_epi32(xin[v], apply_weight8(wv[v], sam));
            let skip = _mm256_or_si256(_mm256_cmpeq_epi32(sam, z), _mm256_cmpeq_epi32(r, z));
            let skip = if prologue { _mm256_or_si256(skip, _mm256_cmpgt_epi32(lane_no[v], step)) } else { skip };
            let s = _mm256_srai_epi32::<31>(_mm256_xor_si256(sam, r));
            let d = _mm256_sub_epi32(_mm256_xor_si256(dv[v], s), s);
            wv[v] = _mm256_add_epi32(wv[v], _mm256_andnot_si256(skip, d));
            res[v] = r;
        }
        if u + 1 >= k {
            buf[u + 1 - k] = _mm256_cvtsi256_si32(_mm256_permutevar8x32_epi32(res[out_v], out_lane));
        }
    }
}
