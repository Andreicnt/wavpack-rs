// x86-64 SSE4.1 kernels, ported from WavPack 5.8.1 pack_x64.S
// (pack_decorr_stereo_pass_x64 and its hard-coded filter idea).
// Copyright (c) 1998 - 2015 Conifer Software. All Rights Reserved.
// Copyright (c) 1998 - 2025 David Bryant. All Rights Reserved.
// Distributed under the BSD Software License (BSD-3-Clause); see
// the LICENSE file for the full license text.
// Rust port and further development: Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic). Licensed under the same BSD-3-Clause terms.

//! Stereo decorrelation with both channels in one SSE register.
//!
//! Lane layout: channel A in 32-bit lane 0, channel B in lane 2 (lanes 1 and 3 are don't-care).
//! That puts each channel in the low half of a 64-bit lane, so `pmuldq` (`_mm_mul_epi32`)
//! yields the *exact* 64-bit products `weight * sample`, and `apply_weight()` is
//! `(product + 512) >> 10` truncated to 32 bits, which a 64-bit *logical* shift gives just as
//! well as an arithmetic one. (libwavpack's MMX code splits the multiply into two 16-bit
//! `pmaddwd`s instead, which is only exact for limited ranges; we need exactness for every
//! input to stay bit-identical to the scalar code.)
//!
//! As in `crate::decorr`, the passes run fused (sample-major), and each pass's state is split
//! into fixed-position registers ([`VRegs`]) and the run-time-indexed ring of terms 1..=8
//! ([`VRing`]), so the weights stay in registers.

use crate::decorr::{fixed_index, STEREO_FIXED, UNPACK_STEREO_FIXED};
use crate::utils::{DecorrPass, MAX_TERM};
use std::arch::x86_64::*;

/// Fixed-position state of one pass.
#[derive(Clone, Copy)]
struct VRegs {
    /// weight_A in lane 0, weight_B in lane 2
    w: __m128i,
    /// `samples_X[0]` and `samples_X[1]` (terms 17, 18 and the negative terms)
    h0: __m128i,
    h1: __m128i,
}

/// `samples_A[j]` / `samples_B[j]` in lanes 0 / 2 (terms 1..=8).
type VRing = [__m128i; 8];

/// Entry point (called only after SSE4.1 was detected). Returns false if nothing was done.
pub fn stereo_decorr(buffer: &mut [i32], passes: &mut [DecorrPass], joint: bool) -> bool {
    if passes.len() > crate::utils::MAX_NTERMS || passes.iter().any(|p| !matches!(p.term, -3..=-1 | 1..=8 | 17 | 18)) {
        return false; // not a valid term list; let the scalar code handle it verbatim
    }
    let delta = passes.first().map_or(0, |p| p.delta);
    let fixed = if passes.iter().all(|p| p.delta == delta) { fixed_index(&STEREO_FIXED, passes) } else { None };
    // SAFETY: the only caller (`crate::simd`, this module is private to it) calls this after
    // `crate::simd::level()` returned Sse41, i.e. `is_x86_feature_detected!("sse4.1")` was
    // true; CPU support for SSE4.1 is the only requirement of these target_feature functions
    // (they access memory through safe slices only).
    unsafe {
        match fixed {
            Some(0) => stereo_fast(buffer, passes, joint, delta),
            Some(1) => stereo_default(buffer, passes, joint, delta),
            Some(2) => stereo_high(buffer, passes, joint, delta),
            Some(3) => stereo_very_high(buffer, passes, joint, delta),
            _ => stereo_generic(buffer, passes, joint),
        }
    }
    true
}

/// # Safety
/// The CPU must support SSE4.1 (checked at run time by `crate::simd::level()`).
#[inline(always)]
unsafe fn load(d: &DecorrPass) -> (VRegs, VRing) {
    let mut h = [_mm_setzero_si128(); 8];
    for (j, v) in h.iter_mut().enumerate() {
        *v = _mm_set_epi32(0, d.samples_b[j], 0, d.samples_a[j]);
    }
    (VRegs { w: _mm_set_epi32(0, d.weight_b, 0, d.weight_a), h0: h[0], h1: h[1] }, h)
}

/// Write the state back, touching exactly the fields the scalar code would have touched.
///
/// # Safety
/// The CPU must support SSE4.1 (checked at run time by `crate::simd::level()`).
#[inline(always)]
unsafe fn store(term: i32, v: &VRegs, ring: &VRing, d: &mut DecorrPass) {
    macro_rules! a {
        ($x:expr) => {
            _mm_extract_epi32::<0>($x)
        };
    }
    macro_rules! b {
        ($x:expr) => {
            _mm_extract_epi32::<2>($x)
        };
    }
    d.weight_a = a!(v.w);
    d.weight_b = b!(v.w);
    match term {
        17 | 18 => {
            d.samples_a[0] = a!(v.h0);
            d.samples_b[0] = b!(v.h0);
            d.samples_a[1] = a!(v.h1);
            d.samples_b[1] = b!(v.h1);
        }
        -1 => d.samples_a[0] = a!(v.h0),
        -2 => d.samples_b[0] = b!(v.h0),
        -3 => {
            d.samples_a[0] = a!(v.h0);
            d.samples_b[0] = b!(v.h0);
        }
        _ => {
            for j in 0..8 {
                d.samples_a[j] = a!(ring[j]);
                d.samples_b[j] = b!(ring[j]);
            }
        }
    }
}

/// One pass on one sample pair `x` (lanes 0 / 2); returns the decorrelated pair.
/// `T` is the term, or 0 for "use `term`" (read at run time).
///
/// # Safety
/// The CPU must support SSE4.1 (checked at run time by `crate::simd::level()`).
#[inline(always)]
unsafe fn step<const T: i32>(term: i32, p: &mut VRegs, ring: &mut VRing, i: usize, x: __m128i, delta: __m128i) -> __m128i {
    let term = if T != 0 { T } else { term };
    let (sam, clip) = match term {
        17 => {
            let sam = _mm_sub_epi32(_mm_add_epi32(p.h0, p.h0), p.h1);
            p.h1 = p.h0;
            p.h0 = x;
            (sam, false)
        }
        18 => {
            let sam = _mm_add_epi32(p.h0, _mm_srai_epi32::<1>(_mm_sub_epi32(p.h0, p.h1)));
            p.h1 = p.h0;
            p.h0 = x;
            (sam, false)
        }
        // -1: A predicts from the previous B input, B from the current A input
        -1 => {
            let xs = _mm_shuffle_epi32::<0b01_00_11_10>(x); // B's sample in lane 0, A's in lane 2
            let sam = _mm_blend_epi16::<0b1111_0000>(p.h0, xs);
            p.h0 = xs;
            (sam, true)
        }
        // -2: B predicts from the previous A input, A from the current B input
        -2 => {
            let xs = _mm_shuffle_epi32::<0b01_00_11_10>(x);
            let sam = _mm_blend_epi16::<0b0000_1111>(p.h0, xs);
            p.h0 = xs;
            (sam, true)
        }
        // -3: both predict from the other channel's previous input
        -3 => {
            let xs = _mm_shuffle_epi32::<0b01_00_11_10>(x);
            let sam = p.h0;
            p.h0 = xs;
            (sam, true)
        }
        _ => {
            let sam = ring[i & 7];
            ring[(i + term as usize) & 7] = x;
            (sam, false)
        }
    };

    // apply_weight(): exact 64-bit products in the 64-bit lanes
    let prod = _mm_mul_epi32(p.w, sam);
    let aw = _mm_srli_epi64::<10>(_mm_add_epi64(prod, _mm_set1_epi64x(512)));
    let out = _mm_sub_epi32(x, aw);

    // update_weight() / update_weight_clip(): only when sam != 0 && out != 0
    let zero = _mm_setzero_si128();
    let skip = _mm_or_si128(_mm_cmpeq_epi32(sam, zero), _mm_cmpeq_epi32(out, zero));
    let s = _mm_srai_epi32::<31>(_mm_xor_si128(sam, out));
    if clip {
        let w = _mm_add_epi32(_mm_xor_si128(p.w, s), _mm_sub_epi32(delta, s));
        let w = _mm_min_epi32(w, _mm_set1_epi32(1024));
        let w = _mm_sub_epi32(_mm_xor_si128(w, s), s);
        p.w = _mm_blendv_epi8(w, p.w, skip);
    } else {
        let d = _mm_sub_epi32(_mm_xor_si128(delta, s), s);
        p.w = _mm_add_epi32(p.w, _mm_andnot_si128(skip, d));
    }
    out
}

/// Load one interleaved pair (with the joint-stereo transform) into lanes 0 / 2.
///
/// # Safety
/// The CPU must support SSE4.1 (checked at run time by `crate::simd::level()`).
#[inline(always)]
unsafe fn load_pair(p: &[i32], joint: bool) -> __m128i {
    let (mut l, mut r) = (p[0], p[1]);
    if joint {
        l = l.wrapping_sub(r);
        r = r.wrapping_add(l >> 1);
    }
    _mm_set_epi32(r, r, l, l)
}

/// # Safety
/// The CPU must support SSE4.1 (checked at run time by `crate::simd::level()`).
#[inline(always)]
unsafe fn store_pair(p: &mut [i32], x: __m128i) {
    p[0] = _mm_cvtsi128_si32(x);
    p[1] = _mm_extract_epi32::<2>(x);
}

macro_rules! stereo_kernel {
    ($name:ident, [$(($t:literal, $v:ident, $h:ident, $idx:literal)),+]) => {
        /// # Safety
        /// The CPU must support SSE4.1 (checked at run time by `crate::simd::level()`).
        #[target_feature(enable = "sse4.1")]
        unsafe fn $name(buf: &mut [i32], passes: &mut [DecorrPass], joint: bool, delta: i32) {
            let delta = _mm_set1_epi32(delta);
            $( let (mut $v, mut $h) = load(&passes[$idx]); )+
            for (i, p) in buf.chunks_exact_mut(2).enumerate() {
                let x = load_pair(p, joint);
                $( let x = step::<$t>($t, &mut $v, &mut $h, i, x, delta); )+
                store_pair(p, x);
            }
            $( store($t, &$v, &$h, &mut passes[$idx]); )+
        }
    };
}

stereo_kernel!(stereo_fast, [(18, a, ha, 0), (17, b, hb, 1)]);
stereo_kernel!(stereo_default, [(18, a, ha, 0), (18, b, hb, 1), (2, c, hc, 2), (17, d, hd, 3), (3, e, he, 4)]);
stereo_kernel!(
    stereo_high,
    [
        (18, a, ha, 0), (18, b, hb, 1), (18, c, hc, 2), (-2, d, hd, 3), (2, e, he, 4),
        (3, f, hf, 5), (5, g, hg, 6), (-1, h, hh, 7), (17, j, hj, 8), (4, k, hk, 9)
    ]
);
stereo_kernel!(
    stereo_very_high,
    [
        (18, a, ha, 0), (18, b, hb, 1), (2, c, hc, 2), (3, d, hd, 3), (-2, e, he, 4), (18, f, hf, 5),
        (2, g, hg, 6), (4, h, hh, 7), (7, j, hj, 8), (5, k, hk, 9), (3, l, hl, 10), (6, m, hm, 11),
        (8, n, hn, 12), (-1, o, ho, 13), (18, p, hp, 14), (2, q, hq, 15)
    ]
);

/// Any (valid) term list and deltas, terms dispatched at run time.
///
/// # Safety
/// The CPU must support SSE4.1 (checked at run time by `crate::simd::level()`).
#[target_feature(enable = "sse4.1")]
unsafe fn stereo_generic(buf: &mut [i32], passes: &mut [DecorrPass], joint: bool) {
    // (at most MAX_NTERMS passes: checked by the entry point)
    let z = _mm_setzero_si128();
    let mut all = [(0i32, z, VRegs { w: z, h0: z, h1: z }, [z; 8]); crate::utils::MAX_NTERMS];
    let st = &mut all[..passes.len()];
    for (s, d) in st.iter_mut().zip(passes.iter()) {
        let (r, h) = load(d);
        *s = (d.term, _mm_set1_epi32(d.delta), r, h);
    }
    for (i, p) in buf.chunks_exact_mut(2).enumerate() {
        let mut x = load_pair(p, joint);
        for (term, delta, r, h) in st.iter_mut() {
            x = step::<0>(*term, r, h, i, x, *delta);
        }
        store_pair(p, x);
    }
    for ((term, _, r, h), d) in st.iter().zip(passes.iter_mut()) {
        store(*term, r, h, d);
    }
}

// ------------------------------------------------------------------------------------------
// decoder (unpack.c decorr_stereo_pass(), unpack_x64.S unpack_decorr_stereo_pass_cont)
// ------------------------------------------------------------------------------------------

/// Entry point for the decoder (called only after SSE4.1 was detected). Returns false if
/// nothing was done.
pub fn unpack_stereo_decorr(buffer: &mut [i32], passes: &mut [DecorrPass]) -> bool {
    if passes.iter().any(|p| !matches!(p.term, -3..=-1 | 1..=8 | 17 | 18)) {
        return false; // not a valid term list; let the scalar code handle it verbatim
    }
    let delta = passes.first().map_or(0, |p| p.delta);
    let fixed = if passes.iter().all(|p| p.delta == delta) { fixed_index(&UNPACK_STEREO_FIXED, passes) } else { None };
    // SAFETY: the only caller (`crate::simd`, this module is private to it) calls this after
    // `crate::simd::level()` returned Sse41, i.e. `is_x86_feature_detected!("sse4.1")` was
    // true; CPU support for SSE4.1 is the only requirement of these target_feature functions
    // (they access memory through safe slices only).
    unsafe {
        match fixed {
            Some(0) => unpack_stereo_fast(buffer, passes, delta),
            Some(1) => unpack_stereo_default(buffer, passes, delta),
            Some(2) => unpack_stereo_high(buffer, passes, delta),
            Some(3) => unpack_stereo_very_high(buffer, passes, delta),
            _ => unpack_stereo_generic(buffer, passes),
        }
    }
    true
}

/// `apply_weight(w, sam)` in lanes 0 and 2 (exact, see the module documentation).
///
/// # Safety
/// The CPU must support SSE4.1 (checked at run time by `crate::simd::level()`).
#[inline(always)]
unsafe fn apply_weight2(w: __m128i, sam: __m128i) -> __m128i {
    _mm_srli_epi64::<10>(_mm_add_epi64(_mm_mul_epi32(w, sam), _mm_set1_epi64x(512)))
}

/// One decoder pass on one residual pair `x` (lanes 0 / 2); returns the restored pair.
/// `T` is the term, or 0 for "use `term`".
///
/// # Safety
/// The CPU must support SSE4.1 (checked at run time by `crate::simd::level()`).
#[inline(always)]
unsafe fn unpack_step<const T: i32>(term: i32, p: &mut VRegs, ring: &mut VRing, i: usize, x: __m128i, delta: __m128i) -> __m128i {
    let term = if T != 0 { T } else { term };
    let (sam, out, clip) = match term {
        17 | 18 => {
            let sam = if term == 17 {
                _mm_sub_epi32(_mm_add_epi32(p.h0, p.h0), p.h1)
            } else {
                _mm_add_epi32(p.h0, _mm_srai_epi32::<1>(_mm_sub_epi32(p.h0, p.h1)))
            };
            let out = _mm_add_epi32(x, apply_weight2(p.w, sam));
            p.h1 = p.h0;
            p.h0 = out;
            (sam, out, false)
        }
        // -1: A from samples_A[0]; then B from A's *restored* sample; samples_A[0] = B's
        -1 => {
            let first = _mm_add_epi32(x, apply_weight2(p.w, p.h0));
            let sam = _mm_blend_epi16::<0b1111_0000>(p.h0, _mm_shuffle_epi32::<0b00_00_00_00>(first));
            let out = _mm_add_epi32(x, apply_weight2(p.w, sam));
            p.h0 = _mm_shuffle_epi32::<0b01_00_11_10>(out);
            (sam, out, true)
        }
        // -2: B from samples_B[0]; then A from B's restored sample; samples_B[0] = A's
        -2 => {
            let first = _mm_add_epi32(x, apply_weight2(p.w, p.h0));
            let sam = _mm_blend_epi16::<0b0000_1111>(p.h0, _mm_shuffle_epi32::<0b10_10_10_10>(first));
            let out = _mm_add_epi32(x, apply_weight2(p.w, sam));
            p.h0 = _mm_shuffle_epi32::<0b01_00_11_10>(out);
            (sam, out, true)
        }
        // -3: both from the stored samples, which then take the other channel's result
        -3 => {
            let sam = p.h0;
            let out = _mm_add_epi32(x, apply_weight2(p.w, sam));
            p.h0 = _mm_shuffle_epi32::<0b01_00_11_10>(out);
            (sam, out, true)
        }
        _ => {
            let sam = ring[i & 7];
            let out = _mm_add_epi32(x, apply_weight2(p.w, sam));
            ring[(i + term as usize) & 7] = out;
            (sam, out, false)
        }
    };

    // update_weight() / update_weight_clip() with (sam, residual): only when both are != 0
    let zero = _mm_setzero_si128();
    let skip = _mm_or_si128(_mm_cmpeq_epi32(sam, zero), _mm_cmpeq_epi32(x, zero));
    let s = _mm_srai_epi32::<31>(_mm_xor_si128(sam, x));
    if clip {
        let w = _mm_add_epi32(_mm_xor_si128(p.w, s), _mm_sub_epi32(delta, s));
        let w = _mm_min_epi32(w, _mm_set1_epi32(1024));
        let w = _mm_sub_epi32(_mm_xor_si128(w, s), s);
        p.w = _mm_blendv_epi8(w, p.w, skip);
    } else {
        let d = _mm_sub_epi32(_mm_xor_si128(delta, s), s);
        p.w = _mm_add_epi32(p.w, _mm_andnot_si128(skip, d));
    }
    out
}

macro_rules! unpack_stereo_kernel {
    ($name:ident, [$(($t:literal, $v:ident, $h:ident, $idx:literal)),+]) => {
        /// # Safety
        /// The CPU must support SSE4.1 (checked at run time by `crate::simd::level()`).
        #[target_feature(enable = "sse4.1")]
        unsafe fn $name(buf: &mut [i32], passes: &mut [DecorrPass], delta: i32) {
            let delta = _mm_set1_epi32(delta);
            $( let (mut $v, mut $h) = load(&passes[$idx]); )+
            for (i, p) in buf.chunks_exact_mut(2).enumerate() {
                let x = _mm_set_epi32(p[1], p[1], p[0], p[0]);
                $( let x = unpack_step::<$t>($t, &mut $v, &mut $h, i, x, delta); )+
                store_pair(p, x);
            }
            $( store($t, &$v, &$h, &mut passes[$idx]); )+
        }
    };
}

unpack_stereo_kernel!(unpack_stereo_fast, [(17, a, ha, 0), (18, b, hb, 1)]);
unpack_stereo_kernel!(unpack_stereo_default, [(3, a, ha, 0), (17, b, hb, 1), (2, c, hc, 2), (18, d, hd, 3), (18, e, he, 4)]);
unpack_stereo_kernel!(
    unpack_stereo_high,
    [
        (4, a, ha, 0), (17, b, hb, 1), (-1, c, hc, 2), (5, d, hd, 3), (3, e, he, 4),
        (2, f, hf, 5), (-2, g, hg, 6), (18, h, hh, 7), (18, j, hj, 8), (18, k, hk, 9)
    ]
);
unpack_stereo_kernel!(
    unpack_stereo_very_high,
    [
        (2, a, ha, 0), (18, b, hb, 1), (-1, c, hc, 2), (8, d, hd, 3), (6, e, he, 4), (3, f, hf, 5),
        (5, g, hg, 6), (7, h, hh, 7), (4, j, hj, 8), (2, k, hk, 9), (18, l, hl, 10), (-2, m, hm, 11),
        (3, n, hn, 12), (2, o, ho, 13), (18, p, hp, 14), (18, q, hq, 15)
    ]
);

/// Any (valid) term list and deltas, terms dispatched at run time.
///
/// # Safety
/// The CPU must support SSE4.1 (checked at run time by `crate::simd::level()`).
#[target_feature(enable = "sse4.1")]
unsafe fn unpack_stereo_generic(buf: &mut [i32], passes: &mut [DecorrPass]) {
    let mut st: Vec<(i32, __m128i, VRegs, VRing)> = Vec::with_capacity(passes.len());
    for d in passes.iter() {
        let (r, h) = load(d);
        st.push((d.term, _mm_set1_epi32(d.delta), r, h));
    }
    for (i, p) in buf.chunks_exact_mut(2).enumerate() {
        let mut x = _mm_set_epi32(p[1], p[1], p[0], p[0]);
        for (term, delta, r, h) in st.iter_mut() {
            x = unpack_step::<0>(*term, r, h, i, x, *delta);
        }
        store_pair(p, x);
    }
    for ((term, _, r, h), d) in st.iter().zip(passes.iter_mut()) {
        store(*term, r, h, d);
    }
}

const _: () = assert!(MAX_TERM == 8);
