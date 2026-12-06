// aarch64 NEON kernels: the SSE4.1 kernels of `x86.rs` (ported from WavPack 5.8.1
// pack_x64.S / unpack_x64.S) expressed with NEON intrinsics.
// Copyright (c) 1998 - 2015 Conifer Software. All Rights Reserved.
// Copyright (c) 1998 - 2025 David Bryant. All Rights Reserved.
// Distributed under the BSD Software License (BSD-3-Clause); see
// the LICENSE file for the full license text.
// Rust port and further development: Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic). Licensed under the same BSD-3-Clause terms.

//! Stereo decorrelation (encoder and decoder) with both channels in one 64-bit NEON
//! register: channel A in lane 0, channel B in lane 1 of an `int32x2_t`.
//!
//! `apply_weight()` is exact: `vmull_s32` gives the full 64-bit products and `vrshrn_n_s64::<10>`
//! is precisely `(product + 512) >> 10` truncated to 32 bits. Everything else (zero tests,
//! sign masks, clipping, selects) maps one-to-one onto the SSE4.1 code and onto the scalar
//! reference in `crate::decorr`, so the results are bit-identical to both.
//!
//! NEON is part of the aarch64 baseline, so no run-time detection is needed.

use crate::decorr::{fixed_index, STEREO_FIXED, UNPACK_STEREO_FIXED};
use crate::utils::DecorrPass;
use std::arch::aarch64::*;

/// Fixed-position state of one pass (A in lane 0, B in lane 1).
#[derive(Clone, Copy)]
struct VRegs {
    w: int32x2_t,
    h0: int32x2_t,
    h1: int32x2_t,
}

/// samples_A[j] / samples_B[j] (terms 1..=8).
type VRing = [int32x2_t; 8];

fn valid(passes: &[DecorrPass]) -> bool {
    passes.iter().all(|p| matches!(p.term, -3..=-1 | 1..=8 | 17 | 18))
}

/// Encoder entry point. Returns false if nothing was done.
pub fn stereo_decorr(buffer: &mut [i32], passes: &mut [DecorrPass], joint: bool) -> bool {
    if !valid(passes) || passes.len() > crate::utils::MAX_NTERMS {
        return false; // not a valid term list; let the scalar code handle it verbatim
    }
    let delta = passes.first().map_or(0, |p| p.delta);
    let fixed = if passes.iter().all(|p| p.delta == delta) { fixed_index(&STEREO_FIXED, passes) } else { None };
    // SAFETY: NEON is a mandatory part of the aarch64 target (enabled in its baseline
    // features), which is the only requirement of these target_feature functions.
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

/// Decoder entry point. Returns false if nothing was done.
pub fn unpack_stereo_decorr(buffer: &mut [i32], passes: &mut [DecorrPass]) -> bool {
    if !valid(passes) {
        return false;
    }
    let delta = passes.first().map_or(0, |p| p.delta);
    let fixed = if passes.iter().all(|p| p.delta == delta) { fixed_index(&UNPACK_STEREO_FIXED, passes) } else { None };
    // SAFETY: as in `stereo_decorr` (NEON is part of the aarch64 baseline).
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

/// `[a, b]`
///
/// # Safety
/// The CPU must support NEON (always true on aarch64).
#[inline(always)]
unsafe fn pair(a: i32, b: i32) -> int32x2_t {
    vset_lane_s32::<1>(b, vdup_n_s32(a))
}

/// All-ones in lane 1: `vbsl_s32(LANE1, x, y)` takes lane 0 from `y` and lane 1 from `x`.
///
/// # Safety
/// The CPU must support NEON (always true on aarch64).
#[inline(always)]
unsafe fn lane1() -> uint32x2_t {
    vcreate_u32(0xffff_ffff_0000_0000)
}

/// # Safety
/// The CPU must support NEON (always true on aarch64).
#[inline(always)]
unsafe fn load(d: &DecorrPass) -> (VRegs, VRing) {
    let mut h = [vdup_n_s32(0); 8];
    for (j, v) in h.iter_mut().enumerate() {
        *v = pair(d.samples_a[j], d.samples_b[j]);
    }
    (VRegs { w: pair(d.weight_a, d.weight_b), h0: h[0], h1: h[1] }, h)
}

/// Write the state back, touching exactly the fields the scalar code would have touched.
///
/// # Safety
/// The CPU must support NEON (always true on aarch64).
#[inline(always)]
unsafe fn store(term: i32, v: &VRegs, ring: &VRing, d: &mut DecorrPass) {
    let a = |x: int32x2_t| vget_lane_s32::<0>(x);
    let b = |x: int32x2_t| vget_lane_s32::<1>(x);
    d.weight_a = a(v.w);
    d.weight_b = b(v.w);
    match term {
        17 | 18 => {
            d.samples_a[0] = a(v.h0);
            d.samples_b[0] = b(v.h0);
            d.samples_a[1] = a(v.h1);
            d.samples_b[1] = b(v.h1);
        }
        -1 => d.samples_a[0] = a(v.h0),
        -2 => d.samples_b[0] = b(v.h0),
        -3 => {
            d.samples_a[0] = a(v.h0);
            d.samples_b[0] = b(v.h0);
        }
        _ => {
            for j in 0..8 {
                d.samples_a[j] = a(ring[j]);
                d.samples_b[j] = b(ring[j]);
            }
        }
    }
}

/// apply_weight() on both lanes (exact).
///
/// # Safety
/// The CPU must support NEON (always true on aarch64).
#[inline(always)]
unsafe fn apply_weight2(w: int32x2_t, sam: int32x2_t) -> int32x2_t {
    vrshrn_n_s64::<10>(vmull_s32(w, sam))
}

/// update_weight() / update_weight_clip() on both lanes, with (source, result).
///
/// # Safety
/// The CPU must support NEON (always true on aarch64).
#[inline(always)]
unsafe fn update(w: int32x2_t, delta: int32x2_t, source: int32x2_t, result: int32x2_t, clip: bool) -> int32x2_t {
    let zero = vdup_n_s32(0);
    let skip = vorr_u32(vceq_s32(source, zero), vceq_s32(result, zero));
    let s = vshr_n_s32::<31>(veor_s32(source, result));
    let nw = if clip {
        let x = vadd_s32(veor_s32(w, s), vsub_s32(delta, s));
        let x = vmin_s32(x, vdup_n_s32(1024));
        vsub_s32(veor_s32(x, s), s)
    } else {
        vadd_s32(w, vsub_s32(veor_s32(delta, s), s))
    };
    vbsl_s32(skip, w, nw)
}

/// Encoder: one pass on one sample pair `x`; returns the decorrelated pair.
/// `T` is the term, or 0 for "use `term`".
///
/// # Safety
/// The CPU must support NEON (always true on aarch64).
#[inline(always)]
unsafe fn step<const T: i32>(term: i32, p: &mut VRegs, ring: &mut VRing, i: usize, x: int32x2_t, delta: int32x2_t) -> int32x2_t {
    let term = if T != 0 { T } else { term };
    let (sam, clip) = match term {
        17 => {
            let sam = vsub_s32(vadd_s32(p.h0, p.h0), p.h1);
            p.h1 = p.h0;
            p.h0 = x;
            (sam, false)
        }
        18 => {
            let sam = vadd_s32(p.h0, vshr_n_s32::<1>(vsub_s32(p.h0, p.h1)));
            p.h1 = p.h0;
            p.h0 = x;
            (sam, false)
        }
        // -1: A predicts from the previous B input, B from the current A input
        -1 => {
            let xs = vrev64_s32(x);
            let sam = vbsl_s32(lane1(), xs, p.h0);
            p.h0 = xs;
            (sam, true)
        }
        // -2: B predicts from the previous A input, A from the current B input
        -2 => {
            let xs = vrev64_s32(x);
            let sam = vbsl_s32(lane1(), p.h0, xs);
            p.h0 = xs;
            (sam, true)
        }
        // -3: both predict from the other channel's previous input
        -3 => {
            let sam = p.h0;
            p.h0 = vrev64_s32(x);
            (sam, true)
        }
        _ => {
            let sam = ring[i & 7];
            ring[(i + term as usize) & 7] = x;
            (sam, false)
        }
    };
    let out = vsub_s32(x, apply_weight2(p.w, sam));
    p.w = update(p.w, delta, sam, out, clip);
    out
}

/// Decoder: one pass on one residual pair `x`; returns the restored pair.
///
/// # Safety
/// The CPU must support NEON (always true on aarch64).
#[inline(always)]
unsafe fn unpack_step<const T: i32>(term: i32, p: &mut VRegs, ring: &mut VRing, i: usize, x: int32x2_t, delta: int32x2_t) -> int32x2_t {
    let term = if T != 0 { T } else { term };
    let (sam, out, clip) = match term {
        17 | 18 => {
            let sam = if term == 17 {
                vsub_s32(vadd_s32(p.h0, p.h0), p.h1)
            } else {
                vadd_s32(p.h0, vshr_n_s32::<1>(vsub_s32(p.h0, p.h1)))
            };
            let out = vadd_s32(x, apply_weight2(p.w, sam));
            p.h1 = p.h0;
            p.h0 = out;
            (sam, out, false)
        }
        // -1: A from samples_A[0]; then B from A's restored sample; samples_A[0] = B's
        -1 => {
            let first = vadd_s32(x, apply_weight2(p.w, p.h0));
            let sam = vbsl_s32(lane1(), vdup_lane_s32::<0>(first), p.h0);
            let out = vadd_s32(x, apply_weight2(p.w, sam));
            p.h0 = vrev64_s32(out);
            (sam, out, true)
        }
        // -2: B from samples_B[0]; then A from B's restored sample; samples_B[0] = A's
        -2 => {
            let first = vadd_s32(x, apply_weight2(p.w, p.h0));
            let sam = vbsl_s32(lane1(), p.h0, vdup_lane_s32::<1>(first));
            let out = vadd_s32(x, apply_weight2(p.w, sam));
            p.h0 = vrev64_s32(out);
            (sam, out, true)
        }
        -3 => {
            let sam = p.h0;
            let out = vadd_s32(x, apply_weight2(p.w, sam));
            p.h0 = vrev64_s32(out);
            (sam, out, true)
        }
        _ => {
            let sam = ring[i & 7];
            let out = vadd_s32(x, apply_weight2(p.w, sam));
            ring[(i + term as usize) & 7] = out;
            (sam, out, false)
        }
    };
    p.w = update(p.w, delta, sam, x, clip);
    out
}

/// # Safety
/// The CPU must support NEON (always true on aarch64).
#[inline(always)]
unsafe fn load_pair(p: &[i32], joint: bool) -> int32x2_t {
    let (mut l, mut r) = (p[0], p[1]);
    if joint {
        l = l.wrapping_sub(r);
        r = r.wrapping_add(l >> 1);
    }
    pair(l, r)
}

/// # Safety
/// The CPU must support NEON (always true on aarch64).
#[inline(always)]
unsafe fn store_pair(p: &mut [i32], x: int32x2_t) {
    p[0] = vget_lane_s32::<0>(x);
    p[1] = vget_lane_s32::<1>(x);
}

macro_rules! kernels {
    ($name:ident, $uname:ident, [$(($t:literal, $v:ident, $h:ident, $idx:literal)),+],
     [$(($ut:literal, $uv:ident, $uh:ident, $uidx:literal)),+]) => {
        /// # Safety
        /// The CPU must support NEON (always true on aarch64).
        #[target_feature(enable = "neon")]
        unsafe fn $name(buf: &mut [i32], passes: &mut [DecorrPass], joint: bool, delta: i32) {
            let delta = vdup_n_s32(delta);
            $( let (mut $v, mut $h) = load(&passes[$idx]); )+
            for (i, p) in buf.chunks_exact_mut(2).enumerate() {
                let x = load_pair(p, joint);
                $( let x = step::<$t>($t, &mut $v, &mut $h, i, x, delta); )+
                store_pair(p, x);
            }
            $( store($t, &$v, &$h, &mut passes[$idx]); )+
        }

        /// # Safety
        /// The CPU must support NEON (always true on aarch64).
        #[target_feature(enable = "neon")]
        unsafe fn $uname(buf: &mut [i32], passes: &mut [DecorrPass], delta: i32) {
            let delta = vdup_n_s32(delta);
            $( let (mut $uv, mut $uh) = load(&passes[$uidx]); )+
            for (i, p) in buf.chunks_exact_mut(2).enumerate() {
                let x = pair(p[0], p[1]);
                $( let x = unpack_step::<$ut>($ut, &mut $uv, &mut $uh, i, x, delta); )+
                store_pair(p, x);
            }
            $( store($ut, &$uv, &$uh, &mut passes[$uidx]); )+
        }
    };
}

kernels!(stereo_fast, unpack_stereo_fast, [(18, a, ha, 0), (17, b, hb, 1)], [(17, a, ha, 0), (18, b, hb, 1)]);
kernels!(
    stereo_default,
    unpack_stereo_default,
    [(18, a, ha, 0), (18, b, hb, 1), (2, c, hc, 2), (17, d, hd, 3), (3, e, he, 4)],
    [(3, a, ha, 0), (17, b, hb, 1), (2, c, hc, 2), (18, d, hd, 3), (18, e, he, 4)]
);
kernels!(
    stereo_high,
    unpack_stereo_high,
    [
        (18, a, ha, 0), (18, b, hb, 1), (18, c, hc, 2), (-2, d, hd, 3), (2, e, he, 4),
        (3, f, hf, 5), (5, g, hg, 6), (-1, h, hh, 7), (17, j, hj, 8), (4, k, hk, 9)
    ],
    [
        (4, a, ha, 0), (17, b, hb, 1), (-1, c, hc, 2), (5, d, hd, 3), (3, e, he, 4),
        (2, f, hf, 5), (-2, g, hg, 6), (18, h, hh, 7), (18, j, hj, 8), (18, k, hk, 9)
    ]
);
kernels!(
    stereo_very_high,
    unpack_stereo_very_high,
    [
        (18, a, ha, 0), (18, b, hb, 1), (2, c, hc, 2), (3, d, hd, 3), (-2, e, he, 4), (18, f, hf, 5),
        (2, g, hg, 6), (4, h, hh, 7), (7, j, hj, 8), (5, k, hk, 9), (3, l, hl, 10), (6, m, hm, 11),
        (8, n, hn, 12), (-1, o, ho, 13), (18, p, hp, 14), (2, q, hq, 15)
    ],
    [
        (2, a, ha, 0), (18, b, hb, 1), (-1, c, hc, 2), (8, d, hd, 3), (6, e, he, 4), (3, f, hf, 5),
        (5, g, hg, 6), (7, h, hh, 7), (4, j, hj, 8), (2, k, hk, 9), (18, l, hl, 10), (-2, m, hm, 11),
        (3, n, hn, 12), (2, o, ho, 13), (18, p, hp, 14), (18, q, hq, 15)
    ]
);

/// # Safety
/// The CPU must support NEON (always true on aarch64).
#[target_feature(enable = "neon")]
unsafe fn stereo_generic(buf: &mut [i32], passes: &mut [DecorrPass], joint: bool) {
    // (at most MAX_NTERMS passes: checked by the entry point)
    let z = vdup_n_s32(0);
    let mut all = [(0i32, z, VRegs { w: z, h0: z, h1: z }, [z; 8]); crate::utils::MAX_NTERMS];
    let st = &mut all[..passes.len()];
    for (s, d) in st.iter_mut().zip(passes.iter()) {
        let (r, h) = load(d);
        *s = (d.term, vdup_n_s32(d.delta), r, h);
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

/// # Safety
/// The CPU must support NEON (always true on aarch64).
#[target_feature(enable = "neon")]
unsafe fn unpack_stereo_generic(buf: &mut [i32], passes: &mut [DecorrPass]) {
    let mut st: Vec<(i32, int32x2_t, VRegs, VRing)> = Vec::with_capacity(passes.len());
    for d in passes.iter() {
        let (r, h) = load(d);
        st.push((d.term, vdup_n_s32(d.delta), r, h));
    }
    for (i, p) in buf.chunks_exact_mut(2).enumerate() {
        let mut x = pair(p[0], p[1]);
        for (term, delta, r, h) in st.iter_mut() {
            x = unpack_step::<0>(*term, r, h, i, x, *delta);
        }
        store_pair(p, x);
    }
    for ((term, _, r, h), d) in st.iter().zip(passes.iter_mut()) {
        store(*term, r, h, d);
    }
}
