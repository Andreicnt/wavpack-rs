// WavPack encoder decorrelation kernels, ported to Rust from WavPack 5.8.1
// (pack.c: decorr_mono_buffer(), decorr_stereo_pass(); the hard-coded filter loops of
// pack_x64.S).
// Copyright (c) 1998 - 2013 Conifer Software. All Rights Reserved.
// Copyright (c) 1998 - 2025 David Bryant. All Rights Reserved.
// Distributed under the BSD Software License (BSD-3-Clause); see
// the LICENSE file for the full license text.
// Rust port and further development: Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic). Licensed under the same BSD-3-Clause terms.

//! Decorrelation of one block for the normal (non-"extra") modes, and the per-term steps
//! shared with the filter search in `extra.rs`.
//!
//! libwavpack's x86-64 assembly gets its speed from *hard-coded filters*: for the default
//! term list of each mode it runs a loop with the terms baked in. We do the same with
//! const-generic per-term steps instead of assembly, and additionally run the stereo passes
//! *fused* (sample-major: every pass for sample n, then sample n+1) instead of one pass over
//! the whole block at a time. Each pass only depends on its own state and on the previous
//! pass's output for the same sample, so the order change cannot alter any result, but it
//! turns a latency-bound loop (one weight-update chain at a time) into a throughput-bound
//! one (all passes' chains in flight).
//!
//! A pass's state is split in two locals: [`Regs`] (weights and the two most recent samples,
//! only ever accessed at fixed positions, so the compiler keeps them in registers) and
//! [`Ring`] (the 8-entry history of terms 1..=8, indexed by sample position, which lives in
//! memory). Keeping the weights out of an array that is indexed at run time is what keeps
//! them out of memory, and they are on the critical path.
//!
//! Every kernel here computes exactly what pack.c's C code computes, sample for sample;
//! the SIMD kernels in `crate::simd` must in turn match these bit for bit.
//!
//! The decoder side (`unpack_*`) is built the same way from unpack.c's
//! `decorr_mono_pass()` / `decorr_stereo_pass()` and unpack_x64.S: the passes run in stream
//! order (the encoder's lists reversed), and each adds its prediction back.
//!
//! C correspondence: `mono_step` / `decorr_mono_buffer` = pack.c `decorr_mono_buffer()`
//! (its loop body per term); `stereo_step` / `decorr_stereo_pass` = pack.c
//! `decorr_stereo_pass()`; the `*_FIXED` lists and kernels = the hard-coded filter loops of
//! pack_x64.S / unpack_x64.S; `unpack_mono_step` / `unpack_stereo_step` = unpack.c
//! `decorr_mono_pass()` / `decorr_stereo_pass()`.

use crate::utils::*;

/// The fixed-position part of a pass's state.
#[derive(Clone, Copy)]
pub(crate) struct Regs {
    pub delta: i32,
    pub wa: i32,
    pub wb: i32,
    /// `samples_A[0]`, `samples_A[1]`, `samples_B[0]`, `samples_B[1]`
    pub a0: i32,
    pub a1: i32,
    pub b0: i32,
    pub b1: i32,
}

/// The run-time-indexed history of terms 1..=8 (samples_A / samples_B).
#[derive(Clone, Copy)]
pub(crate) struct Ring {
    pub a: [i32; 8],
    pub b: [i32; 8],
}

impl Regs {
    #[inline(always)]
    pub fn load(d: &DecorrPass) -> Self {
        Regs {
            delta: d.delta,
            wa: d.weight_a,
            wb: d.weight_b,
            a0: d.samples_a[0],
            a1: d.samples_a[1],
            b0: d.samples_b[0],
            b1: d.samples_b[1],
        }
    }
}

impl Ring {
    #[inline(always)]
    pub fn load(d: &DecorrPass) -> Self {
        Ring { a: d.samples_a, b: d.samples_b }
    }
}

/// Write a pass's state back. Terms 1..=8 keep their history in the ring, all others in the
/// fixed slots; either way every field holds what the scalar C code would have left there.
#[inline(always)]
pub(crate) fn store(term: i32, r: &Regs, ring: &Ring, d: &mut DecorrPass) {
    d.weight_a = r.wa;
    d.weight_b = r.wb;
    if (1..=MAX_TERM).contains(&term) {
        d.samples_a = ring.a;
        d.samples_b = ring.b;
    } else {
        d.samples_a[0] = r.a0;
        d.samples_a[1] = r.a1;
        d.samples_b[0] = r.b0;
        d.samples_b[1] = r.b1;
    }
}

// ------------------------------------------------------------------------------------------
// per-term steps
// ------------------------------------------------------------------------------------------

/// One mono pass on one sample (`T` the term). `i` is the sample index within the block: the
/// ring position for terms 1..=8 is `i & 7`, exactly as in pack.c.
#[inline(always)]
pub(crate) fn mono_step<const T: i32>(r: &mut Regs, ring: &mut [i32; 8], i: usize, code: i32, delta: i32) -> i32 {
    let sam;
    if T > MAX_TERM {
        sam = if T & 1 != 0 {
            r.a0.wrapping_mul(2).wrapping_sub(r.a1)
        } else {
            (r.a0.wrapping_mul(3).wrapping_sub(r.a1)) >> 1
        };
        r.a1 = r.a0;
        r.a0 = code;
    } else {
        sam = ring[i & 7];
        ring[(i + T as usize) & 7] = code;
    }
    let out = code.wrapping_sub(apply_weight(r.wa, sam));
    update_weight(&mut r.wa, delta, sam, out);
    out
}

/// One stereo pass on one sample pair (in place). Semantics of decorr_stereo_pass().
#[inline(always)]
pub(crate) fn stereo_step<const T: i32>(r: &mut Regs, ring: &mut Ring, i: usize, left: &mut i32, right: &mut i32, delta: i32) {
    let (l, rr) = (*left, *right);
    match T {
        17 | 18 => {
            let (sa, sb) = if T == 17 {
                (r.a0.wrapping_mul(2).wrapping_sub(r.a1), r.b0.wrapping_mul(2).wrapping_sub(r.b1))
            } else {
                (r.a0.wrapping_add((r.a0.wrapping_sub(r.a1)) >> 1), r.b0.wrapping_add((r.b0.wrapping_sub(r.b1)) >> 1))
            };
            r.a1 = r.a0;
            r.a0 = l;
            r.b1 = r.b0;
            r.b0 = rr;
            *left = l.wrapping_sub(apply_weight(r.wa, sa));
            update_weight(&mut r.wa, delta, sa, *left);
            *right = rr.wrapping_sub(apply_weight(r.wb, sb));
            update_weight(&mut r.wb, delta, sb, *right);
        }
        -1 => {
            // A predicts from the previous B input, B from the current A input
            let (sa, sb) = (r.a0, l);
            r.a0 = rr;
            *left = l.wrapping_sub(apply_weight(r.wa, sa));
            update_weight_clip(&mut r.wa, delta, sa, *left);
            *right = rr.wrapping_sub(apply_weight(r.wb, sb));
            update_weight_clip(&mut r.wb, delta, sb, *right);
        }
        -2 => {
            // B predicts from the previous A input, A from the current B input
            let (sa, sb) = (rr, r.b0);
            r.b0 = l;
            *right = rr.wrapping_sub(apply_weight(r.wb, sb));
            update_weight_clip(&mut r.wb, delta, sb, *right);
            *left = l.wrapping_sub(apply_weight(r.wa, sa));
            update_weight_clip(&mut r.wa, delta, sa, *left);
        }
        -3 => {
            // both predict from the other channel's previous input
            let (sa, sb) = (r.a0, r.b0);
            r.a0 = rr;
            r.b0 = l;
            *right = rr.wrapping_sub(apply_weight(r.wb, sb));
            update_weight_clip(&mut r.wb, delta, sb, *right);
            *left = l.wrapping_sub(apply_weight(r.wa, sa));
            update_weight_clip(&mut r.wa, delta, sa, *left);
        }
        _ => {
            let m = i & 7;
            let k = (i + T as usize) & 7;
            let (sa, sb) = (ring.a[m], ring.b[m]);
            ring.a[k] = l;
            ring.b[k] = rr;
            *left = l.wrapping_sub(apply_weight(r.wa, sa));
            update_weight(&mut r.wa, delta, sa, *left);
            *right = rr.wrapping_sub(apply_weight(r.wb, sb));
            update_weight(&mut r.wb, delta, sb, *right);
        }
    }
}

// ------------------------------------------------------------------------------------------
// hard-coded term lists
// ------------------------------------------------------------------------------------------

/// The default (first) filter of each mode, i.e. the term lists the non-extra modes use.
/// Mono lists have the negative (cross-channel) terms replaced by 1, as execute_mono() does.
pub const MONO_FIXED: [&[i32]; 4] = [
    &[18, 17],
    &[18, 18, 2, 17, 3],
    &[18, 18, 18, 1, 2, 3, 5, 1, 17, 4],
    &[18, 18, 2, 3, 1, 18, 2, 4, 7, 5, 3, 6, 8, 1, 18, 2],
];
/// The default stereo term lists of the fast, default, high and very high modes (first
/// spec of each table in `tables.rs`), which get hard-coded kernels.
pub const STEREO_FIXED: [&[i32]; 4] = [
    &[18, 17],
    &[18, 18, 2, 17, 3],
    &[18, 18, 18, -2, 2, 3, 5, -1, 17, 4],
    &[18, 18, 2, 3, -2, 18, 2, 4, 7, 5, 3, 6, 8, -1, 18, 2],
];

/// Index into `*_FIXED` of the list the passes match, if any.
#[inline]
pub fn fixed_index(table: &[&[i32]; 4], passes: &[DecorrPass]) -> Option<usize> {
    table.iter().position(|t| t.len() == passes.len() && t.iter().zip(passes).all(|(&a, p)| a == p.term))
}

/// Generates a fused kernel for one term list. Every pass gets its own locals (named by the
/// caller: registers `$v` and ring `$h`), which are written back at the end.
macro_rules! mono_kernel {
    ($name:ident, [$(($t:literal, $v:ident, $h:ident, $idx:literal)),+]) => {
        #[inline(never)]
        fn $name(buf: &mut [i32], passes: &mut [DecorrPass], delta: i32) -> u32 {
            $( let mut $v = Regs::load(&passes[$idx]); let mut $h = passes[$idx].samples_a; )+
            let mut mag = 0u32;
            for (i, x) in buf.iter_mut().enumerate() {
                let mut code = *x;
                $( code = mono_step::<$t>(&mut $v, &mut $h, i, code, delta); )+
                *x = code;
                mag |= (code ^ (code >> 31)) as u32;
            }
            $( store($t, &$v, &Ring { a: $h, b: passes[$idx].samples_b }, &mut passes[$idx]); )+
            mag
        }
    };
}

mono_kernel!(mono_fast, [(18, a, ha, 0), (17, b, hb, 1)]);
mono_kernel!(mono_default, [(18, a, ha, 0), (18, b, hb, 1), (2, c, hc, 2), (17, d, hd, 3), (3, e, he, 4)]);
mono_kernel!(
    mono_high,
    [
        (18, a, ha, 0), (18, b, hb, 1), (18, c, hc, 2), (1, d, hd, 3), (2, e, he, 4),
        (3, f, hf, 5), (5, g, hg, 6), (1, h, hh, 7), (17, j, hj, 8), (4, k, hk, 9)
    ]
);
mono_kernel!(
    mono_very_high,
    [
        (18, a, ha, 0), (18, b, hb, 1), (2, c, hc, 2), (3, d, hd, 3), (1, e, he, 4), (18, f, hf, 5),
        (2, g, hg, 6), (4, h, hh, 7), (7, j, hj, 8), (5, k, hk, 9), (3, l, hl, 10), (6, m, hm, 11),
        (8, n, hn, 12), (1, o, ho, 13), (18, p, hp, 14), (2, q, hq, 15)
    ]
);

/// decorr_mono_buffer() from pack.c: all passes, sample-major. Returns the magnitude mask
/// (see scan_max_magnitude()).
pub fn decorr_mono_buffer(buffer: &mut [i32], passes: &mut [DecorrPass], sample_count: usize) -> u32 {
    let buf = &mut buffer[..sample_count];
    if passes.is_empty() {
        return buf.iter().fold(0u32, |m, &c| m | (c ^ (c >> 31)) as u32);
    }
    let delta = passes[0].delta;
    if passes.iter().any(|p| p.delta != delta) {
        return decorr_mono_buffer_generic(buf, passes);
    }
    match fixed_index(&MONO_FIXED, passes) {
        Some(0) => mono_fast(buf, passes, delta),
        Some(1) => mono_default(buf, passes, delta),
        Some(2) => mono_high(buf, passes, delta),
        Some(3) => mono_very_high(buf, passes, delta),
        _ => decorr_mono_buffer_generic(buf, passes),
    }
}

/// Any term list (the C loop, verbatim).
fn decorr_mono_buffer_generic(buf: &mut [i32], passes: &mut [DecorrPass]) -> u32 {
    let mut max_magnitude = 0u32;
    for (i, x) in buf.iter_mut().enumerate() {
        let mut code = *x;
        for dpp in passes.iter_mut() {
            let sam;
            if dpp.term > MAX_TERM {
                sam = if dpp.term & 1 != 0 {
                    dpp.samples_a[0].wrapping_mul(2).wrapping_sub(dpp.samples_a[1])
                } else {
                    (dpp.samples_a[0].wrapping_mul(3).wrapping_sub(dpp.samples_a[1])) >> 1
                };
                dpp.samples_a[1] = dpp.samples_a[0];
                dpp.samples_a[0] = code;
            } else {
                sam = dpp.samples_a[i & 7];
                dpp.samples_a[(i + dpp.term as usize) & 7] = code;
            }
            code = code.wrapping_sub(apply_weight(dpp.weight_a, sam));
            update_weight(&mut dpp.weight_a, dpp.delta, sam, code);
        }
        *x = code;
        max_magnitude |= (if code < 0 { !code } else { code }) as u32;
    }
    max_magnitude
}

macro_rules! stereo_kernel {
    ($name:ident, [$(($t:literal, $v:ident, $h:ident, $idx:literal)),+]) => {
        #[inline(never)]
        fn $name(buf: &mut [i32], passes: &mut [DecorrPass], joint: bool, delta: i32) {
            $( let mut $v = Regs::load(&passes[$idx]); let mut $h = Ring::load(&passes[$idx]); )+
            for (i, p) in buf.chunks_exact_mut(2).enumerate() {
                let (mut l, mut r) = (p[0], p[1]);
                if joint {
                    l = l.wrapping_sub(r);
                    r = r.wrapping_add(l >> 1);
                }
                $( stereo_step::<$t>(&mut $v, &mut $h, i, &mut l, &mut r, delta); )+
                p[0] = l;
                p[1] = r;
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

/// Joint-stereo conversion (if `joint`) followed by every stereo pass, for interleaved
/// `buffer`. Equivalent to pack.c's per-pass loop over decorr_stereo_pass().
pub fn decorr_stereo_buffer(buffer: &mut [i32], passes: &mut [DecorrPass], joint: bool) {
    if crate::simd::stereo_decorr(buffer, passes, joint) {
        return;
    }
    decorr_stereo_buffer_scalar(buffer, passes, joint)
}

/// The portable implementation of [`decorr_stereo_buffer`].
pub fn decorr_stereo_buffer_scalar(buffer: &mut [i32], passes: &mut [DecorrPass], joint: bool) {
    let delta = passes.first().map_or(0, |p| p.delta);
    let fixed = if passes.iter().all(|p| p.delta == delta) { fixed_index(&STEREO_FIXED, passes) } else { None };
    match fixed {
        Some(0) => stereo_fast(buffer, passes, joint, delta),
        Some(1) => stereo_default(buffer, passes, joint, delta),
        Some(2) => stereo_high(buffer, passes, joint, delta),
        Some(3) => stereo_very_high(buffer, passes, joint, delta),
        _ => {
            if joint {
                for p in buffer.chunks_exact_mut(2) {
                    p[0] = p[0].wrapping_sub(p[1]);
                    p[1] = p[1].wrapping_add(p[0] >> 1);
                }
            }
            for dpp in passes.iter_mut() {
                decorr_stereo_pass(dpp, buffer);
            }
        }
    }
}

/// decorr_stereo_pass() from pack.c (C version): one pass over the whole buffer.
pub fn decorr_stereo_pass(dpp: &mut DecorrPass, buffer: &mut [i32]) {
    fn run<const T: i32>(dpp: &mut DecorrPass, buffer: &mut [i32]) {
        let (mut r, mut h) = (Regs::load(dpp), Ring::load(dpp));
        let delta = r.delta;
        for (i, p) in buffer.chunks_exact_mut(2).enumerate() {
            let (mut a, mut b) = (p[0], p[1]);
            stereo_step::<T>(&mut r, &mut h, i, &mut a, &mut b, delta);
            p[0] = a;
            p[1] = b;
        }
        store(T, &r, &h, dpp);
    }
    match dpp.term {
        17 => run::<17>(dpp, buffer),
        18 => run::<18>(dpp, buffer),
        -1 => run::<-1>(dpp, buffer),
        -2 => run::<-2>(dpp, buffer),
        -3 => run::<-3>(dpp, buffer),
        1 => run::<1>(dpp, buffer),
        2 => run::<2>(dpp, buffer),
        3 => run::<3>(dpp, buffer),
        4 => run::<4>(dpp, buffer),
        5 => run::<5>(dpp, buffer),
        6 => run::<6>(dpp, buffer),
        7 => run::<7>(dpp, buffer),
        8 => run::<8>(dpp, buffer),
        _ => {
            // (no other terms occur; this is the C default case, kept for completeness)
            let mut m = 0usize;
            let mut k = (dpp.term & (MAX_TERM - 1)) as usize;
            for p in buffer.chunks_exact_mut(2) {
                let sam = dpp.samples_a[m];
                dpp.samples_a[k] = p[0];
                p[0] = p[0].wrapping_sub(apply_weight(dpp.weight_a, sam));
                update_weight(&mut dpp.weight_a, dpp.delta, sam, p[0]);
                let sam = dpp.samples_b[m];
                dpp.samples_b[k] = p[1];
                p[1] = p[1].wrapping_sub(apply_weight(dpp.weight_b, sam));
                update_weight(&mut dpp.weight_b, dpp.delta, sam, p[1]);
                m = (m + 1) & 7;
                k = (k + 1) & 7;
            }
        }
    }
}

// ------------------------------------------------------------------------------------------
// decoder side (unpack.c decorr_mono_pass() / decorr_stereo_pass()), fused the same way
// ------------------------------------------------------------------------------------------

/// One mono pass of the decoder on one residual: returns the restored sample.
#[inline(always)]
pub(crate) fn unpack_mono_step<const T: i32>(r: &mut Regs, ring: &mut [i32; 8], i: usize, x: i32, delta: i32) -> i32 {
    if T > MAX_TERM {
        let sam = if T & 1 != 0 {
            r.a0.wrapping_mul(2).wrapping_sub(r.a1)
        } else {
            (r.a0.wrapping_mul(3).wrapping_sub(r.a1)) >> 1
        };
        r.a1 = r.a0;
        r.a0 = apply_weight(r.wa, sam).wrapping_add(x);
        update_weight(&mut r.wa, delta, sam, x);
        r.a0
    } else {
        let sam = ring[i & 7];
        let out = apply_weight(r.wa, sam).wrapping_add(x);
        ring[(i + T as usize) & 7] = out;
        update_weight(&mut r.wa, delta, sam, x);
        out
    }
}

/// One stereo pass of the decoder on one residual pair (in place).
#[inline(always)]
pub(crate) fn unpack_stereo_step<const T: i32>(r: &mut Regs, ring: &mut Ring, i: usize, left: &mut i32, right: &mut i32, delta: i32) {
    let (l, rr) = (*left, *right);
    match T {
        17 | 18 => {
            let (sa, sb) = if T == 17 {
                (r.a0.wrapping_mul(2).wrapping_sub(r.a1), r.b0.wrapping_mul(2).wrapping_sub(r.b1))
            } else {
                (r.a0.wrapping_add((r.a0.wrapping_sub(r.a1)) >> 1), r.b0.wrapping_add((r.b0.wrapping_sub(r.b1)) >> 1))
            };
            r.a1 = r.a0;
            r.b1 = r.b0;
            r.a0 = apply_weight(r.wa, sa).wrapping_add(l);
            r.b0 = apply_weight(r.wb, sb).wrapping_add(rr);
            update_weight(&mut r.wa, delta, sa, l);
            update_weight(&mut r.wb, delta, sb, rr);
            *left = r.a0;
            *right = r.b0;
        }
        -1 => {
            let sam = l.wrapping_add(apply_weight(r.wa, r.a0));
            update_weight_clip(&mut r.wa, delta, r.a0, l);
            *left = sam;
            r.a0 = rr.wrapping_add(apply_weight(r.wb, sam));
            update_weight_clip(&mut r.wb, delta, sam, rr);
            *right = r.a0;
        }
        -2 => {
            let sam = rr.wrapping_add(apply_weight(r.wb, r.b0));
            update_weight_clip(&mut r.wb, delta, r.b0, rr);
            *right = sam;
            r.b0 = l.wrapping_add(apply_weight(r.wa, sam));
            update_weight_clip(&mut r.wa, delta, sam, l);
            *left = r.b0;
        }
        -3 => {
            let sam_a = l.wrapping_add(apply_weight(r.wa, r.a0));
            update_weight_clip(&mut r.wa, delta, r.a0, l);
            let sam_b = rr.wrapping_add(apply_weight(r.wb, r.b0));
            update_weight_clip(&mut r.wb, delta, r.b0, rr);
            r.b0 = sam_a;
            r.a0 = sam_b;
            *left = sam_a;
            *right = sam_b;
        }
        _ => {
            let m = i & 7;
            let k = (i + T as usize) & 7;
            let (sa, sb) = (ring.a[m], ring.b[m]);
            let (oa, ob) = (apply_weight(r.wa, sa).wrapping_add(l), apply_weight(r.wb, sb).wrapping_add(rr));
            ring.a[k] = oa;
            ring.b[k] = ob;
            update_weight(&mut r.wa, delta, sa, l);
            update_weight(&mut r.wb, delta, sb, rr);
            *left = oa;
            *right = ob;
        }
    }
}

/// The decoder applies the passes in stream order, i.e. the encoder's lists reversed.
pub const UNPACK_MONO_FIXED: [&[i32]; 4] = [
    &[17, 18],
    &[3, 17, 2, 18, 18],
    &[4, 17, 1, 5, 3, 2, 1, 18, 18, 18],
    &[2, 18, 1, 8, 6, 3, 5, 7, 4, 2, 18, 1, 3, 2, 18, 18],
];
/// [`STEREO_FIXED`] in decoder (stream) order.
pub const UNPACK_STEREO_FIXED: [&[i32]; 4] = [
    &[17, 18],
    &[3, 17, 2, 18, 18],
    &[4, 17, -1, 5, 3, 2, -2, 18, 18, 18],
    &[2, 18, -1, 8, 6, 3, 5, 7, 4, 2, 18, -2, 3, 2, 18, 18],
];

macro_rules! unpack_mono_kernel {
    ($name:ident, [$(($t:literal, $v:ident, $h:ident, $idx:literal)),+]) => {
        #[inline(never)]
        fn $name(buf: &mut [i32], passes: &mut [DecorrPass], delta: i32) {
            $( let mut $v = Regs::load(&passes[$idx]); let mut $h = passes[$idx].samples_a; )+
            for (i, x) in buf.iter_mut().enumerate() {
                let mut v = *x;
                $( v = unpack_mono_step::<$t>(&mut $v, &mut $h, i, v, delta); )+
                *x = v;
            }
            // state as unpack.c leaves it (ring rotated to the "normalized" positions)
            let m = buf.len() & 7;
            $(
                store($t, &$v, &Ring { a: $h, b: passes[$idx].samples_b }, &mut passes[$idx]);
                if (1..=MAX_TERM).contains(&$t) && m != 0 {
                    let t = passes[$idx].samples_a;
                    for (kk, s) in passes[$idx].samples_a.iter_mut().enumerate() {
                        *s = t[(m + kk) & 7];
                    }
                }
            )+
        }
    };
}

unpack_mono_kernel!(unpack_mono_fast, [(17, a, ha, 0), (18, b, hb, 1)]);
unpack_mono_kernel!(unpack_mono_default, [(3, a, ha, 0), (17, b, hb, 1), (2, c, hc, 2), (18, d, hd, 3), (18, e, he, 4)]);
unpack_mono_kernel!(
    unpack_mono_high,
    [
        (4, a, ha, 0), (17, b, hb, 1), (1, c, hc, 2), (5, d, hd, 3), (3, e, he, 4),
        (2, f, hf, 5), (1, g, hg, 6), (18, h, hh, 7), (18, j, hj, 8), (18, k, hk, 9)
    ]
);
unpack_mono_kernel!(
    unpack_mono_very_high,
    [
        (2, a, ha, 0), (18, b, hb, 1), (1, c, hc, 2), (8, d, hd, 3), (6, e, he, 4), (3, f, hf, 5),
        (5, g, hg, 6), (7, h, hh, 7), (4, j, hj, 8), (2, k, hk, 9), (18, l, hl, 10), (1, m, hm, 11),
        (3, n, hn, 12), (2, o, ho, 13), (18, p, hp, 14), (18, q, hq, 15)
    ]
);

/// All mono passes of a block (decoder), in stream order. Returns false (doing nothing) if
/// no hard-coded kernel applies; the caller then runs the passes one at a time.
pub fn unpack_mono_buffer(buf: &mut [i32], passes: &mut [DecorrPass]) -> bool {
    let Some(delta) = passes.first().map(|p| p.delta) else { return false };
    if passes.iter().any(|p| p.delta != delta) {
        return false;
    }
    match fixed_index(&UNPACK_MONO_FIXED, passes) {
        Some(0) => unpack_mono_fast(buf, passes, delta),
        Some(1) => unpack_mono_default(buf, passes, delta),
        Some(2) => unpack_mono_high(buf, passes, delta),
        Some(3) => unpack_mono_very_high(buf, passes, delta),
        _ => return false,
    }
    true
}

macro_rules! unpack_stereo_kernel {
    ($name:ident, [$(($t:literal, $v:ident, $h:ident, $idx:literal)),+]) => {
        #[inline(never)]
        fn $name(buf: &mut [i32], passes: &mut [DecorrPass], delta: i32) {
            $( let mut $v = Regs::load(&passes[$idx]); let mut $h = Ring::load(&passes[$idx]); )+
            for (i, p) in buf.chunks_exact_mut(2).enumerate() {
                let (mut l, mut r) = (p[0], p[1]);
                $( unpack_stereo_step::<$t>(&mut $v, &mut $h, i, &mut l, &mut r, delta); )+
                p[0] = l;
                p[1] = r;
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

/// All stereo passes of a block (decoder), in stream order, on interleaved residuals.
/// Returns false (doing nothing) if no hard-coded kernel applies.
pub fn unpack_stereo_buffer(buf: &mut [i32], passes: &mut [DecorrPass]) -> bool {
    if crate::simd::unpack_stereo_decorr(buf, passes) {
        return true;
    }
    unpack_stereo_buffer_scalar(buf, passes)
}

/// The portable implementation of [`unpack_stereo_buffer`].
pub fn unpack_stereo_buffer_scalar(buf: &mut [i32], passes: &mut [DecorrPass]) -> bool {
    let Some(delta) = passes.first().map(|p| p.delta) else { return false };
    if passes.iter().any(|p| p.delta != delta) {
        return false;
    }
    match fixed_index(&UNPACK_STEREO_FIXED, passes) {
        Some(0) => unpack_stereo_fast(buf, passes, delta),
        Some(1) => unpack_stereo_default(buf, passes, delta),
        Some(2) => unpack_stereo_high(buf, passes, delta),
        Some(3) => unpack_stereo_very_high(buf, passes, delta),
        _ => return false,
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rng(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    fn passes(seed: &mut u64, terms: &[i32], delta: i32) -> Vec<DecorrPass> {
        terms
            .iter()
            .map(|&t| {
                let mut d = DecorrPass { term: t, delta, ..Default::default() };
                d.weight_a = (rng(seed) % 2049) as i32 - 1024;
                d.weight_b = (rng(seed) % 2049) as i32 - 1024;
                for k in 0..8 {
                    d.samples_a[k] = (rng(seed) as i32) >> 8;
                    d.samples_b[k] = (rng(seed) as i32) >> 8;
                }
                d
            })
            .collect()
    }

    /// The fused, hard-coded kernels against pack.c's order (one pass at a time / the
    /// generic per-sample loop), including the state left behind.
    #[test]
    fn fused_kernels_match_c_order() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        for round in 0..400 {
            let n = (rng(&mut seed) % 500) as usize;
            let delta = (rng(&mut seed) % 8) as i32;
            let shift = [0, 4, 8, 12][round % 4];
            let buf: Vec<i32> = (0..n * 2).map(|_| (rng(&mut seed) as i32) >> shift).collect();

            let terms = MONO_FIXED[round % 4];
            let p0 = passes(&mut seed, terms, delta);
            let (mut b1, mut p1) = (buf[..n].to_vec(), p0.clone());
            let m1 = decorr_mono_buffer(&mut b1, &mut p1, n);
            let (mut b2, mut p2) = (buf[..n].to_vec(), p0.clone());
            let m2 = decorr_mono_buffer_generic(&mut b2, &mut p2);
            assert_eq!((b1, m1), (b2, m2), "mono round {round}");
            for (x, y) in p1.iter().zip(&p2) {
                assert_eq!((x.weight_a, x.samples_a), (y.weight_a, y.samples_a), "mono state, round {round}");
            }

            let terms = STEREO_FIXED[round % 4];
            let p0 = passes(&mut seed, terms, delta);
            let joint = round % 2 == 0;
            let (mut b1, mut p1) = (buf.clone(), p0.clone());
            decorr_stereo_buffer_scalar(&mut b1, &mut p1, joint);
            let (mut b2, mut p2) = (buf.clone(), p0.clone());
            if joint {
                for p in b2.chunks_exact_mut(2) {
                    p[0] = p[0].wrapping_sub(p[1]);
                    p[1] = p[1].wrapping_add(p[0] >> 1);
                }
            }
            for d in p2.iter_mut() {
                decorr_stereo_pass(d, &mut b2);
            }
            assert_eq!(b1, b2, "stereo round {round}");
            for (x, y) in p1.iter().zip(&p2) {
                assert_eq!(
                    (x.weight_a, x.weight_b, x.samples_a, x.samples_b),
                    (y.weight_a, y.weight_b, y.samples_a, y.samples_b),
                    "stereo state, round {round}"
                );
            }
        }
    }
}
