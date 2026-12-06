// aarch64 NEON kernels for the filter search of the extra modes (extra1.c, extra2.c): the
// kernels of `search_x86.rs` expressed with NEON intrinsics.
// Copyright (c) 1998 - 2015 Conifer Software. All Rights Reserved.
// Copyright (c) 1998 - 2025 David Bryant. All Rights Reserved.
// Distributed under the BSD Software License (BSD-3-Clause); see
// the LICENSE file for the full license text.
// Rust port and further development: Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic). Licensed under the same BSD-3-Clause terms.

//! `log2buffer()` with four values per step.
//!
//! With `a = |x| + (|x| >> 9)`, `dbits = 32 - clz(a)` (`vclzq_u32`) and the table index is
//! `a` shifted left by `9 - dbits` (a negative count shifts right, `vshlq_u32`), masked to 8
//! bits, exactly the two branches of `wp_log2()`. The 256-byte `LOG2_TABLE` is looked up with
//! four 64-byte `tbl`/`tbx` lookups on the index bytes: the three upper bytes of every lane
//! are 0 and `LOG2_TABLE[0]` is 0, so each 32-bit lane receives exactly `LOG2_TABLE[idx]`.
//! `a == 0` gives `dbits = 0`, index 0 and log 0, as in the scalar code. Limit semantics as in
//! `utils::log2buffer()` (see `search_x86.rs`).

use crate::utils::LOG2_TABLE;
use std::arch::aarch64::*;

/// Values per early-exit check.
const CHUNK: usize = 256;

/// NEON `log2buffer()`.
pub fn log2buffer(samples: &[i32], limit: i32) -> u32 {
    // SAFETY: NEON is a mandatory part of the aarch64 target (enabled in its baseline
    // features), which is the only requirement of the target_feature function; it reads
    // memory through slices only.
    unsafe { log2buffer_k(samples, limit) }
}

/// The four 64-byte quarters of `LOG2_TABLE`.
///
/// # Safety
/// NEON (aarch64 baseline).
#[inline]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn log2_table() -> [uint8x16x4_t; 4] {
    let q = |k: usize| {
        let t = &LOG2_TABLE[k * 64..k * 64 + 64];
        // SAFETY (loads): each 16-byte load reads a 16-element subslice of `t`
        uint8x16x4_t(
            vld1q_u8(t[0..16].as_ptr()),
            vld1q_u8(t[16..32].as_ptr()),
            vld1q_u8(t[32..48].as_ptr()),
            vld1q_u8(t[48..64].as_ptr()),
        )
    };
    [q(0), q(1), q(2), q(3)]
}

/// Logs of four values (`wp_log2(|x|)` per lane, 0 for 0).
///
/// # Safety
/// NEON (aarch64 baseline).
#[inline]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn log2_4(x: int32x4_t, tab: &[uint8x16x4_t; 4]) -> int32x4_t {
    let abs = vreinterpretq_u32_s32(vabsq_s32(x)); // |INT_MIN| = 0x80000000, as C's abs()
    let a = vaddq_u32(abs, vshrq_n_u32::<9>(abs));
    let dbits = vsubq_s32(vdupq_n_s32(32), vreinterpretq_s32_u32(vclzq_u32(a)));
    let idx = vandq_u32(vshlq_u32(a, vsubq_s32(vdupq_n_s32(9), dbits)), vdupq_n_u32(0xff));
    let i = vreinterpretq_u8_u32(idx);
    let mut t = vqtbl4q_u8(tab[0], i);
    t = vqtbx4q_u8(t, tab[1], vsubq_u8(i, vdupq_n_u8(64)));
    t = vqtbx4q_u8(t, tab[2], vsubq_u8(i, vdupq_n_u8(128)));
    t = vqtbx4q_u8(t, tab[3], vsubq_u8(i, vdupq_n_u8(192)));
    vaddq_s32(vshlq_n_s32::<8>(dbits), vreinterpretq_s32_u8(t))
}

/// Lanes of `v` that reach the limit, for non-zero `x`: `v >= limit && x != 0`.
///
/// # Safety
/// NEON (aarch64 baseline).
#[inline]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn over_4(v: int32x4_t, x: int32x4_t, lim: int32x4_t) -> uint32x4_t {
    vandq_u32(vcgeq_s32(v, lim), vtstq_s32(x, x))
}

/// # Safety
/// NEON (aarch64 baseline).
#[target_feature(enable = "neon")]
unsafe fn log2buffer_k(samples: &[i32], limit: i32) -> u32 {
    let tab = log2_table();
    let lim = vdupq_n_s32(limit);
    let mut sum = 0u32;
    let mut over = vdupq_n_u32(0);
    let mut acc = vdupq_n_s32(0);
    for (k, q) in samples.chunks_exact(4).enumerate() {
        // SAFETY (load): `q` has exactly 4 elements
        let x = vld1q_s32(q.as_ptr());
        let v = log2_4(x, &tab);
        acc = vaddq_s32(acc, v);
        over = vorrq_u32(over, over_4(v, x, lim));
        if k % (CHUNK / 4) == CHUNK / 4 - 1 {
            if limit != 0 && vmaxvq_u32(over) != 0 {
                return u32::MAX;
            }
            sum = sum.wrapping_add(vaddvq_s32(acc) as u32);
            acc = vdupq_n_s32(0);
        }
    }
    sum = sum.wrapping_add(vaddvq_s32(acc) as u32);
    let mut tail_over = false;
    for &s in samples.chunks_exact(4).remainder() {
        let a = s.wrapping_abs() as u32;
        let a = a.wrapping_add(a >> 9);
        let dbits = 32 - a.leading_zeros();
        let idx = if dbits <= 9 { (a << (9 - dbits)) & 0xff } else { (a >> (dbits - 9)) & 0xff };
        let v = ((dbits << 8) + LOG2_TABLE[idx as usize] as u32) as i32;
        sum = sum.wrapping_add(v as u32);
        tail_over |= a != 0 && v >= limit;
    }
    if limit != 0 && (vmaxvq_u32(over) != 0 || tail_over) {
        return u32::MAX;
    }
    sum
}

// ------------------------------------------------------------------------------------------
// batched candidate passes (`crate::search`)
// ------------------------------------------------------------------------------------------

use crate::search::{Body, Lanes, KIND_17, KIND_18M, KIND_18S, MAX_LANES};

/// NEON kernel of the batched search (4 lanes per register, all of a batch's registers per
/// sample; the SSE4.1 kernel of `search_x86.rs` in NEON).
pub fn search_body(l: &mut Lanes, b: &mut Body) -> bool {
    b.check(l);
    let mono = b.stride == 1;
    // SAFETY: NEON is a mandatory part of the aarch64 target (enabled in its baseline
    // features), which is the only requirement of the target_feature functions. The lane
    // inputs are read with bounds-checked indexing (`Body::check` holds), vector loads and
    // stores go through slices of exactly the vector length.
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

/// 4 lanes of an `[i32; MAX_LANES]` array, starting at lane `4 * g`.
///
/// # Safety
/// NEON (aarch64 baseline).
#[inline]
#[target_feature(enable = "neon")]
unsafe fn ld4(a: &[i32; MAX_LANES], g: usize) -> int32x4_t {
    vld1q_s32(a[g * 4..g * 4 + 4].as_ptr())
}

/// # Safety
/// NEON (aarch64 baseline).
#[inline]
#[target_feature(enable = "neon")]
unsafe fn st4(a: &mut [i32; MAX_LANES], g: usize, v: int32x4_t) {
    vst1q_s32(a[g * 4..g * 4 + 4].as_mut_ptr(), v)
}

/// `apply_weight(w, sam)` per lane: exact 64-bit products, `vrshrn` = `(p + 512) >> 10`
/// truncated to 32 bits.
///
/// # Safety
/// NEON (aarch64 baseline).
#[inline]
#[target_feature(enable = "neon")]
unsafe fn apply_weight4(w: int32x4_t, sam: int32x4_t) -> int32x4_t {
    let lo = vrshrn_n_s64::<10>(vmull_s32(vget_low_s32(w), vget_low_s32(sam)));
    let hi = vrshrn_n_s64::<10>(vmull_high_s32(w, sam));
    vcombine_s32(lo, hi)
}

/// # Safety
/// NEON (aarch64 baseline); `Body::check` must hold (see `search_body`).
#[target_feature(enable = "neon")]
unsafe fn body4<const G: usize, const MONO: bool>(l: &mut Lanes, b: &mut Body) {
    let z = vdupq_n_s32(0);
    let zu = vdupq_n_u32(0);
    let tab = log2_table();
    let (mut w, mut sum, mut lsum, mut over) = ([z; G], [z; G], [z; G], [zu; G]);
    let (mut delta, mut m17, mut m18m, mut m18s, mut clip) = ([z; G], [zu; G], [zu; G], [zu; G], [zu; G]);
    let mut has_b = [false; G];
    let mut has_clip = [false; G];
    let (mut xo, mut ao, mut bo) = ([[0isize; 4]; G], [[0isize; 4]; G], [[0isize; 4]; G]);
    let lsum0 = l.lsum.map(|v| v as i32);
    for g in 0..G {
        let kind = ld4(&l.kind, g);
        delta[g] = ld4(&l.delta, g);
        m17[g] = vceqq_s32(kind, vdupq_n_s32(KIND_17));
        m18m[g] = vceqq_s32(kind, vdupq_n_s32(KIND_18M));
        m18s[g] = vceqq_s32(kind, vdupq_n_s32(KIND_18S));
        clip[g] = vreinterpretq_u32_s32(ld4(&l.clip, g));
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
        over[g] = vreinterpretq_u32_s32(ld4(&l.over, g));
    }
    let lim = vdupq_n_s32(b.limit);
    let row = l.row();
    let (do_sum, do_log) = (b.sum, b.log);
    let seq = b.seq;
    let stride = b.stride;
    for i in b.from..b.to {
        let base = (i * stride) as isize;
        let at = |o: isize| seq[(base + o) as usize];
        let (xm, bm) = if MONO { (vdupq_n_s32(at(0)), vdupq_n_s32(at(-2))) } else { (z, z) };
        for g in 0..G {
            let gat = |o: &[isize; 4]| {
                let v = [at(o[0]), at(o[1]), at(o[2]), at(o[3])];
                vld1q_s32(v.as_ptr())
            };
            let x = if MONO { xm } else { gat(&xo[g]) };
            let a = gat(&ao[g]);
            let sam = if has_b[g] {
                let bb = if MONO { bm } else { gat(&bo[g]) };
                let s17 = vsubq_s32(vaddq_s32(a, a), bb);
                let s18m = vshrq_n_s32::<1>(vsubq_s32(vaddq_s32(a, vaddq_s32(a, a)), bb));
                let s18s = vaddq_s32(a, vshrq_n_s32::<1>(vsubq_s32(a, bb)));
                let s = vbslq_s32(m17[g], s17, a);
                let s = vbslq_s32(m18m[g], s18m, s);
                vbslq_s32(m18s[g], s18s, s)
            } else {
                a
            };
            let r = vsubq_s32(x, apply_weight4(w[g], sam));
            // update_weight() / update_weight_clip(), only where sam != 0 && r != 0
            let skip = vorrq_u32(vceqq_s32(sam, z), vceqq_s32(r, z));
            let s = vshrq_n_s32::<31>(veorq_s32(sam, r));
            let d = vsubq_s32(veorq_s32(delta[g], s), s);
            let wp = vaddq_s32(w[g], vbicq_s32(d, vreinterpretq_s32_u32(skip)));
            w[g] = if has_clip[g] {
                let wc = vaddq_s32(veorq_s32(w[g], s), vsubq_s32(delta[g], s));
                let wc = vminq_s32(wc, vdupq_n_s32(1024));
                let wc = vsubq_s32(veorq_s32(wc, s), s);
                let wc = vbslq_s32(skip, w[g], wc);
                vbslq_s32(clip[g], wc, wp)
            } else {
                wp
            };
            if do_sum {
                sum[g] = vaddq_s32(sum[g], w[g]);
            }
            if do_log {
                let v = log2_4(r, &tab);
                lsum[g] = vaddq_s32(lsum[g], v);
                over[g] = vorrq_u32(over[g], over_4(v, r, lim));
            }
            if let Some(st) = b.store.as_deref_mut() {
                let o = i * row + g * 4;
                vst1q_s32(st[o..o + 4].as_mut_ptr(), r);
            }
        }
    }
    let mut ls = [0i32; MAX_LANES];
    for g in 0..G {
        st4(&mut l.w, g, w[g]);
        st4(&mut l.sum, g, sum[g]);
        st4(&mut ls, g, lsum[g]);
        st4(&mut l.over, g, vreinterpretq_s32_u32(over[g]));
    }
    for (d, s) in l.lsum.iter_mut().zip(ls).take(G * 4) {
        *d = s as u32;
    }
}

// ------------------------------------------------------------------------------------------
// a chain of mono passes, one pass per lane (`extra::chain`)
// ------------------------------------------------------------------------------------------

/// NEON version of `search_x86::mono_chain_avx2` (see there): the mono passes `passes`
/// (at most 16; terms 1..=8, 17, 18) over `buf` in place, one pass per lane, four lanes per
/// register. Returns false (doing nothing) if the passes do not fit.
pub fn mono_chain(buf: &mut [i32], passes: &[crate::utils::DecorrPass]) -> bool {
    if passes.is_empty() || passes.len() > 16 || !passes.iter().all(|p| matches!(p.term, 1..=8 | 17 | 18)) {
        return false;
    }
    // SAFETY: NEON is a mandatory part of the aarch64 target (enabled in its baseline
    // features), which is the only requirement of the target_feature function; it accesses
    // memory through bounds-checked indexing and slices of exactly the vector length.
    unsafe {
        match passes.len().div_ceil(4) {
            1 => mono_chain4::<1>(buf, passes),
            2 => mono_chain4::<2>(buf, passes),
            3 => mono_chain4::<3>(buf, passes),
            _ => mono_chain4::<4>(buf, passes),
        }
    }
    true
}

/// The skewed chain kernel of `search_x86::mono_chain_avx2`: at step `u`, lane (pass) `j`
/// works on sample `u - j`, its input being lane `j - 1`'s output of the previous step.
///
/// Everything on the step-to-step recurrence stays in registers or goes through memory as
/// whole vectors: the lanes' inputs are stored as one 16-byte row per step, and `sam` of a
/// lane with term 1..=8 comes from a full 16-byte load of the row `term` steps back, merged
/// by lane masks (one load and one `bsl` per distinct term of the vector). Lane-by-lane
/// inserts (`ld1 {v.s}[n]`) would chain four loads per vector and per step, each waiting
/// for a store of the previous steps. The first `K - 1` steps (lanes not started yet) run
/// in a loop of their own, so the main loop carries no start-up selects.
///
/// # Safety
/// NEON (aarch64 baseline); `passes` as checked by `mono_chain` (`4 * V` lanes).
#[target_feature(enable = "neon")]
unsafe fn mono_chain4<const V: usize>(buf: &mut [i32], passes: &[crate::utils::DecorrPass]) {
    const ROWS: usize = 16;
    let width = 4 * V;
    let k = passes.len();
    let len = buf.len();
    // the ring of the lanes' inputs by step; rows of steps -8..-1 and the prologue rows hold
    // each lane's starting history (its input at samples q < 0)
    let mut ring = [0i32; ROWS * 16];
    let mut pro = [0i32; 16 * 16];
    let (mut w, mut delta, mut kind) = ([0i32; 16], [0i32; 16], [0i32; 16]);
    let hist = |p: &crate::utils::DecorrPass, q: i32| -> i32 {
        match p.term {
            17 | 18 if q >= -2 => p.samples_a[(-1 - q) as usize],
            t @ 1..=8 if q >= -t => p.samples_a[(q + t) as usize],
            _ => 0,
        }
    };
    // per vector: the distinct terms 1..=8 of its lanes, each with its lane mask
    let mut taus = [[(0usize, [0u32; 4]); 4]; V];
    let mut ntaus = [0usize; V];
    for (j, p) in passes.iter().enumerate() {
        w[j] = p.weight_a;
        delta[j] = p.delta;
        match p.term {
            17 | 18 => kind[j] = p.term,
            t => {
                let (v, t) = (j / 4, t as usize);
                let slot = match taus[v][..ntaus[v]].iter().position(|e| e.0 == t) {
                    Some(s) => s,
                    None => {
                        ntaus[v] += 1;
                        ntaus[v] - 1
                    }
                };
                taus[v][slot].0 = t;
                taus[v][slot].1[j % 4] = u32::MAX;
            }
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
    let z = vdupq_n_s32(0);
    let zu = vdupq_n_u32(0);
    let (mut wv, mut dv, mut ndv, mut m17, mut m18, mut lane_no) = ([z; V], [z; V], [z; V], [zu; V], [zu; V], [z; V]);
    let mut tmask = [[zu; 4]; V];
    let mut has = [false; V];
    for v in 0..V {
        wv[v] = vld1q_s32(w[v * 4..v * 4 + 4].as_ptr());
        dv[v] = vld1q_s32(delta[v * 4..v * 4 + 4].as_ptr());
        ndv[v] = vnegq_s32(dv[v]);
        let n = [(v * 4) as i32, (v * 4 + 1) as i32, (v * 4 + 2) as i32, (v * 4 + 3) as i32];
        lane_no[v] = vld1q_s32(n.as_ptr());
        let kd = vld1q_s32(kind[v * 4..v * 4 + 4].as_ptr());
        m17[v] = vceqq_s32(kd, vdupq_n_s32(17));
        m18[v] = vceqq_s32(kd, vdupq_n_s32(18));
        has[v] = kind[v * 4..v * 4 + 4].iter().any(|&k| k != 0);
        for t in 0..ntaus[v] {
            tmask[v][t] = vld1q_u32(taus[v][t].1.as_ptr());
        }
    }
    // the output: lane `last_l` of vector `last_v`, moved to lane 0 by a byte shuffle
    let (last_v, last_l) = ((k - 1) / 4, (k - 1) % 4);
    let sel: [u8; 16] = std::array::from_fn(|b| (last_l * 4 + b % 4) as u8);
    let sel = vld1q_u8(sel.as_ptr());
    let mut res = [z; V];
    let steps = len + k - 1;

    // One step `u`; `$pro`: lanes above `u` have not started (their inputs come from their
    // starting history and their weights stay).
    macro_rules! step {
        ($u:expr, $pro:expr) => {{
            let u: usize = $u;
            // this step's lane inputs: the new sample, then the previous step's outputs
            let x0 = vdupq_n_s32(if u < len { buf[u] } else { 0 });
            let mut xin = [z; V];
            for v in 0..V {
                let lower = if v == 0 { x0 } else { res[v - 1] };
                xin[v] = vextq_s32::<3>(lower, res[v]);
            }
            let step = vdupq_n_s32(u as i32);
            if $pro {
                for v in 0..V {
                    let h = vld1q_s32(pro[u * 16 + v * 4..u * 16 + v * 4 + 4].as_ptr());
                    xin[v] = vbslq_s32(vcgtq_s32(lane_no[v], step), h, xin[v]);
                }
            }
            let row = (u % ROWS) * width;
            let prev = ((u + ROWS - 1) % ROWS) * width;
            let prev2 = ((u + ROWS - 2) % ROWS) * width;
            for v in 0..V {
                let mut a = z;
                for t in 0..ntaus[v] {
                    let r = ((u + ROWS - taus[v][t].0) % ROWS) * width + v * 4;
                    a = vbslq_s32(tmask[v][t], vld1q_s32(ring[r..r + 4].as_ptr()), a);
                }
                let sam = if has[v] {
                    let a1 = vld1q_s32(ring[prev + v * 4..prev + v * 4 + 4].as_ptr());
                    let b1 = vld1q_s32(ring[prev2 + v * 4..prev2 + v * 4 + 4].as_ptr());
                    let s17 = vsubq_s32(vaddq_s32(a1, a1), b1);
                    let s18 = vshrq_n_s32::<1>(vsubq_s32(vaddq_s32(a1, vaddq_s32(a1, a1)), b1));
                    vbslq_s32(m18[v], s18, vbslq_s32(m17[v], s17, a))
                } else {
                    a
                };
                vst1q_s32(ring[row + v * 4..row + v * 4 + 4].as_mut_ptr(), xin[v]);
                let r = vsubq_s32(xin[v], apply_weight4(wv[v], sam));
                let mut skip = vorrq_u32(vceqq_s32(sam, z), vceqq_s32(r, z));
                if $pro {
                    skip = vorrq_u32(skip, vcgtq_s32(lane_no[v], step));
                }
                // +delta, or -delta where sam and r differ in sign (a select, which keeps the
                // weight chain two operations shorter than C's `(delta ^ s) - s`)
                let d = vbslq_s32(vcltzq_s32(veorq_s32(sam, r)), ndv[v], dv[v]);
                wv[v] = vaddq_s32(wv[v], vbicq_s32(d, vreinterpretq_s32_u32(skip)));
                res[v] = r;
            }
            if u + 1 >= k {
                let mut o = res[0];
                for (v, r) in res.iter().enumerate().skip(1) {
                    if v == last_v {
                        o = *r;
                    }
                }
                buf[u + 1 - k] = vgetq_lane_s32::<0>(vreinterpretq_s32_u8(vqtbl1q_u8(vreinterpretq_u8_s32(o), sel)));
            }
        }};
    }
    let start = (k - 1).min(steps);
    for u in 0..start {
        step!(u, true);
    }
    for u in start..steps {
        step!(u, false);
    }
}
