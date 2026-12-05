// WavPack decorrelation filter selection ("extra" modes), ported to Rust from
// WavPack 5.8.1 (extra1.c = mono, extra2.c = stereo).
// Copyright (c) 1998 - 2013 Conifer Software. All Rights Reserved.
// Copyright (c) 1998 - 2025 David Bryant. All Rights Reserved.
// Distributed under the BSD Software License (BSD-3-Clause); see
// the LICENSE file for the full license text.
// Rust port and further development: Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic). Licensed under the same BSD-3-Clause terms.

//! `execute_mono()` / `execute_stereo()` pick the decorrelation filter for a block. They are
//! used by every mode (on the first block, and whenever history is lost) and, with
//! `num_passes > 0`, by the "extra" modes on every block.
//!
//! # Search
//!
//! 1. `execute_*()` (extra1.c / extra2.c: `execute_mono()` / `execute_stereo()`) tries
//!    `num_passes` specs of the mode's table, chosen from the previous winner
//!    (`best_decorr`) by flipping one bit at a time (`mask_decorr`). Each candidate runs
//!    backwards over the block to seed its weights and history (`decorr_*_pass_reverse()`,
//!    `reverse_*decorr()`), then forwards; its cost is `log2buffer()` of the residuals plus
//!    `log2overhead_*()` for the metadata. If a residual's log exceeds `log_limit` the
//!    candidate is retried with half the terms. Stereo candidates are tried on L/R or on
//!    mid/side according to the spec's joint-stereo flag (or the override).
//! 2. From `-x4` up (`xmode > 3`), `analyze_*()` refines the winner, controlled by the
//!    `XTABLE` flags: `recurse_*()` builds term lists depth-first, trying every term at each
//!    depth and descending into the best `branches`; `delta_*()` tries smaller and larger
//!    deltas; `sort_*()` swaps neighbouring passes while that helps.
//! 3. In hybrid mode with any extra level (`num_passes > 1`), the search runs on a "noisy" copy of the block that
//!    approximates what the decoder will see (`*_add_noise()`: the quantisation noise of
//!    `nosend_word()` on the residuals of a fixed reference filter).
//!
//! The winning residuals are optionally written back to the caller (`do_samples`), and the
//! medians are re-initialised with `scan_word()` when the filter changed.
//!
//! The fast forward loops (`mono_pass_fwd()`, `stereo_pass_fwd()`) reuse the per-term steps
//! of `decorr.rs` with the pass state in locals; the arithmetic, and therefore every output,
//! is that of the C loops.
//!
//! Byte-identity quirks kept from the C code: the unsigned division in the mono delta-0
//! weight (see `decorr_mono_buffer()`), and `log2buffer()`'s limit check as in the x86-64
//! assembly (see `utils::log2buffer`), or as in the portable C code with
//! `EncodeConfig::log2_portable` (see `log_limit()`).

use crate::decorr::{mono_step, stereo_step, store, Regs, Ring};
use crate::pack::{PackCtx, PackStream};
use crate::simd::log2buffer;
use crate::utils::*;
use crate::words::{nosend_word, scan_word};

/// Upper bound of `log_limit` (a per-sample log2 of 27 bits in 8.8 format).
const LOG_LIMIT: i32 = 6912;

/// Smallest log2 (8.8 format) of a value that the portable C `log2buffer()` checks against
/// its limit: the C code checks only values >= 256 (after rounding), whose logs are >= 9 << 8;
/// every smaller value has a log <= 0x8ff.
const PORTABLE_MIN_LOG_LIMIT: i32 = 9 << 8;

/// The per-sample limit of the filter search's `log2buffer()` calls:
/// `(magnitude bits + 4) * 256`, at most [`LOG_LIMIT`], as in extra1.c / extra2.c.
///
/// `utils::log2buffer()` checks the limit on every non-zero value, as libwavpack's x86-64
/// assembly does. With [`crate::EncodeConfig::log2_portable`] the limit is raised to at
/// least `9 << 8`, which reproduces the portable C version exactly: for limits up to
/// `9 << 8` both then return "over the limit" exactly when some value is >= 256 (logs of
/// smaller values are below `9 << 8`, those of larger values are at least that), and for
/// larger limits the two never differ. So only blocks of at most 4 magnitude bits (limit
/// <= `8 << 8`) are affected, and `log2buffer()` itself stays the same.
#[inline]
fn log_limit(ps: &PackStream, ctx: &PackCtx) -> i32 {
    let mut log_limit = (((ps.flags & MAG_MASK) >> MAG_LSB) as i32 + 4) * 256;
    if log_limit > LOG_LIMIT {
        log_limit = LOG_LIMIT;
    }
    if ctx.log2_portable && log_limit < PORTABLE_MIN_LOG_LIMIT {
        log_limit = PORTABLE_MIN_LOG_LIMIT;
    }
    log_limit
}

const EXTRA_TRY_DELTAS: u32 = 8;
const EXTRA_ADJUST_DELTAS: u32 = 16;
const EXTRA_SORT_FIRST: u32 = 32;
const EXTRA_BRANCHES: u32 = 0x1c0;
const EXTRA_SORT_LAST: u32 = 32768;

/// `extra_flags` per extra level (`xtable[]` of extra1.c / extra2.c): bits 6..8 are the
/// recursion branch count, plus the EXTRA_* flags above. Indexed by `xmode - 3`, or by
/// `xmode - 4` in high / very high mode.
static XTABLE: [u32; 4] = [91, 123, 187, 251];

/// Search state of `analyze_*()` (struct extra_info): one residual buffer per depth
/// (`sampleptrs[0]` = input, `[nterms + 1]` = best so far), the trial passes and the best
/// cost.
struct ExtraInfo {
    sampleptrs: Vec<Vec<i32>>,
    dps: [DecorrPass; MAX_NTERMS],
    nterms: usize,
    log_limit: i32,
    best_bits: u32,
}

/// (&v[i], &mut v[j]) for i != j
fn pair(v: &mut [Vec<i32>], i: usize, j: usize) -> (&[i32], &mut [i32]) {
    assert!(i != j);
    if i < j {
        let (a, b) = v.split_at_mut(j);
        (&a[i], &mut b[0])
    } else {
        let (a, b) = v.split_at_mut(i);
        (&b[0], &mut a[j])
    }
}

fn copy_vec(v: &mut [Vec<i32>], dst: usize, src: usize, n: usize) {
    if dst == src {
        return;
    }
    let (s, d) = pair(v, src, dst);
    d[..n].copy_from_slice(&s[..n]);
}

/// Estimated metadata cost of `num_terms` mono passes (log2 units, << 11).
fn log2overhead_mono(first_term: i32, num_terms: usize) -> u32 {
    if first_term > MAX_TERM {
        ((4 + num_terms * 2) << 11) as u32
    } else {
        ((2 + num_terms * 2) << 11) as u32
    }
}

/// Estimated metadata cost of `num_terms` stereo passes.
fn log2overhead_stereo(first_term: i32, num_terms: usize) -> u32 {
    if first_term > MAX_TERM {
        ((8 + num_terms * 3) << 11) as u32
    } else {
        ((4 + num_terms * 3) << 11) as u32
    }
}

// =========================================================================================
// mono (extra1.c)
// =========================================================================================

/// Port of extra1.c: decorr_mono_pass(): one pass over the block, forwards (`dir > 0`) or
/// backwards, also accumulating the weight sum (`sum_a`). The starting weight and history
/// are quantised first, as they will be when stored.
fn decorr_mono_pass(input: &[i32], out: &mut [i32], num_samples: usize, dpp: &mut DecorrPass, dir: i32) {
    let mut m = 0usize;
    dpp.sum_a = 0;
    dpp.weight_a = restore_weight(store_weight(dpp.weight_a));
    for s in dpp.samples_a.iter_mut() {
        *s = wp_exp2s(wp_log2s(*s));
    }

    let idx = |n: usize| if dir < 0 { num_samples - 1 - n } else { n };

    if dir > 0 && mono_pass_fwd(&input[..num_samples], &mut out[..num_samples], dpp) {
        m = num_samples & 7; // where the per-sample ring index would have ended
    } else if dpp.term > MAX_TERM {
        for n in 0..num_samples {
            let i = idx(n);
            let sam_a = if dpp.term & 1 != 0 {
                dpp.samples_a[0].wrapping_mul(2).wrapping_sub(dpp.samples_a[1])
            } else {
                (dpp.samples_a[0].wrapping_mul(3).wrapping_sub(dpp.samples_a[1])) >> 1
            };
            dpp.samples_a[1] = dpp.samples_a[0];
            let mut left = input[i];
            dpp.samples_a[0] = left;
            left = left.wrapping_sub(apply_weight(dpp.weight_a, sam_a));
            update_weight(&mut dpp.weight_a, dpp.delta, sam_a, left);
            dpp.sum_a = dpp.sum_a.wrapping_add(dpp.weight_a);
            out[i] = left;
        }
    } else if dpp.term > 0 {
        for n in 0..num_samples {
            let i = idx(n);
            let k = (m + dpp.term as usize) & 7;
            let sam_a = dpp.samples_a[m];
            let mut left = input[i];
            dpp.samples_a[k] = left;
            m = (m + 1) & 7;
            left = left.wrapping_sub(apply_weight(dpp.weight_a, sam_a));
            update_weight(&mut dpp.weight_a, dpp.delta, sam_a, left);
            dpp.sum_a = dpp.sum_a.wrapping_add(dpp.weight_a);
            out[i] = left;
        }
    }

    if m != 0 && dpp.term > 0 && dpp.term <= MAX_TERM {
        let t = dpp.samples_a;
        for k in 0..8 {
            dpp.samples_a[k] = t[m];
            m = (m + 1) & 7;
        }
    }
}

/// The forward loop of decorr_mono_pass() with the term as a constant and the pass state in
/// locals (exactly the same arithmetic, so the same outputs, sum and final state). Returns
/// false, doing nothing, for terms it does not cover.
fn mono_pass_fwd(input: &[i32], out: &mut [i32], dpp: &mut DecorrPass) -> bool {
    fn run<const T: i32>(input: &[i32], out: &mut [i32], dpp: &mut DecorrPass) {
        let (mut r, mut h) = (Regs::load(dpp), dpp.samples_a);
        let delta = r.delta;
        let mut sum = dpp.sum_a;
        for (i, (o, &x)) in out.iter_mut().zip(input).enumerate() {
            *o = mono_step::<T>(&mut r, &mut h, i, x, delta);
            sum = sum.wrapping_add(r.wa);
        }
        store(T, &r, &Ring { a: h, b: dpp.samples_b }, dpp);
        dpp.sum_a = sum;
    }
    match dpp.term {
        17 => run::<17>(input, out, dpp),
        18 => run::<18>(input, out, dpp),
        1 => run::<1>(input, out, dpp),
        2 => run::<2>(input, out, dpp),
        3 => run::<3>(input, out, dpp),
        4 => run::<4>(input, out, dpp),
        5 => run::<5>(input, out, dpp),
        6 => run::<6>(input, out, dpp),
        7 => run::<7>(input, out, dpp),
        8 => run::<8>(input, out, dpp),
        _ => return false,
    }
    true
}

/// Port of extra1.c: decorr_mono_pass() with `dir = -1` (seeds weights and history).
fn decorr_mono_pass_reverse(input: &[i32], out: &mut [i32], num_samples: usize, dpp: &mut DecorrPass) {
    if num_samples < 2048 {
        let mut passes = 2048usize.div_ceil(num_samples);
        while passes > 0 {
            decorr_mono_pass(input, out, num_samples, dpp, -1);
            passes -= 1;
        }
    } else {
        decorr_mono_pass(input, out, 2048, dpp, -1);
    }
}

/// Port of extra1.c: reverse_mono_decorr(): convert the history left by a backward pass
/// into forward order, as the forward pass from the block start expects it.
fn reverse_mono_decorr(dpp: &mut DecorrPass) {
    if dpp.term > MAX_TERM {
        let calc = |a: &[i32; 8], t: i32| {
            if t & 1 != 0 {
                a[0].wrapping_mul(2).wrapping_sub(a[1])
            } else {
                (a[0].wrapping_mul(3).wrapping_sub(a[1])) >> 1
            }
        };
        let sam_a = calc(&dpp.samples_a, dpp.term);
        dpp.samples_a[1] = dpp.samples_a[0];
        dpp.samples_a[0] = sam_a;
        let sam_a = calc(&dpp.samples_a, dpp.term);
        dpp.samples_a[1] = sam_a;
    } else if dpp.term > 1 {
        let (mut i, mut j) = (0usize, (dpp.term - 1) as usize);
        let mut cnt = dpp.term / 2;
        while cnt > 0 {
            i &= 7;
            j &= 7;
            dpp.samples_a.swap(i, j);
            i += 1;
            j = j.wrapping_sub(1);
            cnt -= 1;
        }
    }
}

/// Port of extra1.c: decorr_mono_buffer(): pass `tindex` of a candidate list (seeded by a
/// backward pass with a larger delta; delta 0 gets the average weight of a delta-1 pass).
fn decorr_mono_buffer(samples: &[i32], outsamples: &mut [i32], num_samples: usize, dps: &mut [DecorrPass; MAX_NTERMS], tindex: usize) {
    let delta = dps[tindex].delta;
    let term = dps[tindex].term;
    let pre_delta = if delta == 7 {
        7
    } else if delta < 2 {
        3
    } else {
        delta + 1
    };

    let mut dp = DecorrPass { term, delta: pre_delta, ..Default::default() };
    decorr_mono_pass_reverse(samples, outsamples, num_samples, &mut dp);
    dp.delta = delta;

    if tindex == 0 {
        reverse_mono_decorr(&mut dp);
    } else {
        dp.samples_a = [0; 8];
    }

    dps[tindex].samples_a = dp.samples_a;
    dps[tindex].weight_a = dp.weight_a;

    if delta == 0 {
        dp.delta = 1;
        decorr_mono_pass(samples, outsamples, num_samples, &mut dp, 1);
        dp.delta = 0;
        dp.samples_a = dps[tindex].samples_a;
        // NB: in extra1.c this is `int32_t / uint32_t`, i.e. an UNSIGNED division (negative
        // sums produce huge weights and the candidate is then rejected). Replicated exactly
        // so that output stays byte-identical to libwavpack. (extra2.c divides signed.)
        dp.weight_a = ((dp.sum_a as u32) / num_samples as u32) as i32;
        dps[tindex].weight_a = dp.weight_a;
    }

    decorr_mono_pass(samples, outsamples, num_samples, &mut dp, 1);
}

/// Port of extra1.c: recurse_mono().
fn recurse_mono(ps: &mut PackStream, ctx: &PackCtx, info: &mut ExtraInfo, depth: usize, delta: i32, input_bits: u32) {
    let n = ps.block_samples as usize;
    let mut branches = ((ps.extra_flags & EXTRA_BRANCHES) >> 6) as i32 - depth as i32;
    let mut term_bits = [0u32; 22];

    if branches < 1 || depth + 1 == info.nterms {
        branches = 1;
    }

    for term in 1..=18i32 {
        if term == 17 && branches == 1 && depth + 1 < info.nterms {
            continue;
        }
        if term > 8 && term < 17 {
            continue;
        }
        if ctx.config_flags & CONFIG_FAST_FLAG != 0 && term > 4 && term < 17 {
            continue;
        }
        info.dps[depth].term = term;
        info.dps[depth].delta = delta;
        {
            let (s, o) = pair(&mut info.sampleptrs, depth, depth + 1);
            decorr_mono_buffer(s, o, n, &mut info.dps, depth);
        }
        let mut bits = log2buffer(&info.sampleptrs[depth + 1][..n], info.log_limit);
        if bits != u32::MAX && ps.flags & HYBRID_FLAG == 0 {
            bits = bits.wrapping_add(log2overhead_mono(info.dps[0].term, depth + 1));
        }
        if bits < info.best_bits {
            info.best_bits = bits;
            ps.decorr_passes = [DecorrPass::default(); MAX_NTERMS];
            ps.decorr_passes[..depth + 1].copy_from_slice(&info.dps[..depth + 1]);
            copy_vec(&mut info.sampleptrs, info.nterms + 1, depth + 1, n);
        }
        term_bits[(term + 3) as usize] = bits;
    }

    while depth + 1 < info.nterms && branches > 0 {
        branches -= 1;
        let mut local_best_bits = input_bits;
        let mut best_term = 0i32;
        for (i, &tb) in term_bits.iter().enumerate() {
            if tb != 0 && tb < local_best_bits {
                local_best_bits = tb;
                best_term = i as i32 - 3;
            }
        }
        if best_term == 0 {
            break;
        }
        term_bits[(best_term + 3) as usize] = 0;
        info.dps[depth].term = best_term;
        info.dps[depth].delta = delta;
        {
            let (s, o) = pair(&mut info.sampleptrs, depth, depth + 1);
            decorr_mono_buffer(s, o, n, &mut info.dps, depth);
        }
        recurse_mono(ps, ctx, info, depth + 1, delta, local_best_bits);
    }
}

/// Port of extra1.c: delta_mono().
fn delta_mono(ps: &mut PackStream, info: &mut ExtraInfo) {
    let n = ps.block_samples as usize;
    let mut lower = false;
    if ps.decorr_passes[0].term == 0 {
        return;
    }
    let delta = ps.decorr_passes[0].delta;

    let mut d = delta - 1;
    while d >= 0 {
        if d == 0 && ps.flags & HYBRID_FLAG != 0 {
            break;
        }
        let mut i = 0;
        while i < info.nterms && ps.decorr_passes[i].term != 0 {
            info.dps[i].term = ps.decorr_passes[i].term;
            info.dps[i].delta = d;
            let (s, o) = pair(&mut info.sampleptrs, i, i + 1);
            decorr_mono_buffer(s, o, n, &mut info.dps, i);
            i += 1;
        }
        let mut bits = log2buffer(&info.sampleptrs[i][..n], info.log_limit);
        if bits != u32::MAX && ps.flags & HYBRID_FLAG == 0 {
            bits = bits.wrapping_add(log2overhead_mono(ps.decorr_passes[0].term, i));
        }
        if bits < info.best_bits {
            lower = true;
            info.best_bits = bits;
            ps.decorr_passes = [DecorrPass::default(); MAX_NTERMS];
            ps.decorr_passes[..i].copy_from_slice(&info.dps[..i]);
            copy_vec(&mut info.sampleptrs, info.nterms + 1, i, n);
        } else {
            break;
        }
        d -= 1;
    }

    let mut d = delta + 1;
    while !lower && d <= 7 {
        let mut i = 0;
        while i < info.nterms && ps.decorr_passes[i].term != 0 {
            info.dps[i].term = ps.decorr_passes[i].term;
            info.dps[i].delta = d;
            let (s, o) = pair(&mut info.sampleptrs, i, i + 1);
            decorr_mono_buffer(s, o, n, &mut info.dps, i);
            i += 1;
        }
        let mut bits = log2buffer(&info.sampleptrs[i][..n], info.log_limit);
        if bits != u32::MAX && ps.flags & HYBRID_FLAG == 0 {
            bits = bits.wrapping_add(log2overhead_mono(ps.decorr_passes[0].term, i));
        }
        if bits < info.best_bits {
            info.best_bits = bits;
            ps.decorr_passes = [DecorrPass::default(); MAX_NTERMS];
            ps.decorr_passes[..i].copy_from_slice(&info.dps[..i]);
            copy_vec(&mut info.sampleptrs, info.nterms + 1, i, n);
        } else {
            break;
        }
        d += 1;
    }
}

/// Port of extra1.c: sort_mono().
fn sort_mono(ps: &mut PackStream, info: &mut ExtraInfo) {
    let n = ps.block_samples as usize;
    let mut reversed = true;
    while reversed {
        info.dps = ps.decorr_passes;
        reversed = false;
        let mut ri = 0;
        while ri < info.nterms && ps.decorr_passes[ri].term != 0 {
            if ri + 1 >= info.nterms || ps.decorr_passes[ri + 1].term == 0 {
                break;
            }
            if ps.decorr_passes[ri].term == ps.decorr_passes[ri + 1].term {
                let (s, o) = pair(&mut info.sampleptrs, ri, ri + 1);
                decorr_mono_buffer(s, o, n, &mut info.dps, ri);
                ri += 1;
                continue;
            }
            info.dps[ri] = ps.decorr_passes[ri + 1];
            info.dps[ri + 1] = ps.decorr_passes[ri];
            let mut i = ri;
            while i < info.nterms && ps.decorr_passes[i].term != 0 {
                let (s, o) = pair(&mut info.sampleptrs, i, i + 1);
                decorr_mono_buffer(s, o, n, &mut info.dps, i);
                i += 1;
            }
            let mut bits = log2buffer(&info.sampleptrs[i][..n], info.log_limit);
            if bits != u32::MAX && ps.flags & HYBRID_FLAG == 0 {
                bits = bits.wrapping_add(log2overhead_mono(ps.decorr_passes[0].term, i));
            }
            if bits < info.best_bits {
                reversed = true;
                info.best_bits = bits;
                ps.decorr_passes = [DecorrPass::default(); MAX_NTERMS];
                ps.decorr_passes[..i].copy_from_slice(&info.dps[..i]);
                copy_vec(&mut info.sampleptrs, info.nterms + 1, i, n);
            } else {
                info.dps[ri] = ps.decorr_passes[ri];
                info.dps[ri + 1] = ps.decorr_passes[ri + 1];
                let (s, o) = pair(&mut info.sampleptrs, ri, ri + 1);
                decorr_mono_buffer(s, o, n, &mut info.dps, ri);
            }
            ri += 1;
        }
    }
}

/// Port of extra1.c: analyze_mono().
fn analyze_mono(ps: &mut PackStream, ctx: &PackCtx, samples: &[i32], best_buffer: &mut [i32]) {
    let n = ps.block_samples as usize;
    let log_limit = log_limit(ps, ctx);

    ps.extra_flags = if ctx.config_flags & (CONFIG_HIGH_FLAG | CONFIG_VERY_HIGH_FLAG) != 0 {
        XTABLE[(ctx.xmode - 4) as usize]
    } else {
        XTABLE[(ctx.xmode - 3) as usize]
    };

    let nterms = ps.num_terms;
    let mut info = ExtraInfo {
        sampleptrs: (0..nterms + 2).map(|_| vec![0i32; n]).collect(),
        dps: ps.decorr_passes,
        nterms,
        log_limit,
        best_bits: 0,
    };
    info.sampleptrs[0].copy_from_slice(&samples[..n]);

    let mut i = 0;
    while i < info.nterms && info.dps[i].term != 0 {
        let (s, o) = pair(&mut info.sampleptrs, i, i + 1);
        decorr_mono_pass(s, o, n, &mut info.dps[i], 1);
        i += 1;
    }

    info.best_bits = log2buffer(&info.sampleptrs[info.nterms][..n], 0);
    if ps.flags & HYBRID_FLAG == 0 {
        info.best_bits = info.best_bits.wrapping_add(log2overhead_mono(info.dps[0].term, i));
    }
    copy_vec(&mut info.sampleptrs, info.nterms + 1, i, n);

    if ps.extra_flags & EXTRA_BRANCHES != 0 {
        let mut recurse_delta = 2;
        if ps.extra_flags & EXTRA_TRY_DELTAS != 0 && ps.extra_flags & EXTRA_ADJUST_DELTAS != 0 {
            recurse_delta = (ps.delta_decay as f64 + 0.5).floor() as i32;
        }
        let ib = log2buffer(&info.sampleptrs[0][..n], 0);
        recurse_mono(ps, ctx, &mut info, 0, recurse_delta, ib);
    }
    if ps.extra_flags & EXTRA_SORT_FIRST != 0 {
        sort_mono(ps, &mut info);
    }
    if ps.extra_flags & EXTRA_TRY_DELTAS != 0 {
        delta_mono(ps, &mut info);
    }
    if ps.extra_flags & EXTRA_SORT_LAST != 0 {
        sort_mono(ps, &mut info);
    }

    best_buffer[..n].copy_from_slice(&info.sampleptrs[info.nterms + 1][..n]);

    let mut i = 0;
    while i < info.nterms {
        if ps.decorr_passes[i].term == 0 {
            break;
        }
        i += 1;
    }
    ps.num_terms = i;
}

/// Port of extra1.c: mono_add_noise().
fn mono_add_noise(ps: &mut PackStream, lptr: &mut [i32], rptr: &[i32]) {
    let n = ps.block_samples as usize;
    let is_new = ps.flags & NEW_SHAPING != 0;
    let mut shaping_idx = ps.dc.shaping_array;
    let mut error: i32 = 0;

    scan_word(&mut ps.w, ps.flags, ps.bits, rptr, n, -1);

    if ps.flags & HYBRID_SHAPE != 0 {
        for i in 0..n {
            let shaping_weight = match shaping_idx {
                Some(ix) => {
                    let v = ps.dc.shaping_data.as_ref().map(|d| d[ix] as i32).unwrap_or(0);
                    shaping_idx = Some(ix + 1);
                    v
                }
                None => {
                    ps.dc.shaping_acc[0] = ps.dc.shaping_acc[0].wrapping_add(ps.dc.shaping_delta[0]);
                    ps.dc.shaping_acc[0] >> 16
                }
            };
            let mut temp = apply_weight(shaping_weight, error).wrapping_neg();
            if is_new && shaping_weight < 0 && temp != 0 {
                if temp == error {
                    temp = if temp < 0 { temp + 1 } else { temp - 1 };
                }
                error = nosend_word(&mut ps.w, ps.flags, rptr[i], 0).wrapping_sub(rptr[i]).wrapping_add(temp);
                lptr[i] = lptr[i].wrapping_add(error);
            } else {
                error = nosend_word(&mut ps.w, ps.flags, rptr[i], 0).wrapping_sub(rptr[i]);
                lptr[i] = lptr[i].wrapping_add(error.wrapping_add(temp));
            }
        }
        if shaping_idx.is_none() || ps.dc.shaping_array.is_none() {
            ps.dc.shaping_acc[0] = ps.dc.shaping_acc[0].wrapping_sub(ps.dc.shaping_delta[0].wrapping_mul(n as i32));
        }
    } else {
        for i in 0..n {
            let v = nosend_word(&mut ps.w, ps.flags, rptr[i], 0).wrapping_sub(rptr[i]);
            lptr[i] = lptr[i].wrapping_add(v);
        }
    }
}

/// Port of extra1.c: execute_mono(). `no_history`: the stream has no usable filter state
/// (first block, or reset); `do_samples`: replace `samples` with the winner's residuals.
pub fn execute_mono(ps: &mut PackStream, ctx: &PackCtx, samples: &mut [i32], mut no_history: bool, do_samples: bool) {
    let num_samples = ps.block_samples as usize;

    if samples[..num_samples].iter().all(|&s| s == 0) {
        ps.decorr_passes = [DecorrPass::default(); MAX_NTERMS];
        ps.num_terms = 0;
        ps.init_words();
        return;
    }

    let log_limit = log_limit(ps, ctx);

    // (assigned at the start of every trial below, before any use)
    let mut save_decorr_passes: [DecorrPass; MAX_NTERMS];
    let mut temp_buffer = [vec![0i32; num_samples], vec![0i32; num_samples]];
    let mut best_buffer = vec![0i32; num_samples];
    let mut noisy_buffer: Option<Vec<i32>> = None;
    let mut best_size = u32::MAX;

    if ps.num_passes > 1 && ps.flags & HYBRID_FLAG != 0 {
        let mut noisy = samples[..num_samples].to_vec();
        no_history = true;

        let terms = [18, 18, 2, 17, 3];
        let mut src: Vec<i32> = samples[..num_samples].to_vec();
        for &t in terms.iter() {
            let mut dp = DecorrPass { delta: 2, term: t, ..Default::default() };
            let mut out = vec![0i32; num_samples];
            decorr_mono_pass_reverse(&src, &mut out, num_samples, &mut dp);
            reverse_mono_decorr(&mut dp);
            decorr_mono_pass(&src, &mut out, num_samples, &mut dp, 1);
            src = out;
        }
        mono_add_noise(ps, &mut noisy, &src);
        noisy_buffer = Some(noisy);
    }

    if no_history || ps.num_passes >= 7 {
        ps.best_decorr = 0;
        ps.mask_decorr = 0;
    }

    let source: Vec<i32> = match &noisy_buffer {
        Some(nb) => nb.clone(),
        None => samples[..num_samples].to_vec(),
    };

    let mut pi = 0;
    while pi < ps.num_passes {
        let c;
        if pi == 0 {
            c = ps.best_decorr;
        } else {
            c = if ps.mask_decorr == 0 { 0 } else { (ps.best_decorr & (ps.mask_decorr - 1)) | ps.mask_decorr };
            if c == ps.best_decorr {
                ps.mask_decorr = if ps.mask_decorr != 0 { (ps.mask_decorr << 1) & (ps.num_decorrs - 1) } else { 1 };
                continue;
            }
        }

        let wpds = ps.decorr_specs[c];
        let mut nterms = wpds.nterms();
        let mut size;
        let mut j;

        loop {
            temp_buffer[0].copy_from_slice(&source);
            save_decorr_passes = [DecorrPass::default(); MAX_NTERMS];
            j = 0;
            while j < nterms {
                let mut tdp = DecorrPass { delta: wpds.delta, term: wpds.terms[j] as i32, ..Default::default() };
                if tdp.term < 0 {
                    tdp.term = 1;
                }
                let (a, b) = temp_buffer.split_at_mut(1);
                let (src, dst): (&[i32], &mut [i32]) = if j & 1 == 0 { (&a[0], &mut b[0]) } else { (&b[0], &mut a[0]) };
                decorr_mono_pass_reverse(src, dst, num_samples, &mut tdp);
                if j != 0 {
                    tdp.samples_a = [0; 8];
                } else {
                    reverse_mono_decorr(&mut tdp);
                }
                save_decorr_passes[j] = tdp;
                decorr_mono_pass(src, dst, num_samples, &mut tdp, 1);
                j += 1;
            }
            size = log2buffer(&temp_buffer[j & 1], log_limit);
            if size == u32::MAX && nterms != 0 {
                nterms >>= 1;
            } else {
                break;
            }
        }

        if ps.flags & HYBRID_FLAG == 0 {
            size = size.wrapping_add(log2overhead_mono(wpds.terms[0] as i32, nterms));
        }

        if size < best_size {
            best_buffer.copy_from_slice(&temp_buffer[j & 1]);
            ps.decorr_passes = save_decorr_passes;
            ps.num_terms = nterms;
            ps.best_decorr = c;
            best_size = size;
        }

        let was = pi;
        pi += 1;
        if was != 0 {
            ps.mask_decorr = if ps.mask_decorr != 0 { (ps.mask_decorr << 1) & (ps.num_decorrs - 1) } else { 1 };
        }
    }

    if ctx.xmode > 3 {
        let src = noisy_buffer.as_deref().unwrap_or(&samples[..num_samples]).to_vec();
        analyze_mono(ps, ctx, &src, &mut best_buffer);
    }

    if do_samples {
        samples[..num_samples].copy_from_slice(&best_buffer);
    }

    if no_history || ctx.xmode > 3 {
        scan_word(&mut ps.w, ps.flags, ps.bits, &best_buffer, num_samples, -1);
    }
}

// =========================================================================================
// stereo (extra2.c)
// =========================================================================================

/// Port of extra2.c: decorr_stereo_pass() (forwards or backwards, with weight sums).
fn decorr_stereo_pass(input: &[i32], out: &mut [i32], num_samples: usize, dpp: &mut DecorrPass, dir: i32) {
    let mut m = 0usize;
    dpp.sum_a = 0;
    dpp.sum_b = 0;
    dpp.weight_a = restore_weight(store_weight(dpp.weight_a));
    dpp.weight_b = restore_weight(store_weight(dpp.weight_b));
    for i in 0..8 {
        dpp.samples_a[i] = wp_exp2s(wp_log2s(dpp.samples_a[i]));
        dpp.samples_b[i] = wp_exp2s(wp_log2s(dpp.samples_b[i]));
    }

    let idx = |n: usize| if dir < 0 { (num_samples - 1 - n) * 2 } else { n * 2 };

    if dir > 0 && stereo_pass_fwd(&input[..num_samples * 2], &mut out[..num_samples * 2], dpp) {
        return;
    }

    match dpp.term {
        2 => {
            for n in 0..num_samples {
                let i = idx(n);
                let sam = dpp.samples_a[0];
                dpp.samples_a[0] = dpp.samples_a[1];
                dpp.samples_a[1] = input[i];
                let tmp = input[i].wrapping_sub(apply_weight(dpp.weight_a, sam));
                out[i] = tmp;
                update_weight(&mut dpp.weight_a, dpp.delta, sam, tmp);
                dpp.sum_a = dpp.sum_a.wrapping_add(dpp.weight_a);

                let sam = dpp.samples_b[0];
                dpp.samples_b[0] = dpp.samples_b[1];
                dpp.samples_b[1] = input[i + 1];
                let tmp = input[i + 1].wrapping_sub(apply_weight(dpp.weight_b, sam));
                out[i + 1] = tmp;
                update_weight(&mut dpp.weight_b, dpp.delta, sam, tmp);
                dpp.sum_b = dpp.sum_b.wrapping_add(dpp.weight_b);
            }
        }
        17 => {
            for n in 0..num_samples {
                let i = idx(n);
                let sam = dpp.samples_a[0].wrapping_mul(2).wrapping_sub(dpp.samples_a[1]);
                dpp.samples_a[1] = dpp.samples_a[0];
                dpp.samples_a[0] = input[i];
                let tmp = input[i].wrapping_sub(apply_weight(dpp.weight_a, sam));
                out[i] = tmp;
                update_weight(&mut dpp.weight_a, dpp.delta, sam, tmp);
                dpp.sum_a = dpp.sum_a.wrapping_add(dpp.weight_a);

                let sam = dpp.samples_b[0].wrapping_mul(2).wrapping_sub(dpp.samples_b[1]);
                dpp.samples_b[1] = dpp.samples_b[0];
                dpp.samples_b[0] = input[i + 1];
                let tmp = input[i + 1].wrapping_sub(apply_weight(dpp.weight_b, sam));
                out[i + 1] = tmp;
                update_weight(&mut dpp.weight_b, dpp.delta, sam, tmp);
                dpp.sum_b = dpp.sum_b.wrapping_add(dpp.weight_b);
            }
        }
        18 => {
            for n in 0..num_samples {
                let i = idx(n);
                let sam = dpp.samples_a[0].wrapping_add((dpp.samples_a[0].wrapping_sub(dpp.samples_a[1])) >> 1);
                dpp.samples_a[1] = dpp.samples_a[0];
                dpp.samples_a[0] = input[i];
                let tmp = input[i].wrapping_sub(apply_weight(dpp.weight_a, sam));
                out[i] = tmp;
                update_weight(&mut dpp.weight_a, dpp.delta, sam, tmp);
                dpp.sum_a = dpp.sum_a.wrapping_add(dpp.weight_a);

                let sam = dpp.samples_b[0].wrapping_add((dpp.samples_b[0].wrapping_sub(dpp.samples_b[1])) >> 1);
                dpp.samples_b[1] = dpp.samples_b[0];
                dpp.samples_b[0] = input[i + 1];
                let tmp = input[i + 1].wrapping_sub(apply_weight(dpp.weight_b, sam));
                out[i + 1] = tmp;
                update_weight(&mut dpp.weight_b, dpp.delta, sam, tmp);
                dpp.sum_b = dpp.sum_b.wrapping_add(dpp.weight_b);
            }
        }
        -1 => {
            for n in 0..num_samples {
                let i = idx(n);
                let sam_a = dpp.samples_a[0];
                let sam_b = input[i];
                let tmp = sam_b.wrapping_sub(apply_weight(dpp.weight_a, sam_a));
                out[i] = tmp;
                update_weight_clip(&mut dpp.weight_a, dpp.delta, sam_a, tmp);
                dpp.sum_a = dpp.sum_a.wrapping_add(dpp.weight_a);

                dpp.samples_a[0] = input[i + 1];
                let tmp = input[i + 1].wrapping_sub(apply_weight(dpp.weight_b, sam_b));
                out[i + 1] = tmp;
                update_weight_clip(&mut dpp.weight_b, dpp.delta, sam_b, tmp);
                dpp.sum_b = dpp.sum_b.wrapping_add(dpp.weight_b);
            }
        }
        -2 => {
            for n in 0..num_samples {
                let i = idx(n);
                let sam_b = dpp.samples_b[0];
                let sam_a = input[i + 1];
                let tmp = sam_a.wrapping_sub(apply_weight(dpp.weight_b, sam_b));
                out[i + 1] = tmp;
                update_weight_clip(&mut dpp.weight_b, dpp.delta, sam_b, tmp);
                dpp.sum_b = dpp.sum_b.wrapping_add(dpp.weight_b);

                dpp.samples_b[0] = input[i];
                let tmp = input[i].wrapping_sub(apply_weight(dpp.weight_a, sam_a));
                out[i] = tmp;
                update_weight_clip(&mut dpp.weight_a, dpp.delta, sam_a, tmp);
                dpp.sum_a = dpp.sum_a.wrapping_add(dpp.weight_a);
            }
        }
        -3 => {
            for n in 0..num_samples {
                let i = idx(n);
                let sam_a = dpp.samples_a[0];
                let sam_b = dpp.samples_b[0];

                dpp.samples_a[0] = input[i + 1];
                let tmp = input[i + 1].wrapping_sub(apply_weight(dpp.weight_b, sam_b));
                out[i + 1] = tmp;
                update_weight_clip(&mut dpp.weight_b, dpp.delta, sam_b, tmp);
                dpp.sum_b = dpp.sum_b.wrapping_add(dpp.weight_b);

                dpp.samples_b[0] = input[i];
                let tmp = input[i].wrapping_sub(apply_weight(dpp.weight_a, sam_a));
                out[i] = tmp;
                update_weight_clip(&mut dpp.weight_a, dpp.delta, sam_a, tmp);
                dpp.sum_a = dpp.sum_a.wrapping_add(dpp.weight_a);
            }
        }
        term => {
            let mut k = (term as usize) & 7;
            for n in 0..num_samples {
                let i = idx(n);
                let sam = dpp.samples_a[m];
                dpp.samples_a[k] = input[i];
                let tmp = input[i].wrapping_sub(apply_weight(dpp.weight_a, sam));
                out[i] = tmp;
                update_weight(&mut dpp.weight_a, dpp.delta, sam, tmp);
                dpp.sum_a = dpp.sum_a.wrapping_add(dpp.weight_a);

                let sam = dpp.samples_b[m];
                dpp.samples_b[k] = input[i + 1];
                let tmp = input[i + 1].wrapping_sub(apply_weight(dpp.weight_b, sam));
                out[i + 1] = tmp;
                update_weight(&mut dpp.weight_b, dpp.delta, sam, tmp);
                dpp.sum_b = dpp.sum_b.wrapping_add(dpp.weight_b);

                m = (m + 1) & 7;
                k = (k + 1) & 7;
            }
            if m != 0 {
                let ta = dpp.samples_a;
                let tb = dpp.samples_b;
                for kk in 0..8 {
                    dpp.samples_a[kk] = ta[m];
                    dpp.samples_b[kk] = tb[m];
                    m = (m + 1) & 7;
                }
            }
        }
    }
}

/// The forward loop of decorr_stereo_pass() with the term as a constant and the pass state
/// in locals (exactly the same arithmetic, so the same outputs, sums and final state,
/// including term 2's shift-register layout and the ring rotation of the other terms 1..8).
/// Returns false, doing nothing, for terms it does not cover.
fn stereo_pass_fwd(input: &[i32], out: &mut [i32], dpp: &mut DecorrPass) -> bool {
    fn run<const T: i32>(input: &[i32], out: &mut [i32], dpp: &mut DecorrPass) {
        let (mut r, mut h) = (Regs::load(dpp), Ring::load(dpp));
        let delta = r.delta;
        let (mut sum_a, mut sum_b) = (dpp.sum_a, dpp.sum_b);
        for (i, (o, x)) in out.chunks_exact_mut(2).zip(input.chunks_exact(2)).enumerate() {
            let (mut a, mut b) = (x[0], x[1]);
            if T == 2 {
                // extra2.c keeps term 2's history as a two-sample shift register
                let sam = r.a0;
                r.a0 = r.a1;
                r.a1 = a;
                a = a.wrapping_sub(apply_weight(r.wa, sam));
                update_weight(&mut r.wa, r.delta, sam, a);
                let sam = r.b0;
                r.b0 = r.b1;
                r.b1 = b;
                b = b.wrapping_sub(apply_weight(r.wb, sam));
                update_weight(&mut r.wb, r.delta, sam, b);
            } else {
                stereo_step::<T>(&mut r, &mut h, i, &mut a, &mut b, delta);
            }
            sum_a = sum_a.wrapping_add(r.wa);
            sum_b = sum_b.wrapping_add(r.wb);
            o[0] = a;
            o[1] = b;
        }
        store(T, &r, &h, dpp);
        if T == 2 {
            dpp.samples_a[0] = r.a0;
            dpp.samples_a[1] = r.a1;
            dpp.samples_b[0] = r.b0;
            dpp.samples_b[1] = r.b1;
        }
        let mut m = (input.len() / 2) & 7;
        if (1..=MAX_TERM).contains(&T) && T != 2 && m != 0 {
            let (ta, tb) = (dpp.samples_a, dpp.samples_b);
            for k in 0..8 {
                dpp.samples_a[k] = ta[m];
                dpp.samples_b[k] = tb[m];
                m = (m + 1) & 7;
            }
        }
        dpp.sum_a = sum_a;
        dpp.sum_b = sum_b;
    }
    match dpp.term {
        17 => run::<17>(input, out, dpp),
        18 => run::<18>(input, out, dpp),
        -1 => run::<-1>(input, out, dpp),
        -2 => run::<-2>(input, out, dpp),
        -3 => run::<-3>(input, out, dpp),
        1 => run::<1>(input, out, dpp),
        2 => run::<2>(input, out, dpp),
        3 => run::<3>(input, out, dpp),
        4 => run::<4>(input, out, dpp),
        5 => run::<5>(input, out, dpp),
        6 => run::<6>(input, out, dpp),
        7 => run::<7>(input, out, dpp),
        8 => run::<8>(input, out, dpp),
        _ => return false,
    }
    true
}

/// Port of extra2.c: decorr_stereo_pass() with `dir = -1`.
fn decorr_stereo_pass_reverse(input: &[i32], out: &mut [i32], num_samples: usize, dpp: &mut DecorrPass) {
    if num_samples < 2048 {
        let mut passes = 2048usize.div_ceil(num_samples);
        while passes > 0 {
            decorr_stereo_pass(input, out, num_samples, dpp, -1);
            passes -= 1;
        }
    } else {
        decorr_stereo_pass(input, out, 2048, dpp, -1);
    }
}

/// Port of extra2.c: reverse_decorr().
fn reverse_decorr(dpp: &mut DecorrPass) {
    if dpp.term > MAX_TERM {
        let calc = |a: &[i32; 8], t: i32| {
            if t & 1 != 0 {
                a[0].wrapping_mul(2).wrapping_sub(a[1])
            } else {
                (a[0].wrapping_mul(3).wrapping_sub(a[1])) >> 1
            }
        };
        let sam_a = calc(&dpp.samples_a, dpp.term);
        let sam_b = calc(&dpp.samples_b, dpp.term);
        dpp.samples_a[1] = dpp.samples_a[0];
        dpp.samples_b[1] = dpp.samples_b[0];
        dpp.samples_a[0] = sam_a;
        dpp.samples_b[0] = sam_b;
        let sam_a = calc(&dpp.samples_a, dpp.term);
        let sam_b = calc(&dpp.samples_b, dpp.term);
        dpp.samples_a[1] = sam_a;
        dpp.samples_b[1] = sam_b;
    } else if dpp.term > 1 {
        let (mut i, mut j) = (0usize, (dpp.term - 1) as usize);
        let mut cnt = dpp.term / 2;
        while cnt > 0 {
            i &= 7;
            j &= 7;
            dpp.samples_a.swap(i, j);
            dpp.samples_b.swap(i, j);
            i += 1;
            j = j.wrapping_sub(1);
            cnt -= 1;
        }
    }
}

/// Port of extra2.c: decorr_stereo_buffer().
fn decorr_stereo_buffer(dps: &mut [DecorrPass; MAX_NTERMS], samples: &[i32], outsamples: &mut [i32], num_samples: usize, tindex: usize) {
    let delta = dps[tindex].delta;
    let term = dps[tindex].term;
    let pre_delta = if delta == 7 {
        7
    } else if delta < 2 {
        3
    } else {
        delta + 1
    };

    let mut dp = DecorrPass { term, delta: pre_delta, ..Default::default() };
    decorr_stereo_pass_reverse(samples, outsamples, num_samples, &mut dp);
    dp.delta = delta;

    if tindex == 0 {
        reverse_decorr(&mut dp);
    } else {
        dp.samples_a = [0; 8];
        dp.samples_b = [0; 8];
    }

    dps[tindex].samples_a = dp.samples_a;
    dps[tindex].samples_b = dp.samples_b;
    dps[tindex].weight_a = dp.weight_a;
    dps[tindex].weight_b = dp.weight_b;

    if delta == 0 {
        dp.delta = 1;
        decorr_stereo_pass(samples, outsamples, num_samples, &mut dp, 1);
        dp.delta = 0;
        dp.samples_a = dps[tindex].samples_a;
        dp.samples_b = dps[tindex].samples_b;
        dp.weight_a = dp.sum_a / num_samples as i32;
        dp.weight_b = dp.sum_b / num_samples as i32;
        dps[tindex].weight_a = dp.weight_a;
        dps[tindex].weight_b = dp.weight_b;
    }

    decorr_stereo_pass(samples, outsamples, num_samples, &mut dp, 1);
}

/// Port of extra2.c: recurse_stereo().
fn recurse_stereo(ps: &mut PackStream, ctx: &PackCtx, info: &mut ExtraInfo, depth: usize, delta: i32, input_bits: u32) {
    let n = ps.block_samples as usize;
    let mut branches = ((ps.extra_flags & EXTRA_BRANCHES) >> 6) as i32 - depth as i32;
    let mut term_bits = [0u32; 22];

    if branches < 1 || depth + 1 == info.nterms {
        branches = 1;
    }

    for term in -3..=18i32 {
        if term == 0 || (term > 8 && term < 17) {
            continue;
        }
        if term == 17 && branches == 1 && depth + 1 < info.nterms {
            continue;
        }
        if (term == -1 || term == -2) && ps.flags & CROSS_DECORR == 0 {
            continue;
        }
        if ctx.config_flags & CONFIG_FAST_FLAG != 0 && term > 4 && term < 17 {
            continue;
        }
        info.dps[depth].term = term;
        info.dps[depth].delta = delta;
        {
            let (s, o) = pair(&mut info.sampleptrs, depth, depth + 1);
            decorr_stereo_buffer(&mut info.dps, s, o, n, depth);
        }
        let mut bits = log2buffer(&info.sampleptrs[depth + 1][..n * 2], info.log_limit);
        if bits != u32::MAX && ps.flags & HYBRID_FLAG == 0 {
            bits = bits.wrapping_add(log2overhead_stereo(info.dps[0].term, depth + 1));
        }
        if bits < info.best_bits {
            info.best_bits = bits;
            ps.decorr_passes = [DecorrPass::default(); MAX_NTERMS];
            ps.decorr_passes[..depth + 1].copy_from_slice(&info.dps[..depth + 1]);
            copy_vec(&mut info.sampleptrs, info.nterms + 1, depth + 1, n * 2);
        }
        term_bits[(term + 3) as usize] = bits;
    }

    while depth + 1 < info.nterms && branches > 0 {
        branches -= 1;
        let mut local_best_bits = input_bits;
        let mut best_term = 0i32;
        for (i, &tb) in term_bits.iter().enumerate() {
            if tb != 0 && tb < local_best_bits {
                local_best_bits = tb;
                best_term = i as i32 - 3;
            }
        }
        if best_term == 0 {
            break;
        }
        term_bits[(best_term + 3) as usize] = 0;
        info.dps[depth].term = best_term;
        info.dps[depth].delta = delta;
        {
            let (s, o) = pair(&mut info.sampleptrs, depth, depth + 1);
            decorr_stereo_buffer(&mut info.dps, s, o, n, depth);
        }
        recurse_stereo(ps, ctx, info, depth + 1, delta, local_best_bits);
    }
}

/// Port of extra2.c: delta_stereo().
fn delta_stereo(ps: &mut PackStream, info: &mut ExtraInfo) {
    let n = ps.block_samples as usize;
    let mut lower = false;
    if ps.decorr_passes[0].term == 0 {
        return;
    }
    let delta = ps.decorr_passes[0].delta;

    let mut d = delta - 1;
    while d >= 0 {
        if d == 0 && ps.flags & HYBRID_FLAG != 0 {
            break;
        }
        let mut i = 0;
        while i < info.nterms && ps.decorr_passes[i].term != 0 {
            info.dps[i].term = ps.decorr_passes[i].term;
            info.dps[i].delta = d;
            let (s, o) = pair(&mut info.sampleptrs, i, i + 1);
            decorr_stereo_buffer(&mut info.dps, s, o, n, i);
            i += 1;
        }
        let mut bits = log2buffer(&info.sampleptrs[i][..n * 2], info.log_limit);
        if bits != u32::MAX && ps.flags & HYBRID_FLAG == 0 {
            bits = bits.wrapping_add(log2overhead_stereo(ps.decorr_passes[0].term, i));
        }
        if bits < info.best_bits {
            lower = true;
            info.best_bits = bits;
            ps.decorr_passes = [DecorrPass::default(); MAX_NTERMS];
            ps.decorr_passes[..i].copy_from_slice(&info.dps[..i]);
            copy_vec(&mut info.sampleptrs, info.nterms + 1, i, n * 2);
        } else {
            break;
        }
        d -= 1;
    }

    let mut d = delta + 1;
    while !lower && d <= 7 {
        let mut i = 0;
        while i < info.nterms && ps.decorr_passes[i].term != 0 {
            info.dps[i].term = ps.decorr_passes[i].term;
            info.dps[i].delta = d;
            let (s, o) = pair(&mut info.sampleptrs, i, i + 1);
            decorr_stereo_buffer(&mut info.dps, s, o, n, i);
            i += 1;
        }
        let mut bits = log2buffer(&info.sampleptrs[i][..n * 2], info.log_limit);
        if bits != u32::MAX && ps.flags & HYBRID_FLAG == 0 {
            bits = bits.wrapping_add(log2overhead_stereo(ps.decorr_passes[0].term, i));
        }
        if bits < info.best_bits {
            info.best_bits = bits;
            ps.decorr_passes = [DecorrPass::default(); MAX_NTERMS];
            ps.decorr_passes[..i].copy_from_slice(&info.dps[..i]);
            copy_vec(&mut info.sampleptrs, info.nterms + 1, i, n * 2);
        } else {
            break;
        }
        d += 1;
    }
}

/// Port of extra2.c: sort_stereo().
fn sort_stereo(ps: &mut PackStream, info: &mut ExtraInfo) {
    let n = ps.block_samples as usize;
    let mut reversed = true;
    while reversed {
        info.dps = ps.decorr_passes;
        reversed = false;
        let mut ri = 0;
        while ri < info.nterms && ps.decorr_passes[ri].term != 0 {
            if ri + 1 >= info.nterms || ps.decorr_passes[ri + 1].term == 0 {
                break;
            }
            if ps.decorr_passes[ri].term == ps.decorr_passes[ri + 1].term {
                let (s, o) = pair(&mut info.sampleptrs, ri, ri + 1);
                decorr_stereo_buffer(&mut info.dps, s, o, n, ri);
                ri += 1;
                continue;
            }
            info.dps[ri] = ps.decorr_passes[ri + 1];
            info.dps[ri + 1] = ps.decorr_passes[ri];
            let mut i = ri;
            while i < info.nterms && ps.decorr_passes[i].term != 0 {
                let (s, o) = pair(&mut info.sampleptrs, i, i + 1);
                decorr_stereo_buffer(&mut info.dps, s, o, n, i);
                i += 1;
            }
            let mut bits = log2buffer(&info.sampleptrs[i][..n * 2], info.log_limit);
            if bits != u32::MAX && ps.flags & HYBRID_FLAG == 0 {
                bits = bits.wrapping_add(log2overhead_stereo(ps.decorr_passes[0].term, i));
            }
            if bits < info.best_bits {
                reversed = true;
                info.best_bits = bits;
                ps.decorr_passes = [DecorrPass::default(); MAX_NTERMS];
                ps.decorr_passes[..i].copy_from_slice(&info.dps[..i]);
                copy_vec(&mut info.sampleptrs, info.nterms + 1, i, n * 2);
            } else {
                info.dps[ri] = ps.decorr_passes[ri];
                info.dps[ri + 1] = ps.decorr_passes[ri + 1];
                let (s, o) = pair(&mut info.sampleptrs, ri, ri + 1);
                decorr_stereo_buffer(&mut info.dps, s, o, n, ri);
            }
            ri += 1;
        }
    }
}

/// Port of extra2.c: analyze_stereo().
fn analyze_stereo(ps: &mut PackStream, ctx: &PackCtx, samples: &[i32], best_buffer: &mut [i32]) {
    let n = ps.block_samples as usize;
    let log_limit = log_limit(ps, ctx);

    ps.extra_flags = if ctx.config_flags & (CONFIG_HIGH_FLAG | CONFIG_VERY_HIGH_FLAG) != 0 {
        XTABLE[(ctx.xmode - 4) as usize]
    } else {
        XTABLE[(ctx.xmode - 3) as usize]
    };

    let nterms = ps.num_terms;
    let mut info = ExtraInfo {
        sampleptrs: (0..nterms + 2).map(|_| vec![0i32; n * 2]).collect(),
        dps: ps.decorr_passes,
        nterms,
        log_limit,
        best_bits: 0,
    };
    info.sampleptrs[0].copy_from_slice(&samples[..n * 2]);

    let mut i = 0;
    while i < info.nterms && info.dps[i].term != 0 {
        let (s, o) = pair(&mut info.sampleptrs, i, i + 1);
        decorr_stereo_pass(s, o, n, &mut info.dps[i], 1);
        i += 1;
    }

    info.best_bits = log2buffer(&info.sampleptrs[info.nterms][..n * 2], 0);
    if ps.flags & HYBRID_FLAG == 0 {
        info.best_bits = info.best_bits.wrapping_add(log2overhead_stereo(info.dps[0].term, i));
    }
    copy_vec(&mut info.sampleptrs, info.nterms + 1, i, n * 2);

    if ps.extra_flags & EXTRA_BRANCHES != 0 {
        let mut recurse_delta = 2;
        if ps.extra_flags & EXTRA_TRY_DELTAS != 0 && ps.extra_flags & EXTRA_ADJUST_DELTAS != 0 {
            recurse_delta = (ps.delta_decay as f64 + 0.5).floor() as i32;
        }
        let ib = log2buffer(&info.sampleptrs[0][..n * 2], 0);
        recurse_stereo(ps, ctx, &mut info, 0, recurse_delta, ib);
    }
    if ps.extra_flags & EXTRA_SORT_FIRST != 0 {
        sort_stereo(ps, &mut info);
    }
    if ps.extra_flags & EXTRA_TRY_DELTAS != 0 {
        delta_stereo(ps, &mut info);
    }
    if ps.extra_flags & EXTRA_SORT_LAST != 0 {
        sort_stereo(ps, &mut info);
    }

    best_buffer[..n * 2].copy_from_slice(&info.sampleptrs[info.nterms + 1][..n * 2]);

    let mut i = 0;
    while i < info.nterms {
        if ps.decorr_passes[i].term == 0 {
            break;
        }
        i += 1;
    }
    ps.num_terms = i;
}

/// Port of extra2.c: stereo_add_noise().
fn stereo_add_noise(ps: &mut PackStream, lptr: &mut [i32], rptr: &[i32]) {
    let n = ps.block_samples as usize;
    let is_new = ps.flags & NEW_SHAPING != 0;
    let mut shaping_idx = ps.dc.shaping_array;
    let mut error = [0i32; 2];

    scan_word(&mut ps.w, ps.flags, ps.bits, rptr, n, -1);

    if ps.flags & HYBRID_SHAPE != 0 {
        for i in 0..n {
            let mut shaping_weight = match shaping_idx {
                Some(ix) => {
                    let v = ps.dc.shaping_data.as_ref().map(|d| d[ix] as i32).unwrap_or(0);
                    shaping_idx = Some(ix + 1);
                    v
                }
                None => {
                    ps.dc.shaping_acc[0] = ps.dc.shaping_acc[0].wrapping_add(ps.dc.shaping_delta[0]);
                    ps.dc.shaping_acc[0] >> 16
                }
            };
            for ch in 0..2 {
                if ch == 1 && shaping_idx.is_none() {
                    ps.dc.shaping_acc[1] = ps.dc.shaping_acc[1].wrapping_add(ps.dc.shaping_delta[1]);
                    shaping_weight = ps.dc.shaping_acc[1] >> 16;
                }
                let mut temp = apply_weight(shaping_weight, error[ch]).wrapping_neg();
                let r = rptr[i * 2 + ch];
                if is_new && shaping_weight < 0 && temp != 0 {
                    if temp == error[ch] {
                        temp = if temp < 0 { temp + 1 } else { temp - 1 };
                    }
                    error[ch] = nosend_word(&mut ps.w, ps.flags, r, ch).wrapping_sub(r).wrapping_add(temp);
                    lptr[i * 2 + ch] = lptr[i * 2 + ch].wrapping_add(error[ch]);
                } else {
                    error[ch] = nosend_word(&mut ps.w, ps.flags, r, ch).wrapping_sub(r);
                    lptr[i * 2 + ch] = lptr[i * 2 + ch].wrapping_add(error[ch].wrapping_add(temp));
                }
            }
        }
        if ps.dc.shaping_array.is_none() {
            ps.dc.shaping_acc[0] = ps.dc.shaping_acc[0].wrapping_sub(ps.dc.shaping_delta[0].wrapping_mul(n as i32));
            ps.dc.shaping_acc[1] = ps.dc.shaping_acc[1].wrapping_sub(ps.dc.shaping_delta[1].wrapping_mul(n as i32));
        }
    } else {
        for i in 0..n {
            for ch in 0..2 {
                let r = rptr[i * 2 + ch];
                let v = nosend_word(&mut ps.w, ps.flags, r, ch).wrapping_sub(r);
                lptr[i * 2 + ch] = lptr[i * 2 + ch].wrapping_add(v);
            }
        }
    }
}

/// Port of extra2.c: execute_stereo() (arguments as for [`execute_mono`]); also decides
/// `JOINT_STEREO` for the block.
pub fn execute_stereo(ps: &mut PackStream, ctx: &PackCtx, samples: &mut [i32], mut no_history: bool, do_samples: bool) {
    let num_samples = ps.block_samples as usize;
    let nv = num_samples * 2;

    if samples[..nv].iter().all(|&s| s == 0) {
        ps.flags &= !JOINT_STEREO;
        ps.decorr_passes = [DecorrPass::default(); MAX_NTERMS];
        ps.num_terms = 0;
        ps.init_words();
        return;
    }

    let log_limit = log_limit(ps, ctx);

    let (mut force_js, mut force_ts) = (false, false);
    if ctx.config_flags & CONFIG_JOINT_OVERRIDE != 0 {
        if ps.flags & JOINT_STEREO != 0 {
            force_js = true;
        } else {
            force_ts = true;
        }
    }

    // (assigned at the start of every trial below, before any use)
    let mut save_decorr_passes: [DecorrPass; MAX_NTERMS];
    let mut temp_buffer = [vec![0i32; nv], vec![0i32; nv]];
    let mut best_buffer = vec![0i32; nv];
    let mut noisy_buffer: Option<Vec<i32>> = None;
    let mut js_buffer: Option<Vec<i32>> = None;
    let mut best_size = u32::MAX;

    if ps.num_passes > 1 && ps.flags & HYBRID_FLAG != 0 {
        let mut noisy = samples[..nv].to_vec();
        no_history = true;
        let terms = [18, 18, 2, 17, 3];
        let mut src: Vec<i32> = samples[..nv].to_vec();
        for &t in terms.iter() {
            let mut dp = DecorrPass { delta: 2, term: t, ..Default::default() };
            let mut out = vec![0i32; nv];
            decorr_stereo_pass_reverse(&src, &mut out, num_samples, &mut dp);
            reverse_decorr(&mut dp);
            decorr_stereo_pass(&src, &mut out, num_samples, &mut dp, 1);
            src = out;
        }
        stereo_add_noise(ps, &mut noisy, &src);
        noisy_buffer = Some(noisy);
    }

    if no_history || ps.num_passes >= 7 {
        ps.best_decorr = 0;
        ps.mask_decorr = 0;
    }

    let base: Vec<i32> = match &noisy_buffer {
        Some(nb) => nb.clone(),
        None => samples[..nv].to_vec(),
    };

    let mut pi = 0;
    while pi < ps.num_passes {
        let c;
        if pi == 0 {
            c = ps.best_decorr;
        } else {
            c = if ps.mask_decorr == 0 { 0 } else { (ps.best_decorr & (ps.mask_decorr - 1)) | ps.mask_decorr };
            if c == ps.best_decorr {
                ps.mask_decorr = if ps.mask_decorr != 0 { (ps.mask_decorr << 1) & (ps.num_decorrs - 1) } else { 1 };
                continue;
            }
        }

        let wpds = ps.decorr_specs[c];
        let mut nterms = wpds.nterms();
        let mut size;
        let mut j;

        loop {
            if force_js || (wpds.joint_stereo && !force_ts) {
                if js_buffer.is_none() {
                    let mut jb = base.clone();
                    for p in jb.chunks_exact_mut(2) {
                        p[0] = p[0].wrapping_sub(p[1]);
                        p[1] = p[1].wrapping_add(p[0] >> 1);
                    }
                    js_buffer = Some(jb);
                }
                temp_buffer[0].copy_from_slice(js_buffer.as_ref().unwrap());
            } else {
                temp_buffer[0].copy_from_slice(&base);
            }

            save_decorr_passes = [DecorrPass::default(); MAX_NTERMS];
            j = 0;
            while j < nterms {
                let mut tdp = DecorrPass { delta: wpds.delta, term: wpds.terms[j] as i32, ..Default::default() };
                if tdp.term < 0 && ps.flags & CROSS_DECORR == 0 {
                    tdp.term = -3;
                }
                let (a, b) = temp_buffer.split_at_mut(1);
                let (src, dst): (&[i32], &mut [i32]) = if j & 1 == 0 { (&a[0], &mut b[0]) } else { (&b[0], &mut a[0]) };
                decorr_stereo_pass_reverse(src, dst, num_samples, &mut tdp);
                if j != 0 {
                    tdp.samples_a = [0; 8];
                    tdp.samples_b = [0; 8];
                } else {
                    reverse_decorr(&mut tdp);
                }
                save_decorr_passes[j] = tdp;
                decorr_stereo_pass(src, dst, num_samples, &mut tdp, 1);
                j += 1;
            }
            size = log2buffer(&temp_buffer[j & 1], log_limit);
            if size == u32::MAX && nterms != 0 {
                nterms >>= 1;
            } else {
                break;
            }
        }

        if ps.flags & HYBRID_FLAG == 0 {
            size = size.wrapping_add(log2overhead_stereo(wpds.terms[0] as i32, nterms));
        }

        if size < best_size {
            best_buffer.copy_from_slice(&temp_buffer[j & 1]);
            ps.decorr_passes = save_decorr_passes;
            ps.num_terms = nterms;
            ps.best_decorr = c;
            best_size = size;
        }

        let was = pi;
        pi += 1;
        if was != 0 {
            ps.mask_decorr = if ps.mask_decorr != 0 { (ps.mask_decorr << 1) & (ps.num_decorrs - 1) } else { 1 };
        }
    }

    let best_js = ps.decorr_specs[ps.best_decorr].joint_stereo;
    if force_js || (best_js && !force_ts) {
        ps.flags |= JOINT_STEREO;
    } else {
        ps.flags &= !JOINT_STEREO;
    }

    if ctx.xmode > 3 {
        let src: Vec<i32> = if ps.flags & JOINT_STEREO != 0 {
            match &js_buffer {
                Some(j) => j.clone(),
                None => {
                    // (cannot happen in C: JOINT_STEREO implies js_buffer was built)
                    let mut jb = base.clone();
                    for p in jb.chunks_exact_mut(2) {
                        p[0] = p[0].wrapping_sub(p[1]);
                        p[1] = p[1].wrapping_add(p[0] >> 1);
                    }
                    jb
                }
            }
        } else if let Some(nb) = &noisy_buffer {
            nb.clone()
        } else {
            samples[..nv].to_vec()
        };
        analyze_stereo(ps, ctx, &src, &mut best_buffer);
    }

    if do_samples {
        samples[..nv].copy_from_slice(&best_buffer);
    }

    if ctx.xmode > 3 || no_history || ps.joint_stereo != ps.decorr_specs[ps.best_decorr].joint_stereo {
        ps.joint_stereo = ps.decorr_specs[ps.best_decorr].joint_stereo;
        scan_word(&mut ps.w, ps.flags, ps.bits, &best_buffer, num_samples, -1);
    }
}


#[cfg(test)]
mod tests {
    use super::PORTABLE_MIN_LOG_LIMIT;
    use crate::utils::{log2buffer, wp_log2};

    /// libwavpack's portable C `log2buffer()` (entropy_utils.c): the per-value log is
    /// `wp_log2(|value|)`, and the limit is checked only for values >= 256 after rounding.
    fn log2buffer_portable_c(samples: &[i32], limit: i32) -> u32 {
        let mut result: u32 = 0;
        for &s in samples {
            let abs = s.wrapping_abs() as u32;
            let log = wp_log2(abs);
            result = result.wrapping_add(log as u32);
            if abs.wrapping_add(abs >> 9) >= 256 && limit != 0 && log >= limit {
                return u32::MAX;
            }
        }
        result
    }

    /// Raising the limit to at least 9 << 8 turns the x86-64 assembly behaviour into the
    /// portable C behaviour, for every limit the filter search uses ((0..=27 + 4) * 256,
    /// capped) and for value sets around the 256 boundary.
    #[test]
    fn raised_limit_reproduces_portable_log2buffer() {
        let mut x: u64 = 0x1234_5678;
        let mut next = || {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (x >> 33) as u32
        };
        let mut differing = 0;
        for round in 0..20_000 {
            let n = 1 + (next() % 64) as usize;
            let span = [4u32, 64, 255, 256, 300, 1 << 12, 1 << 20, u32::MAX][round % 8];
            let v: Vec<i32> = (0..n)
                .map(|_| {
                    let m = if span == u32::MAX { next() } else { next() % (span + 1) };
                    let m = m as i32;
                    if next() & 1 == 0 { m } else { m.wrapping_neg() }
                })
                .collect();
            for mag in 0..=27 {
                let limit = ((mag + 4) * 256).min(super::LOG_LIMIT);
                let c = log2buffer_portable_c(&v, limit);
                assert_eq!(log2buffer(&v, limit.max(PORTABLE_MIN_LOG_LIMIT)), c, "{v:?} limit {limit}");
                differing += (log2buffer(&v, limit) != c) as u32;
            }
        }
        // (and the unraised limit, the assembly behaviour, does differ for small blocks)
        assert!(differing > 0);
    }
}
