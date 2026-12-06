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
//! is that of the C loops. A backward pass is a forward pass over a reversed copy.
//!
//! # Speed
//!
//! The C loops wait for one weight-update chain at a time. Without changing what is
//! computed, or the order in which results are compared:
//!
//! * `recurse_*()` evaluates all candidate terms of a depth together (`crate::search`: one
//!   SIMD lane per candidate and channel, scored on the fly);
//! * candidate filters (`execute_*()`, `sort_*()`, `delta_*()`) are chains of passes
//!   ([`chain`]): each pass is seeded from the first 2048 samples of its input one at a
//!   time, then all passes run fused over the rest of the block (stereo: the SSE4.1 / NEON
//!   kernels of `crate::decorr`; mono on AVX2 / NEON: one SIMD lane per pass);
//! * `log2buffer()` is a SIMD kernel (`crate::simd::log2buffer`);
//! * the buffers are kept in the encoder context ([`Scratch`]) and reused.
//!
//! Byte-identity quirks kept from the C code: the unsigned division in the mono delta-0
//! weight (see `decorr_mono_buffer()`), and `log2buffer()`'s limit check as in the x86-64
//! assembly (see `utils::log2buffer`), or as in the portable C code with
//! `EncodeConfig::log2_portable` (see `log_limit()`).

use crate::decorr::{mono_step, stereo_step, store, Regs, Ring};
use crate::pack::{PackCtx, PackStream};
use crate::search::{Batch, Cand, CandResult, MIN_BATCH};
use crate::simd::{log2buffer, MonoChain};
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

/// The buffers of the filter search, kept by the encoder from block to block
/// (`PackCtx::search`), so that the search allocates nothing once they have grown to the
/// block size.
#[derive(Default)]
pub struct Scratch {
    temp: [Vec<i32>; 2],
    best: Vec<i32>,
    source: Vec<i32>,
    js: Vec<i32>,
    an: AnalyzeBufs,
}

/// The buffers of `analyze_*()` (moved into its [`ExtraInfo`] and back).
#[derive(Default)]
struct AnalyzeBufs {
    sampleptrs: Vec<Vec<i32>>,
    batch: Batch,
    spare: Vec<Vec<Vec<i32>>>,
    tmp: Vec<i32>,
}

impl ExtraInfo {
    /// The search state for `nterms` passes on blocks of `len` values, with the buffers of
    /// `bufs` (`sampleptrs`: `nterms + 2` buffers of exactly `len` values).
    fn new(bufs: &mut AnalyzeBufs, dps: [DecorrPass; MAX_NTERMS], nterms: usize, log_limit: i32, len: usize) -> Self {
        let mut sampleptrs = std::mem::take(&mut bufs.sampleptrs);
        sampleptrs.resize_with(nterms + 2, Vec::new);
        for v in sampleptrs.iter_mut() {
            v.resize(len, 0);
        }
        ExtraInfo {
            sampleptrs,
            dps,
            nterms,
            log_limit,
            best_bits: 0,
            batch: std::mem::take(&mut bufs.batch),
            spare: std::mem::take(&mut bufs.spare),
            tmp: std::mem::take(&mut bufs.tmp),
        }
    }

    /// Give the buffers back.
    fn release(self, bufs: &mut AnalyzeBufs) {
        bufs.sampleptrs = self.sampleptrs;
        bufs.batch = self.batch;
        bufs.spare = self.spare;
        bufs.tmp = self.tmp;
    }
}

/// Search state of `analyze_*()` (struct extra_info): one residual buffer per depth
/// (`sampleptrs[0]` = input, `[nterms + 1]` = best so far), the trial passes and the best
/// cost.
struct ExtraInfo {
    sampleptrs: Vec<Vec<i32>>,
    dps: [DecorrPass; MAX_NTERMS],
    nterms: usize,
    log_limit: i32,
    best_bits: u32,
    /// the batched candidate evaluation of `recurse_*()` (`crate::search`)
    batch: Batch,
    /// residuals of the second and further branches of a depth (`spare[depth][b - 1]`)
    spare: Vec<Vec<Vec<i32>>>,
    /// scratch of [`buffer_chain`]
    tmp: Vec<i32>,
}

/// decorr_*_buffer() for the stages `from..to` of `info.dps` in turn, stage `i` from
/// `sampleptrs[i]` to `sampleptrs[i + 1]`, as the C code does in delta_*() and sort_*();
/// with [`chain`] (unless a stage has delta 0, whose seeding needs its whole input), which
/// leaves only the result, `sampleptrs[to]`, and not the buffers in between: after these
/// trials only the result is read (and, in sort_*(), `sampleptrs[from + 1]` if the trial
/// wins, which the caller recomputes). Returns whether the buffers in between were filled.
fn buffer_chain(info: &mut ExtraInfo, from: usize, to: usize, n: usize, stereo: bool) -> bool {
    let len = if stereo { n * 2 } else { n };
    if info.dps[from..to].iter().any(|d| d.delta == 0) {
        for i in from..to {
            let (s, o) = pair(&mut info.sampleptrs, i, i + 1);
            if stereo {
                decorr_stereo_buffer(&mut info.dps, s, o, n, i);
            } else {
                decorr_mono_buffer(s, o, n, &mut info.dps, i);
            }
        }
        return true;
    }
    if to == from {
        return true;
    }
    copy_vec(&mut info.sampleptrs, to, from, len);
    let mut tmp = std::mem::take(&mut info.tmp);
    tmp.resize(len, 0);
    chain(&mut info.sampleptrs[to][..len], &mut tmp, n, stereo, &mut info.dps[from..to], Seed::Buffer(from));
    info.tmp = tmp;
    to == from + 1
}

/// The branches `recurse_*()` will descend into, in order (its branch loop's choices, which
/// depend only on the term scores): (term, score).
fn branch_picks(term_bits: &[u32; 22], input_bits: u32, mut branches: i32, descend: bool) -> ([(i32, u32); 8], usize) {
    let mut tb = *term_bits;
    let mut picks = [(0, 0); 8];
    let mut n = 0;
    while descend && branches > 0 {
        branches -= 1;
        let mut local_best_bits = input_bits;
        let mut best_term = 0i32;
        for (i, &b) in tb.iter().enumerate() {
            if b != 0 && b < local_best_bits {
                local_best_bits = b;
                best_term = i as i32 - 3;
            }
        }
        if best_term == 0 {
            break;
        }
        tb[(best_term + 3) as usize] = 0;
        picks[n] = (best_term, local_best_bits);
        n += 1;
    }
    (picks, n)
}

/// Put branch `b`'s residuals into `sampleptrs[depth + 1]`: the first branch's straight from
/// the batch, the others' (extracted before the first descent, which reuses the batch) from
/// `spare`.
fn take_branch(info: &mut ExtraInfo, depth: usize, b: usize, k: usize, len: usize) {
    if b == 0 {
        info.batch.residuals(k, &mut info.sampleptrs[depth + 1][..len]);
    } else {
        std::mem::swap(&mut info.sampleptrs[depth + 1], &mut info.spare[depth][b - 1]);
    }
}

/// Extract the residuals of branches 1.. of a depth into `spare` (before any descent).
fn save_branches(info: &mut ExtraInfo, depth: usize, ks: &[usize], len: usize) {
    if info.spare.len() <= depth {
        info.spare.resize_with(depth + 1, Vec::new);
    }
    while info.spare[depth].len() < ks.len() {
        info.spare[depth].push(Vec::new());
    }
    let full = info.sampleptrs[0].len();
    for (j, &k) in ks.iter().enumerate() {
        let buf = &mut info.spare[depth][j];
        buf.resize(full, 0);
        info.batch.residuals(k, &mut buf[..len]);
    }
}

/// `(&v[i], &mut v[j])` for `i != j`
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
// chains of passes
// =========================================================================================

/// Frames over which the stages of a chain run one at a time ([`chain`]): every stage's
/// backward seeding pass reads its input over (at most) these first 2048 frames.
const SEED_LEN: usize = 2048;

/// How [`chain`] seeds each stage from its input.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Seed {
    /// as execute_mono() / execute_stereo(): a backward pass with the stage's own delta, the
    /// whole state saved
    Execute,
    /// as decorr_mono_buffer() / decorr_stereo_buffer() at list position `tindex` (no
    /// delta 0): a backward pass with the larger delta, weights and history saved
    Buffer(usize),
}

/// A chain of passes over a block: `stages[j]` (term, delta) is seeded from its input as
/// `seed` says (the seeded state is left in `stages[j]`), then run forwards over the whole
/// block, its output being the next stage's input; `buf` holds the input (`n` samples or
/// pairs) and receives the last stage's output. Exactly what the C code computes running one
/// full pass after the other, but only the first `SEED_LEN` frames (which the next stage's
/// seeding reads) are run one stage at a time; the rest runs all stages fused, sample by
/// sample (`crate::decorr`, SIMD for stereo), which keeps every stage's weight chain in
/// flight at once. (A forward pass is the same computation whether it runs to the end in one
/// call or stops after `SEED_LEN` frames with its state rotated to the C ring layout and
/// continues there.) `tmp` is scratch of the same size. Mono chains run the rest as
/// `crate::simd::mono_chain_kernel` says (all choices compute the same samples).
fn chain(buf: &mut [i32], tmp: &mut [i32], n: usize, stereo: bool, stages: &mut [DecorrPass], seed: Seed) {
    // (stereo chains always run fused: the choice is for mono chains only)
    let mono = if stereo { MonoChain::Fused } else { crate::simd::mono_chain_kernel(stages.len()) };
    chain_with(buf, tmp, n, stereo, stages, seed, mono);
}

/// [`chain`] with the mono chain choice given.
fn chain_with(buf: &mut [i32], tmp: &mut [i32], n: usize, stereo: bool, stages: &mut [DecorrPass], seed: Seed, mono: MonoChain) {
    let s = if stereo { 2 } else { 1 };
    // (MonoChain::PerPass: every stage over the whole block, one at a time)
    let len = if stereo || mono != MonoChain::PerPass { n.min(SEED_LEN) } else { n };
    let mut run = [DecorrPass::default(); MAX_NTERMS];
    for (j, st) in stages.iter_mut().enumerate() {
        let mut dp;
        match seed {
            Seed::Execute => {
                dp = DecorrPass { term: st.term, delta: st.delta, ..Default::default() };
                if stereo {
                    decorr_stereo_pass_reverse(buf, tmp, n, &mut dp);
                } else {
                    decorr_mono_pass_reverse(buf, tmp, n, &mut dp);
                }
                if j != 0 {
                    dp.samples_a = [0; 8];
                    dp.samples_b = [0; 8];
                } else if stereo {
                    reverse_decorr(&mut dp);
                } else {
                    reverse_mono_decorr(&mut dp);
                }
                *st = dp;
            }
            Seed::Buffer(tbase) => {
                let delta = st.delta;
                debug_assert!(delta != 0);
                let pre_delta = if delta == 7 {
                    7
                } else if delta < 2 {
                    3
                } else {
                    delta + 1
                };
                dp = DecorrPass { term: st.term, delta: pre_delta, ..Default::default() };
                if stereo {
                    decorr_stereo_pass_reverse(buf, tmp, n, &mut dp);
                } else {
                    decorr_mono_pass_reverse(buf, tmp, n, &mut dp);
                }
                dp.delta = delta;
                if tbase + j == 0 {
                    if stereo {
                        reverse_decorr(&mut dp);
                    } else {
                        reverse_mono_decorr(&mut dp);
                    }
                } else {
                    dp.samples_a = [0; 8];
                    dp.samples_b = [0; 8];
                }
                st.samples_a = dp.samples_a;
                st.weight_a = dp.weight_a;
                if stereo {
                    st.samples_b = dp.samples_b;
                    st.weight_b = dp.weight_b;
                }
            }
        }
        if stereo {
            decorr_stereo_pass(&buf[..len * 2], &mut tmp[..len * 2], len, &mut dp, 1);
        } else {
            decorr_mono_pass(&buf[..len], &mut tmp[..len], len, &mut dp, 1);
        }
        buf[..len * s].copy_from_slice(&tmp[..len * s]);
        run[j] = dp;
    }
    let k = stages.len();
    if n > len && k > 0 {
        if stereo {
            crate::decorr::decorr_stereo_buffer(&mut buf[len * 2..n * 2], &mut run[..k], false);
        } else {
            if mono != MonoChain::Simd || !crate::simd::mono_chain(&mut buf[len..n], &run[..k]) {
                crate::decorr::decorr_mono_buffer(&mut buf[len..n], &mut run[..k], n - len);
            }
        }
    }
}

/// Calibration for `crate::simd::mono_chain_kernel`: ns per sample of the forward part of
/// a mono [`chain`] (past the stage-by-stage start) for size class `class` (1..=4: a
/// default term list of 4, 5, 10 or 16 passes), with the SIMD kernel (`None` if
/// `simd` is false), the scalar fused kernels and the per-pass loops, in that order. Fixed,
/// deterministic input (programme-like 24-bit material); best of a few interleaved runs.
pub(crate) fn time_mono_chains(class: usize, simd: bool) -> [Option<f64>; 3] {
    use std::time::Instant;
    const N: usize = 3072;
    const REPS: usize = 4;
    let terms: &[i32] = match class {
        1 => &[18, 18, 2, 17],
        2 => &[18, 18, 2, 17, 3],
        3 => &[18, 18, 18, 1, 2, 3, 5, 1, 17, 4],
        _ => &[18, 18, 2, 3, 1, 18, 2, 4, 7, 5, 3, 6, 8, 1, 18, 2],
    };
    // a low-passed pseudo-random walk plus a tone, 24-bit
    let mut x: u32 = 0x1234_5678;
    let mut lp = 0i64;
    let input: Vec<i32> = (0..N)
        .map(|i| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            lp = (lp * 15 + ((x as i32 >> 10) as i64)) / 16;
            let tone = ((i as i64 * 37) % 400 - 200) * 9000;
            (lp + tone).clamp(-(1 << 23), (1 << 23) - 1) as i32
        })
        .collect();
    let passes: Vec<DecorrPass> = terms.iter().map(|&t| DecorrPass { term: t, delta: 2, ..Default::default() }).collect();
    let mut buf = vec![0i32; N];
    let mut tmp = vec![0i32; N];
    let mut best = [f64::MAX; 3];
    for _ in 0..REPS {
        for (c, b) in best.iter_mut().enumerate() {
            if c == 0 && !simd {
                continue;
            }
            buf.copy_from_slice(&input);
            let mut run = passes.clone();
            let t = Instant::now();
            match c {
                0 => {
                    crate::simd::mono_chain(&mut buf, &run);
                }
                1 => {
                    crate::decorr::decorr_mono_buffer(&mut buf, &mut run, N);
                }
                _ => {
                    for dp in run.iter_mut() {
                        decorr_mono_pass(&buf, &mut tmp, N, dp, 1);
                        buf.copy_from_slice(&tmp);
                    }
                }
            }
            let e = t.elapsed().as_secs_f64();
            std::hint::black_box(&buf);
            *b = b.min(e);
        }
    }
    let ns = |t: f64| if t == f64::MAX { None } else { Some(t * 1e9 / N as f64) };
    [ns(best[0]), ns(best[1]), ns(best[2])]
}

// =========================================================================================
// mono (extra1.c)
// =========================================================================================

/// Port of extra1.c: decorr_mono_pass(): one pass over the block, forwards (`dir > 0`) or
/// backwards, also accumulating the weight sum (`sum_a`). The starting weight and history
/// are quantised first, as they will be when stored.
fn decorr_mono_pass(input: &[i32], out: &mut [i32], num_samples: usize, dpp: &mut DecorrPass, dir: i32) {
    if dir > 0 && mono_fwd_term(dpp.term) {
        out[..num_samples].copy_from_slice(&input[..num_samples]);
        decorr_mono_pass_inplace(&mut out[..num_samples], dpp);
        return;
    }
    let mut m = 0usize;
    mono_pass_start(dpp);

    let idx = |n: usize| if dir < 0 { num_samples - 1 - n } else { n };

    if dpp.term > MAX_TERM {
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

    mono_pass_end(dpp, m);
}

/// The start of decorr_mono_pass(): weight sum reset, weight and history quantised.
fn mono_pass_start(dpp: &mut DecorrPass) {
    dpp.sum_a = 0;
    dpp.weight_a = restore_weight(store_weight(dpp.weight_a));
    for s in dpp.samples_a.iter_mut() {
        *s = wp_exp2s(wp_log2s(*s));
    }
}

/// The end of decorr_mono_pass(): the ring of terms 1..=8 rotated so that the next sample
/// would start at index 0 (`m`: where the ring index ended).
fn mono_pass_end(dpp: &mut DecorrPass, mut m: usize) {
    if m != 0 && dpp.term > 0 && dpp.term <= MAX_TERM {
        let t = dpp.samples_a;
        for k in 0..8 {
            dpp.samples_a[k] = t[m];
            m = (m + 1) & 7;
        }
    }
}

/// Terms the fast forward loop ([`mono_pass_fwd`]) covers.
fn mono_fwd_term(term: i32) -> bool {
    matches!(term, 1..=8 | 17 | 18)
}

/// decorr_mono_pass() forwards over `buf`, in place (input = `buf`, output replaces it),
/// for the terms of [`mono_fwd_term`].
fn decorr_mono_pass_inplace(buf: &mut [i32], dpp: &mut DecorrPass) {
    mono_pass_start(dpp);
    mono_pass_fwd(buf, dpp);
    mono_pass_end(dpp, buf.len() & 7); // where the per-sample ring index would have ended
}

/// The forward loop of decorr_mono_pass() in place, with the term as a constant and the pass
/// state in locals (exactly the same arithmetic, so the same outputs, sum and final state),
/// for the terms of [`mono_fwd_term`] (others: nothing done).
fn mono_pass_fwd(buf: &mut [i32], dpp: &mut DecorrPass) {
    fn run<const T: i32>(buf: &mut [i32], dpp: &mut DecorrPass) {
        let (mut r, mut h) = (Regs::load(dpp), dpp.samples_a);
        let delta = r.delta;
        let mut sum = dpp.sum_a;
        for (i, x) in buf.iter_mut().enumerate() {
            *x = mono_step::<T>(&mut r, &mut h, i, *x, delta);
            sum = sum.wrapping_add(r.wa);
        }
        store(T, &r, &Ring { a: h, b: dpp.samples_b }, dpp);
        dpp.sum_a = sum;
    }
    match dpp.term {
        17 => run::<17>(buf, dpp),
        18 => run::<18>(buf, dpp),
        1 => run::<1>(buf, dpp),
        2 => run::<2>(buf, dpp),
        3 => run::<3>(buf, dpp),
        4 => run::<4>(buf, dpp),
        5 => run::<5>(buf, dpp),
        6 => run::<6>(buf, dpp),
        7 => run::<7>(buf, dpp),
        8 => run::<8>(buf, dpp),
        _ => {}
    }
}

/// Port of extra1.c: decorr_mono_pass() with `dir = -1` (seeds weights and history). A pass
/// backwards over the input is a pass forwards over its reversed copy (same values in the
/// same order, same state), which runs on the fast forward loop; the copy goes to `out`,
/// which the C pass fills with residuals nobody reads.
fn decorr_mono_pass_reverse(input: &[i32], out: &mut [i32], num_samples: usize, dpp: &mut DecorrPass) {
    if mono_fwd_term(dpp.term) && num_samples > 0 {
        let len = num_samples.min(2048);
        let reps = if num_samples < 2048 { 2048usize.div_ceil(num_samples) } else { 1 };
        for _ in 0..reps {
            for (o, &x) in out[..len].iter_mut().zip(input[..len].iter().rev()) {
                *o = x;
            }
            decorr_mono_pass_inplace(&mut out[..len], dpp);
        }
        return;
    }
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
pub(crate) fn reverse_mono_decorr(dpp: &mut DecorrPass) {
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

/// Port of extra1.c: recurse_mono(). The candidate terms of a depth are evaluated together
/// (`crate::search`) and then taken in C's order, with C's comparisons.
fn recurse_mono(ps: &mut PackStream, ctx: &PackCtx, info: &mut ExtraInfo, depth: usize, delta: i32, input_bits: u32) {
    let n = ps.block_samples as usize;
    let mut branches = ((ps.extra_flags & EXTRA_BRANCHES) >> 6) as i32 - depth as i32;
    let mut term_bits = [0u32; 22];

    if branches < 1 || depth + 1 == info.nterms {
        branches = 1;
    }

    let mut cands = [Cand { term: 0, delta }; 18];
    let mut nc = 0;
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
        cands[nc] = Cand { term, delta };
        nc += 1;
    }
    let cands = &cands[..nc];
    let batched = n >= MIN_BATCH && crate::simd::search_kernels();
    let mut res = [CandResult::default(); 18];
    if batched {
        info.batch.run(&info.sampleptrs[depth][..n], n, false, cands, depth, info.log_limit, &mut res);
    }

    let mut improved = None;
    for (k, c) in cands.iter().enumerate() {
        info.dps[depth].term = c.term;
        info.dps[depth].delta = delta;
        let mut bits = if batched {
            info.dps[depth].weight_a = res[k].weight_a;
            info.dps[depth].samples_a = res[k].samples_a;
            res[k].bits
        } else {
            let (s, o) = pair(&mut info.sampleptrs, depth, depth + 1);
            decorr_mono_buffer(s, o, n, &mut info.dps, depth);
            log2buffer(&info.sampleptrs[depth + 1][..n], info.log_limit)
        };
        if bits != u32::MAX && ps.flags & HYBRID_FLAG == 0 {
            bits = bits.wrapping_add(log2overhead_mono(info.dps[0].term, depth + 1));
        }
        if bits < info.best_bits {
            info.best_bits = bits;
            ps.decorr_passes = [DecorrPass::default(); MAX_NTERMS];
            ps.decorr_passes[..depth + 1].copy_from_slice(&info.dps[..depth + 1]);
            if batched {
                improved = Some(k); // (only the last copy would survive)
            } else {
                copy_vec(&mut info.sampleptrs, info.nterms + 1, depth + 1, n);
            }
        }
        term_bits[(c.term + 3) as usize] = bits;
    }
    if let Some(k) = improved {
        let nt = info.nterms;
        info.batch.residuals(k, &mut info.sampleptrs[nt + 1][..n]);
    }

    // the branch loop of the C code; its choices are fixed by `term_bits` already
    let (picks, npicks) = branch_picks(&term_bits, input_bits, branches, depth + 1 < info.nterms);
    let kof = |t: i32| cands.iter().position(|c| c.term == t).unwrap_or(0);
    if batched && npicks > 1 {
        let mut ks = [0usize; 8];
        for (j, p) in picks[1..npicks].iter().enumerate() {
            ks[j] = kof(p.0);
        }
        save_branches(info, depth, &ks[..npicks - 1], n);
    }
    for (b, &(best_term, local_best_bits)) in picks[..npicks].iter().enumerate() {
        info.dps[depth].term = best_term;
        info.dps[depth].delta = delta;
        if batched {
            let k = kof(best_term);
            info.dps[depth].weight_a = res[k].weight_a;
            info.dps[depth].samples_a = res[k].samples_a;
            take_branch(info, depth, b, k, n);
        } else {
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
            i += 1;
        }
        buffer_chain(info, 0, i, n, false);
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
            i += 1;
        }
        buffer_chain(info, 0, i, n, false);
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
                i += 1;
            }
            let filled = buffer_chain(info, ri, i, n, false);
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
                if !filled {
                    // the next position starts from this stage's output (recomputed exactly)
                    let (s, o) = pair(&mut info.sampleptrs, ri, ri + 1);
                    decorr_mono_buffer(s, o, n, &mut info.dps, ri);
                }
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
fn analyze_mono(ps: &mut PackStream, ctx: &PackCtx, bufs: &mut AnalyzeBufs, samples: &[i32], best_buffer: &mut [i32]) {
    let n = ps.block_samples as usize;
    let log_limit = log_limit(ps, ctx);

    ps.extra_flags = if ctx.config_flags & (CONFIG_HIGH_FLAG | CONFIG_VERY_HIGH_FLAG) != 0 {
        XTABLE[(ctx.xmode - 4) as usize]
    } else {
        XTABLE[(ctx.xmode - 3) as usize]
    };

    let nterms = ps.num_terms;
    let mut info = ExtraInfo::new(bufs, ps.decorr_passes, nterms, log_limit, n);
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
    info.release(bufs);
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
pub fn execute_mono(ps: &mut PackStream, ctx: &mut PackCtx, samples: &mut [i32], no_history: bool, do_samples: bool) {
    let mut sc = std::mem::take(&mut ctx.search);
    execute_mono_in(ps, ctx, &mut sc, samples, no_history, do_samples);
    ctx.search = sc;
}

/// [`execute_mono`] with the scratch buffers taken out of the context.
fn execute_mono_in(ps: &mut PackStream, ctx: &PackCtx, sc: &mut Scratch, samples: &mut [i32], mut no_history: bool, do_samples: bool) {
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
    let Scratch { temp: temp_buffer, best: best_buffer, source, an, .. } = sc;
    for t in temp_buffer.iter_mut() {
        t.resize(num_samples, 0);
    }
    best_buffer.resize(num_samples, 0);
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

    source.clear();
    source.extend_from_slice(noisy_buffer.as_deref().unwrap_or(&samples[..num_samples]));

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
            temp_buffer[0].copy_from_slice(source);
            save_decorr_passes = [DecorrPass::default(); MAX_NTERMS];
            for (j, sp) in save_decorr_passes[..nterms].iter_mut().enumerate() {
                sp.delta = wpds.delta;
                sp.term = (wpds.terms[j] as i32).max(1); // (negative terms: 1)
            }
            let (a, b) = temp_buffer.split_at_mut(1);
            chain(&mut a[0], &mut b[0], num_samples, false, &mut save_decorr_passes[..nterms], Seed::Execute);
            j = 0;
            size = log2buffer(&temp_buffer[j], log_limit);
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
            best_buffer.copy_from_slice(&temp_buffer[j]);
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
        analyze_mono(ps, ctx, an, source, best_buffer);
    }

    if do_samples {
        samples[..num_samples].copy_from_slice(best_buffer);
    }

    if no_history || ctx.xmode > 3 {
        scan_word(&mut ps.w, ps.flags, ps.bits, best_buffer, num_samples, -1);
    }
}

// =========================================================================================
// stereo (extra2.c)
// =========================================================================================

/// Port of extra2.c: decorr_stereo_pass() (forwards or backwards, with weight sums).
fn decorr_stereo_pass(input: &[i32], out: &mut [i32], num_samples: usize, dpp: &mut DecorrPass, dir: i32) {
    if dir > 0 && stereo_fwd_term(dpp.term) {
        out[..num_samples * 2].copy_from_slice(&input[..num_samples * 2]);
        decorr_stereo_pass_inplace(&mut out[..num_samples * 2], dpp);
        return;
    }
    let mut m = 0usize;
    stereo_pass_start(dpp);

    let idx = |n: usize| if dir < 0 { (num_samples - 1 - n) * 2 } else { n * 2 };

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

/// The start of decorr_stereo_pass(): weight sums reset, weights and history quantised.
fn stereo_pass_start(dpp: &mut DecorrPass) {
    dpp.sum_a = 0;
    dpp.sum_b = 0;
    dpp.weight_a = restore_weight(store_weight(dpp.weight_a));
    dpp.weight_b = restore_weight(store_weight(dpp.weight_b));
    for i in 0..8 {
        dpp.samples_a[i] = wp_exp2s(wp_log2s(dpp.samples_a[i]));
        dpp.samples_b[i] = wp_exp2s(wp_log2s(dpp.samples_b[i]));
    }
}

/// Terms the fast forward loop ([`stereo_pass_fwd`]) covers.
fn stereo_fwd_term(term: i32) -> bool {
    matches!(term, -3..=-1 | 1..=8 | 17 | 18)
}

/// decorr_stereo_pass() forwards over `buf` (pairs), in place, for the terms of
/// [`stereo_fwd_term`].
fn decorr_stereo_pass_inplace(buf: &mut [i32], dpp: &mut DecorrPass) {
    stereo_pass_start(dpp);
    stereo_pass_fwd(buf, dpp);
}

/// The forward loop of decorr_stereo_pass() in place, with the term as a constant and the
/// pass state in locals (exactly the same arithmetic, so the same outputs, sums and final
/// state, including term 2's shift-register layout and the ring rotation of the other terms
/// 1..8), for the terms of [`stereo_fwd_term`] (others: nothing done).
fn stereo_pass_fwd(buf: &mut [i32], dpp: &mut DecorrPass) {
    fn run<const T: i32>(buf: &mut [i32], dpp: &mut DecorrPass) {
        let (mut r, mut h) = (Regs::load(dpp), Ring::load(dpp));
        let delta = r.delta;
        let (mut sum_a, mut sum_b) = (dpp.sum_a, dpp.sum_b);
        let frames = buf.len() / 2;
        for (i, o) in buf.chunks_exact_mut(2).enumerate() {
            let (mut a, mut b) = (o[0], o[1]);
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
        let mut m = frames & 7;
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
        17 => run::<17>(buf, dpp),
        18 => run::<18>(buf, dpp),
        -1 => run::<-1>(buf, dpp),
        -2 => run::<-2>(buf, dpp),
        -3 => run::<-3>(buf, dpp),
        1 => run::<1>(buf, dpp),
        2 => run::<2>(buf, dpp),
        3 => run::<3>(buf, dpp),
        4 => run::<4>(buf, dpp),
        5 => run::<5>(buf, dpp),
        6 => run::<6>(buf, dpp),
        7 => run::<7>(buf, dpp),
        8 => run::<8>(buf, dpp),
        _ => {}
    }
}

/// Port of extra2.c: decorr_stereo_pass() with `dir = -1`: as `decorr_mono_pass_reverse()`,
/// a forward pass over the reversed pairs (copied to `out`).
fn decorr_stereo_pass_reverse(input: &[i32], out: &mut [i32], num_samples: usize, dpp: &mut DecorrPass) {
    if stereo_fwd_term(dpp.term) && num_samples > 0 {
        let len = num_samples.min(2048);
        let reps = if num_samples < 2048 { 2048usize.div_ceil(num_samples) } else { 1 };
        for _ in 0..reps {
            for (o, x) in out[..len * 2].chunks_exact_mut(2).zip(input[..len * 2].chunks_exact(2).rev()) {
                o.copy_from_slice(x);
            }
            decorr_stereo_pass_inplace(&mut out[..len * 2], dpp);
        }
        return;
    }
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
pub(crate) fn reverse_decorr(dpp: &mut DecorrPass) {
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

/// Port of extra2.c: recurse_stereo(). The candidate terms of a depth are evaluated together
/// (`crate::search`) and then taken in C's order, with C's comparisons.
fn recurse_stereo(ps: &mut PackStream, ctx: &PackCtx, info: &mut ExtraInfo, depth: usize, delta: i32, input_bits: u32) {
    let n = ps.block_samples as usize;
    let mut branches = ((ps.extra_flags & EXTRA_BRANCHES) >> 6) as i32 - depth as i32;
    let mut term_bits = [0u32; 22];

    if branches < 1 || depth + 1 == info.nterms {
        branches = 1;
    }

    let mut cands = [Cand { term: 0, delta }; 22];
    let mut nc = 0;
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
        cands[nc] = Cand { term, delta };
        nc += 1;
    }
    let cands = &cands[..nc];
    let batched = n >= MIN_BATCH && crate::simd::search_kernels();
    let mut res = [CandResult::default(); 22];
    if batched {
        info.batch.run(&info.sampleptrs[depth][..n * 2], n, true, cands, depth, info.log_limit, &mut res);
    }

    let mut improved = None;
    for (k, c) in cands.iter().enumerate() {
        info.dps[depth].term = c.term;
        info.dps[depth].delta = delta;
        let mut bits = if batched {
            let d = &mut info.dps[depth];
            d.weight_a = res[k].weight_a;
            d.weight_b = res[k].weight_b;
            d.samples_a = res[k].samples_a;
            d.samples_b = res[k].samples_b;
            res[k].bits
        } else {
            let (s, o) = pair(&mut info.sampleptrs, depth, depth + 1);
            decorr_stereo_buffer(&mut info.dps, s, o, n, depth);
            log2buffer(&info.sampleptrs[depth + 1][..n * 2], info.log_limit)
        };
        if bits != u32::MAX && ps.flags & HYBRID_FLAG == 0 {
            bits = bits.wrapping_add(log2overhead_stereo(info.dps[0].term, depth + 1));
        }
        if bits < info.best_bits {
            info.best_bits = bits;
            ps.decorr_passes = [DecorrPass::default(); MAX_NTERMS];
            ps.decorr_passes[..depth + 1].copy_from_slice(&info.dps[..depth + 1]);
            if batched {
                improved = Some(k); // (only the last copy would survive)
            } else {
                copy_vec(&mut info.sampleptrs, info.nterms + 1, depth + 1, n * 2);
            }
        }
        term_bits[(c.term + 3) as usize] = bits;
    }
    if let Some(k) = improved {
        let nt = info.nterms;
        info.batch.residuals(k, &mut info.sampleptrs[nt + 1][..n * 2]);
    }

    // the branch loop of the C code; its choices are fixed by `term_bits` already
    let (picks, npicks) = branch_picks(&term_bits, input_bits, branches, depth + 1 < info.nterms);
    let kof = |t: i32| cands.iter().position(|c| c.term == t).unwrap_or(0);
    if batched && npicks > 1 {
        let mut ks = [0usize; 8];
        for (j, p) in picks[1..npicks].iter().enumerate() {
            ks[j] = kof(p.0);
        }
        save_branches(info, depth, &ks[..npicks - 1], n * 2);
    }
    for (b, &(best_term, local_best_bits)) in picks[..npicks].iter().enumerate() {
        info.dps[depth].term = best_term;
        info.dps[depth].delta = delta;
        if batched {
            let k = kof(best_term);
            let d = &mut info.dps[depth];
            d.weight_a = res[k].weight_a;
            d.weight_b = res[k].weight_b;
            d.samples_a = res[k].samples_a;
            d.samples_b = res[k].samples_b;
            take_branch(info, depth, b, k, n * 2);
        } else {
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
            i += 1;
        }
        buffer_chain(info, 0, i, n, true);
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
            i += 1;
        }
        buffer_chain(info, 0, i, n, true);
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
                i += 1;
            }
            let filled = buffer_chain(info, ri, i, n, true);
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
                if !filled {
                    // the next position starts from this stage's output (recomputed exactly)
                    let (s, o) = pair(&mut info.sampleptrs, ri, ri + 1);
                    decorr_stereo_buffer(&mut info.dps, s, o, n, ri);
                }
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
fn analyze_stereo(ps: &mut PackStream, ctx: &PackCtx, bufs: &mut AnalyzeBufs, samples: &[i32], best_buffer: &mut [i32]) {
    let n = ps.block_samples as usize;
    let log_limit = log_limit(ps, ctx);

    ps.extra_flags = if ctx.config_flags & (CONFIG_HIGH_FLAG | CONFIG_VERY_HIGH_FLAG) != 0 {
        XTABLE[(ctx.xmode - 4) as usize]
    } else {
        XTABLE[(ctx.xmode - 3) as usize]
    };

    let nterms = ps.num_terms;
    let mut info = ExtraInfo::new(bufs, ps.decorr_passes, nterms, log_limit, n * 2);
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
    info.release(bufs);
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
pub fn execute_stereo(ps: &mut PackStream, ctx: &mut PackCtx, samples: &mut [i32], no_history: bool, do_samples: bool) {
    let mut sc = std::mem::take(&mut ctx.search);
    execute_stereo_in(ps, ctx, &mut sc, samples, no_history, do_samples);
    ctx.search = sc;
}

/// [`execute_stereo`] with the scratch buffers taken out of the context.
fn execute_stereo_in(ps: &mut PackStream, ctx: &PackCtx, sc: &mut Scratch, samples: &mut [i32], mut no_history: bool, do_samples: bool) {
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
    let Scratch { temp: temp_buffer, best: best_buffer, source: base, js: js_buffer, an } = sc;
    for t in temp_buffer.iter_mut() {
        t.resize(nv, 0);
    }
    best_buffer.resize(nv, 0);
    let mut noisy_buffer: Option<Vec<i32>> = None;
    let mut js_built = false;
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

    base.clear();
    base.extend_from_slice(noisy_buffer.as_deref().unwrap_or(&samples[..nv]));
    // the joint-stereo (mid/side) version of `base`, made when first needed
    let make_js = |js: &mut Vec<i32>, base: &[i32]| {
        js.clear();
        js.extend(base.chunks_exact(2).flat_map(|p| {
            let l = p[0].wrapping_sub(p[1]);
            [l, p[1].wrapping_add(l >> 1)]
        }));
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
                if !js_built {
                    make_js(js_buffer, base);
                    js_built = true;
                }
                temp_buffer[0].copy_from_slice(js_buffer);
            } else {
                temp_buffer[0].copy_from_slice(base);
            }

            save_decorr_passes = [DecorrPass::default(); MAX_NTERMS];
            for (j, sp) in save_decorr_passes[..nterms].iter_mut().enumerate() {
                sp.delta = wpds.delta;
                sp.term = wpds.terms[j] as i32;
                if sp.term < 0 && ps.flags & CROSS_DECORR == 0 {
                    sp.term = -3;
                }
            }
            let (a, b) = temp_buffer.split_at_mut(1);
            chain(&mut a[0], &mut b[0], num_samples, true, &mut save_decorr_passes[..nterms], Seed::Execute);
            j = 0;
            size = log2buffer(&temp_buffer[j], log_limit);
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
            best_buffer.copy_from_slice(&temp_buffer[j]);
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
        let src: &[i32] = if ps.flags & JOINT_STEREO != 0 {
            if !js_built {
                // (cannot happen in C: JOINT_STEREO implies js_buffer was built)
                make_js(js_buffer, base);
            }
            js_buffer
        } else {
            base
        };
        analyze_stereo(ps, ctx, an, src, best_buffer);
    }

    if do_samples {
        samples[..nv].copy_from_slice(best_buffer);
    }

    if ctx.xmode > 3 || no_history || ps.joint_stereo != ps.decorr_specs[ps.best_decorr].joint_stereo {
        ps.joint_stereo = ps.decorr_specs[ps.best_decorr].joint_stereo;
        scan_word(&mut ps.w, ps.flags, ps.bits, best_buffer, num_samples, -1);
    }
}


#[cfg(test)]
mod tests {
    use super::PORTABLE_MIN_LOG_LIMIT;
    use crate::search::{Batch, Cand, CandResult};
    use crate::simd::MonoChain;
    use crate::utils::{log2buffer, wp_log2, DecorrPass, MAX_NTERMS};

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
    }

    /// Random audio-like or extreme input: a random walk of `bits` bits, sometimes with
    /// full-scale spikes, silence or constant runs.
    fn input(rng: &mut Rng, len: usize, bits: u32) -> Vec<i32> {
        let kind = rng.next() % 4;
        let mut acc: i64 = 0;
        let max = (1i64 << (bits - 1)) - 1;
        (0..len)
            .map(|i| {
                let r = rng.next();
                match kind {
                    0 => ((r >> 20) as i32) >> (32 - bits),
                    1 => {
                        acc = (acc + ((r >> 40) as i64 % (max / 8 + 2)) - max / 16).clamp(-max - 1, max);
                        acc as i32
                    }
                    2 => {
                        if r % 17 == 0 {
                            [i32::MIN, i32::MAX, (max) as i32, (-max - 1) as i32][(r >> 8) as usize % 4]
                        } else {
                            ((r >> 33) as i32 % 5) - 2
                        }
                    }
                    _ => {
                        if (i / 64) % 2 == 0 {
                            0
                        } else {
                            ((r >> 20) as i32) >> (32 - bits)
                        }
                    }
                }
            })
            .collect()
    }

    /// The batched candidate evaluation (`crate::search::Batch`, with the SIMD kernels of
    /// this CPU, or the scalar kernel with `WAVPACK_RS_NO_SIMD=1`) against extra1.c /
    /// extra2.c's one-candidate code (`decorr_*_buffer()` + `log2buffer()`): seeded state,
    /// score and residuals of every candidate, on random inputs (block lengths around 2048
    /// and the head length, blocks of <= 4 bits, extremes), every term, delta 0..7, both
    /// tindex cases and both limit behaviours.
    #[test]
    fn batched_candidates_match_one_by_one() {
        let mut rng = Rng(99);
        let mut batch = Batch::default();
        let mut cases = 0usize;
        for round in 0..900 {
            let stereo = round % 2 == 1;
            let n = match round % 5 {
                0 => 16 + (rng.next() % 40) as usize,
                1 => 2000 + (rng.next() % 100) as usize,
                2 => 100 + (rng.next() % 900) as usize,
                3 => 2048,
                _ => 3000 + (rng.next() % 2000) as usize,
            };
            let bits = [2, 3, 4, 8, 16, 20, 24, 28, 31, 32][(round / 2) % 10];
            let s = if stereo { 2 } else { 1 };
            let samples = input(&mut rng, n * s, bits);
            let delta = (rng.next() % 8) as i32;
            let terms: Vec<i32> = if stereo {
                vec![-3, -2, -1, 1, 2, 3, 4, 5, 6, 7, 8, 17, 18]
            } else {
                vec![1, 2, 3, 4, 5, 6, 7, 8, 17, 18]
            };
            // a random subset (the search skips some terms) in C's order
            let terms: Vec<i32> = terms.into_iter().filter(|_| rng.next() % 5 != 0).collect();
            if terms.is_empty() {
                continue;
            }
            let cands: Vec<Cand> = terms.iter().map(|&term| Cand { term, delta }).collect();
            let tindex = if rng.next() % 2 == 0 { 0 } else { 1 + (rng.next() % 4) as usize };
            let mag = (rng.next() % 28) as i32;
            let mut limit = ((mag + 4) * 256).min(super::LOG_LIMIT);
            if rng.next() % 2 == 0 {
                limit = limit.max(PORTABLE_MIN_LOG_LIMIT);
            }
            if rng.next() % 8 == 0 {
                limit = 0;
            }
            let mut res = vec![CandResult::default(); cands.len()];
            batch.run(&samples, n, stereo, &cands, tindex, limit, &mut res);
            let mut got = vec![0i32; n * s];
            for (k, c) in cands.iter().enumerate() {
                let mut dps = [DecorrPass::default(); MAX_NTERMS];
                dps[tindex] = DecorrPass { term: c.term, delta: c.delta, ..Default::default() };
                let mut out = vec![0i32; n * s];
                if stereo {
                    super::decorr_stereo_buffer(&mut dps, &samples, &mut out, n, tindex);
                } else {
                    super::decorr_mono_buffer(&samples, &mut out, n, &mut dps, tindex);
                }
                let want_bits = super::log2buffer(&out, limit);
                let d = &dps[tindex];
                let r = &res[k];
                let ctx = format!("round {round} stereo={stereo} n={n} bits={bits} term={} delta={delta} tindex={tindex} limit={limit}", c.term);
                assert_eq!(r.bits, want_bits, "{ctx}: score");
                assert_eq!((r.weight_a, r.samples_a), (d.weight_a, d.samples_a), "{ctx}: state A");
                if stereo {
                    assert_eq!((r.weight_b, r.samples_b), (d.weight_b, d.samples_b), "{ctx}: state B");
                }
                batch.residuals(k, &mut got);
                assert_eq!(got, out, "{ctx}: residuals");
                cases += 1;
            }
        }
        eprintln!("batched_candidates_match_one_by_one: {cases} candidates identical (SIMD level {:?})", crate::simd::level());
    }

    /// The C pass over the block one stage at a time: `decorr_*_pass_reverse()` with the
    /// C loop run backwards (`dir = -1`, the code path the fast reversed-copy version
    /// replaces), then the forward pass; returns the output and the seeded stages.
    fn chain_reference(input: &[i32], n: usize, stereo: bool, stages: &[DecorrPass], execute: bool, tbase: usize) -> (Vec<i32>, Vec<DecorrPass>) {
        let s = if stereo { 2 } else { 1 };
        let mut buf = input[..n * s].to_vec();
        let mut out = vec![0i32; n * s];
        let mut seeded = Vec::new();
        for (j, st) in stages.iter().enumerate() {
            let pre_delta = if execute {
                st.delta
            } else if st.delta == 7 {
                7
            } else if st.delta < 2 {
                3
            } else {
                st.delta + 1
            };
            let mut dp = DecorrPass { term: st.term, delta: pre_delta, ..Default::default() };
            let (len, reps) = if n < 2048 { (n, 2048usize.div_ceil(n)) } else { (2048, 1) };
            for _ in 0..reps {
                if stereo {
                    super::decorr_stereo_pass(&buf, &mut out, len, &mut dp, -1);
                } else {
                    super::decorr_mono_pass(&buf, &mut out, len, &mut dp, -1);
                }
            }
            dp.delta = st.delta;
            if (execute && j == 0) || (!execute && tbase + j == 0) {
                if stereo {
                    super::reverse_decorr(&mut dp);
                } else {
                    super::reverse_mono_decorr(&mut dp);
                }
            } else {
                dp.samples_a = [0; 8];
                dp.samples_b = [0; 8];
            }
            seeded.push(dp);
            if stereo {
                super::decorr_stereo_pass(&buf, &mut out, n, &mut dp, 1);
            } else {
                super::decorr_mono_pass(&buf, &mut out, n, &mut dp, 1);
            }
            std::mem::swap(&mut buf, &mut out);
        }
        (buf, seeded)
    }

    /// `chain()` (seeding by reversed copies, the first 2048 samples stage by stage, the
    /// rest fused: `crate::decorr` / the AVX2 mono chain kernel) against the C order of
    /// passes, for execute_*() and decorr_*_buffer() seeding, mono and stereo, random term
    /// lists, deltas and block lengths (around the 2048-sample seeding range); plus the
    /// mono chain kernel against `crate::decorr::decorr_mono_buffer` directly.
    #[test]
    fn chained_passes_match_one_at_a_time() {
        let mut rng = Rng(1234);
        let mut cases = 0usize;
        for round in 0..600 {
            let stereo = round % 2 == 1;
            let n = match round % 4 {
                0 => 1 + (rng.next() % 300) as usize,
                1 => 2040 + (rng.next() % 20) as usize,
                2 => 2048 + (rng.next() % 3000) as usize,
                _ => 5000 + (rng.next() % 3000) as usize,
            };
            let bits = [4, 8, 16, 20, 24, 28, 32][(round / 2) % 7];
            let s = if stereo { 2 } else { 1 };
            let samples = input(&mut rng, n * s, bits);
            let valid: &[i32] = if stereo { &[-3, -2, -1, 1, 2, 3, 4, 5, 6, 7, 8, 17, 18] } else { &[1, 2, 3, 4, 5, 6, 7, 8, 17, 18] };
            let k = 1 + (rng.next() % 16) as usize;
            let execute = round % 3 != 0;
            let delta = 1 + (rng.next() % 7) as i32;
            let stages: Vec<DecorrPass> = (0..k)
                .map(|_| DecorrPass {
                    term: valid[(rng.next() % valid.len() as u64) as usize],
                    delta: if execute { delta } else { 1 + (rng.next() % 7) as i32 },
                    ..Default::default()
                })
                .collect();
            let tbase = if execute { 0 } else { (rng.next() % 3) as usize };
            let (want, seeded) = chain_reference(&samples, n, stereo, &stages, execute, tbase);
            let seed = if execute { super::Seed::Execute } else { super::Seed::Buffer(tbase) };
            let ctx = format!("round {round} stereo={stereo} n={n} bits={bits} execute={execute} terms={:?}", stages.iter().map(|d| d.term).collect::<Vec<_>>());
            // the policy's choice, then every mono chain choice
            let choices = [None, Some(MonoChain::Simd), Some(MonoChain::Fused), Some(MonoChain::PerPass)];
            for mono in choices.into_iter().take(if stereo { 1 } else { 4 }) {
                let mut buf = samples.clone();
                let mut tmp = vec![0i32; n * s];
                let mut st = stages.clone();
                match mono {
                    None => super::chain(&mut buf, &mut tmp, n, stereo, &mut st, seed),
                    Some(m) => super::chain_with(&mut buf, &mut tmp, n, stereo, &mut st, seed, m),
                }
                assert_eq!(buf, want, "{ctx} {mono:?}: output");
                for (a, b) in st.iter().zip(&seeded) {
                    assert_eq!((a.weight_a, a.samples_a), (b.weight_a, b.samples_a), "{ctx} {mono:?}: seeded A");
                    if stereo {
                        assert_eq!((a.weight_b, a.samples_b), (b.weight_b, b.samples_b), "{ctx} {mono:?}: seeded B");
                    }
                }
                cases += 1;
            }

            // the mono chain kernel on its own, from random (extreme) states
            if !stereo && k <= 16 {
                let mut passes = stages.clone();
                for p in passes.iter_mut() {
                    p.weight_a = if rng.next() % 4 == 0 { rng.next() as i32 } else { (rng.next() % 2049) as i32 - 1024 };
                    for v in p.samples_a.iter_mut() {
                        *v = rng.next() as i32 >> (rng.next() % 32);
                    }
                }
                let mut want = samples.clone();
                crate::decorr::decorr_mono_buffer(&mut want, &mut passes.clone(), n);
                let mut got = samples.clone();
                if crate::simd::mono_chain(&mut got, &passes) {
                    assert_eq!(got, want, "{ctx}: mono chain kernel");
                }
            }
        }
        eprintln!("chained_passes_match_one_at_a_time: {cases} chains identical (SIMD level {:?})", crate::simd::level());
    }

    /// The calibration of the mono chain choices runs and yields a timing for every
    /// available choice, and the policy's choice is one of them.
    #[test]
    fn mono_chain_calibration() {
        for class in 1..=4 {
            let t = super::time_mono_chains(class, crate::simd::mono_chain_available());
            assert_eq!(t[0].is_some(), crate::simd::mono_chain_available());
            assert!(t[1].is_some_and(|v| v > 0.0) && t[2].is_some_and(|v| v > 0.0), "{t:?}");
            let m = crate::simd::mono_chain_kernel(class * 4);
            assert!(m != MonoChain::Simd || crate::simd::mono_chain_available());
        }
        eprintln!("mono_chain_calibration: {}", crate::simd::kernel_report());
    }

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
