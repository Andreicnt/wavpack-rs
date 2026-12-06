// Batched evaluation of candidate decorrelation passes for the filter search of the extra
// modes (extra1.c / extra2.c: decorr_mono_buffer(), decorr_stereo_buffer(), log2buffer()).
// Copyright (c) 1998 - 2013 Conifer Software. All Rights Reserved.
// Copyright (c) 1998 - 2025 David Bryant. All Rights Reserved.
// Distributed under the BSD Software License (BSD-3-Clause); see
// the LICENSE file for the full license text.
// Rust port and further development: Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic). Licensed under the same BSD-3-Clause terms.

//! The recursive part of the search (`recurse_mono()` / `recurse_stereo()`) tries every term
//! on the same input buffer: each candidate is one `decorr_*_buffer()` (a backward pass over
//! the first 2048 samples to seed weight and history, an optional delta-1 pass for the
//! average weight of delta 0, and the forward pass over the block), scored with
//! `log2buffer()`. The candidates are independent of each other, so [`Batch::run`] evaluates
//! all of them together, each candidate (and, for stereo, each of its two channels) as one
//! *lane*, sample by sample. With SIMD (`crate::simd`) 4 or 8 lanes run in one register, and
//! several registers' weight-update chains are in flight at once, where the one-candidate
//! loop waits for one chain at a time (its latency is the speed limit of the C code too).
//! The residuals are scored on the fly (no buffer is read back for `log2buffer()`) and
//! kept, lane-interleaved, for the candidates the search goes on with ([`Batch::residuals`]).
//!
//! The search itself (`extra.rs`) then walks the results in C's order with C's comparisons,
//! so the chosen filters and every output byte are unchanged. What makes the lanes exact:
//!
//! * In every pass, the value a candidate predicts from (`sam`) depends only on the pass's
//!   input, never on its weights: input samples 1..=8 back (terms 1..=8), a combination of
//!   the last two (17, 18), or the other channel's current or previous sample (-1..-3). Once
//!   8 samples are in, it can be read straight from the input; the first 8 samples of each
//!   pass ([`head`]) take it from the pass's starting history instead, exactly as the C ring
//!   buffer / shift registers would.
//! * The history a pass leaves behind (which the C code keeps in a ring rotated to its start)
//!   is again a function of the input ([`finish`]).
//! * Weights and history are quantised at the start of every pass and the block of fewer
//!   than 2048 samples is passed over repeatedly, as in the C code.
//!
//! Blocks of fewer than [`MIN_BATCH`] samples are left to the one-candidate code.

use crate::extra::{reverse_decorr, reverse_mono_decorr};
use crate::utils::*;

/// Most lanes of one batch: 13 stereo candidates (terms -3..-1, 1..=8, 17, 18), two lanes
/// each, rounded up to whole 8-lane groups.
pub(crate) const MAX_LANES: usize = 32;

/// Smallest block for which [`Batch::run`] may be used (the pass heads take 8 samples).
pub(crate) const MIN_BATCH: usize = 16;

/// Lane kinds: how `sam` is formed from `a` (and `b`).
pub(crate) const KIND_PLAIN: i32 = 0;
/// `2a - b` (term 17)
pub(crate) const KIND_17: i32 = 17;
/// `(3a - b) >> 1` (term 18, mono: extra1.c)
pub(crate) const KIND_18M: i32 = 18;
/// `a + ((a - b) >> 1)` (term 18, stereo: extra2.c)
pub(crate) const KIND_18S: i32 = 19;

/// The lanes of one batch: where each lane's input sample (`x`) and prediction source (`a`,
/// `b`) are, relative to the first value of the current frame, how `sam` is formed, the
/// weight update (`clip`: -1 for `update_weight_clip()`, 0 for `update_weight()`), and the
/// running state. Lanes `count..` up to the kernels' padding are inert fillers.
#[derive(Clone, Copy)]
pub(crate) struct Lanes {
    pub count: usize,
    pub xoff: [i32; MAX_LANES],
    pub aoff: [i32; MAX_LANES],
    pub boff: [i32; MAX_LANES],
    pub kind: [i32; MAX_LANES],
    pub clip: [i32; MAX_LANES],
    pub delta: [i32; MAX_LANES],
    /// weights (in and out)
    pub w: [i32; MAX_LANES],
    /// wrapping sum of the weights after each sample (as `sum_A` / `sum_B`)
    pub sum: [i32; MAX_LANES],
    /// wrapping sum of the residuals' `wp_log2(|r|)`
    pub lsum: [u32; MAX_LANES],
    /// -1 if some non-zero residual had a log `>= limit`
    pub over: [i32; MAX_LANES],
}

impl Lanes {
    fn new() -> Self {
        Lanes {
            count: 0,
            xoff: [0; MAX_LANES],
            aoff: [-1; MAX_LANES],
            boff: [-1; MAX_LANES],
            kind: [KIND_PLAIN; MAX_LANES],
            clip: [0; MAX_LANES],
            delta: [0; MAX_LANES],
            w: [0; MAX_LANES],
            sum: [0; MAX_LANES],
            lsum: [0; MAX_LANES],
            over: [0; MAX_LANES],
        }
    }

    /// Row length of the residual matrix: the lane count rounded up to whole 8-lane groups.
    #[inline]
    pub fn row(&self) -> usize {
        self.count.div_ceil(8) * 8
    }
}

/// What a kernel computes over frames `from..to` of `seq` (frame `i` starts at
/// `seq[i * stride]`): weight sums (`sum`), residual logs against `limit` (`log`), and the
/// residuals, stored at `store[i * lanes.row() + lane]`.
pub(crate) struct Body<'a> {
    pub seq: &'a [i32],
    pub stride: usize,
    pub from: usize,
    pub to: usize,
    pub sum: bool,
    pub log: bool,
    pub limit: i32,
    pub store: Option<&'a mut [i32]>,
}

impl Body<'_> {
    /// The preconditions every kernel relies on (checked, so that the SIMD kernels' loads
    /// stay inside `seq` and `store`): at least 8 frames of history before `from`, frames up
    /// to `to` inside `seq`, lane offsets within the last 8 frames and the current one.
    pub fn check(&self, l: &Lanes) {
        let s = self.stride as i32;
        assert!(self.stride == 1 || self.stride == 2);
        assert!(self.from >= 8 && self.from <= self.to && self.to * self.stride <= self.seq.len());
        assert!(l.count <= MAX_LANES);
        for k in 0..l.row().min(MAX_LANES) {
            for off in [l.xoff[k], l.aoff[k], l.boff[k]] {
                assert!(off >= -8 * s && off < s);
            }
            if self.stride == 1 {
                // the mono kernels read x at offset 0, a within the 8 previous samples and b
                // at -2
                assert!(l.xoff[k] == 0 && l.aoff[k] < 0 && l.boff[k] == -2);
            } else {
                // the stereo kernels read x in the current pair and b within the 4 previous
                // pairs
                assert!(l.xoff[k] >= 0 && l.boff[k] >= -8 && l.boff[k] < 0);
            }
        }
        if let Some(st) = &self.store {
            assert!(st.len() >= self.to * l.row());
        }
    }
}

/// The scalar kernel (the reference for the SIMD kernels, and the code used without SIMD).
pub(crate) fn body_scalar(l: &mut Lanes, b: &mut Body) {
    b.check(l);
    let row = l.row();
    for i in b.from..b.to {
        let base = i * b.stride;
        let at = |off: i32| b.seq[(base as isize + off as isize) as usize];
        for k in 0..l.count {
            let x = at(l.xoff[k]);
            let a = at(l.aoff[k]);
            let sam = match l.kind[k] {
                KIND_17 => a.wrapping_mul(2).wrapping_sub(at(l.boff[k])),
                KIND_18M => a.wrapping_mul(3).wrapping_sub(at(l.boff[k])) >> 1,
                KIND_18S => a.wrapping_add(a.wrapping_sub(at(l.boff[k])) >> 1),
                _ => a,
            };
            let r = x.wrapping_sub(apply_weight(l.w[k], sam));
            if l.clip[k] != 0 {
                update_weight_clip(&mut l.w[k], l.delta[k], sam, r);
            } else {
                update_weight(&mut l.w[k], l.delta[k], sam, r);
            }
            if b.sum {
                l.sum[k] = l.sum[k].wrapping_add(l.w[k]);
            }
            if b.log {
                let v = wp_log2(r.wrapping_abs() as u32);
                l.lsum[k] = l.lsum[k].wrapping_add(v as u32);
                if r != 0 && v >= b.limit {
                    l.over[k] = -1;
                }
            }
            if let Some(st) = b.store.as_deref_mut() {
                st[i * row + k] = r;
            }
        }
    }
}

/// One candidate: a pass `term` / `delta` at position `tindex` of a term list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Cand {
    pub term: i32,
    pub delta: i32,
}

/// What `decorr_*_buffer()` leaves in `dps[tindex]` (weights and history; term and delta
/// are the candidate's) and the `log2buffer()` of its residuals.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CandResult {
    pub weight_a: i32,
    pub weight_b: i32,
    pub samples_a: [i32; 8],
    pub samples_b: [i32; 8],
    pub bits: u32,
}

/// Scratch buffers of the batched search, kept across blocks.
#[derive(Default)]
pub(crate) struct Batch {
    rev: Vec<i32>,
    store: Vec<i32>,
    row: usize,
    stereo: bool,
    lane_of: Vec<usize>,
    passes: Vec<DecorrPass>,
}

/// `sam` of channel `c` at frame `i` of a pass over `seq` that started with the history of
/// `dp` (quantised): the "virtual" input `v(c, j)`, which is the input for `j >= 0` and the
/// starting history for `j < 0`, combined per term.
#[inline]
fn sam_at(dp: &DecorrPass, stereo: bool, seq: &[i32], s: usize, c: usize, i: usize) -> i32 {
    let t = dp.term;
    let v = |c: usize, j: isize| -> i32 {
        if j >= 0 {
            seq[j as usize * s + c]
        } else {
            let h = if c == 0 { &dp.samples_a } else { &dp.samples_b };
            match t {
                1..=MAX_TERM => h[(j + t as isize) as usize],
                17 | 18 => h[(-1 - j) as usize],
                // the other channel's previous sample: B's in samples_A[0], A's in samples_B[0]
                _ => {
                    if c == 1 {
                        dp.samples_a[0]
                    } else {
                        dp.samples_b[0]
                    }
                }
            }
        }
    };
    let i = i as isize;
    match t {
        1..=MAX_TERM => v(c, i - t as isize),
        17 => v(c, i - 1).wrapping_mul(2).wrapping_sub(v(c, i - 2)),
        18 if !stereo => v(c, i - 1).wrapping_mul(3).wrapping_sub(v(c, i - 2)) >> 1,
        18 => {
            let a = v(c, i - 1);
            a.wrapping_add(a.wrapping_sub(v(c, i - 2)) >> 1)
        }
        -1 => v(1 - c, if c == 0 { i - 1 } else { i }),
        -2 => v(1 - c, if c == 0 { i } else { i - 1 }),
        _ => v(1 - c, i - 1),
    }
}

/// Quantise weights and history as decorr_*_pass() does at its start.
fn quantise(dp: &mut DecorrPass, stereo: bool) {
    dp.weight_a = restore_weight(store_weight(dp.weight_a));
    for s in dp.samples_a.iter_mut() {
        *s = wp_exp2s(wp_log2s(*s));
    }
    if stereo {
        dp.weight_b = restore_weight(store_weight(dp.weight_b));
        for s in dp.samples_b.iter_mut() {
            *s = wp_exp2s(wp_log2s(*s));
        }
    }
}

/// The history a pass over the `n` (>= 8) frames of `seq` leaves in `dp` (whose history was
/// quantised at the pass start): terms 1..=8 keep a ring of the last 8 inputs, rotated so
/// that the pass's next sample would start at index 0 (stereo term 2: a two-sample shift
/// register), 17 and 18 the last two inputs, -1..-3 the other channel's last input.
fn finish(dp: &mut DecorrPass, stereo: bool, seq: &[i32], s: usize, n: usize) {
    let t = dp.term;
    let chans = if stereo { 2 } else { 1 };
    for c in 0..chans {
        let at = |j: usize| seq[j * s + c];
        let h = if c == 0 { &mut dp.samples_a } else { &mut dp.samples_b };
        match t {
            2 if stereo => {
                h[0] = at(n - 2);
                h[1] = at(n - 1);
            }
            1..=MAX_TERM => {
                let t = t as usize;
                for (k, v) in h.iter_mut().enumerate() {
                    *v = at(n + k - t - if k >= t { 8 } else { 0 });
                }
            }
            17 | 18 => {
                h[0] = at(n - 1);
                h[1] = at(n - 2);
            }
            _ => {}
        }
    }
    match t {
        -1 => dp.samples_a[0] = seq[(n - 1) * s + 1],
        -2 => dp.samples_b[0] = seq[(n - 1) * s],
        -3 => {
            dp.samples_a[0] = seq[(n - 1) * s + 1];
            dp.samples_b[0] = seq[(n - 1) * s];
        }
        _ => {}
    }
}

/// The lanes of the candidates `passes` (mono: one per candidate, stereo: A and B).
fn setup(l: &mut Lanes, passes: &[DecorrPass], stereo: bool) {
    *l = Lanes::new();
    let s = if stereo { 2 } else { 1 };
    let mut k = 0;
    for dp in passes {
        let t = dp.term;
        let chans = if stereo { 2 } else { 1 };
        for c in 0..chans as i32 {
            l.xoff[k] = c;
            l.delta[k] = dp.delta;
            l.w[k] = if c == 0 { dp.weight_a } else { dp.weight_b };
            match t {
                1..=MAX_TERM => l.aoff[k] = -t * s + c,
                17 | 18 => {
                    l.aoff[k] = -s + c;
                    l.boff[k] = -2 * s + c;
                    l.kind[k] = match (t, stereo) {
                        (17, _) => KIND_17,
                        (_, false) => KIND_18M,
                        _ => KIND_18S,
                    };
                }
                _ => {
                    // -1: A from the previous B, B from the current A; -2: A from the
                    // current B, B from the previous A; -3: both from the previous other
                    let prev = match t {
                        -1 => c == 0,
                        -2 => c == 1,
                        _ => true,
                    };
                    l.aoff[k] = (1 - c) - if prev { s } else { 0 };
                    l.clip[k] = -1;
                }
            }
            if !stereo {
                l.boff[k] = -2;
            }
            k += 1;
        }
    }
    l.count = k;
    // fillers: valid offsets, zero weight
    for j in k..MAX_LANES {
        l.aoff[j] = -s;
        l.boff[j] = if stereo { -2 * s } else { -2 };
    }
}

/// One pass of every candidate over the `n` frames of `seq` (forwards), starting from the
/// state in `passes` (quantised first, as by decorr_*_pass()), leaving the final weights and
/// history there and the sums / logs / residuals in `l` / `store`.
fn pass(l: &mut Lanes, passes: &mut [DecorrPass], stereo: bool, seq: &[i32], n: usize, log: Option<i32>, sum: bool, mut store: Option<&mut [i32]>) {
    let s = if stereo { 2 } else { 1 };
    let chans = if stereo { 2 } else { 1 };
    let row = l.row();
    let limit = log.unwrap_or(0);
    for dp in passes.iter_mut() {
        quantise(dp, stereo);
    }
    setup(l, passes, stereo);
    // the first 8 frames, from the starting history
    for (ci, dp) in passes.iter().enumerate() {
        for c in 0..chans {
            let k = ci * chans + c;
            let x0 = c;
            for i in 0..8 {
                let sam = sam_at(dp, stereo, seq, s, c, i);
                let x = seq[i * s + x0];
                let r = x.wrapping_sub(apply_weight(l.w[k], sam));
                if l.clip[k] != 0 {
                    update_weight_clip(&mut l.w[k], l.delta[k], sam, r);
                } else {
                    update_weight(&mut l.w[k], l.delta[k], sam, r);
                }
                l.sum[k] = l.sum[k].wrapping_add(l.w[k]);
                let v = wp_log2(r.wrapping_abs() as u32);
                l.lsum[k] = l.lsum[k].wrapping_add(v as u32);
                if r != 0 && v >= limit {
                    l.over[k] = -1;
                }
                if let Some(st) = store.as_deref_mut() {
                    st[i * row + k] = r;
                }
            }
        }
    }
    // the rest straight from the input
    let mut b = Body { seq, stride: s, from: 8, to: n, sum, log: log.is_some(), limit, store };
    if !crate::simd::search_body(l, &mut b) {
        body_scalar(l, &mut b);
    }
    for (ci, dp) in passes.iter_mut().enumerate() {
        dp.weight_a = l.w[ci * chans];
        if stereo {
            dp.weight_b = l.w[ci * chans + 1];
        }
        finish(dp, stereo, seq, s, n);
    }
}

impl Batch {
    /// For every candidate `k`, independently: what `decorr_*_buffer(input, out, n, dps,
    /// tindex)` with `dps[tindex] = cands[k]` leaves in `dps[tindex]`, and
    /// `log2buffer(out, limit)` (`input`: `n` samples, or `n` interleaved pairs). The
    /// residuals stay available through [`Batch::residuals`] until the next run. Needs
    /// `n >= MIN_BATCH` and at most `MAX_LANES` lanes.
    pub fn run(&mut self, input: &[i32], n: usize, stereo: bool, cands: &[Cand], tindex: usize, limit: i32, out: &mut [CandResult]) {
        let s = if stereo { 2 } else { 1 };
        assert!(n >= MIN_BATCH && cands.len() * s <= MAX_LANES && input.len() >= n * s && out.len() >= cands.len());
        let mut l = Lanes::new();

        // backward passes over the first (up to) 2048 frames, repeated for short blocks
        let len = n.min(2048);
        let reps = if n < 2048 { 2048usize.div_ceil(n) } else { 1 };
        self.rev.clear();
        for f in input[..len * s].chunks_exact(s).rev() {
            self.rev.extend_from_slice(f);
        }
        self.passes.clear();
        for c in cands {
            let pre_delta = if c.delta == 7 {
                7
            } else if c.delta < 2 {
                3
            } else {
                c.delta + 1
            };
            self.passes.push(DecorrPass { term: c.term, delta: pre_delta, ..Default::default() });
        }
        let rev = std::mem::take(&mut self.rev);
        for _ in 0..reps {
            pass(&mut l, &mut self.passes, stereo, &rev, len, None, false, None);
        }
        self.rev = rev;

        // seeded state (dps[tindex])
        for (dp, c) in self.passes.iter_mut().zip(cands) {
            dp.delta = c.delta;
            if tindex == 0 {
                if stereo {
                    reverse_decorr(dp);
                } else {
                    reverse_mono_decorr(dp);
                }
            } else {
                dp.samples_a = [0; 8];
                dp.samples_b = [0; 8];
            }
        }
        for (r, dp) in out.iter_mut().zip(self.passes.iter()) {
            r.weight_a = dp.weight_a;
            r.weight_b = dp.weight_b;
            r.samples_a = dp.samples_a;
            r.samples_b = dp.samples_b;
        }

        // delta 0: the weight is the average of a delta-1 pass (mono: unsigned division,
        // as in extra1.c; stereo: signed, as in extra2.c)
        if cands.iter().any(|c| c.delta == 0) {
            let mut pre = [DecorrPass::default(); MAX_LANES];
            let mut idx = [0usize; MAX_LANES];
            let mut np = 0;
            for (k, c) in cands.iter().enumerate() {
                if c.delta == 0 {
                    pre[np] = DecorrPass { delta: 1, ..self.passes[k] };
                    idx[np] = k;
                    np += 1;
                }
            }
            pass(&mut l, &mut pre[..np], stereo, input, n, None, true, None);
            let chans = if stereo { 2 } else { 1 };
            for (j, &k) in idx[..np].iter().enumerate() {
                if stereo {
                    out[k].weight_a = l.sum[j * chans] / n as i32;
                    out[k].weight_b = l.sum[j * chans + 1] / n as i32;
                } else {
                    out[k].weight_a = ((l.sum[j] as u32) / n as u32) as i32;
                }
                let dp = &mut self.passes[k];
                dp.weight_a = out[k].weight_a;
                dp.weight_b = out[k].weight_b;
                dp.samples_a = out[k].samples_a;
                dp.samples_b = out[k].samples_b;
            }
        }

        // the forward pass, scored and stored
        let chans = if stereo { 2 } else { 1 };
        let row = (cands.len() * chans).div_ceil(8) * 8;
        self.store.resize(n * row, 0);
        let mut st = std::mem::take(&mut self.store);
        pass(&mut l, &mut self.passes, stereo, input, n, Some(limit), false, Some(&mut st));
        self.store = st;
        self.row = row;
        self.stereo = stereo;
        self.lane_of.clear();
        for k in 0..cands.len() {
            self.lane_of.push(k * chans);
            let over = l.over[k * chans] != 0 || (stereo && l.over[k * chans + 1] != 0);
            let mut bits = l.lsum[k * chans];
            if stereo {
                bits = bits.wrapping_add(l.lsum[k * chans + 1]);
            }
            out[k].bits = if limit != 0 && over { u32::MAX } else { bits };
        }
    }

    /// The residuals of candidate `k` of the last [`Batch::run`] (`n` samples or pairs).
    pub fn residuals(&self, k: usize, out: &mut [i32]) {
        let lane = self.lane_of[k];
        let row = self.row;
        if self.stereo {
            for (o, r) in out.chunks_exact_mut(2).zip(self.store.chunks_exact(row)) {
                o[0] = r[lane];
                o[1] = r[lane + 1];
            }
        } else {
            for (o, r) in out.iter_mut().zip(self.store.chunks_exact(row)) {
                *o = r[lane];
            }
        }
    }
}
