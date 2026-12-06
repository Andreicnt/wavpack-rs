// SIMD kernels for wavpack-rs, ported to Rust intrinsics from WavPack 5.8.1's x86-64
// assembly (pack_x64.S, unpack_x64.S).
// Copyright (c) 1998 - 2015 Conifer Software. All Rights Reserved.
// Copyright (c) 1998 - 2025 David Bryant. All Rights Reserved.
// Distributed under the BSD Software License (BSD-3-Clause); see
// the LICENSE file for the full license text.
// Rust port and further development: Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic). Licensed under the same BSD-3-Clause terms.

//! The only module of the crate that contains `unsafe` code.
//!
//! All `unsafe` here is of one kind: calling a function compiled with
//! `#[target_feature(enable = ...)]` (and the `std::arch` intrinsics inside it). That is sound
//! exactly when the CPU supports the feature: on x86-64, [`level`] checks SSE4.1 (and AVX2)
//! at run time with `is_x86_feature_detected!` before any such call; on aarch64, NEON is part
//! of the target's baseline. Every other target uses the scalar code. The kernels access
//! memory only through safe slices: vector loads and stores take their pointer from a slice
//! of exactly the vector's length (bounds-checked by the slicing), and table lookups by
//! AVX2 gathers use indices masked to the table's size.
//!
//! Every kernel has a scalar twin in safe Rust and must produce bit-identical results (see
//! the tests here and the differential suite, which can be run with the SIMD paths disabled
//! by setting `WAVPACK_RS_NO_SIMD=1`).
//!
//! # Kernel selection
//!
//! Which kernels run is decided once per process, per *family*, from the CPU and the
//! environment (any choice gives the same output bytes; only the speed differs):
//!
//! | variable | effect |
//! |---|---|
//! | `WAVPACK_RS_NO_SIMD=1` | every family scalar (the reference code paths) |
//! | `WAVPACK_RS_NO_AVX2=1` | x86-64: SSE4.1 kernels only |
//! | `WAVPACK_RS_SIMD_STEREO=0` / `1` | fused stereo decorrelation, encoder and decoder |
//! | `WAVPACK_RS_SIMD_SEARCH=0` / `1` | filter search: batched candidates and `log2buffer()` |
//! | `WAVPACK_RS_SIMD_MONO=0` / `1` / `fused` / `auto` | how a chain of mono passes runs in the filter search ([`MonoChain`]) |
//!
//! A family switched on (`1`) still needs a kernel for the CPU; without one it runs scalar.
//! `WAVPACK_RS_SIMD_MONO` unset or `auto` measures the mono chain choices once, at first
//! use, on a fixed synthetic block (see [`mono_chain_kernel`]): the skewed SIMD chain kernel
//! is latency-bound, and whether it beats the scalar loops depends on the core.

use crate::utils::DecorrPass;
use std::sync::atomic::{AtomicU8, AtomicU32, Ordering};
use std::sync::OnceLock;

#[cfg(target_arch = "aarch64")]
mod neon;
#[cfg(target_arch = "aarch64")]
mod search_neon;
#[cfg(target_arch = "x86_64")]
mod search_x86;
#[cfg(target_arch = "x86_64")]
mod x86;

/// Instruction-set level the SIMD kernels may use.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    /// Portable scalar code only.
    Scalar = 1,
    /// x86-64 with SSE4.1 (`pmuldq`, `pminsd`, `pblendw`).
    Sse41 = 2,
    /// aarch64 NEON (always present on aarch64).
    Neon = 3,
    /// x86-64 with SSE4.1 and AVX2 (the SSE4.1 kernels, plus 8-lane kernels for the filter
    /// search of the extra modes).
    Avx2 = 4,
}

/// How `extra::chain` runs a chain of mono passes over a block after the stage-by-stage
/// start that seeds the next stage (every choice computes exactly the same samples).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MonoChain {
    /// The skewed SIMD kernel (`mono_chain`): one pass per vector lane, all passes advance
    /// together, one sample per step.
    Simd = 1,
    /// The scalar fused kernels of `crate::decorr` (all passes sample by sample).
    Fused = 2,
    /// Every pass over the whole block, one after the other (scalar; the C order).
    PerPass = 3,
}

impl MonoChain {
    fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::Simd),
            2 => Some(Self::Fused),
            3 => Some(Self::PerPass),
            _ => None,
        }
    }
    /// Short name (as `WAVPACK_RS_SIMD_MONO` spells it, `simd` = `1`, `scalar` = `0`).
    pub fn name(self) -> &'static str {
        match self {
            Self::Simd => "simd",
            Self::Fused => "fused",
            Self::PerPass => "scalar",
        }
    }
}

/// The per-process policy, packed: bits 0..3 the level, bit 3 the stereo family, bit 4 the
/// search family, bits 5..7 a forced `MonoChain` (0: `auto`), bit 7 "set".
static POLICY: AtomicU8 = AtomicU8::new(0);
const SET: u8 = 0x80;
const STEREO_ON: u8 = 0x08;
const SEARCH_ON: u8 = 0x10;

#[inline]
fn policy() -> u8 {
    let p = POLICY.load(Ordering::Relaxed);
    if p & SET != 0 {
        p
    } else {
        detect()
    }
}

/// The SIMD level in use (detected once, then cached). `WAVPACK_RS_NO_SIMD` (any value other
/// than empty or `0`) forces the scalar code paths, for testing and comparison;
/// `WAVPACK_RS_NO_AVX2` (likewise) limits x86-64 to the SSE4.1 kernels.
#[inline]
pub fn level() -> Level {
    match policy() & 7 {
        2 => Level::Sse41,
        3 => Level::Neon,
        4 => Level::Avx2,
        _ => Level::Scalar,
    }
}

#[cold]
fn detect() -> u8 {
    let l = if env_flag("WAVPACK_RS_NO_SIMD") { Level::Scalar } else { detect_cpu() };
    let simd = l != Level::Scalar;
    let mut p = SET | l as u8;
    if simd && env_switch("WAVPACK_RS_SIMD_STEREO").unwrap_or(true) {
        p |= STEREO_ON;
    }
    if simd && env_switch("WAVPACK_RS_SIMD_SEARCH").unwrap_or(true) {
        p |= SEARCH_ON;
    }
    let mono = match std::env::var("WAVPACK_RS_SIMD_MONO").as_deref().map(str::trim) {
        Ok("1") | Ok("simd") => Some(MonoChain::Simd),
        Ok("0") | Ok("scalar") => Some(MonoChain::PerPass),
        Ok("fused") => Some(MonoChain::Fused),
        _ => None,
    };
    let mono = if simd { mono } else { Some(mono.unwrap_or(MonoChain::PerPass)) };
    if let Some(m) = mono {
        p |= (m as u8) << 5;
    }
    POLICY.store(p, Ordering::Relaxed);
    p
}

fn env_flag(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| !v.is_empty() && v != "0")
}

/// `Some(false)` for `0`, `Some(true)` for any other non-empty value, `None` if unset.
fn env_switch(name: &str) -> Option<bool> {
    std::env::var_os(name).filter(|v| !v.is_empty()).map(|v| v != "0")
}

#[cfg(target_arch = "x86_64")]
fn detect_cpu() -> Level {
    if is_x86_feature_detected!("sse4.1") {
        if is_x86_feature_detected!("avx2") && !env_flag("WAVPACK_RS_NO_AVX2") {
            Level::Avx2
        } else {
            Level::Sse41
        }
    } else {
        Level::Scalar
    }
}

/// The stereo family is on and SSE4.1 is available (levels `Sse41` and `Avx2`).
#[cfg(target_arch = "x86_64")]
#[inline]
fn stereo_sse41() -> bool {
    stereo_kernels() && matches!(level(), Level::Sse41 | Level::Avx2)
}

#[cfg(target_arch = "aarch64")]
fn detect_cpu() -> Level {
    Level::Neon // part of the aarch64 baseline
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
fn detect_cpu() -> Level {
    Level::Scalar
}

/// The stereo family (`WAVPACK_RS_SIMD_STEREO`) is on and has kernels here.
#[inline]
pub fn stereo_kernels() -> bool {
    policy() & STEREO_ON != 0
}

/// The level the filter-search kernels may use (`Scalar` when the search family is off).
#[inline]
fn search_level() -> Level {
    if policy() & SEARCH_ON != 0 {
        level()
    } else {
        Level::Scalar
    }
}

/// Fused stereo decorrelation (see `crate::decorr::decorr_stereo_buffer`). Returns false
/// (doing nothing) when no SIMD kernel applies; the caller then runs the scalar code.
#[inline]
pub fn stereo_decorr(buffer: &mut [i32], passes: &mut [DecorrPass], joint: bool) -> bool {
    #[cfg(target_arch = "x86_64")]
    if stereo_sse41() {
        return x86::stereo_decorr(buffer, passes, joint);
    }
    #[cfg(target_arch = "aarch64")]
    if stereo_kernels() {
        return neon::stereo_decorr(buffer, passes, joint);
    }
    let _ = (buffer, passes, joint);
    false
}

/// Fused stereo decorrelation of the decoder (see `crate::decorr::unpack_stereo_buffer`).
/// Returns false (doing nothing) when no SIMD kernel applies.
#[inline]
pub fn unpack_stereo_decorr(buffer: &mut [i32], passes: &mut [DecorrPass]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if stereo_sse41() {
        return x86::unpack_stereo_decorr(buffer, passes);
    }
    #[cfg(target_arch = "aarch64")]
    if stereo_kernels() {
        return neon::unpack_stereo_decorr(buffer, passes);
    }
    let _ = (buffer, passes);
    false
}

/// `utils::log2buffer()` (the sum of `wp_log2(|sample|)`, or `u32::MAX` when some value's
/// log reaches `limit`), with the SIMD kernel of the current level (search family).
/// Bit-identical to the scalar function for every input and limit.
#[inline]
pub fn log2buffer(samples: &[i32], limit: i32) -> u32 {
    #[cfg(target_arch = "x86_64")]
    match search_level() {
        Level::Avx2 => return search_x86::log2buffer_avx2(samples, limit),
        Level::Sse41 => return search_x86::log2buffer_sse41(samples, limit),
        _ => {}
    }
    #[cfg(target_arch = "aarch64")]
    if search_level() == Level::Neon {
        return search_neon::log2buffer(samples, limit);
    }
    crate::utils::log2buffer(samples, limit)
}

/// One kernel run of the batched filter search (`crate::search`): returns false (doing
/// nothing) when no SIMD kernel applies; the caller then runs `search::body_scalar`.
#[inline]
pub fn search_body(lanes: &mut crate::search::Lanes, body: &mut crate::search::Body) -> bool {
    #[cfg(target_arch = "x86_64")]
    match search_level() {
        Level::Avx2 => return search_x86::search_body_avx2(lanes, body),
        Level::Sse41 => return search_x86::search_body_sse41(lanes, body),
        _ => {}
    }
    #[cfg(target_arch = "aarch64")]
    if search_level() == Level::Neon {
        return search_neon::search_body(lanes, body);
    }
    let _ = (lanes, body);
    false
}

/// Whether the batched filter search has SIMD kernels here (search family; the scalar
/// fallback is slower than running the C loops one candidate at a time).
#[inline]
pub fn search_kernels() -> bool {
    search_level() != Level::Scalar
}

/// Whether [`mono_chain`] has a kernel for this CPU (whatever the policy).
pub fn mono_chain_available() -> bool {
    match level() {
        Level::Avx2 => cfg!(target_arch = "x86_64"),
        Level::Neon => cfg!(target_arch = "aarch64"),
        _ => false,
    }
}

/// The mono passes `passes` (in the C ring layout of a pass starting at `buf[0]`) over `buf`
/// in place, one after the other, as `crate::decorr::decorr_mono_buffer` computes them (the
/// passes' final state is not kept), with the skewed SIMD chain kernel. Returns false (doing
/// nothing) when no SIMD kernel applies. Runs regardless of the policy; `extra::chain`
/// consults [`mono_chain_kernel`] first.
#[inline]
pub fn mono_chain(buf: &mut [i32], passes: &[DecorrPass]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if level() == Level::Avx2 {
        return search_x86::mono_chain_avx2(buf, passes);
    }
    #[cfg(target_arch = "aarch64")]
    if level() == Level::Neon {
        return search_neon::mono_chain(buf, passes);
    }
    let _ = (buf, passes);
    false
}

/// Calibrated choices by size class (`(passes + 3) / 4`, 1..=4; index 0 unused), each a
/// `MonoChain` once measured (0: not yet).
static MONO_AUTO: [AtomicU8; 5] = [const { AtomicU8::new(0) }; 5];
/// The calibration timings (ns per sample x 100 for simd, fused, per-pass) by size class,
/// for [`kernel_report`].
static MONO_TIMES: [[AtomicU32; 3]; 5] = [const { [const { AtomicU32::new(0) }; 3] }; 5];
static MONO_LOCK: OnceLock<std::sync::Mutex<()>> = OnceLock::new();

/// How a chain of `passes` mono passes runs (see [`MonoChain`]): `WAVPACK_RS_SIMD_MONO` if
/// set; without SIMD the per-pass loops; otherwise measured once per size class (passes
/// rounded up to a multiple of 4, as the SIMD kernel's vectors) at first use, on a fixed
/// synthetic block, the fastest choice being kept for the life of the process.
#[inline]
pub fn mono_chain_kernel(passes: usize) -> MonoChain {
    let p = policy();
    if let Some(m) = MonoChain::from_u8((p >> 5) & 3) {
        return if m == MonoChain::Simd && !mono_chain_available() { MonoChain::Fused } else { m };
    }
    let class = passes.div_ceil(4).clamp(1, 4);
    match MonoChain::from_u8(MONO_AUTO[class].load(Ordering::Relaxed)) {
        Some(m) => m,
        None => calibrate_mono(class),
    }
}

#[cold]
fn calibrate_mono(class: usize) -> MonoChain {
    let _guard = MONO_LOCK.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner());
    if let Some(m) = MonoChain::from_u8(MONO_AUTO[class].load(Ordering::Relaxed)) {
        return m; // another thread measured it meanwhile
    }
    let t = crate::extra::time_mono_chains(class, mono_chain_available());
    for (slot, v) in MONO_TIMES[class].iter().zip(t) {
        slot.store(v.map_or(0, |ns| (ns * 100.0).round().clamp(1.0, u32::MAX as f64) as u32), Ordering::Relaxed);
    }
    let choices = [MonoChain::Simd, MonoChain::Fused, MonoChain::PerPass];
    let best = choices
        .iter()
        .zip(t)
        .filter_map(|(&c, v)| v.map(|ns| (c, ns)))
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map_or(MonoChain::PerPass, |b| b.0);
    MONO_AUTO[class].store(best as u8, Ordering::Relaxed);
    best
}

/// One line per kernel family: what runs in this process (calibrating the mono chain
/// choices if that has not happened yet), with the calibration timings.
pub fn kernel_report() -> String {
    let p = policy();
    let on = |b: bool| if b { "simd" } else { "scalar" };
    let mut s = format!(
        "level {:?}; stereo {}; search {}; mono chain",
        level(),
        on(p & STEREO_ON != 0),
        on(search_kernels())
    );
    for class in 1..=4 {
        let m = mono_chain_kernel(class * 4);
        s += &format!(" [{}..={} passes: {}", class * 4 - 3, class * 4, m.name());
        let t: Vec<u32> = MONO_TIMES[class].iter().map(|v| v.load(Ordering::Relaxed)).collect();
        if t.iter().any(|&v| v != 0) {
            let f = |v: u32| if v == 0 { "-".to_string() } else { format!("{:.2}", v as f64 / 100.0) };
            s += &format!(" (ns/sample simd {} fused {} scalar {})", f(t[0]), f(t[1]), f(t[2]));
        } else if MonoChain::from_u8((p >> 5) & 3).is_some() {
            s += " (forced)";
        }
        s += "]";
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decorr::{decorr_stereo_buffer_scalar, STEREO_FIXED};

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn sample(&mut self, bits: u32) -> i32 {
            let r = self.next();
            match r % 8 {
                0 => 0,
                1 => i32::MIN >> (32 - bits.max(1)), // most negative of the width
                2 => ((1i64 << (bits - 1)) - 1) as i32,
                _ => ((r >> 16) as i32) >> (32 - bits),
            }
        }
    }

    /// Random passes for a term list, with random (sometimes extreme) state.
    fn random_passes(rng: &mut Rng, terms: &[i32]) -> Vec<DecorrPass> {
        terms
            .iter()
            .map(|&t| {
                let mut d = DecorrPass { term: t, delta: (rng.next() % 8) as i32, ..Default::default() };
                let wild = rng.next() % 4 == 0;
                let w = |r: &mut Rng| if wild { r.next() as i32 } else { (r.next() % 2049) as i32 - 1024 };
                d.weight_a = w(rng);
                d.weight_b = w(rng);
                for k in 0..8 {
                    d.samples_a[k] = rng.sample(32);
                    d.samples_b[k] = rng.sample(32);
                }
                d
            })
            .collect()
    }

    fn same(a: &[DecorrPass], b: &[DecorrPass]) -> bool {
        a.iter().zip(b).all(|(x, y)| {
            x.weight_a == y.weight_a && x.weight_b == y.weight_b && x.samples_a == y.samples_a && x.samples_b == y.samples_b
        })
    }

    /// Every `log2buffer()` kernel this CPU can run, on random buffers (lengths around the
    /// vector and chunk sizes, blocks of <= 4 significant bits, extremes, zeros) and limits
    /// (none, the search limits with and without the portable raise, odd and negative ones,
    /// and the log of a value of the buffer itself, so that hitting the limit at any
    /// position is covered), against the scalar function.
    #[test]
    fn log2buffer_simd_matches_scalar() {
        let mut kernels: Vec<(&str, fn(&[i32], i32) -> u32)> = vec![("dispatch", log2buffer)];
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("sse4.1") {
                kernels.push(("sse4.1", search_x86::log2buffer_sse41));
            }
            if is_x86_feature_detected!("avx2") {
                kernels.push(("avx2", search_x86::log2buffer_avx2));
            }
        }
        #[cfg(target_arch = "aarch64")]
        kernels.push(("neon", search_neon::log2buffer));
        let mut rng = Rng(5);
        let mut cases = 0usize;
        for round in 0..4000 {
            let n = match round % 4 {
                0 => (rng.next() % 40) as usize,
                1 => 250 + (rng.next() % 20) as usize,
                2 => 500 + (rng.next() % 600) as usize,
                _ => (rng.next() % 3000) as usize,
            };
            let bits = [1, 2, 3, 4, 5, 8, 9, 12, 16, 20, 24, 25, 28, 31, 32][round % 15];
            let mut v: Vec<i32> = (0..n).map(|_| rng.sample(bits)).collect();
            if round % 7 == 0 && n > 0 {
                let k = (rng.next() % n as u64) as usize;
                v[k] = [i32::MIN, i32::MAX, -1, 1, 255, 256, -256, 1 << 24, (1 << 24) - 1][(rng.next() % 9) as usize];
            }
            let mut limits = vec![0, 1, -1, i32::MIN, i32::MAX, (rng.next() % 9000) as i32];
            for mag in [0, 1, 2, 4, 8, 16, 24, 27] {
                let l = ((mag + 4) * 256).min(6912);
                limits.push(l);
                limits.push(l.max(9 << 8));
            }
            if n > 0 {
                let k = (rng.next() % n as u64) as usize;
                let l = crate::utils::wp_log2(v[k].wrapping_abs() as u32);
                limits.extend([l, l + 1, l - 1]);
            }
            for &limit in &limits {
                let want = crate::utils::log2buffer(&v, limit);
                for (name, k) in &kernels {
                    assert_eq!(k(&v, limit), want, "{name}: n={n} bits={bits} limit={limit}");
                }
                cases += 1;
            }
        }
        let names: Vec<&str> = kernels.iter().map(|k| k.0).collect();
        eprintln!("log2buffer_simd_matches_scalar: {cases} buffers x limits identical ({names:?})");
    }

    #[test]
    fn stereo_simd_matches_scalar() {
        if !stereo_kernels() {
            eprintln!("stereo SIMD kernels not available or disabled; nothing to compare");
            return;
        }
        let mut rng = Rng(7);
        let mut cases = 0;
        const VALID: [i32; 13] = [-3, -2, -1, 1, 2, 3, 4, 5, 6, 7, 8, 17, 18];
        for round in 0..6000 {
            // 0: a hard-coded list with one delta (the fixed kernels), 1: the same with mixed
            // deltas, 2: a random term list (both of these take the generic kernel)
            let kind = round % 3;
            let random_terms: Vec<i32> =
                (0..1 + rng.next() % 16).map(|_| VALID[(rng.next() % VALID.len() as u64) as usize]).collect();
            let terms: &[i32] = if kind == 2 { &random_terms } else { STEREO_FIXED[(round / 3) % 4] };
            let bits = [8, 16, 20, 24, 28, 31, 32][round % 7];
            let n = (rng.next() % 300) as usize;
            let buf: Vec<i32> = (0..n * 2).map(|_| rng.sample(bits)).collect();
            let mut passes = random_passes(&mut rng, terms);
            if kind == 0 {
                let d = passes[0].delta;
                passes.iter_mut().for_each(|p| p.delta = d);
            }
            let joint = rng.next() & 1 != 0;

            let (mut b1, mut p1) = (buf.clone(), passes.clone());
            decorr_stereo_buffer_scalar(&mut b1, &mut p1, joint);
            let (mut b2, mut p2) = (buf.clone(), passes.clone());
            assert!(stereo_decorr(&mut b2, &mut p2, joint), "a kernel must apply to every valid list");
            assert_eq!(b1, b2, "round {round}: samples differ");
            assert!(same(&p1, &p2), "round {round}: state differs");
            cases += 1;
        }
        eprintln!("stereo_simd_matches_scalar: {cases} random blocks identical");
    }

    /// Decoder: fused kernels (SIMD where available, and the scalar fused kernels) against
    /// unpack.c's one-pass-at-a-time order, outputs and state.
    #[test]
    fn unpack_kernels_match_pass_by_pass() {
        use crate::decorr::{unpack_mono_buffer, unpack_stereo_buffer_scalar, UNPACK_MONO_FIXED, UNPACK_STEREO_FIXED};
        use crate::unpack::{decorr_mono_pass, decorr_stereo_pass};
        let mut rng = Rng(11);
        let mut cases = 0;
        const VALID: [i32; 13] = [-3, -2, -1, 1, 2, 3, 4, 5, 6, 7, 8, 17, 18];
        for round in 0..6000 {
            let kind = round % 3;
            let random_terms: Vec<i32> =
                (0..1 + rng.next() % 16).map(|_| VALID[(rng.next() % VALID.len() as u64) as usize]).collect();
            let terms: &[i32] = if kind == 2 { &random_terms } else { UNPACK_STEREO_FIXED[(round / 3) % 4] };
            let bits = [8, 16, 20, 24, 28, 31, 32][round % 7];
            let n = (rng.next() % 300) as usize;
            let buf: Vec<i32> = (0..n * 2).map(|_| rng.sample(bits)).collect();
            let mut passes = random_passes(&mut rng, terms);
            if kind == 0 {
                let d = passes[0].delta;
                passes.iter_mut().for_each(|p| p.delta = d);
            }

            let (mut b0, mut p0) = (buf.clone(), passes.clone());
            for d in p0.iter_mut() {
                decorr_stereo_pass(d, &mut b0);
            }
            let (mut b1, mut p1) = (buf.clone(), passes.clone());
            if unpack_stereo_buffer_scalar(&mut b1, &mut p1) {
                assert_eq!(b0, b1, "round {round}: scalar fused samples differ");
                assert!(same(&p0, &p1), "round {round}: scalar fused state differs");
            }
            let (mut b2, mut p2) = (buf.clone(), passes.clone());
            if unpack_stereo_decorr(&mut b2, &mut p2) {
                assert_eq!(b0, b2, "round {round}: SIMD samples differ");
                assert!(same(&p0, &p2), "round {round}: SIMD state differs");
            } else {
                assert!(!stereo_kernels(), "a SIMD kernel must apply to every valid list");
            }

            // mono (fixed lists only have positive terms)
            let terms = UNPACK_MONO_FIXED[round % 4];
            let mut passes = random_passes(&mut rng, terms);
            let d = passes[0].delta;
            passes.iter_mut().for_each(|p| p.delta = d);
            let (mut b0, mut p0) = (buf[..n].to_vec(), passes.clone());
            for d in p0.iter_mut() {
                decorr_mono_pass(d, &mut b0);
            }
            let (mut b1, mut p1) = (buf[..n].to_vec(), passes.clone());
            assert!(unpack_mono_buffer(&mut b1, &mut p1));
            assert_eq!(b0, b1, "round {round}: mono samples differ");
            assert!(same(&p0, &p1), "round {round}: mono state differs");
            cases += 1;
        }
        eprintln!("unpack_kernels_match_pass_by_pass: {cases} random blocks identical");
    }
}
