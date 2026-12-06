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

use crate::utils::DecorrPass;
use std::sync::atomic::{AtomicU8, Ordering};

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

static LEVEL: AtomicU8 = AtomicU8::new(0);

/// The SIMD level in use (detected once, then cached). `WAVPACK_RS_NO_SIMD` (any value other
/// than empty or `0`) forces the scalar code paths, for testing and comparison;
/// `WAVPACK_RS_NO_AVX2` (likewise) limits x86-64 to the SSE4.1 kernels.
#[inline]
pub fn level() -> Level {
    match LEVEL.load(Ordering::Relaxed) {
        1 => Level::Scalar,
        2 => Level::Sse41,
        3 => Level::Neon,
        4 => Level::Avx2,
        _ => detect(),
    }
}

#[cold]
fn detect() -> Level {
    let forced_off = env_flag("WAVPACK_RS_NO_SIMD");
    let l = if forced_off { Level::Scalar } else { detect_cpu() };
    LEVEL.store(l as u8, Ordering::Relaxed);
    l
}

fn env_flag(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| !v.is_empty() && v != "0")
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

/// SSE4.1 is available (levels `Sse41` and `Avx2`).
#[cfg(target_arch = "x86_64")]
#[inline]
fn sse41() -> bool {
    matches!(level(), Level::Sse41 | Level::Avx2)
}

#[cfg(target_arch = "aarch64")]
fn detect_cpu() -> Level {
    Level::Neon // part of the aarch64 baseline
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
fn detect_cpu() -> Level {
    Level::Scalar
}

/// Fused stereo decorrelation (see `crate::decorr::decorr_stereo_buffer`). Returns false
/// (doing nothing) when no SIMD kernel applies; the caller then runs the scalar code.
#[inline]
pub fn stereo_decorr(buffer: &mut [i32], passes: &mut [DecorrPass], joint: bool) -> bool {
    #[cfg(target_arch = "x86_64")]
    if sse41() {
        return x86::stereo_decorr(buffer, passes, joint);
    }
    #[cfg(target_arch = "aarch64")]
    if level() == Level::Neon {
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
    if sse41() {
        return x86::unpack_stereo_decorr(buffer, passes);
    }
    #[cfg(target_arch = "aarch64")]
    if level() == Level::Neon {
        return neon::unpack_stereo_decorr(buffer, passes);
    }
    let _ = (buffer, passes);
    false
}

/// `utils::log2buffer()` (the sum of `wp_log2(|sample|)`, or `u32::MAX` when some value's
/// log reaches `limit`), with the SIMD kernel of the current level. Bit-identical to the
/// scalar function for every input and limit.
#[inline]
pub fn log2buffer(samples: &[i32], limit: i32) -> u32 {
    #[cfg(target_arch = "x86_64")]
    match level() {
        Level::Avx2 => return search_x86::log2buffer_avx2(samples, limit),
        Level::Sse41 => return search_x86::log2buffer_sse41(samples, limit),
        _ => {}
    }
    #[cfg(target_arch = "aarch64")]
    if level() == Level::Neon {
        return search_neon::log2buffer(samples, limit);
    }
    crate::utils::log2buffer(samples, limit)
}

/// One kernel run of the batched filter search (`crate::search`): returns false (doing
/// nothing) when no SIMD kernel applies; the caller then runs `search::body_scalar`.
#[inline]
pub fn search_body(lanes: &mut crate::search::Lanes, body: &mut crate::search::Body) -> bool {
    #[cfg(target_arch = "x86_64")]
    match level() {
        Level::Avx2 => return search_x86::search_body_avx2(lanes, body),
        Level::Sse41 => return search_x86::search_body_sse41(lanes, body),
        _ => {}
    }
    #[cfg(target_arch = "aarch64")]
    if level() == Level::Neon {
        return search_neon::search_body(lanes, body);
    }
    let _ = (lanes, body);
    false
}

/// Whether the batched filter search and the fused mono chains have SIMD kernels here (the
/// scalar fallbacks are slower than running the C loops one candidate / pass at a time).
#[inline]
pub fn search_kernels() -> bool {
    level() != Level::Scalar
}

/// The mono passes `passes` (in the C ring layout of a pass starting at `buf[0]`) over `buf`
/// in place, one after the other, as `crate::decorr::decorr_mono_buffer` computes them (the
/// passes' final state is not kept). Returns false (doing nothing) when no SIMD kernel
/// applies.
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
        if level() == Level::Scalar {
            eprintln!("SIMD not available or disabled; nothing to compare");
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
                assert_eq!(level(), Level::Scalar, "a SIMD kernel must apply to every valid list");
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
