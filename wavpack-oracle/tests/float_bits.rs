// Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic).
// SPDX-License-Identifier: BSD-3-Clause

//! IEEE float32 bit-pattern coverage: every exponent with edge/random mantissas and both
//! signs (incl. +/-0, denormals, +/-inf, quiet/signalling NaNs with payloads), mixed into
//! blocks of very different magnitude, plus a strided sweep over the whole 2^32 space.
//! Every pattern must come back bit-exact through wavpack-rs and libwavpack.

mod common;
use common::*;
use wavpack_oracle::{oracle_decode, oracle_encode};
use wavpack_rs::{EncodeConfig, Mode};

fn roundtrip(vals: &[u32], ch: u32, mode: Mode, label: &str) {
    let s: Vec<i32> = vals.iter().map(|&v| v as i32).collect();
    let mut cfg = EncodeConfig::new(ch, 32, 4, true, 48000, mode);
    cfg.block_samples = None;
    cfg.log2_portable = wavpack_oracle::log2_portable();
    let rs = wavpack_rs::encode_with(&s, &cfg).unwrap();
    let (d, _) = wavpack_rs::decode(&rs).unwrap();
    assert!(first_mismatch(&d, &s).is_none(), "{label}: wavpack-rs float roundtrip not bit-exact");
    let o = oracle_decode(&rs, None, 0).unwrap();
    assert_eq!(o.errors, 0, "{label}");
    assert!(first_mismatch(&o.samples, &s).is_none(), "{label}: libwavpack decode not bit-exact");
    let (c, _) = oracle_encode(&s, &cfg).unwrap();
    assert!(c == rs, "{label}: not byte-identical to libwavpack");
}

#[test]
fn float_every_exponent_and_edges() {
    let mut rng = Rng::new(99);
    let mut all = Vec::new();
    for exp in 0u32..=255 {
        for &m in &[0u32, 1, 2, 0x7fffff, 0x400000, 0x3fffff, 0x000100] {
            for sign in [0u32, 1] {
                all.push((sign << 31) | (exp << 23) | m);
            }
        }
        for _ in 0..8 {
            all.push((rng.next_u32() & 0x8000_0000) | (exp << 23) | (rng.next_u32() & 0x7fffff));
        }
    }
    // blocks: everything shuffled together, then grouped by exponent ranges (different max_exp)
    let mut shuffled = all.clone();
    for i in (1..shuffled.len()).rev() {
        let j = rng.below(i as u64 + 1) as usize;
        shuffled.swap(i, j);
    }
    roundtrip(&shuffled, 1, Mode::Default, "all-exponents mono");
    if shuffled.len() % 2 == 1 {
        shuffled.pop();
    }
    roundtrip(&shuffled, 2, Mode::High, "all-exponents stereo");
    for lo in (0u32..256).step_by(16) {
        let part: Vec<u32> = all.iter().copied().filter(|v| ((v >> 23) & 0xff) >= lo && ((v >> 23) & 0xff) < lo + 24).collect();
        roundtrip(&part, 1, Mode::Default, &format!("exp {lo}..{}", lo + 24));
    }
    // only specials
    let mut sp = Vec::new();
    for _ in 0..200 {
        sp.extend_from_slice(&FLOAT_SPECIALS);
    }
    roundtrip(&sp, 2, Mode::Default, "specials only");
    // denormals only / zeros of both signs only / NaN payload only
    let den: Vec<u32> = (0..10000).map(|_| rng.next_u32() & 0x807f_ffff).collect();
    roundtrip(&den, 1, Mode::Default, "denormals");
    let z: Vec<u32> = (0..10000).map(|_| rng.next_u32() & 0x8000_0000).collect();
    roundtrip(&z, 1, Mode::Default, "+/-0");
    let nans: Vec<u32> = (0..10000).map(|_| 0x7f80_0000 | (rng.next_u32() & 0x807f_ffff) | 1).collect();
    roundtrip(&nans, 1, Mode::Default, "NaN payloads");
    // normal audio with sparse specials (the realistic bad case)
    let mut mix: Vec<u32> = (0..48000).map(|i| ((i as f32 * 0.01).sin() * 0.5).to_bits()).collect();
    for k in (0..mix.len()).step_by(997) {
        mix[k] = FLOAT_SPECIALS[(k / 997) % 16];
    }
    roundtrip(&mix, 1, Mode::High, "audio+specials");
    eprintln!("float_every_exponent_and_edges: {} patterns, all bit-exact", all.len());
}

#[test]
fn float_strided_sweep_of_all_patterns() {
    // 2^32 / 4093 ~ 1.05M patterns, in 1 s stereo blocks; stride is odd so it hits all
    // exponents, signs and mantissa residues.
    let stride: u64 = std::env::var("WV_FLOAT_STRIDE").ok().and_then(|v| v.parse().ok()).unwrap_or(4093);
    let mut v = Vec::new();
    let mut x: u64 = 0;
    while x < (1u64 << 32) {
        v.push(x as u32);
        x += stride;
    }
    let total = v.len();
    for chunk in v.chunks(96000) {
        let mut c = chunk.to_vec();
        if c.len() % 2 == 1 {
            c.push(0);
        }
        roundtrip(&c, 2, Mode::Default, "sweep");
    }
    eprintln!("float_strided_sweep_of_all_patterns: {total} patterns (stride {stride}), all bit-exact");
}
