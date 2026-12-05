// Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic).
// SPDX-License-Identifier: BSD-3-Clause

//! Single-core throughput: wavpack-rs vs libwavpack (C, via the test-only oracle).
//!
//! cargo run --release -p wavpack-oracle --bin wvbench
//!
//! Throughput is reported in MB/s of PCM (bytes_per_sample * channels * frames).
//!
//! `WVBENCH_CHUNK=<frames>`: encode the material as independent streams of that many frames
//! (both codecs, same chunks), as a store that keeps short segments would.
//!
//! `WVBENCH_MODES=<list>`: comma-separated modes to run (default `default,high`), each
//! `fast`, `default`, `high` or `vhigh`, optionally with an extra level: `default-x4`,
//! `high-x6`, or just `x4` (= `default-x4`).
//!
//! `WVBENCH_CASES=<list>`: comma-separated substrings; only material whose name contains
//! one of them is run (e.g. `mono,5.1`).

use std::time::Instant;
use wavpack_oracle::{oracle_decode, oracle_encode};
use wavpack_rs::{EncodeConfig, Mode};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn gauss(&mut self) -> f64 {
        let u1 = ((self.next() >> 11) as f64 / (1u64 << 53) as f64).max(1e-300);
        let u2 = (self.next() >> 11) as f64 / (1u64 << 53) as f64;
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

/// "Programme-like" material: voiced harmonics + filtered noise, with pauses.
fn material(ch: usize, frames: usize, rate: f64, bits: u32, float: bool) -> Vec<i32> {
    let mut r = Rng(42);
    let mut out = vec![0i32; ch * frames];
    let full = ((1i64 << (bits - 1)) - 1) as f64;
    for c in 0..ch {
        let mut lp = 0.0;
        let f0 = 110.0 + 30.0 * c as f64;
        for f in 0..frames {
            let t = f as f64 / rate;
            lp = lp * 0.95 + r.gauss() * 0.05;
            let env = if (t * 0.7 + c as f64 * 0.13).fract() < 0.15 { 0.02 } else { 1.0 };
            let x = (0.25 * (2.0 * std::f64::consts::PI * f0 * t).sin()
                + 0.1 * (2.0 * std::f64::consts::PI * 3.0 * f0 * t).sin()
                + 0.5 * lp)
                * env;
            let x = x.clamp(-1.0, 1.0);
            out[f * ch + c] = if float { (x as f32).to_bits() as i32 } else { (x * full).round() as i32 };
        }
    }
    out
}

fn best_of<F: FnMut() -> usize>(n: usize, mut f: F) -> (f64, usize) {
    let mut best = f64::MAX;
    let mut size = 0;
    for _ in 0..n {
        let t = Instant::now();
        size = f();
        best = best.min(t.elapsed().as_secs_f64());
    }
    (best, size)
}

/// One `WVBENCH_MODES` entry: (label, mode, extra level).
fn parse_mode(m: &str) -> (String, Mode, u32) {
    let (base, extra) = match m.split_once("-x") {
        Some((b, x)) => (b, x.parse().expect("extra level 0..=6")),
        None if m.starts_with('x') => ("default", m[1..].parse().expect("extra level 0..=6")),
        None => (m, 0),
    };
    let mode = match base {
        "fast" => Mode::Fast,
        "default" => Mode::Default,
        "high" => Mode::High,
        "vhigh" => Mode::VeryHigh,
        _ => panic!("unknown mode {m}"),
    };
    let label = if extra > 0 { format!("{base}-x{extra}") } else { base.to_string() };
    (label, mode, extra)
}

fn main() {
    let modes: Vec<(String, Mode, u32)> =
        std::env::var("WVBENCH_MODES").unwrap_or_else(|_| "default,high".into()).split(',').map(parse_mode).collect();
    let only: Vec<String> = std::env::var("WVBENCH_CASES").map(|s| s.split(',').map(String::from).collect()).unwrap_or_default();
    let secs: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(20);
    let chunk: usize = std::env::var("WVBENCH_CHUNK").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    let cases: [(&str, usize, u32, u32, bool, u32); 7] = [
        ("mono 24-bit 48k", 1, 24, 3, false, 48000),
        ("stereo 16-bit 44.1k", 2, 16, 2, false, 44100),
        ("stereo 24-bit 48k", 2, 24, 3, false, 48000),
        ("5.1 24-bit 48k", 6, 24, 3, false, 48000),
        ("stereo float32 48k", 2, 32, 4, true, 48000),
        ("stereo 24-bit 192k", 2, 24, 3, false, 192000),
        ("128ch 24-bit 48k (ADM)", 128, 24, 3, false, 48000),
    ];
    println!("{:<26} {:<10} {:>10} {:>10} {:>10} {:>10} {:>8} {:>9}", "material", "mode", "enc rs", "enc C", "dec rs", "dec C", "ratio", "identical");
    for (name, ch, bits, bytes, float, rate) in cases {
        if !only.is_empty() && !only.iter().any(|o| name.contains(o.as_str())) {
            continue;
        }
        let frames = if ch > 8 { rate as usize * 2 } else { rate as usize * secs };
        let s = material(ch, frames, rate as f64, bits, float);
        let pcm_mb = (frames * ch * bytes as usize) as f64 / 1e6;
        for (label, mode, extra) in &modes {
            let mode = *mode;
            // (log2_portable only matters for blocks of <= 4 significant bits and does not
            // change the speed; it keeps the "identical" column meaningful on any build)
            let mut cfg = EncodeConfig::new(ch as u32, bits, bytes, float, rate, mode);
            cfg.extra = *extra;
            let cfg = wavpack_oracle::for_oracle(&cfg);
            let mut rs_out = Vec::new();
            let mut c_out = Vec::new();
            let (t_enc_rs, size, t_enc_c);
            if chunk > 0 {
                let mut rs_chunks = Vec::new();
                (t_enc_rs, size) = best_of(3, || {
                    rs_chunks = s.chunks(chunk * ch).map(|c| wavpack_rs::encode_with(c, &cfg).unwrap()).collect::<Vec<_>>();
                    rs_chunks.iter().map(|c| c.len()).sum()
                });
                let mut c_chunks = Vec::new();
                (t_enc_c, _) = best_of(3, || {
                    c_chunks = s.chunks(chunk * ch).map(|c| oracle_encode(c, &cfg).unwrap().0).collect::<Vec<_>>();
                    0
                });
                // (decode timing below uses the first chunk only; report encode only)
                rs_out = rs_chunks.concat();
                c_out = c_chunks.concat();
            } else {
                (t_enc_rs, size) = best_of(3, || {
                    rs_out = wavpack_rs::encode_with(&s, &cfg).unwrap();
                    rs_out.len()
                });
                (t_enc_c, _) = best_of(3, || {
                    c_out = oracle_encode(&s, &cfg).unwrap().0;
                    c_out.len()
                });
            }
            let (t_dec_rs, t_dec_c) = if chunk > 0 {
                (f64::NAN, f64::NAN)
            } else {
                (
                    best_of(3, || wavpack_rs::decode(&rs_out).unwrap().0.len()).0,
                    best_of(3, || oracle_decode(&rs_out, None, 0).unwrap().samples.len()).0,
                )
            };
            println!(
                "{:<26} {:<10} {:>9.1}  {:>9.1}  {:>9.1}  {:>9.1}  {:>7.3} {:>9}",
                name,
                label,
                pcm_mb / t_enc_rs,
                pcm_mb / t_enc_c,
                pcm_mb / t_dec_rs,
                pcm_mb / t_dec_c,
                size as f64 / (pcm_mb * 1e6),
                rs_out == c_out
            );
        }
    }
    println!("(MB/s of PCM, single thread, best of 3; C numbers include an in-memory reader/writer shim)");
}
