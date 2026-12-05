// Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic).
// SPDX-License-Identifier: BSD-3-Clause

//! Multi-core scaling of `encode_blocks_par` / `decode_blocks_par`.
//!
//! cargo run --release -p wavpack-rs --example par -- [chunk_seconds] [total_seconds]
//!
//! The wvbench material (2 channels 24/48k and 128 channels 24/48k) is cut into independent
//! chunks of `chunk_seconds` (default 1; 0.25 s for 128 channels) and encoded/decoded with 1, 2,
//! 4 and 6 threads.

use wavpack_rs::{decode_blocks_par, encode_blocks_par, EncodeConfig, Mode};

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

fn material(ch: usize, frames: usize, rate: f64, bits: u32) -> Vec<i32> {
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
            out[f * ch + c] = (x.clamp(-1.0, 1.0) * full).round() as i32;
        }
    }
    out
}

fn best<F: FnMut()>(n: usize, mut f: F) -> f64 {
    (0..n)
        .map(|_| {
            let t = std::time::Instant::now();
            f();
            t.elapsed().as_secs_f64()
        })
        .fold(f64::MAX, f64::min)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let chunk_s: f64 = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(1.0);
    let total_s: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(24);
    // (128 channels: 3 s cut into 0.25 s chunks, so that there is work for every thread)
    for (name, ch, secs, chunk_s) in [("stereo 24/48", 2usize, total_s, chunk_s), ("128ch 24/48", 128, 3, 0.25)] {
        let rate = 48000usize;
        let s = material(ch, rate * secs, rate as f64, 24);
        let chunk = ((rate as f64 * chunk_s) as usize).max(1) * ch;
        let chunks: Vec<&[i32]> = s.chunks(chunk).collect();
        let cfg = EncodeConfig::new(ch as u32, 24, 3, false, rate as u32, Mode::Default);
        let mb = (s.len() * 3) as f64 / 1e6;
        let enc: Vec<Vec<u8>> = encode_blocks_par(&chunks, &cfg, 1).into_iter().map(|r| r.unwrap()).collect();
        let streams: Vec<&[u8]> = enc.iter().map(|v| v.as_slice()).collect();
        println!("{name}: {} chunks of {chunk_s} s", chunks.len());
        let mut base = (0.0, 0.0);
        for threads in [1, 2, 4, 6] {
            let te = best(3, || {
                let r = encode_blocks_par(&chunks, &cfg, threads);
                assert!(r.iter().zip(&enc).all(|(x, y)| x.as_ref().unwrap() == y));
            });
            let td = best(3, || {
                let r = decode_blocks_par(&streams, threads);
                assert_eq!(r.len(), streams.len());
            });
            let (e, d) = (mb / te, mb / td);
            if threads == 1 {
                base = (e, d);
            }
            println!(
                "  {threads} thread(s): encode {e:7.1} MB/s (x{:.2})   decode {d:7.1} MB/s (x{:.2})",
                e / base.0,
                d / base.1
            );
        }
    }
}
