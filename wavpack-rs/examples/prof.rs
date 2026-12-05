// Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic).
// SPDX-License-Identifier: BSD-3-Clause

//! Profiling driver: encode (or decode) one wvbench-style case in a loop.
//!
//! cargo run --release -p wavpack-rs --example prof -- <mono|stereo16|stereo|5.1|float|128ch> [enc|dec|stages] [iters] [default|high] [chunk_frames]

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

/// Same "programme-like" material as wvbench.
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

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let case = a.get(1).map(|s| s.as_str()).unwrap_or("mono");
    let what = a.get(2).map(|s| s.as_str()).unwrap_or("enc");
    let iters: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(10);
    let mode = if a.get(4).map(|s| s == "high").unwrap_or(false) { Mode::High } else { Mode::Default };
    // optional: encode in independent chunks of this many frames
    let chunk: usize = a.get(5).and_then(|s| s.parse().ok()).unwrap_or(0);
    let (ch, bits, bytes, float, rate) = match case {
        "mono" => (1, 24, 3, false, 48000),
        "stereo16" => (2, 16, 2, false, 44100),
        "stereo" => (2, 24, 3, false, 48000),
        "5.1" => (6, 24, 3, false, 48000),
        "float" => (2, 32, 4, true, 48000),
        "128ch" => (128, 24, 3, false, 48000),
        _ => panic!("unknown case"),
    };
    let frames = rate as usize * 2;
    let s = material(ch, frames, rate as f64, bits, float);
    #[cfg(feature = "stage-timing")]
    if what == "stages" {
        // first channel (mono) or first pair (stereo) of integer material
        let stereo = ch == 2;
        let take = if stereo { 2 } else { 1 };
        let v: Vec<i32> = s.chunks(ch).flat_map(|f| f[..take].to_vec()).collect();
        print!("{}", wavpack_rs::stage_timing_report(&v, stereo, 24000));
        return;
    }
    let cfg = EncodeConfig::new(ch as u32, bits, bytes, float, rate, mode);
    let enc = wavpack_rs::encode_with(&s, &cfg).unwrap();
    let t = std::time::Instant::now();
    let mut n = 0usize;
    for _ in 0..iters {
        if what == "enc" && chunk > 0 {
            for c in s.chunks(chunk * ch) {
                n += wavpack_rs::encode_with(c, &cfg).unwrap().len();
            }
        } else if what == "enc" {
            n += wavpack_rs::encode_with(&s, &cfg).unwrap().len();
        } else {
            n += wavpack_rs::decode(&enc).unwrap().0.len();
        }
    }
    let mb = (frames * ch * bytes as usize * iters) as f64 / 1e6;
    eprintln!("{case} {what}: {:.1} MB/s ({n})", mb / t.elapsed().as_secs_f64());
}
