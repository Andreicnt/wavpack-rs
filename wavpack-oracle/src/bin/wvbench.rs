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
//! `WVBENCH_WARMUP_MS=<ms>`: busy work before the first timed case (default 500), so the
//! first row is not measured during a clock ramp or on a little core.
//!
//! `WVBENCH_CASES=<list>`: comma-separated substrings; only material whose name contains
//! one of them is run (e.g. `mono,5.1`).
//!
//! `wvbench --kernels [secs]` (default 2): wavpack-rs only, once per kernel choice, so that
//! the owner of a CPU can see in one run which SIMD kernel family pays off there. Each
//! choice runs in a child process with the environment variables that select it (see the
//! wavpack-rs README, *Kernel selection*); modes default to `default,high,x4`. On CPUs with
//! big and little cores, pin the run to one core type (`taskset -c N` on Linux), since the
//! children are separate processes.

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

/// The bench material: (name, channels, bits, bytes per sample, float, rate).
const CASES: [(&str, usize, u32, u32, bool, u32); 7] = [
    ("mono 24-bit 48k", 1, 24, 3, false, 48000),
    ("stereo 16-bit 44.1k", 2, 16, 2, false, 44100),
    ("stereo 24-bit 48k", 2, 24, 3, false, 48000),
    ("5.1 24-bit 48k", 6, 24, 3, false, 48000),
    ("stereo float32 48k", 2, 32, 4, true, 48000),
    ("stereo 24-bit 192k", 2, 24, 3, false, 192000),
    ("128ch 24-bit 48k (ADM)", 128, 24, 3, false, 48000),
];

/// The kernel choices of `--kernels`: (column label, environment).
const CHOICES: [(&str, &[(&str, &str)]); 7] = [
    ("auto", &[]),
    ("scalar", &[("WAVPACK_RS_NO_SIMD", "1")]),
    ("stereo=0", &[("WAVPACK_RS_SIMD_STEREO", "0")]),
    ("search=0", &[("WAVPACK_RS_SIMD_SEARCH", "0")]),
    ("mono=1", &[("WAVPACK_RS_SIMD_MONO", "1")]),
    ("mono=fused", &[("WAVPACK_RS_SIMD_MONO", "fused")]),
    ("mono=0", &[("WAVPACK_RS_SIMD_MONO", "0")]),
];
/// Columns of the decode table (only the stereo family is used by the decoder).
const DECODE_CHOICES: [&str; 3] = ["auto", "scalar", "stereo=0"];

/// About half a second of busy work before the first timed case, so that the first row is
/// not measured while the clock ramps up, or on a little core before the scheduler moves
/// the process to a big one (`WVBENCH_WARMUP_MS`, default 500; 0 = none).
fn warm_up() {
    let ms: u64 = std::env::var("WVBENCH_WARMUP_MS").ok().and_then(|s| s.parse().ok()).unwrap_or(500);
    let t = Instant::now();
    let s = material(1, 4800, 48000.0, 24, false);
    let cfg = EncodeConfig::new(1, 24, 3, false, 48000, Mode::Default);
    while t.elapsed().as_millis() < ms as u128 {
        std::hint::black_box(wavpack_rs::encode_with(&s, &cfg).unwrap());
    }
}

fn selected(name: &str, only: &[String]) -> bool {
    only.is_empty() || only.iter().any(|o| name.contains(o.as_str()))
}

/// `--kernels`: one child process per kernel choice, then the tables.
fn kernels(secs: usize) {
    let exe = std::env::current_exe().expect("own path");
    let modes = std::env::var("WVBENCH_MODES").unwrap_or_else(|_| "default,high,x4".into());
    // rows: (material, mode) -> per choice (enc, dec)
    let mut rows: Vec<(String, String, Vec<(f64, f64)>)> = Vec::new();
    let mut reports = Vec::new();
    for (k, (label, env)) in CHOICES.iter().enumerate() {
        let mut cmd = std::process::Command::new(&exe);
        cmd.arg("--kernel-child").arg(secs.to_string()).env("WVBENCH_MODES", &modes);
        for (name, _) in std::env::vars() {
            if name.starts_with("WAVPACK_RS_") {
                cmd.env_remove(name);
            }
        }
        for (name, value) in env.iter() {
            cmd.env(name, value);
        }
        eprintln!("running {label} ...");
        let out = cmd.output().expect("run the child");
        assert!(out.status.success(), "{label}: {}", String::from_utf8_lossy(&out.stderr));
        for line in String::from_utf8_lossy(&out.stdout).lines() {
            let f: Vec<&str> = line.split('\t').collect();
            match f.as_slice() {
                ["kernels", r] => reports.push(format!("{label:<11} {r}")),
                [name, mode, enc, dec] => {
                    let v = (enc.parse().unwrap_or(f64::NAN), dec.parse().unwrap_or(f64::NAN));
                    if k == 0 {
                        rows.push((name.to_string(), mode.to_string(), vec![v]));
                    } else if let Some(r) = rows.iter_mut().find(|r| r.0 == *name && r.1 == *mode) {
                        r.2.push(v);
                    }
                }
                _ => {}
            }
        }
    }
    println!("kernel choices (wavpack-rs {}, {} s of material per case; MB/s of PCM, single thread, best of 3)", env!("CARGO_PKG_VERSION"), secs);
    for r in &reports {
        println!("  {r}");
    }
    let table = |title: &str, cols: &[&str], dec: bool| {
        println!("\n{title}");
        print!("{:<26} {:<10}", "material", "mode");
        for c in cols {
            print!(" {c:>10}");
        }
        println!();
        for (name, mode, v) in &rows {
            print!("{name:<26} {mode:<10}");
            for c in cols {
                let i = CHOICES.iter().position(|x| x.0 == *c).expect("known choice");
                let x = v.get(i).map_or(f64::NAN, |p| if dec { p.1 } else { p.0 });
                print!(" {x:>10.1}");
            }
            println!();
        }
    };
    let all: Vec<&str> = CHOICES.iter().map(|c| c.0).collect();
    table("encode", &all, false);
    table("decode", &DECODE_CHOICES, true);
}

/// The child of `--kernels`: wavpack-rs only, tab-separated rows.
fn kernel_child(secs: usize) {
    let modes: Vec<(String, Mode, u32)> =
        std::env::var("WVBENCH_MODES").unwrap_or_else(|_| "default,high".into()).split(',').map(parse_mode).collect();
    let only: Vec<String> = std::env::var("WVBENCH_CASES").map(|s| s.split(',').map(String::from).collect()).unwrap_or_default();
    println!("kernels\t{}", wavpack_rs::kernel_report());
    warm_up();
    for (name, ch, bits, bytes, float, rate) in CASES {
        if !selected(name, &only) {
            continue;
        }
        let frames = if ch > 8 { rate as usize * 2 } else { rate as usize * secs };
        let s = material(ch, frames, rate as f64, bits, float);
        let pcm_mb = (frames * ch * bytes as usize) as f64 / 1e6;
        for (label, mode, extra) in &modes {
            let mut cfg = EncodeConfig::new(ch as u32, bits, bytes, float, rate, *mode);
            cfg.extra = *extra;
            let cfg = wavpack_oracle::for_oracle(&cfg);
            let mut out = Vec::new();
            let (t_enc, _) = best_of(3, || {
                out = wavpack_rs::encode_with(&s, &cfg).unwrap();
                out.len()
            });
            let (t_dec, _) = best_of(3, || wavpack_rs::decode(&out).unwrap().0.len());
            println!("{name}\t{label}\t{:.1}\t{:.1}", pcm_mb / t_enc, pcm_mb / t_dec);
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("--kernels") => return kernels(args.get(2).and_then(|s| s.parse().ok()).unwrap_or(2)),
        Some("--kernel-child") => return kernel_child(args.get(2).and_then(|s| s.parse().ok()).unwrap_or(2)),
        _ => {}
    }
    let modes: Vec<(String, Mode, u32)> =
        std::env::var("WVBENCH_MODES").unwrap_or_else(|_| "default,high".into()).split(',').map(parse_mode).collect();
    let only: Vec<String> = std::env::var("WVBENCH_CASES").map(|s| s.split(',').map(String::from).collect()).unwrap_or_default();
    let secs: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(20);
    let chunk: usize = std::env::var("WVBENCH_CHUNK").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    warm_up();
    println!("{:<26} {:<10} {:>10} {:>10} {:>10} {:>10} {:>8} {:>9}", "material", "mode", "enc rs", "enc C", "dec rs", "dec C", "ratio", "identical");
    for (name, ch, bits, bytes, float, rate) in CASES {
        if !selected(name, &only) {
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
