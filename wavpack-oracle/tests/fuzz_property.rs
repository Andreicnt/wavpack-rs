// Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic).
// SPDX-License-Identifier: BSD-3-Clause

//! Property / fuzz-style tests with a deterministic seeded PRNG (std only).
//!
//! 1. Random encoder configurations and random signals: wavpack-rs output must be lossless
//!    through both decoders and byte-identical to libwavpack (with `log2_portable` set to
//!    match the linked build, see `wavpack_oracle::for_oracle`). The stream of the *other*
//!    `log2buffer()` version must decode losslessly too, and may differ from libwavpack's
//!    only from a block with at most 4 significant bits on: those differences are counted
//!    as benign.
//! 2. Corrupted streams (bit flips, byte overwrites, truncation, splices, with and without
//!    re-computed block checksums): wavpack-rs must never panic; whenever it returns Ok, the
//!    result must equal libwavpack's error-free decode.

mod common;
use common::*;
use wavpack_oracle::{first_block_difference, for_oracle, lib_build, oracle_decode, oracle_encode};
use wavpack_rs::{EncodeConfig, Mode};

fn iterations(default: usize) -> usize {
    std::env::var("WV_FUZZ_ITERS").ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn random_signal(rng: &mut Rng, fmt: Fmt, ch: u32, frames: usize) -> Vec<i32> {
    let nch = ch as usize;
    let mut out = vec![0i32; frames * nch];
    // piecewise segments of different character
    let mut f = 0;
    while f < frames {
        let seg = (1 + rng.below(4000) as usize).min(frames - f);
        let kind = rng.below(9);
        let amp = rng.unit().powi(3);
        for c in 0..nch {
            let mut walk = rng.sym() * amp;
            let freq = rng.unit() * 0.3;
            for k in 0..seg {
                let x = match kind {
                    0 => 0.0,
                    1 => rng.sym() * amp,
                    2 => (freq * (f + k) as f64).sin() * amp,
                    3 => {
                        walk = (walk + rng.sym() * 0.01 * amp).clamp(-1.0, 1.0);
                        walk
                    }
                    4 => {
                        if (f + k) & 1 == 0 {
                            1.0
                        } else {
                            -1.0
                        }
                    }
                    5 => amp,
                    _ => (rng.gauss() * amp * 0.3).clamp(-1.0, 1.0),
                };
                let mut v = fmt.from_unit(x);
                if kind == 8 {
                    v = if fmt.float {
                        if rng.below(2) == 0 {
                            FLOAT_SPECIALS[rng.below(16) as usize] as i32
                        } else {
                            rng.next_u32() as i32
                        }
                    } else {
                        let r = rng.next_u64() as i64;
                        fmt.quantize(fmt.min() + r.rem_euclid(fmt.max() - fmt.min() + 1))
                    };
                }
                out[(f + k) * nch + c] = v;
            }
        }
        f += seg;
    }
    out
}

fn random_config(rng: &mut Rng) -> (EncodeConfig, Fmt) {
    let fmt = match rng.below(9) {
        0 => Fmt::int(8, 1),
        1 => Fmt::int(16, 2),
        2 => Fmt::int(24, 3),
        3 => Fmt::int(32, 4),
        4 => Fmt::f32(),
        5 => Fmt::int(1 + rng.below(16) as u32, 2),
        6 => Fmt::int(1 + rng.below(24) as u32, 3),
        7 => Fmt::int(1 + rng.below(32) as u32, 4),
        _ => Fmt::int(1 + rng.below(8) as u32, 1),
    };
    let ch = match rng.below(10) {
        0..=3 => 1 + rng.below(2) as u32,
        4..=7 => 1 + rng.below(12) as u32,
        8 => 16 + rng.below(20) as u32,
        _ => [64u32, 128][rng.below(2) as usize],
    };
    let rate = [44100u32, 48000, 96000, 192000, 22050, 11025, 32000, 7999, 100_000][rng.below(9) as usize];
    let mode = [Mode::Fast, Mode::Default, Mode::High, Mode::VeryHigh][rng.below(4) as usize];
    let mut cfg = EncodeConfig::new(ch, fmt.bits, fmt.bytes, fmt.float, rate, mode);
    if rng.below(4) == 0 {
        cfg.extra = 1 + rng.below(6) as u32;
    }
    if rng.below(4) == 0 {
        cfg.block_samples = Some(16 + rng.below(20000) as u32);
    }
    if rng.below(5) == 0 {
        cfg.joint_stereo = Some(rng.below(2) == 0);
    }
    if rng.below(3) == 0 {
        let mut m = rng.next_u32() & 0x3ffff;
        while m.count_ones() > ch {
            m &= m - 1;
        }
        cfg.channel_mask = Some(m);
    }
    cfg.pair_undef_chans = rng.below(3) == 0;
    cfg.optimize_32bit = rng.below(3) == 0;
    cfg.compatible_write = rng.below(6) == 0;
    (cfg, fmt)
}

#[test]
fn property_random_configs() {
    let iters = iterations(600);
    let mut rng = Rng::new(0xC0FFEE);
    let mut total_bytes = 0usize;
    let mut benign = 0usize;
    for it in 0..iters {
        let (cfg, fmt) = random_config(&mut rng);
        let cfg = for_oracle(&cfg);
        let max_frames = if cfg.channels > 16 { 3000 } else { 60000 };
        let frames = match rng.below(5) {
            0 => 1 + rng.below(8) as usize,
            _ => 1 + rng.below(max_frames) as usize,
        };
        let frames = if cfg.extra >= 4 { frames.min(8000) } else { frames };
        let s = random_signal(&mut rng, fmt, cfg.channels, frames);
        let label = format!("iter {it}: {:?} {} frames={frames}", cfg, fmt.name());
        let rs = wavpack_rs::encode_with(&s, &cfg).unwrap_or_else(|e| panic!("{label}: encode: {e}"));
        let o = oracle_decode(&rs, None, 0).unwrap_or_else(|e| panic!("{label}: oracle open: {e}"));
        assert_eq!(o.errors, 0, "{label}: oracle errors");
        assert!(first_mismatch(&o.samples, &s).is_none(), "{label}: oracle decode differs");
        let (d, _) = wavpack_rs::decode(&rs).unwrap_or_else(|e| panic!("{label}: decode: {e}"));
        assert!(first_mismatch(&d, &s).is_none(), "{label}: rs decode differs");
        let (c, _) = oracle_encode(&s, &cfg).unwrap();
        if rs != c {
            if let Ok(dir) = std::env::var("WV_DUMP_DIR") {
                std::fs::write(format!("{dir}/rs.wv"), &rs).unwrap();
                std::fs::write(format!("{dir}/c.wv"), &c).unwrap();
            }
        }
        assert!(rs == c, "{label}: not byte-identical to libwavpack (rs={} c={})", rs.len(), c.len());
        total_bytes += rs.len();

        // the other log2buffer() version: lossless, and different only from a block of
        // at most 4 significant bits on
        let mut other_cfg = cfg.clone();
        other_cfg.log2_portable = !cfg.log2_portable;
        let other = wavpack_rs::encode_with(&s, &other_cfg).unwrap_or_else(|e| panic!("{label}: encode (other log2buffer): {e}"));
        if let Some(d) = first_block_difference(&other, &c) {
            let bits = d.max_significant_bits();
            assert!(bits.is_some_and(|b| b <= 4), "{label}: other log2buffer() version differs from libwavpack in block {} ({:?} significant bits)", d.block, bits);
            let o = oracle_decode(&other, None, 0).unwrap_or_else(|e| panic!("{label}: other: oracle open: {e}"));
            assert!(o.errors == 0 && first_mismatch(&o.samples, &s).is_none(), "{label}: other: oracle decode differs");
            let (d, _) = wavpack_rs::decode(&other).unwrap_or_else(|e| panic!("{label}: other: decode: {e}"));
            assert!(first_mismatch(&d, &s).is_none(), "{label}: other: rs decode differs");
            benign += 1;
        }
    }
    eprintln!(
        "property_random_configs: {iters} random configs lossless + byte-identical to libwavpack ({}; {total_bytes} bytes); \
         {benign} benign differences of the other log2buffer() version (first differing block <= 4 significant bits, lossless)",
        lib_build().describe()
    );
}

/// Recompute the WavPack 5 block checksum of every block (so corruption reaches the decoder).
fn fix_checksums(s: &mut [u8]) {
    let mut pos = 0;
    while pos + 32 <= s.len() {
        let ck = u32::from_le_bytes(s[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let end = pos + ck + 8;
        if end > s.len() || ck < 24 {
            return;
        }
        let mut p = pos + 32;
        while p + 2 <= end {
            let id = s[p];
            let mut len = (s[p + 1] as usize) << 1;
            let mut h = 2;
            if id & 0x80 != 0 {
                if p + 4 > end {
                    break;
                }
                len += ((s[p + 2] as usize) << 9) + ((s[p + 3] as usize) << 17);
                h = 4;
            }
            if id & 0x3f == 0x2f && p + h + len == end && (len == 2 || len == 4) {
                let words = &s[pos..p];
                let mut csum: u32 = 0xffff_ffff;
                for w in words.chunks_exact(2) {
                    csum = csum.wrapping_mul(3).wrapping_add(u16::from_le_bytes([w[0], w[1]]) as u32);
                }
                if len == 4 {
                    s[p + h..p + h + 4].copy_from_slice(&csum.to_le_bytes());
                } else {
                    csum ^= csum >> 16;
                    s[p + h] = csum as u8;
                    s[p + h + 1] = (csum >> 8) as u8;
                }
            }
            p += h + len;
        }
        pos = end;
    }
}

#[test]
fn fuzz_corrupted_streams() {
    let iters = iterations(4000);
    let mut rng = Rng::new(0xBADC0DE);
    let mut base_streams = Vec::new();
    for k in 0..24 {
        let (mut cfg, fmt) = random_config(&mut rng);
        cfg.channels = cfg.channels.min(8);
        cfg.channel_mask = None;
        let frames = 1 + rng.below(5000) as usize;
        let s = random_signal(&mut rng, fmt, cfg.channels, frames);
        if k % 4 == 1 && !cfg.float {
            cfg.hybrid = Some(wavpack_rs::HybridConfig { bitrate: 3.0, kbps: false, create_wvc: false, optimize_wvc: false, shaping: None, calc_noise: false });
        }
        let mut st = wavpack_rs::encode_with(&s, &cfg).unwrap();
        if k % 3 == 0 {
            // also libwavpack-produced streams with a RIFF header
            let mut c2 = cfg.clone();
            c2.wrapper_header = Some(b"RIFF\x00\x00\x00\x00WAVEfmt ".to_vec());
            st = oracle_encode(&s, &c2).unwrap().0;
        }
        base_streams.push(st);
    }
    let (mut ok, mut err, mut agree) = (0usize, 0usize, 0usize);
    for _ in 0..iters {
        let mut s = base_streams[rng.below(base_streams.len() as u64) as usize].clone();
        let nmut = 1 + rng.below(4);
        for _ in 0..nmut {
            if s.is_empty() {
                break;
            }
            match rng.below(6) {
                0 | 1 => {
                    let i = rng.below(s.len() as u64) as usize;
                    s[i] ^= 1 << rng.below(8);
                }
                2 => {
                    let i = rng.below(s.len() as u64) as usize;
                    s[i] = rng.next_u32() as u8;
                }
                3 => {
                    let n = rng.below(s.len() as u64 + 1) as usize;
                    s.truncate(n);
                }
                4 => {
                    // overwrite a header field with random data (keeps "wvpk")
                    if s.len() >= 32 {
                        let i = 8 + rng.below(24) as usize;
                        s[i] = rng.next_u32() as u8;
                    }
                }
                _ => {
                    // duplicate / splice a random range
                    if s.len() > 4 {
                        let a = rng.below(s.len() as u64) as usize;
                        let b = (a + rng.below(64) as usize).min(s.len());
                        let piece = s[a..b].to_vec();
                        let at = rng.below(s.len() as u64) as usize;
                        s.splice(at..at, piece);
                    }
                }
            }
        }
        if rng.below(2) == 0 {
            fix_checksums(&mut s);
        }
        match std::panic::catch_unwind(|| wavpack_rs::decode_hybrid(&s, None)) {
            Err(_) => panic!("wavpack-rs panicked on corrupted input"),
            Ok(Err(_)) => err += 1,
            Ok(Ok((d, _))) => {
                ok += 1;
                // anything we accept must be accepted identically and error-free by libwavpack
                if let Ok(o) = oracle_decode(&s, None, 0) {
                    if o.errors == 0 && o.samples == d {
                        agree += 1;
                    } else {
                        panic!("wavpack-rs accepted a stream libwavpack flags (errors={}, same={})", o.errors, o.samples == d);
                    }
                } else {
                    panic!("wavpack-rs accepted a stream libwavpack cannot open");
                }
            }
        }
    }
    eprintln!("fuzz_corrupted_streams: {iters} corrupted inputs, no panic; rejected {err}, accepted {ok} (all {agree} identical to libwavpack)");
}
