// Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic).
// SPDX-License-Identifier: BSD-3-Clause

//! Milestone E: DSD (1-bit) audio, both compression modes, LSB/MSB-first and channel-blocked
//! qmode variants, DSD64/128/256 (and 48k-family rates), mono .. 6 channels.

mod common;
use common::*;
use wavpack_oracle::{oracle_decode, oracle_encode, OPEN_DSD_NATIVE};
use wavpack_rs::{qmode, EncodeConfig, Mode};

#[derive(Clone, Copy, Debug)]
enum DsdSig {
    SigmaDelta,
    Silence6996,
    Constant55,
    Random,
    Bursty,
}

/// 2nd-order sigma-delta modulation of a few tones -> DSD bytes (MSB = first bit).
fn dsd_signal(sig: DsdSig, ch: usize, frames: usize, byte_rate: u32, seed: u64) -> Vec<u8> {
    let mut rng = Rng::new(seed);
    let mut out = vec![0u8; ch * frames];
    let bit_rate = byte_rate as f64 * 8.0;
    for c in 0..ch {
        let (mut i1, mut i2) = (0.0f64, 0.0f64);
        let f = 440.0 * (c as f64 + 1.0);
        for n in 0..frames {
            let b: u8 = match sig {
                DsdSig::Silence6996 => {
                    if n & 1 == 0 {
                        0x69
                    } else {
                        0x96
                    }
                }
                DsdSig::Constant55 => 0x55,
                DsdSig::Random => rng.next_u32() as u8,
                DsdSig::SigmaDelta | DsdSig::Bursty => {
                    let mut byte = 0u8;
                    for k in 0..8 {
                        let t = (n * 8 + k) as f64 / bit_rate;
                        let mut x = 0.5 * (2.0 * std::f64::consts::PI * f * t).sin() + 0.1 * (2.0 * std::f64::consts::PI * 3.3 * f * t).sin();
                        if let DsdSig::Bursty = sig {
                            if (t * 4.0) as u64 % 2 == 1 {
                                x = 0.0;
                            }
                        }
                        let y = if i2 >= 0.0 { 1.0 } else { -1.0 };
                        i1 += x - y;
                        i2 += i1 - y;
                        byte = (byte << 1) | (y > 0.0) as u8;
                    }
                    byte
                }
            };
            out[n * ch + c] = b;
        }
    }
    out
}

fn dsd_cfg(ch: u32, byte_rate: u32, q: u32, high: bool) -> EncodeConfig {
    let mut c = EncodeConfig::new(ch, 8, 1, false, byte_rate, if high { Mode::High } else { Mode::Default });
    c.qmode = q;
    c
}

#[test]
fn dsd_roundtrip_and_interop() {
    let (mut cases, mut identical) = (0usize, 0usize);
    let rates = [352_800u32, 705_600, 1_411_200, 384_000, 768_000];
    for &rate in &rates {
        for ch in [1u32, 2, 3, 6] {
            for sig in [DsdSig::SigmaDelta, DsdSig::Silence6996, DsdSig::Constant55, DsdSig::Random, DsdSig::Bursty] {
                for &frames in &[1usize, 100, 1000, 70_000] {
                    if ch == 6 && frames > 1000 && !matches!(sig, DsdSig::SigmaDelta) {
                        continue;
                    }
                    for q in [qmode::DSD_MSB_FIRST, qmode::DSD_LSB_FIRST | qmode::DSD_IN_BLOCKS] {
                        for high in [false, true] {
                            let bytes = dsd_signal(sig, ch as usize, frames, rate, 3 + frames as u64);
                            let label = format!("rate={rate} ch={ch} {sig:?} n={frames} q={q:#x} high={high}");
                            let rs = wavpack_rs::encode_dsd(&bytes, ch, rate, q, high).unwrap_or_else(|e| panic!("{label}: {e}"));
                            // libwavpack decodes our stream
                            let o = oracle_decode(&rs, None, OPEN_DSD_NATIVE).unwrap_or_else(|e| panic!("{label}: oracle open {e}"));
                            assert_eq!(o.errors, 0, "{label}: oracle errors");
                            let ob: Vec<u8> = o.samples.iter().map(|&v| v as u8).collect();
                            assert_eq!(ob, bytes, "{label}: libwavpack decode differs");
                            assert_eq!(o.sample_rate, rate, "{label}: rate");
                            assert_eq!(o.qmode & 0xff, q as i32, "{label}: qmode");
                            // we decode our stream
                            let (d, info) = wavpack_rs::decode_dsd(&rs).unwrap_or_else(|e| panic!("{label}: decode {e}"));
                            assert_eq!(d, bytes, "{label}: wavpack-rs decode differs");
                            assert_eq!(info.sample_rate, rate, "{label}: info rate");
                            assert!(info.dsd);
                            assert_eq!(info.qmode & 0xff, q, "{label}: info qmode");
                            // libwavpack's encoding: identical bytes, and we decode it
                            let s: Vec<i32> = bytes.iter().map(|&b| b as i32).collect();
                            let (c, _) = oracle_encode(&s, &dsd_cfg(ch, rate, q, high)).unwrap();
                            let (dc, _) = wavpack_rs::decode_dsd(&c).unwrap_or_else(|e| panic!("{label}: decode C stream {e}"));
                            assert_eq!(dc, bytes, "{label}: decode of libwavpack stream differs");
                            cases += 1;
                            if c == rs {
                                identical += 1;
                            } else {
                                panic!("{label}: not byte-identical (rs={} c={})", rs.len(), c.len());
                            }
                        }
                    }
                }
            }
        }
    }
    eprintln!("dsd_roundtrip_and_interop: {cases} cases lossless both ways; byte-identical {identical}/{cases}");
}
