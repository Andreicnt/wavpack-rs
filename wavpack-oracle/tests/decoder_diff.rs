// Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic).
// SPDX-License-Identifier: BSD-3-Clause

//! Milestone A: streams produced by libwavpack decode with wavpack-rs to exactly the same
//! samples (and stream parameters) as libwavpack's own decoder.

mod common;
use common::*;
use wavpack_oracle::{oracle_decode, oracle_encode};
use wavpack_rs::{EncodeConfig, Mode};

fn check(samples: &[i32], cfg: &EncodeConfig, label: &str) -> usize {
    let (wv, _) = oracle_encode(samples, cfg).unwrap_or_else(|e| panic!("{label}: oracle encode failed: {e}"));
    let o = oracle_decode(&wv, None, 0).unwrap_or_else(|e| panic!("{label}: oracle decode failed: {e}"));
    assert_eq!(o.errors, 0, "{label}: libwavpack reported errors");
    let (r, info) = wavpack_rs::decode(&wv).unwrap_or_else(|e| panic!("{label}: wavpack-rs decode failed: {e}"));
    if let Some(i) = first_mismatch(&r, &o.samples) {
        panic!(
            "{label}: sample mismatch at {i}: rs={:?} c={:?} (len rs={} c={})",
            r.get(i),
            o.samples.get(i),
            r.len(),
            o.samples.len()
        );
    }
    // libwavpack itself must be lossless here
    if let Some(i) = first_mismatch(&o.samples, samples) {
        panic!("{label}: libwavpack not lossless at {i}: {:?} vs {:?}", o.samples.get(i), samples.get(i));
    }
    assert_eq!(info.channels, o.channels, "{label}: channels");
    assert_eq!(info.bits_per_sample, o.bits_per_sample, "{label}: bits");
    assert_eq!(info.bytes_per_sample, o.bytes_per_sample, "{label}: bytes");
    assert_eq!(info.sample_rate, o.sample_rate, "{label}: rate");
    assert_eq!(info.channel_mask, o.channel_mask, "{label}: mask");
    assert_eq!(info.float_norm_exp, o.float_norm_exp, "{label}: float_norm_exp");
    assert_eq!(info.total_samples.map(|t| t as i64), Some(o.total_samples), "{label}: total");
    wv.len()
}

fn cfg(fmt: Fmt, ch: u32, rate: u32, mode: Mode) -> EncodeConfig {
    EncodeConfig::new(ch, fmt.bits, fmt.bytes, fmt.float, rate, mode)
}

#[test]
fn decode_all_formats_mono_stereo() {
    let mut cases = 0;
    for fmt in FORMATS {
        for ch in [1u32, 2] {
            for sig in SIGNALS {
                for &frames in &[1usize, 2, 7, 1001, 44100] {
                    for mode in [Mode::Default, Mode::High] {
                        let s = generate(sig, fmt, ch, frames, 44100, 1);
                        check(&s, &cfg(fmt, ch, 44100, mode), &format!("{} ch={ch} {sig:?} n={frames} {mode:?}", fmt.name()));
                        cases += 1;
                    }
                }
            }
        }
    }
    eprintln!("decode_all_formats_mono_stereo: {cases} cases OK");
}

#[test]
fn decode_all_modes() {
    let mut cases = 0;
    for fmt in [Fmt::int(16, 2), Fmt::int(24, 3), Fmt::int(32, 4), Fmt::f32()] {
        for ch in [1u32, 2, 6] {
            for sig in [Signal::Sine, Signal::Dialogue, Signal::FullNoise, Signal::Correlated, Signal::FloatSpecials] {
                for mode in [Mode::Fast, Mode::Default, Mode::High, Mode::VeryHigh] {
                    for extra in [0u32, 1, 2, 3, 4, 5, 6] {
                        if extra >= 4 && ch > 2 && sig != Signal::Sine {
                            continue;
                        }
                        let s = generate(sig, fmt, ch, 9000, 48000, 7);
                        let mut c = cfg(fmt, ch, 48000, mode);
                        c.extra = extra;
                        check(&s, &c, &format!("{} ch={ch} {sig:?} {mode:?} x{extra}", fmt.name()));
                        cases += 1;
                    }
                }
            }
        }
    }
    eprintln!("decode_all_modes: {cases} cases OK");
}

#[test]
fn decode_multichannel() {
    let mut cases = 0;
    for &ch in &[6u32, 8, 16, 64, 128] {
        for fmt in [Fmt::int(16, 2), Fmt::int(24, 3), Fmt::int(32, 4), Fmt::f32(), Fmt::int(8, 1)] {
            for sig in [Signal::Dialogue, Signal::Sine, Signal::FullNoise, Signal::Silence, Signal::Correlated] {
                for &frames in &[1usize, 333, 4800] {
                    let s = generate(sig, fmt, ch, frames, 48000, 3);
                    check(&s, &cfg(fmt, ch, 48000, Mode::Default), &format!("{} ch={ch} {sig:?} n={frames}", fmt.name()));
                    cases += 1;
                }
            }
        }
        // channel masks: 5.1, 7.1 and Atmos-like beds + objects with/without pairing
        for (mask, pair) in [(0x3fu32, false), (0x63f, false), (0, true), (0x2d63f, true)] {
            if mask.count_ones() > ch {
                continue;
            }
            let s = generate(Signal::Correlated, Fmt::int(24, 3), ch, 2000, 48000, 11);
            let mut c = cfg(Fmt::int(24, 3), ch, 48000, Mode::High);
            c.channel_mask = Some(mask);
            c.pair_undef_chans = pair;
            check(&s, &c, &format!("ch={ch} mask={mask:#x} pair={pair}"));
            cases += 1;
        }
    }
    eprintln!("decode_multichannel: {cases} cases OK");
}

#[test]
fn decode_rates_and_options() {
    let mut cases = 0;
    for &rate in &[44100u32, 48000, 88200, 96000, 176400, 192000, 22050, 8000, 12345, 384000] {
        for fmt in [Fmt::int(16, 2), Fmt::int(24, 3), Fmt::f32()] {
            let frames = (rate as usize).min(200_000);
            let s = generate(Signal::Dialogue, fmt, 2, frames, rate, 5);
            check(&s, &cfg(fmt, 2, rate, Mode::Default), &format!("{} rate={rate}", fmt.name()));
            cases += 1;
        }
    }
    // custom block sizes, joint stereo overrides, optimize-32bit, compatible streams
    for &bs in &[16u32, 100, 4096, 131072] {
        let s = generate(Signal::Sine, Fmt::int(24, 3), 2, 50_000, 48000, 9);
        let mut c = cfg(Fmt::int(24, 3), 2, 48000, Mode::Default);
        c.block_samples = Some(bs);
        check(&s, &c, &format!("block_samples={bs}"));
        cases += 1;
    }
    for js in [Some(true), Some(false)] {
        let s = generate(Signal::Correlated, Fmt::int(16, 2), 2, 30_000, 44100, 2);
        let mut c = cfg(Fmt::int(16, 2), 2, 44100, Mode::Default);
        c.joint_stereo = js;
        check(&s, &c, &format!("joint={js:?}"));
        cases += 1;
    }
    for sig in SIGNALS {
        for fmt in [Fmt::int(32, 4), Fmt::int(24, 4)] {
            let s = generate(sig, fmt, 2, 20_000, 96000, 4);
            let mut c = cfg(fmt, 2, 96000, Mode::High);
            c.optimize_32bit = true;
            check(&s, &c, &format!("opt32 {} {sig:?}", fmt.name()));
            let mut c = cfg(fmt, 2, 96000, Mode::Default);
            c.compatible_write = true;
            check(&s, &c, &format!("compat {} {sig:?}", fmt.name()));
            cases += 2;
        }
    }
    eprintln!("decode_rates_and_options: {cases} cases OK");
}
