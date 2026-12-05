// Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic).
// SPDX-License-Identifier: BSD-3-Clause

//! Milestones B/C/D: streams produced by wavpack-rs decode (with libwavpack AND wavpack-rs)
//! to exactly the input; compressed size is compared with libwavpack's for the same input
//! and settings (and byte-identical output is counted).

mod common;
use common::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use wavpack_oracle::{oracle_decode, oracle_encode};
use wavpack_rs::{EncodeConfig, Mode};

pub struct Stats {
    pub cases: AtomicUsize,
    pub identical: AtomicUsize,
    pub rs_bytes: AtomicUsize,
    pub c_bytes: AtomicUsize,
}

impl Stats {
    const fn new() -> Self {
        Stats { cases: AtomicUsize::new(0), identical: AtomicUsize::new(0), rs_bytes: AtomicUsize::new(0), c_bytes: AtomicUsize::new(0) }
    }
    fn report(&self, name: &str) {
        let c = self.cases.load(Ordering::Relaxed);
        let i = self.identical.load(Ordering::Relaxed);
        let r = self.rs_bytes.load(Ordering::Relaxed);
        let o = self.c_bytes.load(Ordering::Relaxed);
        eprintln!(
            "{name}: {c} cases lossless OK; byte-identical to libwavpack: {i}/{c}; total size rs={r} c={o} ({:+.4}%)",
            (r as f64 / o.max(1) as f64 - 1.0) * 100.0
        );
    }
}

fn check(samples: &[i32], cfg: &EncodeConfig, label: &str, st: &Stats) {
    let cfg = &wavpack_oracle::for_oracle(cfg);
    let rs = wavpack_rs::encode_with(samples, cfg).unwrap_or_else(|e| panic!("{label}: wavpack-rs encode failed: {e}"));
    // 1) libwavpack decodes our stream to exactly the input, without errors
    let o = oracle_decode(&rs, None, 0).unwrap_or_else(|e| panic!("{label}: libwavpack can't open our stream: {e}"));
    assert_eq!(o.errors, 0, "{label}: libwavpack reports errors in our stream");
    assert!(!o.lossy_blocks, "{label}: libwavpack considers our stream lossy");
    if let Some(i) = first_mismatch(&o.samples, samples) {
        panic!("{label}: libwavpack decode of our stream differs at {i}: {:?} vs {:?}", o.samples.get(i), samples.get(i));
    }
    // 2) wavpack-rs decodes it to exactly the input
    let (d, info) = wavpack_rs::decode(&rs).unwrap_or_else(|e| panic!("{label}: wavpack-rs decode failed: {e}"));
    if let Some(i) = first_mismatch(&d, samples) {
        panic!("{label}: wavpack-rs decode differs at {i}: {:?} vs {:?}", d.get(i), samples.get(i));
    }
    assert_eq!(info.channels, cfg.channels);
    assert_eq!(info.bytes_per_sample, cfg.bytes_per_sample);
    // 3) compare with libwavpack's own encoding of the same input
    let (c, _) = oracle_encode(samples, cfg).unwrap_or_else(|e| panic!("{label}: oracle encode failed: {e}"));
    st.cases.fetch_add(1, Ordering::Relaxed);
    st.rs_bytes.fetch_add(rs.len(), Ordering::Relaxed);
    st.c_bytes.fetch_add(c.len(), Ordering::Relaxed);
    if rs == c {
        st.identical.fetch_add(1, Ordering::Relaxed);
    } else {
        let diff = (rs.len() as f64 / c.len() as f64 - 1.0) * 100.0;
        if std::env::var("WV_VERBOSE").is_ok() || (diff.abs() > 1.0 && c.len() > 2000) {
            eprintln!("{label}: not identical, size rs={} c={} ({diff:+.3}%)", rs.len(), c.len());
        }
        assert!(diff.abs() <= 1.0 || c.len() < 2000, "{label}: size differs by {diff:.3}% (rs={} c={})", rs.len(), c.len());
    }
}

fn cfg(fmt: Fmt, ch: u32, rate: u32, mode: Mode) -> EncodeConfig {
    EncodeConfig::new(ch, fmt.bits, fmt.bytes, fmt.float, rate, mode)
}

static S_MONO_STEREO: Stats = Stats::new();
#[test]
fn encode_all_formats_mono_stereo() {
    for fmt in FORMATS {
        for ch in [1u32, 2] {
            for sig in SIGNALS {
                for &frames in &[1usize, 2, 7, 1001, 44100] {
                    for mode in [Mode::Default, Mode::High] {
                        let s = generate(sig, fmt, ch, frames, 44100, 21);
                        check(&s, &cfg(fmt, ch, 44100, mode), &format!("{} ch={ch} {sig:?} n={frames} {mode:?}", fmt.name()), &S_MONO_STEREO);
                    }
                }
            }
        }
    }
    S_MONO_STEREO.report("encode_all_formats_mono_stereo");
}

static S_MULTI: Stats = Stats::new();
#[test]
fn encode_multichannel() {
    for &ch in &[6u32, 8, 16, 64, 128] {
        for fmt in [Fmt::int(16, 2), Fmt::int(24, 3), Fmt::int(32, 4), Fmt::f32(), Fmt::int(8, 1)] {
            for sig in [Signal::Dialogue, Signal::Sine, Signal::FullNoise, Signal::Silence, Signal::Correlated] {
                for &frames in &[1usize, 333, 4800] {
                    for mode in [Mode::Default, Mode::High] {
                        let s = generate(sig, fmt, ch, frames, 48000, 23);
                        check(&s, &cfg(fmt, ch, 48000, mode), &format!("{} ch={ch} {sig:?} n={frames} {mode:?}", fmt.name()), &S_MULTI);
                    }
                }
            }
        }
        for (mask, pair) in [(0x3fu32, false), (0x63f, false), (0, true), (0x2d63f, true)] {
            if mask.count_ones() > ch {
                continue;
            }
            let s = generate(Signal::Correlated, Fmt::int(24, 3), ch, 2000, 48000, 11);
            let mut c = cfg(Fmt::int(24, 3), ch, 48000, Mode::High);
            c.channel_mask = Some(mask);
            c.pair_undef_chans = pair;
            check(&s, &c, &format!("ch={ch} mask={mask:#x} pair={pair}"), &S_MULTI);
        }
    }
    S_MULTI.report("encode_multichannel");
}

static S_ONE_SECOND: Stats = Stats::new();
#[test]
fn encode_one_second_blocks() {
    // the storage layer's chunk: 1 s at the file's rate
    for &rate in &[44100u32, 48000, 96000, 192000] {
        for fmt in [Fmt::int(16, 2), Fmt::int(24, 3), Fmt::f32()] {
            for &ch in &[1u32, 2, 6] {
                for mode in [Mode::Default, Mode::High] {
                    let s = generate(Signal::Dialogue, fmt, ch, rate as usize, rate, 31);
                    check(&s, &cfg(fmt, ch, rate, mode), &format!("1s {} ch={ch} rate={rate} {mode:?}", fmt.name()), &S_ONE_SECOND);
                }
            }
        }
    }
    // 128 channels x 1 s x 48 kHz (Atmos ADM bed+objects)
    let s = generate(Signal::Dialogue, Fmt::int(24, 3), 128, 48000, 48000, 33);
    check(&s, &cfg(Fmt::int(24, 3), 128, 48000, Mode::Default), "1s 128ch i24", &S_ONE_SECOND);
    S_ONE_SECOND.report("encode_one_second_blocks");
}

static S_OPTIONS: Stats = Stats::new();
#[test]
fn encode_rates_and_options() {
    for &rate in &[44100u32, 48000, 88200, 96000, 176400, 192000, 22050, 8000, 12345, 384000] {
        for fmt in [Fmt::int(16, 2), Fmt::int(24, 3), Fmt::f32()] {
            let frames = (rate as usize).min(200_000);
            let s = generate(Signal::Dialogue, fmt, 2, frames, rate, 5);
            check(&s, &cfg(fmt, 2, rate, Mode::Default), &format!("{} rate={rate}", fmt.name()), &S_OPTIONS);
        }
    }
    for &bs in &[16u32, 100, 4096, 131072] {
        let s = generate(Signal::Sine, Fmt::int(24, 3), 2, 50_000, 48000, 9);
        let mut c = cfg(Fmt::int(24, 3), 2, 48000, Mode::Default);
        c.block_samples = Some(bs);
        check(&s, &c, &format!("block_samples={bs}"), &S_OPTIONS);
    }
    for js in [Some(true), Some(false)] {
        for mode in [Mode::Default, Mode::High] {
            let s = generate(Signal::Correlated, Fmt::int(16, 2), 2, 30_000, 44100, 2);
            let mut c = cfg(Fmt::int(16, 2), 2, 44100, mode);
            c.joint_stereo = js;
            check(&s, &c, &format!("joint={js:?} {mode:?}"), &S_OPTIONS);
        }
    }
    for sig in SIGNALS {
        for fmt in [Fmt::int(32, 4), Fmt::int(24, 4)] {
            let s = generate(sig, fmt, 2, 20_000, 96000, 4);
            let mut c = cfg(fmt, 2, 96000, Mode::High);
            c.optimize_32bit = true;
            check(&s, &c, &format!("opt32 {} {sig:?}", fmt.name()), &S_OPTIONS);
            let mut c = cfg(fmt, 2, 96000, Mode::Default);
            c.compatible_write = true;
            check(&s, &c, &format!("compat {} {sig:?}", fmt.name()), &S_OPTIONS);
        }
    }
    S_OPTIONS.report("encode_rates_and_options");
}

static S_FAST_VH: Stats = Stats::new();
#[test]
fn encode_fast_and_very_high() {
    for fmt in [Fmt::int(16, 2), Fmt::int(24, 3), Fmt::int(32, 4), Fmt::f32()] {
        for ch in [1u32, 2, 6] {
            for sig in [Signal::Sine, Signal::Dialogue, Signal::FullNoise, Signal::Correlated, Signal::FloatSpecials] {
                for mode in [Mode::Fast, Mode::VeryHigh] {
                    let s = generate(sig, fmt, ch, 20_000, 48000, 8);
                    check(&s, &cfg(fmt, ch, 48000, mode), &format!("{} ch={ch} {sig:?} {mode:?}", fmt.name()), &S_FAST_VH);
                }
            }
        }
    }
    S_FAST_VH.report("encode_fast_and_very_high");
}
