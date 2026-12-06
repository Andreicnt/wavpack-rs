// Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic).
// SPDX-License-Identifier: BSD-3-Clause

//! Milestone F: hybrid (lossy) streams and correction (.wvc) streams, encode and decode.

mod common;
use common::*;
use wavpack_oracle::{oracle_decode, oracle_encode};
use wavpack_rs::{EncodeConfig, HybridConfig, Mode};

struct Counts {
    cases: usize,
    identical: usize,
    lossy_rejected: usize,
    not_identical: Vec<String>,
}

impl Counts {
    fn new() -> Self {
        Counts { cases: 0, identical: 0, lossy_rejected: 0, not_identical: Vec::new() }
    }
    fn report(&self, name: &str) {
        eprintln!(
            "{name}: {} cases OK (lossless via wvc where enabled; lossy identical to libwavpack, {} lossy streams rejected by both); byte-identical {}/{}; not identical: {:?}",
            self.cases, self.lossy_rejected, self.identical, self.cases, self.not_identical
        );
        // n=15 hits undefined behaviour in pack_dns.c (reads low_freq[1] of a 1-element array).
        // n=1 with a correction stream hits another one: dynamic_noise_shaping() divides by
        // (sample_count - 1) = 0 and converts the infinite / NaN result to int32_t. x86-64
        // gives INT32_MIN there (cvttsd2si), which wavpack-rs reproduces; aarch64 saturates
        // (and gives 0 for NaN), so libwavpack's stream differs on other CPUs. Both streams
        // are still checked above: lossless with the correction stream, same lossy decode.
        let ub = |l: &str| l.starts_with("n=15 ") || (!cfg!(target_arch = "x86_64") && matches!(l, "n=1 ch=1" | "n=1 ch=2"));
        assert!(self.not_identical.iter().all(|l| ub(l)), "{name}: unexpected non-identical output");
    }
}

fn check(s: &[i32], cfg: &EncodeConfig, label: &str, cnt: &mut Counts) {
    let cfg = &wavpack_oracle::for_oracle(cfg);
    let wvc_on = cfg.hybrid.as_ref().unwrap().create_wvc;
    let enc = wavpack_rs::encode_full(s, cfg).unwrap_or_else(|e| panic!("{label}: encode {e}"));
    let (cwv, cwvc) = oracle_encode(s, cfg).unwrap_or_else(|e| panic!("{label}: oracle encode {e}"));
    let identical = enc.wv == cwv && (!wvc_on || enc.wvc.as_deref() == Some(&cwvc[..]));
    if std::env::var("WV_VERBOSE").is_ok() && !identical {
        eprintln!("{label}: not identical wv rs={} c={} wvc rs={:?} c={}", enc.wv.len(), cwv.len(), enc.wvc.as_ref().map(|v| v.len()), cwvc.len());
    }
    if !identical {
        cnt.not_identical.push(label.to_string());
    }

    // lossy decode (main stream only): libwavpack and wavpack-rs must agree exactly. (For
    // extreme settings libwavpack's own lossy streams can trip its sanity limits; then both
    // decoders must reject the stream.)
    let o = oracle_decode(&enc.wv, None, 0).unwrap_or_else(|e| panic!("{label}: oracle open {e}"));
    let r = wavpack_rs::decode_hybrid(&enc.wv, None);
    if o.errors == 0 {
        let (d, info) = r.unwrap_or_else(|e| panic!("{label}: lossy decode {e}"));
        assert!(first_mismatch(&d, &o.samples).is_none(), "{label}: lossy decode differs from libwavpack at {:?}", first_mismatch(&d, &o.samples));
        assert!(info.hybrid && !info.lossless);
    } else {
        assert!(r.is_err(), "{label}: libwavpack flags {} errors in lossy decode but wavpack-rs accepted it", o.errors);
        cnt.lossy_rejected += 1;
    }

    // lossless decode with the correction stream
    if wvc_on {
        let wvc = enc.wvc.as_ref().unwrap();
        let o = oracle_decode(&enc.wv, Some(wvc), 0).unwrap_or_else(|e| panic!("{label}: oracle open wvc {e}"));
        assert_eq!(o.errors, 0, "{label}: oracle errors (wvc)");
        assert!(first_mismatch(&o.samples, s).is_none(), "{label}: libwavpack wv+wvc not lossless");
        let (d, info) = wavpack_rs::decode_hybrid(&enc.wv, Some(wvc)).unwrap_or_else(|e| panic!("{label}: wvc decode {e}"));
        assert!(first_mismatch(&d, s).is_none(), "{label}: wavpack-rs wv+wvc not lossless at {:?}", first_mismatch(&d, s));
        assert!(info.lossless);
    }
    cnt.cases += 1;
    if identical {
        cnt.identical += 1;
    }
}

fn hcfg(fmt: Fmt, ch: u32, rate: u32, mode: Mode, bitrate: f32, kbps: bool, wvc: bool, shaping: Option<f32>, opt_wvc: bool) -> EncodeConfig {
    let mut c = EncodeConfig::new(ch, fmt.bits, fmt.bytes, fmt.float, rate, mode);
    let mut h = HybridConfig::new(bitrate);
    (h.kbps, h.create_wvc, h.optimize_wvc, h.shaping) = (kbps, wvc, opt_wvc, shaping);
    c.hybrid = Some(h);
    c
}

#[test]
fn hybrid_matrix() {
    let mut cnt = Counts::new();
    for fmt in [Fmt::int(16, 2), Fmt::int(24, 3), Fmt::int(8, 1), Fmt::int(32, 4), Fmt::f32()] {
        for ch in [1u32, 2, 6] {
            for sig in [Signal::Dialogue, Signal::FullNoise, Signal::Sine, Signal::Silence, Signal::Correlated] {
                for &(bitrate, kbps) in &[(2.25f32, false), (3.0, false), (5.0, false), (16.0, false), (384.0, true)] {
                    for wvc in [false, true] {
                        for shaping in [None, Some(0.0f32), Some(0.5), Some(-0.5)] {
                            if shaping.is_some() && (sig != Signal::Dialogue || ch == 6) {
                                continue;
                            }
                            let s = generate(sig, fmt, ch, 30_000, 44100, 17);
                            let c = hcfg(fmt, ch, 44100, Mode::Default, bitrate, kbps, wvc, shaping, false);
                            check(&s, &c, &format!("{} ch={ch} {sig:?} b={bitrate}{} wvc={wvc} s={shaping:?}", fmt.name(), if kbps { "k" } else { "" }), &mut cnt);
                        }
                    }
                }
            }
        }
    }
    cnt.report("hybrid_matrix");
}

#[test]
fn hybrid_modes_and_options() {
    let mut cnt = Counts::new();
    for fmt in [Fmt::int(16, 2), Fmt::int(24, 3), Fmt::f32()] {
        for ch in [1u32, 2] {
            for mode in [Mode::Fast, Mode::Default, Mode::High, Mode::VeryHigh] {
                for extra in [0u32, 1, 2, 3, 4, 5, 6] {
                    for wvc in [false, true] {
                        let frames = if extra >= 4 { 8000 } else { 25_000 };
                        let s = generate(Signal::Dialogue, fmt, ch, frames, 48000, 19);
                        let mut c = hcfg(fmt, ch, 48000, mode, 3.0, false, wvc, None, false);
                        c.extra = extra;
                        check(&s, &c, &format!("{} ch={ch} {mode:?} x{extra} wvc={wvc}", fmt.name()), &mut cnt);
                    }
                }
            }
        }
    }
    // optimize-wvc (-cc), high-rate default shaping (rate >= 88200 and >= 4.5 bits), joint stereo override,
    // custom block sizes, calc noise
    for fmt in [Fmt::int(16, 2), Fmt::int(24, 3)] {
        for &rate in &[44100u32, 96000, 192000] {
            for &br in &[3.0f32, 4.5, 6.0] {
                let s = generate(Signal::Dialogue, fmt, 2, 40_000, rate, 23);
                let c = hcfg(fmt, 2, rate, Mode::High, br, false, true, None, true);
                check(&s, &c, &format!("{} rate={rate} b={br} -cc", fmt.name()), &mut cnt);
                let c = hcfg(fmt, 2, rate, Mode::Default, br, false, true, None, false);
                check(&s, &c, &format!("{} rate={rate} b={br}", fmt.name()), &mut cnt);
                let mut c = hcfg(fmt, 2, rate, Mode::Default, br, false, false, None, false);
                c.joint_stereo = Some(false);
                c.block_samples = Some(5000);
                check(&s, &c, &format!("{} rate={rate} b={br} noJS bs=5000", fmt.name()), &mut cnt);
                let mut c = hcfg(fmt, 2, rate, Mode::Default, br, false, true, Some(1.0), false);
                c.hybrid.as_mut().unwrap().calc_noise = true;
                check(&s, &c, &format!("{} rate={rate} b={br} s1 calc_noise", fmt.name()), &mut cnt);
            }
        }
    }
    // short blocks / odd lengths with dynamic shaping + wvc (block shortening path)
    for &frames in &[1usize, 2, 15, 16, 17, 100, 1001] {
        for ch in [1u32, 2] {
            let s = generate(Signal::Chirp, Fmt::int(16, 2), ch, frames, 44100, 29);
            check(&s, &hcfg(Fmt::int(16, 2), ch, 44100, Mode::Default, 3.0, false, true, None, false), &format!("n={frames} ch={ch}"), &mut cnt);
            check(&s, &hcfg(Fmt::int(16, 2), ch, 44100, Mode::Default, 3.0, false, false, None, false), &format!("n={frames} ch={ch} lossy"), &mut cnt);
        }
    }
    cnt.report("hybrid_modes_and_options");
}
