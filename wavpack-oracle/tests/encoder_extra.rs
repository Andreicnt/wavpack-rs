// Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic).
// SPDX-License-Identifier: BSD-3-Clause

//! Milestone D: "extra" modes (-x1 .. -x6) in every base mode.

mod common;
use common::*;
use wavpack_oracle::{oracle_decode, oracle_encode};
use wavpack_rs::{EncodeConfig, Mode};

#[test]
fn encode_extra_modes() {
    let (mut cases, mut identical, mut rs_total, mut c_total) = (0usize, 0usize, 0usize, 0usize);
    let mut worst: f64 = 0.0;
    for fmt in [Fmt::int(16, 2), Fmt::int(24, 3), Fmt::int(32, 4), Fmt::f32(), Fmt::int(8, 1)] {
        for ch in [1u32, 2, 3] {
            for sig in [Signal::Sine, Signal::Dialogue, Signal::FullNoise, Signal::Correlated, Signal::Chirp, Signal::Silence] {
                for mode in [Mode::Fast, Mode::Default, Mode::High, Mode::VeryHigh] {
                    for extra in 1u32..=6 {
                        let frames = if extra >= 4 { 6000 } else { 15000 };
                        let s = generate(sig, fmt, ch, frames, 48000, 77);
                        let mut cfg = EncodeConfig::new(ch, fmt.bits, fmt.bytes, fmt.float, 48000, mode);
                        cfg.extra = extra;
                        cfg.log2_portable = wavpack_oracle::log2_portable();
                        let label = format!("{} ch={ch} {sig:?} {mode:?} x{extra}", fmt.name());
                        let rs = wavpack_rs::encode_with(&s, &cfg).unwrap();
                        let o = oracle_decode(&rs, None, 0).unwrap();
                        assert_eq!(o.errors, 0, "{label}");
                        assert!(first_mismatch(&o.samples, &s).is_none(), "{label}: libwavpack decode differs");
                        let (d, _) = wavpack_rs::decode(&rs).unwrap();
                        assert!(first_mismatch(&d, &s).is_none(), "{label}: wavpack-rs decode differs");
                        let (c, _) = oracle_encode(&s, &cfg).unwrap();
                        cases += 1;
                        rs_total += rs.len();
                        c_total += c.len();
                        if rs == c {
                            identical += 1;
                        } else {
                            let diff = (rs.len() as f64 / c.len() as f64 - 1.0) * 100.0;
                            if diff.abs() > worst.abs() {
                                worst = diff;
                            }
                            if std::env::var("WV_VERBOSE").is_ok() {
                                eprintln!("{label}: rs={} c={} ({diff:+.3}%)", rs.len(), c.len());
                            }
                            assert!(std::env::var("WV_NOASSERT").is_ok() || diff.abs() <= 1.0 || c.len() < 2000, "{label}: size differs {diff:.3}%");
                        }
                    }
                }
            }
        }
    }
    eprintln!(
        "encode_extra_modes: {cases} cases lossless OK; byte-identical {identical}/{cases}; total rs={rs_total} c={c_total} ({:+.4}%); worst case {worst:+.3}%",
        (rs_total as f64 / c_total as f64 - 1.0) * 100.0
    );
}
