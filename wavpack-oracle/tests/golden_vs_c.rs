// Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic).
// SPDX-License-Identifier: BSD-3-Clause

//! The golden cases of wavpack-rs/tests/golden.rs (used to check other architectures, where
//! libwavpack is not available) are themselves byte-identical to libwavpack 5.8.1.
//!
//! The golden hashes are those of the x86-64 assembly build (wavpack-rs's default). Against
//! a portable-C libwavpack, the cases are encoded with `log2_portable` set (see
//! `wavpack_oracle::for_oracle`), and must then be byte-identical to that build instead.

#[path = "../../wavpack-rs/tests/golden.rs"]
mod golden;

#[test]
fn golden_cases_identical_to_libwavpack() {
    for case in golden::CASES {
        let (s, cfg) = golden::setup(case);
        let cfg = wavpack_oracle::for_oracle(&cfg);
        let rs = wavpack_rs::encode_full(&s, &cfg).unwrap();
        let (cwv, cwvc) = wavpack_oracle::oracle_encode(&s, &cfg).unwrap();
        assert!(rs.wv == cwv, "{}: wv differs from libwavpack", case.name);
        if let Some(w) = rs.wvc {
            assert!(w == cwvc, "{}: wvc differs from libwavpack", case.name);
        }
    }
    eprintln!("golden_cases_identical_to_libwavpack: {} cases ({})", golden::CASES.len(), wavpack_oracle::lib_build().describe());
}
