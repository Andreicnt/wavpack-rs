// Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic).
// SPDX-License-Identifier: BSD-3-Clause

//! Golden-output test: hashes of encoder output produced on x86-64, where the differential
//! suite (wavpack-oracle) proves the output byte-identical to libwavpack 5.8.1.
//!
//! Its purpose is to check other architectures (e.g. aarch64 with the NEON kernels, run under
//! qemu or on real hardware) where the libwavpack oracle is not available: identical hashes
//! there mean identical bytes, i.e. still byte-identical to libwavpack.
//!
//! Regenerate (on x86-64, after the oracle suite passed): `WAVPACK_RS_GOLDEN_PRINT=1 cargo
//! test --release -p wavpack-rs --test golden -- --nocapture`.

use wavpack_rs::{EncodeConfig, HybridConfig, Mode};

fn fnv(data: &[u8]) -> u64 {
    data.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3))
}

/// Deterministic programme-like material (integer arithmetic only, so it is the same on
/// every platform): two partials plus filtered noise, with a quiet section and digital silence.
pub fn material(ch: usize, frames: usize, bits: u32, float: bool) -> Vec<i32> {
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut out = Vec::with_capacity(ch * frames);
    let mut lp = vec![0i64; ch];
    let full = (1i64 << (bits.min(24) - 1)) - 1;
    for f in 0..frames {
        for c in 0..ch {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let noise = ((seed >> 40) as i64) - (1 << 23);
            lp[c] = (lp[c] * 15 + noise) / 16;
            let ph = (f as i64 * (40 + 7 * c as i64)) % 4096;
            let tri = if ph < 2048 { ph - 1024 } else { 3072 - ph }; // triangle, +/-1024
            let ph2 = (f as i64 * (131 + c as i64)) % 1000;
            let saw = ph2 - 500;
            let mut x = tri * (full / 2048) + saw * (full / 4000) + lp[c] / (1 << (24 - bits.min(24)) + 2).max(1);
            let pos = f % 20000;
            if pos > 15000 && pos < 17000 {
                x /= 64; // quiet
            } else if pos >= 17000 && pos < 17500 {
                x = 0; // digital silence
            }
            let x = x.clamp(-full, full);
            out.push(if float { ((x as f32) / (full as f32 + 1.0)).to_bits() as i32 } else { x as i32 });
        }
    }
    out
}

pub struct Case {
    pub name: &'static str,
    pub ch: u32,
    pub bits: u32,
    pub bytes: u32,
    pub float: bool,
    pub mode: Mode,
    pub extra: u32,
    pub hybrid: bool,
}

const fn c(name: &'static str, ch: u32, bits: u32, bytes: u32, float: bool, mode: Mode, extra: u32, hybrid: bool) -> Case {
    Case { name, ch, bits, bytes, float, mode, extra, hybrid }
}

pub const CASES: &[Case] = &[
    c("mono16 fast", 1, 16, 2, false, Mode::Fast, 0, false),
    c("mono24 default", 1, 24, 3, false, Mode::Default, 0, false),
    c("mono24 high", 1, 24, 3, false, Mode::High, 0, false),
    c("mono24 vhigh", 1, 24, 3, false, Mode::VeryHigh, 0, false),
    c("stereo16 fast", 2, 16, 2, false, Mode::Fast, 0, false),
    c("stereo16 default", 2, 16, 2, false, Mode::Default, 0, false),
    c("stereo24 default", 2, 24, 3, false, Mode::Default, 0, false),
    c("stereo24 high", 2, 24, 3, false, Mode::High, 0, false),
    c("stereo24 vhigh", 2, 24, 3, false, Mode::VeryHigh, 0, false),
    c("stereo24 default x3", 2, 24, 3, false, Mode::Default, 3, false),
    c("stereo24 high x6", 2, 24, 3, false, Mode::High, 6, false),
    c("mono24 high x6", 1, 24, 3, false, Mode::High, 6, false),
    c("stereo float default", 2, 32, 4, true, Mode::Default, 0, false),
    c("stereo float high", 2, 32, 4, true, Mode::High, 0, false),
    c("5.1 24 default", 6, 24, 3, false, Mode::Default, 0, false),
    c("stereo32 default", 2, 32, 4, false, Mode::Default, 0, false),
    c("stereo16 hybrid", 2, 16, 2, false, Mode::Default, 0, true),
];

/// (name, hash of the .wv stream, hash of the .wvc stream or 0), generated on x86-64.
const GOLDEN: &[(&str, u64, u64)] = &[
    ("mono16 fast", 0x2a9caa59fd54ed0d, 0x0000000000000000),
    ("mono24 default", 0xe0af874b0f1ebb3e, 0x0000000000000000),
    ("mono24 high", 0xebb6d472e9866594, 0x0000000000000000),
    ("mono24 vhigh", 0x2ddf31a9694a8232, 0x0000000000000000),
    ("stereo16 fast", 0x1992c0796a648908, 0x0000000000000000),
    ("stereo16 default", 0x8c5ede0e15831231, 0x0000000000000000),
    ("stereo24 default", 0x34b9c41bee966e56, 0x0000000000000000),
    ("stereo24 high", 0xb1f746caece66be8, 0x0000000000000000),
    ("stereo24 vhigh", 0xef0fc57c5ce27a69, 0x0000000000000000),
    ("stereo24 default x3", 0xff8334f4dcdadca2, 0x0000000000000000),
    ("stereo24 high x6", 0xdf4719d6575cf543, 0x0000000000000000),
    ("mono24 high x6", 0x5e55e07b04964673, 0x0000000000000000),
    ("stereo float default", 0x34c9c97f10dffe70, 0x0000000000000000),
    ("stereo float high", 0x3fa6bc940e7b23f7, 0x0000000000000000),
    ("5.1 24 default", 0xffda931ff10bbe01, 0x0000000000000000),
    ("stereo32 default", 0xad6095b64692364e, 0x0000000000000000),
    ("stereo16 hybrid", 0xd2de5e73d80c977c, 0x01ef8f5b341aa893),
];

/// Input and configuration of a case.
pub fn setup(case: &Case) -> (Vec<i32>, EncodeConfig) {
    let s = material(case.ch as usize, 40000, case.bits, case.float);
    let mut cfg = EncodeConfig::new(case.ch, case.bits, case.bytes, case.float, 48000, case.mode);
    cfg.extra = case.extra;
    if case.hybrid {
        cfg.hybrid = Some(HybridConfig {
            bitrate: 3.0,
            kbps: false,
            create_wvc: true,
            optimize_wvc: false,
            shaping: None,
            calc_noise: false,
        });
    }
    (s, cfg)
}

#[test]
fn golden_outputs() {
    let print = std::env::var_os("WAVPACK_RS_GOLDEN_PRINT").is_some();
    let mut checked = 0;
    for case in CASES {
        let (s, cfg) = setup(case);
        let enc = wavpack_rs::encode_full(&s, &cfg).unwrap();
        let (hw, hc) = (fnv(&enc.wv), enc.wvc.as_deref().map_or(0, fnv));
        // whatever the platform, the stream must decode back to the input
        let (dec, _) = wavpack_rs::decode_hybrid(&enc.wv, enc.wvc.as_deref()).unwrap();
        assert_eq!(dec, s, "{}: lossless round trip", case.name);
        if print {
            println!("    (\"{}\", {hw:#018x}, {hc:#018x}),", case.name);
            continue;
        }
        let g = GOLDEN.iter().find(|g| g.0 == case.name).unwrap_or_else(|| panic!("no golden entry for {}", case.name));
        assert_eq!((hw, hc), (g.1, g.2), "{}: output differs from the x86-64 golden output", case.name);
        checked += 1;
    }
    eprintln!("golden_outputs: {checked} cases identical to the x86-64 golden output ({})", std::env::consts::ARCH);
}
