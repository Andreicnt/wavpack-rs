// Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic).
// SPDX-License-Identifier: BSD-3-Clause

//! Debug helper (ignored by default): dump block metadata of wavpack-rs vs libwavpack output.

mod common;
use common::*;
use wavpack_oracle::oracle_encode;
use wavpack_rs::{EncodeConfig, Mode};

fn dump(name: &str, s: &[u8]) {
    let mut pos = 0;
    while pos + 32 <= s.len() {
        let ck = u32::from_le_bytes(s[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let flags = u32::from_le_bytes(s[pos + 24..pos + 28].try_into().unwrap());
        let bs = u32::from_le_bytes(s[pos + 20..pos + 24].try_into().unwrap());
        eprintln!("{name}: block size={} samples={bs} flags={flags:#x}", ck + 8);
        let mut p = pos + 32;
        let end = pos + ck + 8;
        while p + 2 <= end {
            let id = s[p];
            let mut len = (s[p + 1] as usize) << 1;
            let mut h = 2;
            if id & 0x80 != 0 {
                len += ((s[p + 2] as usize) << 9) + ((s[p + 3] as usize) << 17);
                h = 4;
            }
            let data = &s[p + h..p + h + len];
            let uid = id & 0x3f;
            if uid != 0xa && uid != 0xc {
                eprintln!("   id={uid:#x} len={len} {:?}", &data[..len.min(40)]);
            } else {
                eprintln!("   id={uid:#x} len={len}");
            }
            p += h + len;
        }
        pos = end;
    }
}

#[test]
#[ignore]
fn dump_case() {
    let ch: u32 = std::env::var("CH").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    let x: u32 = std::env::var("X").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    let fmt = Fmt::int(16, 2);
    let s = generate(Signal::Sine, fmt, ch, 6000, 48000, 77);
    let mut cfg = EncodeConfig::new(ch, 16, 2, false, 48000, Mode::Default);
    cfg.extra = x;
    cfg.log2_portable = wavpack_oracle::log2_portable();
    let rs = wavpack_rs::encode_with(&s, &cfg).unwrap();
    let (c, _) = oracle_encode(&s, &cfg).unwrap();
    dump("rs", &rs);
    dump("c ", &c);
}

#[test]
#[ignore]
fn dump_channel_from_file() {
    let dir = std::env::var("WV_DUMP_DIR").unwrap();
    let ch: usize = std::env::var("CH").unwrap().parse().unwrap();
    let x: u32 = std::env::var("X").unwrap().parse().unwrap();
    let st = std::fs::read(format!("{dir}/rs.wv")).unwrap();
    let (d, info) = wavpack_rs::decode(&st).unwrap();
    let n = info.channels as usize;
    let mono: Vec<i32> = d.iter().skip(ch).step_by(n).copied().collect();
    let mut cfg = EncodeConfig::new(1, info.bits_per_sample, info.bytes_per_sample, info.float, info.sample_rate, Mode::High);
    cfg.extra = x;
    cfg.log2_portable = wavpack_oracle::log2_portable();
    let rs = wavpack_rs::encode_with(&mono, &cfg).unwrap();
    let (c, _) = oracle_encode(&mono, &cfg).unwrap();
    eprintln!("identical={} vals={:?}", rs == c, mono.iter().take(20).collect::<Vec<_>>());
    std::fs::write(format!("{dir}/m_rs.wv"), &rs).unwrap();
    std::fs::write(format!("{dir}/m_c.wv"), &c).unwrap();
}
