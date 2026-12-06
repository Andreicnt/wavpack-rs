// Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic).
// SPDX-License-Identifier: BSD-3-Clause

//! Interop with the reference command-line tools on real WAV files:
//! * `wavpack` (C) encodes WAVs -> wavpack-rs decodes them to the exact PCM and recovers the
//!   stored RIFF header byte-for-byte;
//! * wavpack-rs encodes -> `wvunpack` (C) restores the exact PCM.

mod common;
use common::*;
use std::path::PathBuf;
use std::process::Command;
use wavpack_rs::{EncodeConfig, Mode};

/// Scratch directory: `$WAVPACK_TEST_TMPDIR`, else Cargo's target tmp dir (fixed at build
/// time, so a prebuilt test executable on another machine falls back to the system temp
/// directory).
fn tmpdir() -> PathBuf {
    let candidates = [std::env::var_os("WAVPACK_TEST_TMPDIR").map(PathBuf::from), Some(PathBuf::from(env!("CARGO_TARGET_TMPDIR")))];
    for base in candidates.into_iter().flatten() {
        let d = base.join("cli_interop");
        if std::fs::create_dir_all(&d).is_ok() {
            return d;
        }
    }
    let d = std::env::temp_dir().join(format!("wavpack-cli-interop-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn have(tool: &str) -> bool {
    Command::new(tool).arg("--version").output().is_ok()
}

/// WAV bytes (WAVE_FORMAT_EXTENSIBLE when > 2 channels or > 16 bits or float).
fn wav_bytes(s: &[i32], ch: u32, fmt: Fmt, rate: u32) -> (Vec<u8>, usize) {
    let block_align = ch * fmt.bytes;
    let ext = ch > 2 || fmt.bytes > 2 || fmt.float;
    let mut fmt_chunk = Vec::new();
    let tag: u16 = if ext { 0xfffe } else if fmt.float { 3 } else { 1 };
    fmt_chunk.extend_from_slice(&tag.to_le_bytes());
    fmt_chunk.extend_from_slice(&(ch as u16).to_le_bytes());
    fmt_chunk.extend_from_slice(&rate.to_le_bytes());
    fmt_chunk.extend_from_slice(&(rate * block_align).to_le_bytes());
    fmt_chunk.extend_from_slice(&(block_align as u16).to_le_bytes());
    fmt_chunk.extend_from_slice(&((fmt.bytes * 8) as u16).to_le_bytes());
    if ext {
        fmt_chunk.extend_from_slice(&22u16.to_le_bytes());
        fmt_chunk.extend_from_slice(&(fmt.bits as u16).to_le_bytes());
        let mask: u32 = match ch {
            1 => 4,
            2 => 3,
            6 => 0x3f,
            8 => 0x63f,
            _ => 0,
        };
        fmt_chunk.extend_from_slice(&mask.to_le_bytes());
        let guid_tail = [0x00u8, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71];
        fmt_chunk.extend_from_slice(&(if fmt.float { 3u16 } else { 1u16 }).to_le_bytes());
        fmt_chunk.extend_from_slice(&guid_tail);
    }
    let mut data = Vec::with_capacity(s.len() * fmt.bytes as usize);
    for &v in s {
        match fmt.bytes {
            1 => data.push((v + 128) as u8),
            2 => data.extend_from_slice(&(v as i16).to_le_bytes()),
            3 => data.extend_from_slice(&v.to_le_bytes()[..3]),
            _ => data.extend_from_slice(&v.to_le_bytes()),
        }
    }
    let mut w = Vec::new();
    w.extend_from_slice(b"RIFF");
    let riff_len = 4 + 8 + fmt_chunk.len() + 8 + data.len() + (data.len() & 1);
    w.extend_from_slice(&(riff_len as u32).to_le_bytes());
    w.extend_from_slice(b"WAVE");
    w.extend_from_slice(b"fmt ");
    w.extend_from_slice(&(fmt_chunk.len() as u32).to_le_bytes());
    w.extend_from_slice(&fmt_chunk);
    w.extend_from_slice(b"data");
    w.extend_from_slice(&(data.len() as u32).to_le_bytes());
    let header_len = w.len();
    w.extend_from_slice(&data);
    if data.len() & 1 == 1 {
        w.push(0);
    }
    (w, header_len)
}

fn parse_wav_data(w: &[u8], ch: u32, fmt: Fmt) -> Vec<i32> {
    // find "data"
    let mut p = 12;
    loop {
        let id = &w[p..p + 4];
        let len = u32::from_le_bytes(w[p + 4..p + 8].try_into().unwrap()) as usize;
        if id == b"data" {
            let d = &w[p + 8..p + 8 + len];
            let b = fmt.bytes as usize;
            let _ = ch;
            return d
                .chunks_exact(b)
                .map(|c| match b {
                    1 => c[0] as i32 - 128,
                    2 => i16::from_le_bytes([c[0], c[1]]) as i32,
                    3 => (i32::from_le_bytes([0, c[0], c[1], c[2]])) >> 8,
                    _ => i32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                })
                .collect();
        }
        p += 8 + len + (len & 1);
    }
}

#[test]
fn cli_wavpack_to_rust_and_rust_to_wvunpack() {
    if !have("wavpack") || !have("wvunpack") {
        // (println: shown by run-tests.sh, which runs the tests with --nocapture)
        println!("SKIPPED: no wavpack CLI (wavpack/wvunpack not on PATH)");
        return;
    }
    let dir = tmpdir();
    let mut cases = 0;
    for fmt in [Fmt::int(8, 1), Fmt::int(16, 2), Fmt::int(24, 3), Fmt::int(32, 4), Fmt::f32(), Fmt::int(20, 3)] {
        for ch in [1u32, 2, 6, 8] {
            for (frames, sig) in [(1usize, Signal::FullNoise), (12345, Signal::Dialogue), (48000, Signal::Correlated)] {
                let s = generate(sig, fmt, ch, frames, 48000, 55);
                let (wav, hdr_len) = wav_bytes(&s, ch, fmt, 48000);
                let wav_path = dir.join("in.wav");
                std::fs::write(&wav_path, &wav).unwrap();
                for opts in [&[][..], &["-h"][..], &["-hh", "-x4"][..], &["-f"][..]] {
                    let wv_path = dir.join("cli.wv");
                    let st = Command::new("wavpack").args(["-q", "-y"]).args(opts).arg(&wav_path).arg("-o").arg(&wv_path).status().unwrap();
                    assert!(st.success(), "wavpack failed");
                    let wv = std::fs::read(&wv_path).unwrap();
                    let (d, info) = wavpack_rs::decode(&wv).unwrap_or_else(|e| panic!("{} ch={ch} {opts:?}: {e}", fmt.name()));
                    assert!(first_mismatch(&d, &s).is_none(), "{} ch={ch} n={frames} {opts:?}: PCM differs", fmt.name());
                    assert_eq!(&info.wrapper_header[..], &wav[..hdr_len], "{} ch={ch} {opts:?}: RIFF header not recovered", fmt.name());
                    cases += 1;
                }

                // wavpack-rs -> wvunpack
                let mut cfg = EncodeConfig::new(ch, fmt.bits, fmt.bytes, fmt.float, 48000, Mode::High);
                if ch > 2 {
                    cfg.channel_mask = Some(match ch {
                        6 => 0x3f,
                        8 => 0x63f,
                        _ => 0,
                    });
                }
                let rs = wavpack_rs::encode_with(&s, &cfg).unwrap();
                let rs_path = dir.join("rs.wv");
                std::fs::write(&rs_path, &rs).unwrap();
                let out_wav = dir.join("out.wav");
                let st = Command::new("wvunpack").args(["-q", "-y"]).arg(&rs_path).arg("-o").arg(&out_wav).status().unwrap();
                assert!(st.success(), "wvunpack failed on our stream");
                let back = parse_wav_data(&std::fs::read(&out_wav).unwrap(), ch, fmt);
                assert!(first_mismatch(&back, &s).is_none(), "{} ch={ch} n={frames}: wvunpack output differs", fmt.name());
                // wvunpack -v (verify) must report no errors
                let st = Command::new("wvunpack").args(["-q", "-v"]).arg(&rs_path).status().unwrap();
                assert!(st.success(), "wvunpack -v failed");
                cases += 1;
            }
        }
    }
    eprintln!("cli_wavpack_to_rust_and_rust_to_wvunpack: {cases} cases OK");
}
