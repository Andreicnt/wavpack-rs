// Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic)
// SPDX-License-Identifier: BSD-3-Clause

//! Integration test: writes small RIFF / RF64 / Wave64 / DSF / DSDIFF files by hand (plus
//! broken and non-audio ones), runs the wvcrosscheck binary over them and checks the
//! report: 0 FATAL, every container recognised, the expected files unsupported, temp
//! directory left empty, `--resume` skipping what is done.
//!
//! Set `WVX_KEEP_DIR=/some/dir` to keep the generated files there.

use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::Value;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
}

fn le16(v: &mut Vec<u8>, x: u16) {
    v.extend_from_slice(&x.to_le_bytes());
}
fn le32(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_le_bytes());
}
fn le64(v: &mut Vec<u8>, x: u64) {
    v.extend_from_slice(&x.to_le_bytes());
}
fn be16(v: &mut Vec<u8>, x: u16) {
    v.extend_from_slice(&x.to_be_bytes());
}
fn be32(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_be_bytes());
}
fn be64(v: &mut Vec<u8>, x: u64) {
    v.extend_from_slice(&x.to_be_bytes());
}

/// Audio-like PCM: a few sines plus noise, `bytes` per sample, `shift` low bits zero.
fn pcm(frames: usize, ch: usize, bytes: usize, shift: u32, seed: u64) -> Vec<u8> {
    let mut r = Lcg(seed);
    let mut v = Vec::with_capacity(frames * ch * bytes);
    for i in 0..frames {
        for c in 0..ch {
            let x = 0.4 * ((i as f64) * 0.013 * (c + 1) as f64).sin() + 0.05 * ((r.next() % 2001) as f64 / 1000.0 - 1.0);
            match bytes {
                1 => v.push(((x * 127.0) as i32 + 128) as u8),
                2 => le16(&mut v, (x * 32767.0) as i16 as u16),
                3 => v.extend_from_slice(&((((x * 8388607.0) as i32) >> shift << shift).to_le_bytes()[..3])),
                _ => le32(&mut v, (((x * 2147483647.0) as i64 as i32) >> shift << shift) as u32),
            }
        }
    }
    v
}

fn fmt_chunk(ch: u16, rate: u32, bytes: u16, bits: u16, tag: u16, ext: Option<(u16, u32)>) -> Vec<u8> {
    let mut f = Vec::new();
    le16(&mut f, if ext.is_some() { 0xfffe } else { tag });
    le16(&mut f, ch);
    le32(&mut f, rate);
    le32(&mut f, rate * (ch * bytes) as u32);
    le16(&mut f, ch * bytes);
    le16(&mut f, bytes * 8);
    if let Some((valid, mask)) = ext {
        le16(&mut f, 22);
        le16(&mut f, valid);
        le32(&mut f, mask);
        le16(&mut f, tag);
        f.extend_from_slice(b"\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71");
    }
    let _ = bits;
    f
}

fn riff_chunk(v: &mut Vec<u8>, id: &[u8; 4], p: &[u8]) {
    v.extend_from_slice(id);
    le32(v, p.len() as u32);
    v.extend_from_slice(p);
    if p.len() % 2 == 1 {
        v.push(0);
    }
}

fn wav(riff: &[u8; 4], fmt: &[u8], data: &[u8], extra_before: &[(&[u8; 4], Vec<u8>)], trailer: &[u8]) -> Vec<u8> {
    let mut v = riff.to_vec();
    le32(&mut v, 0);
    v.extend_from_slice(b"WAVE");
    if riff != b"RIFF" {
        let mut ds = Vec::new();
        le64(&mut ds, 0); // riff size, patched below
        le64(&mut ds, data.len() as u64);
        le64(&mut ds, 0);
        le32(&mut ds, 0);
        riff_chunk(&mut v, b"ds64", &ds);
    }
    riff_chunk(&mut v, b"fmt ", fmt);
    for (id, p) in extra_before {
        riff_chunk(&mut v, id, p);
    }
    v.extend_from_slice(b"data");
    le32(&mut v, if riff == b"RIFF" { data.len() as u32 } else { u32::MAX });
    v.extend_from_slice(data);
    if data.len() % 2 == 1 {
        v.push(0);
    }
    v.extend_from_slice(trailer);
    let total = v.len() as u64 - 8;
    if riff == b"RIFF" {
        v[4..8].copy_from_slice(&(total as u32).to_le_bytes());
    } else {
        v[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
        v[20..28].copy_from_slice(&total.to_le_bytes());
    }
    v
}

const W64_RIFF: [u8; 16] = [b'r', b'i', b'f', b'f', 0x2e, 0x91, 0xcf, 0x11, 0xa5, 0xd6, 0x28, 0xdb, 0x04, 0xc1, 0x00, 0x00];
const W64_WAVE: [u8; 16] = [b'w', b'a', b'v', b'e', 0xf3, 0xac, 0xd3, 0x11, 0x8c, 0xd1, 0x00, 0xc0, 0x4f, 0x8e, 0xdb, 0x8a];
const W64_FMT: [u8; 16] = [b'f', b'm', b't', b' ', 0xf3, 0xac, 0xd3, 0x11, 0x8c, 0xd1, 0x00, 0xc0, 0x4f, 0x8e, 0xdb, 0x8a];
const W64_DATA: [u8; 16] = [b'd', b'a', b't', b'a', 0xf3, 0xac, 0xd3, 0x11, 0x8c, 0xd1, 0x00, 0xc0, 0x4f, 0x8e, 0xdb, 0x8a];
const W64_JUNK: [u8; 16] = [b'j', b'u', b'n', b'k', 0xf3, 0xac, 0xd3, 0x11, 0x8c, 0xd1, 0x00, 0xc0, 0x4f, 0x8e, 0xdb, 0x8a];

fn w64_chunk(v: &mut Vec<u8>, guid: &[u8; 16], p: &[u8]) {
    v.extend_from_slice(guid);
    le64(v, 24 + p.len() as u64);
    v.extend_from_slice(p);
    while v.len() % 8 != 0 {
        v.push(0);
    }
}

fn w64(fmt: &[u8], data: &[u8], trailer_junk: bool) -> Vec<u8> {
    let mut v = W64_RIFF.to_vec();
    le64(&mut v, 0);
    v.extend_from_slice(&W64_WAVE);
    w64_chunk(&mut v, &W64_FMT, fmt);
    w64_chunk(&mut v, &W64_JUNK, b"some junk payload of odd length");
    w64_chunk(&mut v, &W64_DATA, data);
    if trailer_junk {
        w64_chunk(&mut v, &W64_JUNK, b"after the data");
    }
    let n = v.len() as u64;
    v[16..24].copy_from_slice(&n.to_le_bytes());
    v
}

/// DSD bytes from a 1st-order sigma-delta of a sine, plus some randomness.
fn dsd(bytes_per_ch: usize, ch: usize, seed: u64) -> Vec<Vec<u8>> {
    let mut r = Lcg(seed);
    (0..ch)
        .map(|c| {
            let mut acc = 0.0f64;
            (0..bytes_per_ch)
                .map(|i| {
                    let mut b = 0u8;
                    for k in 0..8 {
                        let x = 0.5 * (((i * 8 + k) as f64) * 0.0007 * (c + 1) as f64).sin() + ((r.next() % 100) as f64 - 50.0) * 0.001;
                        let bit = acc < x;
                        acc += if bit { 1.0 } else { -1.0 } - x;
                        b = (b << 1) | bit as u8;
                    }
                    b
                })
                .collect()
        })
        .collect()
}

fn dsf(ch: usize, bits_per_sample: u32, chan_type: u32, samples_per_ch_bits: u64, seed: u64, id3: bool) -> Vec<u8> {
    let bytes_per_ch = samples_per_ch_bits.div_ceil(8) as usize;
    let blocks = bytes_per_ch.div_ceil(4096);
    let chans = dsd(bytes_per_ch, ch, seed);
    let mut data = Vec::new();
    for b in 0..blocks {
        for c in chans.iter() {
            let mut blk = vec![0u8; 4096];
            let s = b * 4096;
            let e = (s + 4096).min(bytes_per_ch);
            for (k, &x) in c[s..e].iter().enumerate() {
                blk[k] = if bits_per_sample == 1 { x.reverse_bits() } else { x };
            }
            data.extend_from_slice(&blk);
        }
    }
    let meta = if id3 { b"ID3\x04\x00\x00\x00\x00\x00\x10TIT2\x00\x00\x00\x06\x00\x00\x03test".to_vec() } else { Vec::new() };
    let mut v = b"DSD ".to_vec();
    le64(&mut v, 28);
    let total = 28 + 52 + 12 + data.len() as u64 + meta.len() as u64;
    le64(&mut v, total);
    le64(&mut v, if id3 { 28 + 52 + 12 + data.len() as u64 } else { 0 });
    v.extend_from_slice(b"fmt ");
    le64(&mut v, 52);
    le32(&mut v, 1);
    le32(&mut v, 0);
    le32(&mut v, chan_type);
    le32(&mut v, ch as u32);
    le32(&mut v, 2_822_400);
    le32(&mut v, bits_per_sample);
    le64(&mut v, samples_per_ch_bits);
    le32(&mut v, 4096);
    le32(&mut v, 0);
    v.extend_from_slice(b"data");
    le64(&mut v, 12 + data.len() as u64);
    v.extend_from_slice(&data);
    v.extend_from_slice(&meta);
    v
}

fn dff_chunk(v: &mut Vec<u8>, id: &[u8; 4], p: &[u8]) {
    v.extend_from_slice(id);
    be64(v, p.len() as u64);
    v.extend_from_slice(p);
    if p.len() % 2 == 1 {
        v.push(0);
    }
}

fn dff(ch: usize, ids: &[&[u8; 4]], bytes_per_ch: usize, cmpr: &[u8; 4], seed: u64) -> Vec<u8> {
    let chans = dsd(bytes_per_ch, ch, seed);
    let mut snd = b"SND ".to_vec();
    let mut fs = Vec::new();
    be32(&mut fs, 2_822_400);
    dff_chunk(&mut snd, b"FS  ", &fs);
    let mut chnl = Vec::new();
    be16(&mut chnl, ch as u16);
    for id in ids {
        chnl.extend_from_slice(*id);
    }
    dff_chunk(&mut snd, b"CHNL", &chnl);
    let mut c = cmpr.to_vec();
    c.extend_from_slice(b"\x0enot compressed\x00");
    dff_chunk(&mut snd, b"CMPR", &c);
    let mut body = b"DSD ".to_vec();
    let mut fver = Vec::new();
    be32(&mut fver, 0x0105_0000);
    dff_chunk(&mut body, b"FVER", &fver);
    dff_chunk(&mut body, b"PROP", &snd);
    let mut data = Vec::new();
    for i in 0..bytes_per_ch {
        for c in &chans {
            data.push(c[i]);
        }
    }
    dff_chunk(&mut body, if cmpr == b"DSD " { b"DSD " } else { b"DST " }, &data);
    dff_chunk(&mut body, b"COMT", b"\x00\x01comment chunk after the audio!");
    let mut v = b"FRM8".to_vec();
    be64(&mut v, body.len() as u64);
    v.extend_from_slice(&body);
    v
}

fn write_corpus(dir: &Path) -> Vec<(&'static str, &'static str)> {
    std::fs::create_dir_all(dir.join("sub")).unwrap();
    let mut expect = Vec::new();
    let mut put = |name: &'static str, data: Vec<u8>, status: &'static str| {
        std::fs::write(dir.join(name), data).unwrap();
        expect.push((name, status));
    };
    // RIFF family
    let bext = vec![b'b'; 602];
    let ixml = b"<?xml version=\"1.0\"?><BWFXML><PROJECT>x</PROJECT></BWFXML>".to_vec();
    put("riff_ext51_24.wav", wav(b"RIFF", &fmt_chunk(6, 48000, 3, 24, 1, Some((24, 0x3f))), &pcm(30_000, 6, 3, 0, 1), &[(b"bext", bext.clone()), (b"iXML", ixml.clone())], b"LIST\x04\x00\x00\x00INFO"), "ok");
    put("riff_u8_mono.bwf", wav(b"RIFF", &fmt_chunk(1, 22050, 1, 8, 1, None), &pcm(20_001, 1, 1, 0, 2), &[(b"bext", bext.clone())], b""), "ok");
    put("rf64_20in24_stereo.rf64", wav(b"RF64", &fmt_chunk(2, 96000, 3, 24, 1, Some((20, 3))), &pcm(40_000, 2, 3, 4, 3), &[(b"axml", b"<ebuCoreMain/>".to_vec()), (b"chna", vec![0; 44])], b"trailing garbage \x01\x02"), "ok");
    // valid bits 20 but the low bits are NOT zero: must be coded with all 24 bits
    put("bw64_bad_padding.wav", wav(b"BW64", &fmt_chunk(2, 48000, 3, 24, 1, Some((20, 3))), &pcm(10_000, 2, 3, 0, 4), &[], b""), "ok");
    // 4676 frames of digital silence, then 1433 frames of -1: the x86-64 assembly and the
    // portable C log2buffer() of libwavpack choose different filters for this in high mode,
    // so the streams are identical only with log2_portable set to match the build
    let mut quiet = vec![0u8; 4676 * 4];
    quiet.resize((4676 + 1433) * 4, 0xff);
    put("riff_quiet_lowbits.wav", wav(b"RIFF", &fmt_chunk(2, 44100, 2, 16, 1, None), &quiet, &[], b""), "ok");
    put("riff_float_odd.wav", wav(b"RIFF", &fmt_chunk(1, 44100, 4, 32, 3, None), &pcm(12_345, 1, 4, 0, 5), &[(b"odd!", b"abc".to_vec())], b"zz"), "ok");
    // Wave64
    put("w64_stereo24.w64", w64(&fmt_chunk(2, 48000, 3, 24, 1, None), &pcm(25_001, 2, 3, 0, 6), true), "ok");
    put("w64_mono16.w64", w64(&fmt_chunk(1, 44100, 2, 16, 1, None), &pcm(9_999, 1, 2, 0, 7), false), "ok");
    // DSF: LSB first with a partial last block and ID3 metadata; 5.1 MSB first
    put("dsd64_stereo_lsb.dsf", dsf(2, 1, 2, 4096 * 8 * 3 + 1000, 8, true), "ok");
    put("dsd64_51_msb.dsf", dsf(6, 8, 7, 4096 * 8 * 2, 9, false), "ok");
    // DSDIFF
    put("dsd64_stereo.dff", dff(2, &[b"SLFT", b"SRGT"], 30_001, b"DSD ", 10), "ok");
    put("dsd64_51.dff", dff(6, &[b"SLFT", b"SRGT", b"C   ", b"LFE ", b"LS  ", b"RS  "], 12_000, b"DSD ", 11), "ok");
    put("dst.dff", dff(2, &[b"SLFT", b"SRGT"], 1000, b"DST ", 12), "unsupported");
    // sniffed by header, no audio extension
    put("sub/riff_without_extension", wav(b"RIFF", &fmt_chunk(2, 48000, 2, 16, 1, None), &pcm(5_000, 2, 2, 0, 13), &[], b""), "ok");
    // broken / unsupported
    let mut trunc = wav(b"RIFF", &fmt_chunk(2, 48000, 2, 16, 1, None), &pcm(5_000, 2, 2, 0, 14), &[], b"");
    trunc.truncate(trunc.len() / 2);
    put("truncated.wav", trunc, "ok");
    put("float64.wav", wav(b"RIFF", &fmt_chunk(1, 48000, 8, 64, 3, None), &vec![0u8; 8000], &[], b""), "unsupported");
    put("text.dsf", b"just text".to_vec(), "unsupported");
    put("already.wv", b"wvpk not really".to_vec(), "skipped-wv");
    std::fs::write(dir.join("notes.txt"), b"ignored").unwrap();
    #[cfg(unix)]
    let _ = std::os::unix::fs::symlink("/etc/hostname", dir.join("link.wav"));
    expect
}

fn records(report: &Path) -> Vec<Value> {
    let v: Value = serde_json::from_str(&std::fs::read_to_string(report).unwrap()).expect("report is valid JSON");
    v["files"].as_array().unwrap().clone()
}

fn tmpdir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("wvcrosscheck-test-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn hand_made_containers() {
    let base = tmpdir("containers");
    let corpus = std::env::var("WVX_KEEP_DIR").map(PathBuf::from).unwrap_or_else(|_| base.join("corpus"));
    let expect = write_corpus(&corpus);
    let tmp = base.join("tmp");
    std::fs::create_dir_all(&tmp).unwrap();
    let report = base.join("report.json");
    let summary = base.join("summary.md");
    let run = |extra: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_wvcrosscheck"))
            .args(["--tmp", tmp.to_str().unwrap(), "--report", report.to_str().unwrap(), "--summary", summary.to_str().unwrap()])
            .args(["--modes", "default,high", "--extra-sample", "3", "--threads", "3"])
            .args(extra)
            .arg(&corpus)
            .output()
            .unwrap();
        let err = String::from_utf8_lossy(&out.stderr).into_owned();
        assert_eq!(out.status.code(), Some(0), "wvcrosscheck failed:\n{err}");
        err
    };
    run(&[]);
    let recs = records(&report);
    for (name, status) in &expect {
        let r = recs.iter().find(|r| r["path"].as_str().unwrap().ends_with(name)).unwrap_or_else(|| panic!("{name} not in the report"));
        assert_eq!(r["status"], *status, "{name}: {r}");
        if *status == "ok" {
            for m in r["modes"].as_array().unwrap() {
                assert_eq!(m["streams_identical"], true, "{name} {}", m["mode"]);
                for d in m["decodes"].as_array().unwrap() {
                    assert!(d.get("skipped").is_some() || d["ok"] == true, "{name}: {d}");
                }
            }
        }
    }
    let find = |n: &str| recs.iter().find(|r| r["path"].as_str().unwrap().ends_with(n)).unwrap().clone();
    assert!(find("bw64_bad_padding.wav").get("valid_bits_padding").is_some());
    assert_eq!(find("dsd64_stereo_lsb.dsf")["container"], "DSF");
    assert_eq!(find("dsd64_51.dff")["channel_mask"], "0x3f");
    assert_eq!(find("w64_stereo24.w64")["container"], "Wave64");
    assert!(recs.iter().all(|r| !r["path"].as_str().unwrap().ends_with("link.wav") && !r["path"].as_str().unwrap().ends_with("notes.txt")));
    let extra = recs.iter().filter(|r| r["modes"].as_array().is_some_and(|m| m.iter().any(|m| m["mode"] == "default-x4"))).count();
    // spread over the candidate files, some of which turn out to be unsupported
    assert!((1..=3).contains(&extra), "--extra-sample 3: {extra}");
    assert!(std::fs::read_to_string(&summary).unwrap().contains("**FATAL mismatches: 0**"));
    assert_eq!(std::fs::read_dir(&tmp).unwrap().count(), 0, "temp directory must be left empty");

    // resume: nothing left to do, every record kept
    let err = run(&["--resume"]);
    assert!(err.contains("0 files to check"), "{err}");
    assert_eq!(records(&report).len(), recs.len());
    let _ = std::fs::remove_dir_all(&base);
}

/// A file whose trailer (a 20 MB chunk after the audio, like Pro Tools' `DGDA`) is larger than
/// libwavpack's reader keeps: libwavpack's rebuild is cut short exactly where its rules say,
/// wavpack-rs rebuilds it exactly, so the file is a `limit`, not FATAL.
#[test]
fn big_trailer_is_a_limit() {
    let base = tmpdir("trailer");
    let corpus = base.join("corpus");
    std::fs::create_dir_all(&corpus).unwrap();
    let mut trailer = Vec::new();
    riff_chunk(&mut trailer, b"DGDA", &(0..20_000_000u32).map(|i| (i * 7 + 3) as u8).collect::<Vec<_>>());
    riff_chunk(&mut trailer, b"_PMX", b"<x:xmpmeta/>");
    let file = wav(b"RIFF", &fmt_chunk(2, 48000, 3, 24, 1, None), &pcm(48_000, 2, 3, 0, 21), &[], &trailer);
    std::fs::write(corpus.join("big_trailer.wav"), &file).unwrap();
    let tmp = base.join("tmp");
    std::fs::create_dir_all(&tmp).unwrap();
    let (report, summary) = (base.join("report.json"), base.join("summary.md"));
    let out = Command::new(env!("CARGO_BIN_EXE_wvcrosscheck"))
        .args(["--tmp", tmp.to_str().unwrap(), "--report", report.to_str().unwrap(), "--summary", summary.to_str().unwrap()])
        .args(["--modes", "default", "--all-decodes"])
        .arg(&corpus)
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0), "wvcrosscheck failed:\n{}", String::from_utf8_lossy(&out.stderr));
    let recs = records(&report);
    let r = &recs[0];
    assert_eq!(r["status"], "limit", "{r}");
    assert_eq!(r["trailer_bytes"], trailer.len() as u64);
    let m = &r["modes"][0];
    assert_eq!(m["streams_identical"], true);
    assert_eq!(m["fatal"], false);
    let header_audio = (file.len() - trailer.len()) as u64;
    for d in m["decodes"].as_array().unwrap() {
        if d["path"].as_str().unwrap().ends_with("-> Rust") {
            assert_eq!(d["ok"], true, "{d}");
        } else {
            assert_eq!(d["ok"], false, "{d}");
            assert_eq!(d["first_diff_region"], "trailer", "{d}");
            assert_eq!(d["rebuilt_bytes"], header_audio + 17_000_000, "{d}");
            let limit = d["limit"].as_str().unwrap_or_else(|| panic!("no limit: {d}"));
            assert!(limit.contains(&format!("keeps only 17000000 of the {} bytes", trailer.len())), "{limit}");
        }
    }
    let md = std::fs::read_to_string(&summary).unwrap();
    assert!(md.contains("**FATAL mismatches: 0**") && md.contains("libwavpack format limits (not fatal): 2"), "{md}");
    assert_eq!(std::fs::read_dir(&tmp).unwrap().count(), 0, "temp directory must be left empty");
    let _ = std::fs::remove_dir_all(&base);
}
