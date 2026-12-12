// Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic)
// SPDX-License-Identifier: BSD-3-Clause

//! Integration test: writes small RIFF / RF64 / Wave64 / AIFF / AIFF-C / DSF / DSDIFF files
//! (`wavpack_container::testfiles::corpus()`, plus broken and non-audio ones), runs the wvcrosscheck binary over them and checks the
//! report: 0 FATAL, every container recognised, the expected files unsupported, temp
//! directory left empty, `--resume` skipping what is done.
//!
//! Set `WVX_KEEP_DIR=/some/dir` to keep the generated files there.

use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::Value;

use wavpack_container::testfiles::{corpus, fmt_chunk, pcm, riff_chunk, wav, Expect};

fn write_corpus(dir: &Path) -> Vec<(&'static str, &'static str)> {
    std::fs::create_dir_all(dir.join("sub")).unwrap();
    let mut expect = Vec::new();
    for (name, data, what) in corpus() {
        std::fs::write(dir.join(name), data).unwrap();
        // a file with an audio extension that is not an audio container is "unsupported"
        expect.push((name, if what == Expect::Audio { "ok" } else { "unsupported" }));
    }
    std::fs::write(dir.join("already.wv"), b"wvpk not really").unwrap();
    expect.push(("already.wv", "skipped-wv"));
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
    assert_eq!(find("aifc_sowt_16.aif")["container"], "AIFF-C");
    assert_eq!(find("aiff_mono8.aiff")["container"], "AIFF");
    assert_eq!(find("aifc_fl32.aif")["float"], true);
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

/// Multichannel files against the official `wavpack` program (skipped without wavpack
/// 5.8.1 on the PATH): every mode's wv(R) must be byte-identical to the CLI's `.wv` and
/// have its channel mask. Extensible headers with `dwChannelMask` 0 and DSDIFF without
/// speaker names (3..=18 channels) are compared with `wavpack --channel-order=FL,FR,...`;
/// a stream with mask 0 there is what FFmpeg refuses.
#[test]
fn channel_masks_match_the_cli() {
    let ok = Command::new("wavpack").arg("--version").output().is_ok_and(|o| String::from_utf8_lossy(&o.stdout).lines().any(|l| l.trim() == "wavpack 5.8.1"));
    if !ok {
        println!("SKIPPED: no wavpack 5.8.1 on the PATH");
        return;
    }
    let base = tmpdir("masks");
    let corpus = base.join("corpus");
    std::fs::create_dir_all(&corpus).unwrap();
    let files: Vec<(&str, Vec<u8>, &str)> = vec![
        ("pcm8.wav", wav(b"RIFF", &fmt_chunk(8, 48000, 3, 24, 1, None), &pcm(9000, 8, 3, 0, 1), &[], b""), "0xff"),
        ("pcm6_16.wav", wav(b"RIFF", &fmt_chunk(6, 48000, 2, 16, 1, None), &pcm(9000, 6, 2, 0, 2), &[], b""), "0x3f"),
        ("ext0_8.wav", wav(b"RIFF", &fmt_chunk(8, 48000, 3, 24, 1, Some((24, 0))), &pcm(9000, 8, 3, 0, 3), &[], b""), "0xff"),
        ("ext0_6.wav", wav(b"RIFF", &fmt_chunk(6, 48000, 3, 24, 1, Some((24, 0))), &pcm(9000, 6, 3, 0, 4), &[], b""), "0x3f"),
        ("ext_63f.wav", wav(b"RIFF", &fmt_chunk(8, 48000, 3, 24, 1, Some((24, 0x63f))), &pcm(9000, 8, 3, 0, 5), &[], b""), "0x63f"),
        ("ext_3f_of_8.wav", wav(b"RIFF", &fmt_chunk(8, 48000, 3, 24, 1, Some((24, 0x3f))), &pcm(9000, 8, 3, 0, 6), &[], b""), "0x3f"),
        ("pcm20.wav", wav(b"RIFF", &fmt_chunk(20, 48000, 2, 16, 1, None), &pcm(3000, 20, 2, 0, 7), &[], b""), "0x3ffff"),
        ("ext0_20.wav", wav(b"RIFF", &fmt_chunk(20, 48000, 2, 16, 1, Some((16, 0))), &pcm(3000, 20, 2, 0, 8), &[], b""), "0x0"),
        ("ext0_8.w64", wavpack_container::testfiles::w64(&fmt_chunk(8, 48000, 3, 24, 1, Some((24, 0))), &pcm(9000, 8, 3, 0, 9), false), "0xff"),
        ("aiff8.aif", wavpack_container::testfiles::aiff(None, 8, 16, 48000, &wavpack_container::testfiles::pcm_aiff(9000, 8, 2, 0, 10, false), 0, &[], b""), "0xff"),
        ("dsd_51.dff", wavpack_container::testfiles::dff(6, &[b"SLFT", b"SRGT", b"C   ", b"LFE ", b"LS  ", b"RS  "], 9000, b"DSD ", 11), "0x3f"),
    ];
    for (n, d, _) in &files {
        std::fs::write(corpus.join(n), d).unwrap();
    }
    let tmp = base.join("tmp");
    std::fs::create_dir_all(&tmp).unwrap();
    let (report, summary) = (base.join("report.json"), base.join("summary.md"));
    let out = Command::new(env!("CARGO_BIN_EXE_wvcrosscheck"))
        .args(["--tmp", tmp.to_str().unwrap(), "--report", report.to_str().unwrap(), "--summary", summary.to_str().unwrap()])
        .args(["--modes", "default,fast,high-x2", "--cli", "wavpack"])
        .arg(&corpus)
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0), "wvcrosscheck failed:\n{}", String::from_utf8_lossy(&out.stderr));
    let recs = records(&report);
    for (n, _, mask) in &files {
        let r = recs.iter().find(|r| r["path"].as_str().unwrap().ends_with(n)).unwrap_or_else(|| panic!("{n} not in the report"));
        assert_eq!(r["status"], "ok", "{n}: {r}");
        for m in r["modes"].as_array().unwrap() {
            let c = &m["cli"];
            assert_eq!(c["identical"], true, "{n} {}: {c}", m["mode"]);
            assert_eq!(c["mask_match"], true, "{n}: {c}");
            assert_eq!(c["channel_mask_rust"], *mask, "{n}: {c}");
            if n.starts_with("ext0_") && *mask != "0x0" {
                // the CLI without --channel-order writes mask 0
                assert_eq!(c["channel_mask_cli_plain"], "0x0", "{n}: {c}");
            }
        }
    }
    let s = std::fs::read_to_string(&summary).unwrap();
    assert!(s.contains("- byte-identical to wv(R): 33\n"), "{s}");
    assert_eq!(std::fs::read_dir(&tmp).unwrap().count(), 0, "temp directory must be left empty");
    let _ = std::fs::remove_dir_all(&base);
}

/// `WAVPACK_TEST_MANY_CHANNELS=1` (slow, about 1 GB of temporary files): wav files of 1 to
/// 4096 channels (1..=20, 24, 32, 48, 64, 128, 255, 256, 257, 512, 1024, 2048, 4095, 4096)
/// and ADM BW64 files (axml + chna + dbmd, 2 to 4096 channels; axml of 2 MB, 15 MB and
/// above 16 MB before the audio) through wvcrosscheck: wv(R) byte-identical to libwavpack's
/// stream, every rebuild exact (or, for a header above libwavpack's 16 MiB, a `limit`
/// for both readers at their default of 17 leading metadata blocks), and the CLI's stream and mask wherever the
/// `wavpack` program takes the file (up to 256 channels, header chunks up to 4 MB).
#[test]
fn many_channels_vs_libwavpack() {
    if std::env::var_os("WAVPACK_TEST_MANY_CHANNELS").is_none_or(|v| v == "0") {
        println!("SKIPPED: set WAVPACK_TEST_MANY_CHANNELS=1 to run");
        return;
    }
    let base = std::env::var_os("WAVPACK_TEST_TMPDIR").map(PathBuf::from).unwrap_or_else(|| PathBuf::from(env!("CARGO_TARGET_TMPDIR"))).join("wvx-many");
    let _ = std::fs::remove_dir_all(&base);
    let corpus = base.join("corpus");
    std::fs::create_dir_all(&corpus).unwrap();
    let wav64 = |form: &[u8; 4], fmt: &[u8], data: &[u8], extra: &[(&[u8; 4], Vec<u8>)], ba: usize| {
        let mut v = wav(form, fmt, data, extra, b"");
        v[36..44].copy_from_slice(&((data.len() / ba) as u64).to_le_bytes());
        v
    };
    let chna = |n: usize| {
        let mut v = Vec::new();
        v.extend_from_slice(&(n as u16).to_le_bytes());
        v.extend_from_slice(&(n as u16).to_le_bytes());
        for t in 0..n {
            v.extend_from_slice(&((t + 1) as u16).to_le_bytes());
            v.extend_from_slice(format!("ATU_{:08X}", t + 1).as_bytes());
            v.extend_from_slice(format!("AT_{:08X}_01", 0x0003_1001 + t).as_bytes());
            v.extend_from_slice(format!("AP_{:08X}", 0x0003_1001 + t).as_bytes());
            v.push(0);
        }
        v
    };
    let axml = |size: usize| {
        let mut x = b"<?xml version=\"1.0\"?><ebuCoreMain><!-- ".to_vec();
        x.resize(size.max(60) - 20, b'.');
        x.extend_from_slice(b" --></ebuCoreMain>\n");
        x
    };
    let mut names = Vec::new();
    for n in [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 24, 32, 48, 64, 128, 255, 256, 257, 512, 1024, 2048, 4095, 4096] {
        let name = format!("pcm{n:04}.wav");
        std::fs::write(corpus.join(&name), wav(b"RIFF", &fmt_chunk(n as u16, 48000, 2, 16, 1, None), &pcm(13_000, n, 2, 0, n as u64), &[], b"")).unwrap();
        names.push((name, n));
    }
    for n in [2usize, 6, 10, 16, 64, 118, 128, 256, 1024, 4096] {
        let name = format!("adm{n:04}.wav");
        let ext = if n % 4 == 2 { Some((24, 0)) } else { None };
        std::fs::write(corpus.join(&name), wav64(b"BW64", &fmt_chunk(n as u16, 48000, 3, 24, 1, ext), &pcm(13_000, n, 3, 0, 7 + n as u64), &[(b"axml", axml(4000 + 300 * n)), (b"chna", chna(n)), (b"dbmd", vec![0x11; 500])], 3 * n)).unwrap();
        names.push((name, n));
    }
    for (mb, tag) in [(2usize, "2mb"), (15, "15mb"), (17, "17mb")] {
        let name = format!("adm0128_axml{tag}.wav");
        std::fs::write(corpus.join(&name), wav64(b"RF64", &fmt_chunk(128, 48000, 3, 24, 1, None), &pcm(13_000, 128, 3, 0, mb as u64), &[(b"axml", axml(mb << 20)), (b"chna", chna(128)), (b"dbmd", vec![0x22; 500])], 384)).unwrap();
        names.push((name, 128));
    }
    let tmp = base.join("tmp");
    std::fs::create_dir_all(&tmp).unwrap();
    let (report, summary) = (base.join("report.json"), base.join("summary.md"));
    let out = Command::new(env!("CARGO_BIN_EXE_wvcrosscheck"))
        .args(["--tmp", tmp.to_str().unwrap(), "--report", report.to_str().unwrap(), "--summary", summary.to_str().unwrap()])
        .args(["--modes", "default", "--threads", "2", "--all-decodes"])
        .arg(&corpus)
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(0), "wvcrosscheck failed:\n{}", String::from_utf8_lossy(&out.stderr));
    let recs = records(&report);
    for (name, n) in &names {
        let r = recs.iter().find(|r| r["path"].as_str().unwrap().ends_with(name.as_str())).unwrap_or_else(|| panic!("{name} not in the report"));
        let m = &r["modes"][0];
        assert_eq!(r["channels"], *n as u64, "{name}");
        assert_eq!(m["streams_identical"], true, "{name}: {m}");
        let big_header = name.ends_with("17mb.wav");
        assert_eq!(r["status"], if big_header { "limit" } else { "ok" }, "{name}: {r}");
        for d in m["decodes"].as_array().unwrap() {
            // a header above 17 metadata blocks is beyond both readers' default limit
            // (wvtools raises wavpack-rs's); wvcrosscheck classifies it as a limit
            if !big_header {
                assert_eq!(d["ok"], true, "{name}: {d}");
            }
        }
        if let Some(c) = m.get("cli") {
            if *n <= 256 && !name.contains("15mb") && !big_header {
                assert_eq!(c["identical"], true, "{name}: {c}");
            } else {
                assert!(c.get("refused").is_some(), "{name}: the CLI takes at most 256 channels and 4 MB header chunks: {c}");
            }
        }
        println!("  {name}: {n} ch, mask {}, status {}, CLI {}", r["channel_mask"], r["status"], m.get("cli").map(|c| if c["identical"] == true { "identical".to_string() } else { format!("{}", c["refused"]) }).unwrap_or_else(|| "-".into()));
    }
    assert_eq!(std::fs::read_dir(&tmp).unwrap().count(), 0, "temp directory must be left empty");
    let _ = std::fs::remove_dir_all(&base);
}
