// Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic).
// SPDX-License-Identifier: BSD-3-Clause

//! Channel masks against the official `wavpack` program (5.8.1, the same build as the
//! linked libwavpack, as `ci/build-libwavpack.sh` installs them).
//!
//! For multichannel files of every container (WAV non-extensible and extensible with mask
//! 0, a real mask, a mask with fewer or more speakers than channels, more than 18
//! channels; RF64/BW64; Wave64; AIFF/AIFF-C; DSF; DSDIFF with and without speaker names)
//! the `.wv` that wavpack-rs writes from [`wavpack_container::Layout::encode_config`] must
//! be **byte-identical** to the one `wavpack` writes, and both must decode to the same
//! channel mask:
//!
//! * when the CLI derives a mask from the header ([`Layout::channel_mask`] != 0, or 0 with
//!   at most 2 or more than 18 channels): `wavpack FILE`;
//! * when it derives 0 for 3..=18 channels (extensible header with `dwChannelMask` 0,
//!   DSDIFF without speaker names): `wavpack --channel-order=FL,FR,FC,...` (the first n
//!   speakers), the mask [`wavpack_container::default_channel_mask`] gives. Plain
//!   `wavpack FILE` writes mask 0 there; that stream must equal ours with
//!   `channel_mask = Some(Layout::channel_mask)`.
//!
//! A header mask with more speakers than channels is kept by the CLI too, but the stream
//! it makes is refused by libwavpack's reader ("not compatible with this version of
//! WavPack file") and by wavpack-rs; the test checks that as well.
//!
//! A second test decodes the `.wv` files with FFmpeg when `ffmpeg` is on the PATH (FFmpeg
//! refuses WavPack streams with more than 2 channels and mask 0, or a mask whose speaker
//! count is not the channel count) and requires the exact samples back for every file whose
//! mask names exactly its channels.
//!
//! `WAVPACK_CLI=/path/to/wavpack` selects the program (default: `wavpack` on the PATH).
//! Without it, or with another version than 5.8.1, the tests print SKIPPED and pass.

use std::path::{Path, PathBuf};
use std::process::Command;

use wavpack_container::testfiles::{aiff, be16, be32, dff_chunk, dsf, fmt_chunk, le16, pcm, pcm_aiff, w64, wav};
use wavpack_container::{default_channel_mask, Layout, Parsed};
use wavpack_rs::Mode;

const SPEAKERS: [&str; 18] = ["FL", "FR", "FC", "LFE", "BL", "BR", "FLC", "FRC", "BC", "SL", "SR", "TC", "TFL", "TFC", "TFR", "TBL", "TBC", "TBR"];

fn tmpdir(name: &str) -> PathBuf {
    let candidates = [std::env::var_os("WAVPACK_TEST_TMPDIR").map(PathBuf::from), Some(PathBuf::from(env!("CARGO_TARGET_TMPDIR")))];
    for base in candidates.into_iter().flatten() {
        let d = base.join(name);
        if std::fs::create_dir_all(&d).is_ok() {
            return d;
        }
    }
    let d = std::env::temp_dir().join(format!("wavpack-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// The `wavpack` program, if it is version 5.8.1.
fn cli() -> Option<PathBuf> {
    let p = std::env::var_os("WAVPACK_CLI").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("wavpack"));
    let out = Command::new(&p).arg("--version").output().ok()?;
    let v = String::from_utf8_lossy(&out.stdout).to_string();
    if v.lines().any(|l| l.trim() == "wavpack 5.8.1") {
        Some(p)
    } else {
        println!("SKIPPED: {} is not wavpack 5.8.1 ({:?})", p.display(), v.lines().next());
        None
    }
}

/// One test file: name (its extension is stored), contents, the mask the stream must
/// have.
struct Case {
    name: String,
    data: Vec<u8>,
    mask: u32,
}

fn fmt18(ch: u16, rate: u32, bytes: u16) -> Vec<u8> {
    let mut f = fmt_chunk(ch, rate, bytes, bytes * 8, 1, None);
    le16(&mut f, 0); // cbSize 0
    f
}

/// An RF64/BW64 file as [`wav`] builds it, with the ds64 sample count filled in (the CLI
/// requires it).
fn wav64(form: &[u8; 4], fmt: &[u8], data: &[u8], extra: &[(&[u8; 4], Vec<u8>)], block_align: usize) -> Vec<u8> {
    let mut v = wav(form, fmt, data, extra, b"");
    v[36..44].copy_from_slice(&((data.len() / block_align) as u64).to_le_bytes());
    v
}

fn float_data(frames: usize, ch: usize) -> Vec<u8> {
    let mut v = Vec::with_capacity(frames * ch * 4);
    for i in 0..frames {
        for c in 0..ch {
            let x = 0.5 * ((i as f32) * 0.011 * (c + 1) as f32).sin();
            v.extend_from_slice(&x.to_le_bytes());
        }
    }
    v
}

/// A DSDIFF file whose `CHNL` chunk names `ids` (possibly fewer than `ch`).
fn dff_named(ch: usize, ids: &[&[u8; 4]], bytes_per_ch: usize, seed: u64) -> Vec<u8> {
    if ids.len() == ch {
        return wavpack_container::testfiles::dff(ch, ids, bytes_per_ch, b"DSD ", seed);
    }
    // testfiles::dff writes CHNL with the ids given; build it here for partial names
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
    let mut c = b"DSD ".to_vec();
    c.extend_from_slice(b"\x0enot compressed\x00");
    dff_chunk(&mut snd, b"CMPR", &c);
    let chans = wavpack_container::testfiles::dsd(bytes_per_ch, ch, seed);
    let mut data = Vec::with_capacity(bytes_per_ch * ch);
    for i in 0..bytes_per_ch {
        for c in chans.iter() {
            data.push(c[i]);
        }
    }
    let mut body = b"DSD ".to_vec();
    let mut fver = Vec::new();
    be32(&mut fver, 0x0105_0000);
    dff_chunk(&mut body, b"FVER", &fver);
    dff_chunk(&mut body, b"PROP", &snd);
    dff_chunk(&mut body, b"DSD ", &data);
    let mut v = b"FRM8".to_vec();
    v.extend_from_slice(&(body.len() as u64).to_be_bytes());
    v.extend_from_slice(&body);
    v
}

fn cases() -> Vec<Case> {
    let mut v = Vec::new();
    let mut add = |name: String, data: Vec<u8>, mask: u32| v.push(Case { name, data, mask });
    let frames = 6000;
    // WAV, non-extensible (16-byte and 18-byte fmt chunk): the default mask
    for ch in [1u16, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 18] {
        add(format!("pcm{ch}.wav"), wav(b"RIFF", &fmt_chunk(ch, 48000, 2, 16, 1, None), &pcm(frames, ch as usize, 2, 0, ch as u64), &[], b""), default_channel_mask(ch as u32));
    }
    add("pcm6_fmt18.wav".into(), wav(b"RIFF", &fmt18(6, 48000, 3), &pcm(frames, 6, 3, 0, 61), &[], b""), 0x3f);
    add("pcm8_24.wav".into(), wav(b"RIFF", &fmt_chunk(8, 48000, 3, 24, 1, None), &pcm(frames, 8, 3, 0, 81), &[(b"bext", vec![b'b'; 602])], b""), 0xff);
    // more than 18 channels: 0x3FFFF (18 speakers, the rest unassigned)
    for ch in [19u16, 20, 24] {
        add(format!("pcm{ch}.wav"), wav(b"RIFF", &fmt_chunk(ch, 48000, 2, 16, 1, None), &pcm(2000, ch as usize, 2, 0, ch as u64), &[], b""), 0x3ffff);
    }
    // WAV extensible with dwChannelMask 0: filled for 3..=18 channels
    for ch in [2u16, 3, 6, 8, 12, 18] {
        let m = if ch <= 2 { 0 } else { default_channel_mask(ch as u32) };
        add(format!("ext0_{ch}.wav"), wav(b"RIFF", &fmt_chunk(ch, 48000, 3, 24, 1, Some((24, 0))), &pcm(frames, ch as usize, 3, 0, 100 + ch as u64), &[], b""), m);
    }
    add("ext0_8_20in24.wav".into(), wav(b"RIFF", &fmt_chunk(8, 96000, 3, 24, 1, Some((20, 0))), &pcm(frames, 8, 3, 4, 120), &[], b""), 0xff);
    add("ext0_8_float.wav".into(), wav(b"RIFF", &fmt_chunk(8, 48000, 4, 32, 3, Some((32, 0))), &float_data(frames, 8), &[], b""), 0xff);
    add("ext0_20.wav".into(), wav(b"RIFF", &fmt_chunk(20, 48000, 2, 16, 1, Some((16, 0))), &pcm(2000, 20, 2, 0, 120), &[], b""), 0);
    // WAV extensible with a mask: kept as it is, whatever its speaker count
    for (ch, mask) in [(6u16, 0x3fu32), (6, 0x60f), (8, 0x63f), (8, 0x3f), (4, 0x3f), (8, 0x3), (24, 0x3ffff), (3, 0x8000_0007)] {
        add(format!("ext{ch}_{mask:x}.wav"), wav(b"RIFF", &fmt_chunk(ch, 48000, 3, 24, 1, Some((24, mask))), &pcm(2000, ch as usize, 3, 0, mask as u64), &[], b""), mask);
    }
    // RF64 / BW64
    add("rf64_ext0_8.wav".into(), wav64(b"RF64", &fmt_chunk(8, 48000, 3, 24, 1, Some((24, 0))), &pcm(frames, 8, 3, 0, 130), &[], 24), 0xff);
    add("bw64_pcm6.wav".into(), wav64(b"BW64", &fmt_chunk(6, 48000, 2, 16, 1, None), &pcm(frames, 6, 2, 0, 131), &[(b"chna", vec![0; 44])], 12), 0x3f);
    add("bw64_ext_63f.wav".into(), wav64(b"BW64", &fmt_chunk(8, 48000, 3, 24, 1, Some((24, 0x63f))), &pcm(frames, 8, 3, 0, 132), &[], 24), 0x63f);
    // Wave64
    add("w64_pcm8.w64".into(), w64(&fmt_chunk(8, 48000, 3, 24, 1, None), &pcm(frames, 8, 3, 0, 140), true), 0xff);
    add("w64_fmt18_6.w64".into(), w64(&fmt18(6, 48000, 2), &pcm(frames, 6, 2, 0, 141), false), 0x3f);
    add("w64_ext0_8.w64".into(), w64(&fmt_chunk(8, 48000, 3, 24, 1, Some((24, 0))), &pcm(frames, 8, 3, 0, 142), false), 0xff);
    add("w64_ext_60f.w64".into(), w64(&fmt_chunk(6, 48000, 3, 24, 1, Some((24, 0x60f))), &pcm(frames, 6, 3, 0, 143), false), 0x60f);
    add("w64_pcm20.w64".into(), w64(&fmt_chunk(20, 48000, 2, 16, 1, None), &pcm(2000, 20, 2, 0, 144), false), 0x3ffff);
    // AIFF / AIFF-C: always the default mask
    add("aiff8.aif".into(), aiff(None, 8, 24, 48000, &pcm_aiff(frames, 8, 3, 0, 150, false), 0, &[], b""), 0xff);
    add("aifc_none6.aifc".into(), aiff(Some(b"NONE"), 6, 16, 48000, &pcm_aiff(frames, 6, 2, 0, 151, false), 0, &[], b""), 0x3f);
    add("aiff3.aif".into(), aiff(None, 3, 16, 44100, &pcm_aiff(frames, 3, 2, 0, 152, false), 0, &[], b""), 0x7);
    add("aiff20.aif".into(), aiff(None, 20, 16, 48000, &pcm_aiff(2000, 20, 2, 0, 153, false), 0, &[], b""), 0x3ffff);
    // DSF: from the channel type
    add("dsf51.dsf".into(), dsf(6, 8, 7, 4096 * 8 * 2, 160, false), 0x3f);
    add("dsf4.dsf".into(), dsf(4, 1, 5, 4096 * 8, 161, false), 0x0f);
    // DSDIFF: the named speakers; none named -> 0 -> filled
    add("dff51.dff".into(), dff_named(6, &[b"SLFT", b"SRGT", b"C   ", b"LFE ", b"LS  ", b"RS  "], 6000, 170), 0x3f);
    add("dff4_unnamed.dff".into(), dff_named(4, &[], 6000, 171), 0xf);
    add("dff3_partial.dff".into(), dff_named(3, &[b"SLFT", b"SRGT"], 6000, 172), 0x3);
    add("dff2_unnamed.dff".into(), dff_named(2, &[], 6000, 173), 0);
    v
}

fn layout(path: &Path) -> Layout {
    let f = std::fs::File::open(path).unwrap();
    match wavpack_container::parse(&f, f.metadata().unwrap().len(), &wavpack_container::head(&f)) {
        Parsed::Audio(l) => l,
        other => panic!("{}: {other:?}", path.display()),
    }
}

/// The `.wv` wavpack-rs writes for `path` with `cfg` (header and trailer stored).
fn encode(path: &Path, l: &Layout, mut cfg: wavpack_rs::EncodeConfig) -> Vec<u8> {
    let data = std::fs::read(path).unwrap();
    cfg.wrapper_header = Some(data[..l.audio_off as usize].to_vec());
    let trailer = &data[l.trailer_off() as usize..];
    cfg.wrapper_trailer = (!trailer.is_empty()).then(|| trailer.to_vec());
    cfg.file_extension = Some(path.extension().unwrap().to_string_lossy().into_owned());
    cfg.log2_portable = wavpack_oracle::log2_portable();
    let mut s = Vec::new();
    wavpack_container::samples::to_samples(l.fmt, l.channels as usize, &data[l.audio_off as usize..l.trailer_off() as usize], &mut s);
    wavpack_rs::encode_with(&s, &cfg).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn run_cli(cli: &Path, src: &Path, out: &Path, args: &[String]) -> Vec<u8> {
    let o = Command::new(cli).args(["-q", "-y"]).args(args).arg(src).arg("-o").arg(out).output().unwrap();
    assert!(o.status.success(), "wavpack {args:?} {}: {}", src.display(), String::from_utf8_lossy(&o.stderr));
    std::fs::read(out).unwrap()
}

fn mask_of(wv: &[u8]) -> u32 {
    wavpack_rs::decode(wv).unwrap().1.channel_mask
}

/// The CLI options that make `wavpack` write what `encode_config` asks for.
fn channel_order_args(l: &Layout) -> Vec<String> {
    if l.encode_channel_mask() != l.channel_mask {
        vec![format!("--channel-order={}", SPEAKERS[..l.channels as usize].join(","))]
    } else {
        Vec::new()
    }
}

#[test]
fn channel_mask_byte_identical_to_cli() {
    let Some(cli) = cli() else {
        println!("SKIPPED: no wavpack 5.8.1 program (set WAVPACK_CLI or put it on the PATH)");
        return;
    };
    let dir = tmpdir("channel_mask_cli");
    let mut n = 0;
    for (i, c) in cases().iter().enumerate() {
        let src = dir.join(&c.name);
        std::fs::write(&src, &c.data).unwrap();
        let l = layout(&src);
        // a few modes on some files (the mask code is the same for all)
        let modes: &[(Mode, &str)] = if i % 4 == 0 { &[(Mode::Default, ""), (Mode::High, "-h"), (Mode::Fast, "-f")] } else { &[(Mode::Default, "")] };
        for &(mode, flag) in modes {
            let mut args: Vec<String> = channel_order_args(&l);
            if !flag.is_empty() {
                args.push(flag.into());
            }
            let ours = encode(&src, &l, l.encode_config(mode));
            let theirs = run_cli(&cli, &src, &dir.join("cli.wv"), &args);
            assert!(ours == theirs, "{} {args:?}: .wv differs from the CLI's ({:?})", c.name, wavpack_oracle::first_block_difference(&ours, &theirs).map(|d| d.block));
            if c.mask.count_ones() > l.channels {
                // more speakers than channels: the CLI keeps the mask, and its stream is one
                // that neither libwavpack nor wavpack-rs reads back ("not compatible")
                assert!(wavpack_rs::decode(&ours).is_err(), "{}", c.name);
                assert!(wavpack_oracle::oracle_decode(&theirs, None, 0).is_err(), "{}", c.name);
                n += 1;
                continue;
            }
            assert_eq!(mask_of(&ours), mask_of(&theirs), "{}", c.name);
            assert_eq!(mask_of(&ours), c.mask, "{}: mask 0x{:x}, expected 0x{:x}", c.name, mask_of(&ours), c.mask);
            n += 1;
            // the CLI without --channel-order: Layout::channel_mask is exactly its mask
            if !args.iter().any(|a| a.starts_with("--channel-order")) {
                continue;
            }
            let mut cfg = l.encode_config(mode);
            cfg.channel_mask = Some(l.channel_mask);
            let ours = encode(&src, &l, cfg);
            let plain: Vec<String> = args.iter().filter(|a| !a.starts_with("--channel-order")).cloned().collect();
            let theirs = run_cli(&cli, &src, &dir.join("cli.wv"), &plain);
            assert!(ours == theirs, "{} {plain:?} (header mask): .wv differs from the CLI's", c.name);
            assert_eq!(mask_of(&theirs), l.channel_mask, "{}", c.name);
            assert_eq!(l.channel_mask, 0, "{}", c.name);
            n += 1;
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    println!("channel_mask_byte_identical_to_cli: {n} encodes byte-identical to {}", cli.display());
}

/// FFmpeg reads what we write: every multichannel `.wv` whose mask names exactly its
/// channels decodes to the source samples (FFmpeg's `wavpack` decoder, 32-bit output).
#[test]
fn ffmpeg_reads_multichannel() {
    if Command::new("ffmpeg").arg("-version").output().is_err() {
        println!("SKIPPED: ffmpeg not found on the PATH");
        return;
    }
    let version = Command::new("ffmpeg").arg("-version").output().unwrap();
    let version = String::from_utf8_lossy(&version.stdout).lines().next().unwrap_or("").to_string();
    let dir = tmpdir("channel_mask_ffmpeg");
    let (mut ok, mut refused) = (0, Vec::new());
    for c in cases() {
        let src = dir.join(&c.name);
        std::fs::write(&src, &c.data).unwrap();
        let l = layout(&src);
        if l.is_dsd() || l.channel_mask.count_ones() > l.channels {
            continue; // FFmpeg's WavPack decoder has its own DSD path; PCM is what matters here
        }
        let wv = encode(&src, &l, l.encode_config(Mode::Default));
        let wv_path = dir.join("x.wv");
        std::fs::write(&wv_path, &wv).unwrap();
        let mask = mask_of(&wv);
        let fmt = if l.is_float() { "f32le" } else { "s32le" };
        let o = Command::new("ffmpeg").args(["-v", "error", "-nostdin", "-i"]).arg(&wv_path).args(["-f", fmt, "-c:a", if l.is_float() { "pcm_f32le" } else { "pcm_s32le" }, "-"]).output().unwrap();
        let exact = mask.count_ones() == l.channels;
        if !exact {
            // the CLI's own mask (0 for 1..=2 channels is fine for FFmpeg: it has defaults)
            if l.channels > 2 && !o.status.success() {
                refused.push(format!("{} (mask 0x{mask:x}, {} channels)", c.name, l.channels));
            }
            continue;
        }
        assert!(o.status.success(), "{}: ffmpeg refused a {}-channel stream with mask 0x{mask:x}: {}", c.name, l.channels, String::from_utf8_lossy(&o.stderr));
        // expected: the source samples, left-justified to 32 bits
        let data = std::fs::read(&src).unwrap();
        let mut s = Vec::new();
        wavpack_container::samples::to_samples(l.fmt, l.channels as usize, &data[l.audio_off as usize..l.trailer_off() as usize], &mut s);
        let shift = if l.is_float() { 0 } else { 32 - 8 * l.bytes_per_sample() };
        let want: Vec<u8> = s.iter().flat_map(|&x| ((x as u32) << shift).to_le_bytes()).collect();
        assert!(o.stdout == want, "{}: ffmpeg decoded other samples ({} bytes, {} expected)", c.name, o.stdout.len(), want.len());
        ok += 1;
    }
    let _ = std::fs::remove_dir_all(&dir);
    assert!(ok >= 20, "only {ok} files checked");
    println!("ffmpeg_reads_multichannel ({version}): {ok} files decoded exactly");
    if !refused.is_empty() {
        println!("  refused by FFmpeg (masks as the CLI writes them, speaker count != channels): {}", refused.join(", "));
    }
}
