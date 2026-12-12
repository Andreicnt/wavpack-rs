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

/// One test file: name (its extension is stored), how to make its contents, the mask the
/// stream must have.
struct Case {
    name: String,
    make: Box<dyn Fn() -> Vec<u8>>,
    mask: u32,
}

/// The channel counts tested: 1..=20 all, then up to the CLI's limit for WAV files (256).
/// Above that the CLI takes raw PCM only ([`raw_pcm_byte_identical_to_cli`]).
const WAV_COUNTS: [u16; 27] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 24, 32, 48, 64, 128, 255, 256];
/// Counts above the CLI's WAV limit, up to WavPack's maximum (4096).
const RAW_COUNTS: [u32; 8] = [1, 256, 257, 512, 1024, 2048, 4095, 4096];

/// `WAVPACK_TEST_MANY_CHANNELS=1`: long enough files that every count has several WavPack
/// blocks (slow: files of up to 250 MB). Otherwise short ones (one or two blocks).
fn heavy() -> bool {
    std::env::var_os("WAVPACK_TEST_MANY_CHANNELS").is_some_and(|v| v != "0")
}

/// Sample frames for `ch` channels.
fn frames_for(ch: usize) -> usize {
    if heavy() {
        25_000
    } else {
        (200_000 / ch).clamp(64, 6000)
    }
}

/// An `axml` chunk of about `size` bytes (a small ADM document, padded with a comment).
pub fn axml(size: usize, ch: usize) -> Vec<u8> {
    let mut x = String::from("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<ebuCoreMain xmlns=\"urn:ebu:metadata-schema:ebuCore_2016\"><coreMetadata><format><audioFormatExtended version=\"ITU-R_BS.2076-2\">\n<audioProgramme audioProgrammeID=\"APR_1001\" audioProgrammeName=\"Programme\"><audioContentIDRef>ACO_1001</audioContentIDRef></audioProgramme>\n<audioContent audioContentID=\"ACO_1001\" audioContentName=\"Content\"><audioObjectIDRef>AO_1001</audioObjectIDRef></audioContent>\n<audioObject audioObjectID=\"AO_1001\" audioObjectName=\"Bed\"><audioPackFormatIDRef>AP_00011001</audioPackFormatIDRef>");
    for t in 0..ch.min(4096) {
        x.push_str(&format!("<audioTrackUIDRef>ATU_{:08X}</audioTrackUIDRef>", t + 1));
    }
    x.push_str("</audioObject>\n");
    if x.len() + 40 < size {
        x.push_str("<!-- ");
        while x.len() + 30 < size {
            x.push_str("padding padding padding padding ");
        }
        x.push_str(" -->");
    }
    x.push_str("\n</audioFormatExtended></format></coreMetadata></ebuCoreMain>\n");
    x.into_bytes()
}

/// A `chna` chunk for `ch` tracks.
pub fn chna(ch: usize) -> Vec<u8> {
    let mut v = Vec::with_capacity(4 + 40 * ch);
    v.extend_from_slice(&(ch as u16).to_le_bytes());
    v.extend_from_slice(&(ch as u16).to_le_bytes());
    for t in 0..ch {
        v.extend_from_slice(&((t + 1) as u16).to_le_bytes());
        v.extend_from_slice(format!("ATU_{:08X}", t + 1).as_bytes());
        v.extend_from_slice(format!("AT_{:08X}_01", 0x0003_1001 + t).as_bytes());
        v.extend_from_slice(format!("AP_{:08X}", 0x0003_1001 + t).as_bytes());
        v.push(0);
    }
    v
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
    let mut v: Vec<Case> = Vec::new();
    let mut add = |name: String, mask: u32, make: Box<dyn Fn() -> Vec<u8>>| v.push(Case { name, make, mask });
    let frames = 6000;
    // WAV, non-extensible (16-byte fmt chunk): the default mask, 0x3FFFF above 18 channels
    for ch in WAV_COUNTS {
        add(format!("pcm{ch}.wav"), default_channel_mask(ch as u32), Box::new(move || wav(b"RIFF", &fmt_chunk(ch, 48000, 2, 16, 1, None), &pcm(frames_for(ch as usize), ch as usize, 2, 0, ch as u64), &[], b"")));
    }
    add("pcm6_fmt18.wav".into(), 0x3f, Box::new(move || wav(b"RIFF", &fmt18(6, 48000, 3), &pcm(frames, 6, 3, 0, 61), &[], b"")));
    add("pcm8_24.wav".into(), 0xff, Box::new(move || wav(b"RIFF", &fmt_chunk(8, 48000, 3, 24, 1, None), &pcm(frames, 8, 3, 0, 81), &[(b"bext", vec![b'b'; 602])], b"")));
    // WAV extensible with dwChannelMask 0: filled for 3..=18 channels, 0 kept otherwise
    for ch in WAV_COUNTS {
        let m = if (3..=18).contains(&ch) { default_channel_mask(ch as u32) } else { 0 };
        add(format!("ext0_{ch}.wav"), m, Box::new(move || wav(b"RIFF", &fmt_chunk(ch, 48000, 3, 24, 1, Some((24, 0))), &pcm(frames_for(ch as usize), ch as usize, 3, 0, 100 + ch as u64), &[], b"")));
    }
    add("ext0_8_20in24.wav".into(), 0xff, Box::new(move || wav(b"RIFF", &fmt_chunk(8, 96000, 3, 24, 1, Some((20, 0))), &pcm(frames, 8, 3, 4, 120), &[], b"")));
    add("ext0_8_float.wav".into(), 0xff, Box::new(move || wav(b"RIFF", &fmt_chunk(8, 48000, 4, 32, 3, Some((32, 0))), &float_data(frames, 8), &[], b"")));
    // WAV extensible with a mask: kept as it is, whatever its speaker count
    for (ch, mask) in [(6u16, 0x3fu32), (6, 0x60f), (8, 0x63f), (8, 0x3f), (4, 0x3f), (8, 0x3), (24, 0x3ffff), (3, 0x8000_0007), (128, 0x3ffff)] {
        add(format!("ext{ch}_{mask:x}.wav"), mask, Box::new(move || wav(b"RIFF", &fmt_chunk(ch, 48000, 3, 24, 1, Some((24, mask))), &pcm(2000, ch as usize, 3, 0, mask as u64), &[], b"")));
    }
    // RF64 / BW64
    add("rf64_ext0_8.wav".into(), 0xff, Box::new(move || wav64(b"RF64", &fmt_chunk(8, 48000, 3, 24, 1, Some((24, 0))), &pcm(frames, 8, 3, 0, 130), &[], 24)));
    add("bw64_ext_63f.wav".into(), 0x63f, Box::new(move || wav64(b"BW64", &fmt_chunk(8, 48000, 3, 24, 1, Some((24, 0x63f))), &pcm(frames, 8, 3, 0, 132), &[], 24)));
    // ADM: BW64 / RF64 with axml + chna (+ dbmd), PCM format tag (as Atmos masters and ADM
    // exports write them) and extensible variants; the CLI takes header chunks up to 4 MB
    for ch in [2u16, 6, 10, 16, 64, 118, 128, 256] {
        add(format!("adm_bw64_pcm{ch}.wav"), default_channel_mask(ch as u32), Box::new(move || {
            let n = ch as usize;
            wav64(b"BW64", &fmt_chunk(ch, 48000, 3, 24, 1, None), &pcm(frames_for(n), n, 3, 0, 200 + ch as u64), &[(b"axml", axml(3000, n)), (b"chna", chna(n)), (b"dbmd", vec![0x5a; 333])], 3 * n)
        }));
    }
    add("adm_rf64_ext0_6.wav".into(), 0x3f, Box::new(move || wav64(b"RF64", &fmt_chunk(6, 48000, 3, 24, 1, Some((24, 0))), &pcm(frames, 6, 3, 0, 210), &[(b"chna", chna(6)), (b"axml", axml(3000, 6))], 18)));
    add("adm_rf64_ext0_128.wav".into(), 0, Box::new(move || wav64(b"RF64", &fmt_chunk(128, 48000, 3, 24, 1, Some((24, 0))), &pcm(frames_for(128), 128, 3, 0, 211), &[(b"axml", axml(3000, 128)), (b"chna", chna(128))], 384)));
    add("adm_bw64_ext_3f.wav".into(), 0x3f, Box::new(move || wav64(b"BW64", &fmt_chunk(6, 48000, 3, 24, 1, Some((24, 0x3f))), &pcm(frames, 6, 3, 0, 212), &[(b"axml", axml(3000, 6)), (b"chna", chna(6))], 18)));
    add("adm_bw64_pcm128_axml2mb.wav".into(), default_channel_mask(128), Box::new(move || {
        wav64(b"BW64", &fmt_chunk(128, 48000, 3, 24, 1, None), &pcm(frames_for(128), 128, 3, 0, 213), &[(b"axml", axml(2 << 20, 128)), (b"chna", chna(128)), (b"dbmd", vec![1; 1000])], 384)
    }));
    // Wave64
    add("w64_pcm8.w64".into(), 0xff, Box::new(move || w64(&fmt_chunk(8, 48000, 3, 24, 1, None), &pcm(frames, 8, 3, 0, 140), true)));
    add("w64_fmt18_6.w64".into(), 0x3f, Box::new(move || w64(&fmt18(6, 48000, 2), &pcm(frames, 6, 2, 0, 141), false)));
    add("w64_ext0_8.w64".into(), 0xff, Box::new(move || w64(&fmt_chunk(8, 48000, 3, 24, 1, Some((24, 0))), &pcm(frames, 8, 3, 0, 142), false)));
    add("w64_ext_60f.w64".into(), 0x60f, Box::new(move || w64(&fmt_chunk(6, 48000, 3, 24, 1, Some((24, 0x60f))), &pcm(frames, 6, 3, 0, 143), false)));
    add("w64_pcm20.w64".into(), 0x3ffff, Box::new(move || w64(&fmt_chunk(20, 48000, 2, 16, 1, None), &pcm(2000, 20, 2, 0, 144), false)));
    add("w64_pcm256.w64".into(), 0x3ffff, Box::new(move || w64(&fmt_chunk(256, 48000, 2, 16, 1, None), &pcm(frames_for(256), 256, 2, 0, 145), false)));
    // AIFF / AIFF-C: always the default mask
    add("aiff8.aif".into(), 0xff, Box::new(move || aiff(None, 8, 24, 48000, &pcm_aiff(frames, 8, 3, 0, 150, false), 0, &[], b"")));
    add("aifc_none6.aifc".into(), 0x3f, Box::new(move || aiff(Some(b"NONE"), 6, 16, 48000, &pcm_aiff(frames, 6, 2, 0, 151, false), 0, &[], b"")));
    add("aiff3.aif".into(), 0x7, Box::new(move || aiff(None, 3, 16, 44100, &pcm_aiff(frames, 3, 2, 0, 152, false), 0, &[], b"")));
    add("aiff20.aif".into(), 0x3ffff, Box::new(move || aiff(None, 20, 16, 48000, &pcm_aiff(2000, 20, 2, 0, 153, false), 0, &[], b"")));
    add("aiff256.aif".into(), 0x3ffff, Box::new(move || aiff(None, 256, 16, 48000, &pcm_aiff(frames_for(256), 256, 2, 0, 154, false), 0, &[], b"")));
    // DSF: from the channel type
    add("dsf51.dsf".into(), 0x3f, Box::new(move || dsf(6, 8, 7, 4096 * 8 * 2, 160, false)));
    add("dsf4.dsf".into(), 0x0f, Box::new(move || dsf(4, 1, 5, 4096 * 8, 161, false)));
    // DSDIFF: the named speakers; none named -> 0 -> filled (3..=18)
    add("dff51.dff".into(), 0x3f, Box::new(move || dff_named(6, &[b"SLFT", b"SRGT", b"C   ", b"LFE ", b"LS  ", b"RS  "], 6000, 170)));
    add("dff4_unnamed.dff".into(), 0xf, Box::new(move || dff_named(4, &[], 6000, 171)));
    add("dff3_partial.dff".into(), 0x3, Box::new(move || dff_named(3, &[b"SLFT", b"SRGT"], 6000, 172)));
    add("dff2_unnamed.dff".into(), 0, Box::new(move || dff_named(2, &[], 6000, 173)));
    add("dff24_unnamed.dff".into(), 0, Box::new(move || dff_named(24, &[], 3000, 174)));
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
    // --no-threads: by default the CLI packs mono and stereo files on worker threads, one
    // block per thread, each starting without the previous block's state, so its stream
    // depends on the number of CPUs; single-threaded is the reference (multichannel files
    // are the same either way: their threads split the channels)
    let o = Command::new(cli).args(["-q", "-y", "--no-threads"]).args(args).arg(src).arg("-o").arg(out).output().unwrap();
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

/// `wvunpack` (the official decoder) restores `wv` to exactly `orig` (`raw`: no header).
fn wvunpack_restores(wv_path: &Path, orig: &[u8], raw: bool) -> bool {
    let wvunpack = cli_dir().map(|d| d.join("wvunpack")).filter(|p| p.exists()).unwrap_or_else(|| PathBuf::from("wvunpack"));
    let out = wv_path.with_extension(if raw { "raw" } else { "restored.wav" });
    let mut cmd = Command::new(wvunpack);
    cmd.args(["-q", "-y"]);
    if raw {
        cmd.arg("--raw");
    }
    let st = cmd.arg(wv_path).arg("-o").arg(&out).output().unwrap();
    let ok = st.status.success() && std::fs::read(&out).map(|b| b == orig).unwrap_or(false);
    if !ok {
        eprintln!("wvunpack {}: {}", wv_path.display(), String::from_utf8_lossy(&st.stderr));
    }
    let _ = std::fs::remove_file(&out);
    ok
}

/// The directory of the `wavpack` program (its `wvunpack` is used with it).
fn cli_dir() -> Option<PathBuf> {
    let p = std::env::var_os("WAVPACK_CLI").map(PathBuf::from)?;
    p.parent().map(Path::to_path_buf)
}

#[test]
fn channel_mask_byte_identical_to_cli() {
    let Some(cli) = cli() else {
        println!("SKIPPED: no wavpack 5.8.1 program (set WAVPACK_CLI or put it on the PATH)");
        return;
    };
    let dir = tmpdir("channel_mask_cli");
    let mut n = 0;
    let mut table = Vec::new();
    for (i, c) in cases().iter().enumerate() {
        let src = dir.join(&c.name);
        let data = (c.make)();
        std::fs::write(&src, &data).unwrap();
        let l = layout(&src);
        // a few modes on some files (the mask code is the same for all)
        let modes: &[(Mode, &str)] = if i % 4 == 0 && l.channels <= 64 { &[(Mode::Default, ""), (Mode::High, "-h"), (Mode::Fast, "-f")] } else { &[(Mode::Default, "")] };
        for &(mode, flag) in modes {
            let mut args: Vec<String> = channel_order_args(&l);
            if !flag.is_empty() {
                args.push(flag.into());
            }
            let ours = encode(&src, &l, l.encode_config(mode));
            let theirs = run_cli(&cli, &src, &dir.join("cli.wv"), &args);
            if ours != theirs {
                std::fs::write(dir.join("ours.wv"), &ours).unwrap();
            }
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
            if flag.is_empty() {
                // the official decoder restores our file exactly (the DSF padding and the
                // data chunk's pad byte excepted, which wvunpack writes as zeros)
                let ours_path = dir.join("ours.wv");
                std::fs::write(&ours_path, &ours).unwrap();
                let exact = l.kind != wavpack_container::Kind::Dsf && l.trailer_len() == 0;
                if exact {
                    assert!(wvunpack_restores(&ours_path, &data, false), "{}: wvunpack does not restore our .wv exactly", c.name);
                }
                table.push(format!("{:<32} {:>4} ch  mask 0x{:<6x} identical  wvunpack {}", c.name, l.channels, c.mask, if exact { "exact" } else { "-" }));
            }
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
        let _ = std::fs::remove_file(&src);
    }
    let _ = std::fs::remove_dir_all(&dir);
    println!("channel_mask_byte_identical_to_cli: {n} encodes byte-identical to {}", cli.display());
    for t in table {
        println!("  {t}");
    }
}

/// Above 256 channels the CLI takes no WAV file, only raw PCM (`--raw-pcm-ex`, up to 4096
/// channels): the stream wavpack-rs makes from the same samples with the CLI's raw-PCM
/// configuration (mask [`default_channel_mask`], the RIFF header the CLI makes up for raw
/// PCM, which wavpack-container must parse to the same layout) must be byte-identical, and
/// `wvunpack --raw` must give the samples back.
#[test]
fn raw_pcm_byte_identical_to_cli() {
    let Some(cli) = cli() else {
        println!("SKIPPED: no wavpack 5.8.1 program");
        return;
    };
    let dir = tmpdir("channel_mask_raw");
    for ch in RAW_COUNTS {
        let frames = frames_for(ch as usize);
        let raw = pcm(frames, ch as usize, 2, 0, 300 + ch as u64);
        let src = dir.join(format!("raw{ch}.pcm"));
        std::fs::write(&src, &raw).unwrap();
        let theirs = run_cli(&cli, &src, &dir.join("cli.wv"), &[format!("--raw-pcm-ex=48000,16,{ch}")]);
        let mut cfg = wavpack_rs::EncodeConfig::new(ch, 16, 2, false, 48000, Mode::Default);
        cfg.channel_mask = Some(default_channel_mask(ch));
        cfg.log2_portable = wavpack_oracle::log2_portable();
        // the CLI makes up a RIFF header for raw PCM and stores it; take it from its stream
        let made_up = wavpack_rs::decode(&theirs).unwrap().1.wrapper_header;
        let parsed = { let f = dir.join("hdr.wav"); let mut w = made_up.clone(); w.extend_from_slice(&raw); std::fs::write(&f, &w).unwrap(); let l = layout(&f); let _ = std::fs::remove_file(&f); l };
        assert_eq!((parsed.channels, parsed.channel_mask, parsed.audio_off as usize), (ch, default_channel_mask(ch), made_up.len()), "{ch} channels: the CLI's RIFF header");
        cfg.wrapper_header = Some(made_up);
        let mut s = Vec::new();
        wavpack_container::samples::to_samples(wavpack_container::SampleFmt::Pcm { bytes: 2, big_endian: false, signed_bytes: false }, ch as usize, &raw, &mut s);
        let ours = wavpack_rs::encode_with(&s, &cfg).unwrap();
        assert!(ours == theirs, "{ch} channels: .wv differs from `wavpack --raw-pcm-ex` ({:?})", wavpack_oracle::first_block_difference(&ours, &theirs).map(|d| d.block));
        let (back, info) = wavpack_rs::decode(&ours).unwrap();
        assert_eq!((info.channels, info.channel_mask), (ch, default_channel_mask(ch)));
        assert!(back == s, "{ch} channels: decode");
        let p = dir.join("ours.wv");
        std::fs::write(&p, &ours).unwrap();
        assert!(wvunpack_restores(&p, &raw, true), "{ch} channels: wvunpack --raw");
        println!("  raw {ch:>4} ch, {frames} frames: byte-identical to wavpack --raw-pcm-ex, mask 0x{:x}, wvunpack exact", default_channel_mask(ch));
        let _ = std::fs::remove_file(&src);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// FFmpeg reads what we write: every PCM `.wv` up to 256 channels whose mask names exactly
/// its channels decodes to the source samples (FFmpeg's `wavpack` decoder, 32-bit output).
/// Streams with other masks (as the CLI writes them: 0x3FFFF above 18 channels, a header
/// mask with fewer speakers than channels, 0 for an extensible header above 18 channels)
/// are listed with FFmpeg's answer.
#[test]
fn ffmpeg_reads_multichannel() {
    if Command::new("ffmpeg").arg("-version").output().is_err() {
        println!("SKIPPED: ffmpeg not found on the PATH");
        return;
    }
    let version = Command::new("ffmpeg").arg("-version").output().unwrap();
    let version = String::from_utf8_lossy(&version.stdout).lines().next().unwrap_or("").to_string();
    let dir = tmpdir("channel_mask_ffmpeg");
    let (mut ok, mut other) = (0, Vec::new());
    for c in cases() {
        let src = dir.join(&c.name);
        let data = (c.make)();
        std::fs::write(&src, &data).unwrap();
        let l = layout(&src);
        if l.is_dsd() || l.channel_mask.count_ones() > l.channels {
            continue;
        }
        let wv = encode(&src, &l, l.encode_config(Mode::Default));
        let wv_path = dir.join("x.wv");
        std::fs::write(&wv_path, &wv).unwrap();
        let mask = mask_of(&wv);
        let fmt = if l.is_float() { "f32le" } else { "s32le" };
        let o = Command::new("ffmpeg").args(["-v", "error", "-nostdin", "-i"]).arg(&wv_path).args(["-f", fmt, "-c:a", if l.is_float() { "pcm_f32le" } else { "pcm_s32le" }, "-"]).output().unwrap();
        let mut s = Vec::new();
        wavpack_container::samples::to_samples(l.fmt, l.channels as usize, &data[l.audio_off as usize..l.trailer_off() as usize], &mut s);
        let shift = if l.is_float() { 0 } else { 32 - 8 * l.bytes_per_sample() };
        let want: Vec<u8> = s.iter().flat_map(|&x| ((x as u32) << shift).to_le_bytes()).collect();
        let exact = o.status.success() && o.stdout == want;
        if mask.count_ones() == l.channels {
            assert!(exact, "{}: ffmpeg did not decode a {}-channel stream with mask 0x{mask:x} exactly: {}", c.name, l.channels, String::from_utf8_lossy(&o.stderr).trim());
            ok += 1;
        } else if l.channels > 2 {
            other.push(format!("{} ({} ch, mask 0x{mask:x}): {}", c.name, l.channels, if exact { "decoded exactly".to_string() } else { format!("refused: {}", String::from_utf8_lossy(&o.stderr).trim().lines().last().unwrap_or("")) }));
        }
        let _ = std::fs::remove_file(&src);
    }
    let _ = std::fs::remove_dir_all(&dir);
    assert!(ok >= 30, "only {ok} files checked");
    println!("ffmpeg_reads_multichannel ({version}): {ok} files decoded exactly");
    for x in other {
        println!("  mask not naming every channel: {x}");
    }
}
