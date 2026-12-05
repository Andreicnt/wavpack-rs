// Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic).
// SPDX-License-Identifier: BSD-3-Clause

//! Large wrappers, file information and the incremental API:
//!
//! * wrapper headers and trailers of any size are split into metadata blocks exactly as
//!   libwavpack splits them (1,000,000-byte metadata blocks, a separate block for a header
//!   of more than 16384 bytes), with and without `WavpackSetFileInformation()`;
//! * `StreamEncoder` output equals `encode_with` for any piece size, and `StreamDecoder`
//!   equals `decode` (samples, parameters, wrapper; errors on damaged streams).

mod common;
use common::*;
use wavpack_oracle::{oracle_decode, oracle_encode, OPEN_ALT_TYPES, OPEN_DSD_NATIVE, OPEN_WRAPPER};
use wavpack_rs::{qmode, EncodeConfig, Mode, StreamDecoder, StreamEncoder};

fn bytes(n: usize, seed: u64) -> Vec<u8> {
    let mut r = Rng::new(seed);
    (0..n).map(|_| r.next_u32() as u8).collect()
}

fn pcm(channels: u32, frames: usize, seed: u64) -> Vec<i32> {
    generate(Signal::Dialogue, Fmt::int(16, 2), channels, frames, 44_100, seed)
}

#[test]
fn large_wrappers_byte_identical() {
    let headers = [0usize, 1, 44, 16_384, 16_385, 999_999, 1_000_000, 1_000_001, 2_500_000];
    let trailers = [0usize, 1, 999_997, 1_000_000, 3_000_001];
    let formats: [(u8, Option<&str>); 3] = [(0, None), (0, Some("wav")), (1, Some("w64"))];
    let samples = pcm(2, 30_000, 1);
    let mut cases = 0;
    for (hi, &h) in headers.iter().enumerate() {
        for (ti, &t) in trailers.iter().enumerate() {
            let (ff, ext) = formats[(hi + ti) % formats.len()];
            let mut cfg = EncodeConfig::new(2, 16, 2, false, 44_100, Mode::Default);
            cfg.log2_portable = wavpack_oracle::log2_portable();
            cfg.file_format = ff;
            cfg.file_extension = ext.map(str::to_string);
            let header = bytes(h, h as u64 * 7 + 1);
            let trailer = bytes(t, t as u64 * 11 + 2);
            cfg.wrapper_header = (h > 0).then(|| header.clone());
            cfg.wrapper_trailer = (t > 0).then(|| trailer.clone());
            let rs = wavpack_rs::encode_with(&samples, &cfg).unwrap();
            let (c, _) = oracle_encode(&samples, &cfg).unwrap();
            assert!(rs == c, "header {h} trailer {t} format {ff}: stream differs from libwavpack");
            let (dec, info) = wavpack_rs::decode(&rs).unwrap();
            assert_eq!(dec, samples);
            assert!(info.riff_header == header && info.riff_trailer == trailer, "wrapper lost (header {h}, trailer {t})");
            // libwavpack returns the header (up to its 16 MiB wrapper limit)
            let o = oracle_decode(&rs, None, OPEN_WRAPPER | OPEN_ALT_TYPES).unwrap();
            assert_eq!(o.errors, 0);
            assert!(o.wrapper.starts_with(&header));
            cases += 1;
        }
    }
    // DSD with an ALT header / trailer (as the CLI stores .dsf / .dff files)
    let dsd: Vec<u8> = bytes(2 * 50_000, 9);
    for (ff, ext, q) in [(4u8, "dsf", qmode::DSD_LSB_FIRST | qmode::DSD_IN_BLOCKS), (3, "dff", qmode::DSD_MSB_FIRST)] {
        for &(h, t) in &[(92usize, 0usize), (20_000, 5), (1_200_000, 1_500_000)] {
            let mut cfg = EncodeConfig::new(2, 8, 1, false, 352_800, Mode::High);
            cfg.qmode = q;
            cfg.file_format = ff;
            cfg.file_extension = Some(ext.into());
            cfg.wrapper_header = Some(bytes(h, 3));
            cfg.wrapper_trailer = (t > 0).then(|| bytes(t, 4));
            let s: Vec<i32> = dsd.iter().map(|&b| b as i32).collect();
            let rs = wavpack_rs::encode_with(&s, &cfg).unwrap();
            let (c, _) = oracle_encode(&s, &cfg).unwrap();
            assert!(rs == c, "DSD {ext} header {h}: stream differs");
            let (back, info) = wavpack_rs::decode_dsd(&rs).unwrap();
            assert_eq!(back, dsd);
            assert_eq!(&info.riff_header, cfg.wrapper_header.as_ref().unwrap());
            assert_eq!(info.riff_trailer, cfg.wrapper_trailer.clone().unwrap_or_default());
            let o = oracle_decode(&rs, None, OPEN_WRAPPER | OPEN_ALT_TYPES | OPEN_DSD_NATIVE).unwrap();
            assert!(o.wrapper.starts_with(cfg.wrapper_header.as_ref().unwrap()));
            cases += 1;
        }
    }
    eprintln!("large_wrappers_byte_identical: {cases} cases");
}

fn configs() -> Vec<(EncodeConfig, Vec<i32>)> {
    let mut v = Vec::new();
    let mut r = Rng::new(77);
    for (i, &(ch, fmt, mode)) in [
        (1u32, Fmt::int(16, 2), Mode::Fast),
        (2, Fmt::int(16, 2), Mode::Default),
        (2, Fmt::int(24, 3), Mode::High),
        (6, Fmt::int(20, 3), Mode::Default),
        (2, Fmt::f32(), Mode::VeryHigh),
        (3, Fmt::int(32, 4), Mode::Default),
        (2, Fmt::int(8, 1), Mode::High),
    ]
    .iter()
    .enumerate()
    {
        let frames = 1 + r.below(150_000) as usize;
        let s = generate(SIGNALS[i % SIGNALS.len()], fmt, ch, frames, 48_000, i as u64);
        let mut cfg = EncodeConfig::new(ch, fmt.bits, fmt.bytes, fmt.float, 48_000, mode);
        if ch == 6 {
            cfg.channel_mask = Some(0x3f);
        }
        if i == 3 {
            cfg.extra = 2;
        }
        if i == 5 {
            cfg.block_samples = Some(4000);
        }
        cfg.wrapper_header = Some(bytes(r.below(40_000) as usize, i as u64));
        cfg.wrapper_trailer = Some(bytes(r.below(1_100_000) as usize, i as u64 + 100));
        v.push((cfg, s));
    }
    // DSD
    let mut cfg = EncodeConfig::new(2, 8, 1, false, 352_800, Mode::High);
    cfg.qmode = qmode::DSD_MSB_FIRST;
    v.push((cfg, bytes(2 * 70_001, 5).into_iter().map(|b| b as i32).collect()));
    v
}

#[test]
fn stream_encoder_equals_whole() {
    let mut r = Rng::new(5);
    for (cfg, s) in configs() {
        let whole = wavpack_rs::encode_with(&s, &cfg).unwrap();
        let nch = cfg.channels as usize;
        let frames = s.len() / nch;
        for piece in [1usize, 7, 4096, 100_000, frames, r.below(30_000) as usize + 1] {
            let mut enc = StreamEncoder::new(&cfg, frames as u64).unwrap();
            let mut out = Vec::new();
            for c in s.chunks(piece * nch) {
                enc.write(c, &mut out).unwrap();
            }
            enc.finish(&mut out).unwrap();
            assert!(out == whole, "{cfg:?}: piece {piece}: StreamEncoder output differs");
        }
        // too few / too many samples
        let mut enc = StreamEncoder::new(&cfg, frames as u64 + 1).unwrap();
        let mut out = Vec::new();
        enc.write(&s, &mut out).unwrap();
        assert!(enc.finish(&mut out).is_err());
        let mut enc = StreamEncoder::new(&cfg, frames as u64 - 1).unwrap();
        assert!(enc.write(&s, &mut Vec::new()).is_err());
    }
}

fn stream_decode(wv: &[u8], piece: usize) -> Result<(Vec<i32>, wavpack_rs::Info, Vec<u8>), wavpack_rs::Error> {
    let mut dec = StreamDecoder::new();
    let mut out = Vec::new();
    let mut header = None;
    for c in wv.chunks(piece) {
        dec.write(c, &mut out)?;
        if header.is_none() && !out.is_empty() {
            header = Some(dec.wrapper_header().to_vec());
        }
    }
    let info = dec.finish()?;
    Ok((out, info, header.unwrap_or_default()))
}

#[test]
fn stream_decoder_equals_whole() {
    let mut r = Rng::new(6);
    for (cfg, s) in configs() {
        let wv = wavpack_rs::encode_with(&s, &cfg).unwrap();
        let (whole, winfo) = wavpack_rs::decode(&wv).unwrap();
        assert_eq!(whole, s);
        for piece in [1usize, 31, 32, 33, 4096, 1 << 20, wv.len()] {
            let (out, info, header) = stream_decode(&wv, piece).unwrap();
            assert!(out == whole, "piece {piece}: samples differ");
            assert_eq!(info, winfo);
            assert_eq!(header, winfo.riff_header, "header must be complete when the first samples come out");
        }
        // with trailing tags
        let mut tagged = wv.clone();
        tagged.extend_from_slice(b"APETAGEX and whatever follows");
        assert_eq!(stream_decode(&tagged, 1000).unwrap().0, whole);
        // damaged streams: an error exactly when the whole-stream decoder reports one
        for k in 0..60 {
            let mut bad = wv.clone();
            match k % 3 {
                0 => {
                    let p = r.below(bad.len() as u64) as usize;
                    bad[p] ^= 1 << r.below(8);
                }
                1 => bad.truncate(r.below(bad.len() as u64) as usize),
                _ => {
                    let p = r.below(bad.len() as u64) as usize;
                    let n = (r.below(200) as usize).min(bad.len() - p);
                    bad.drain(p..p + n);
                }
            }
            let a = wavpack_rs::decode(&bad);
            let b = stream_decode(&bad, 1 + r.below(70_000) as usize);
            match (a, b) {
                (Ok((x, _)), Ok((y, _, _))) => assert!(x == y),
                (Err(_), Err(_)) => {}
                (a, b) => panic!("whole {:?} vs stream {:?}", a.map(|_| ()), b.map(|_| ())),
            }
        }
    }
}
