// Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic)
// SPDX-License-Identifier: BSD-3-Clause

//! Synthetic test files (feature `testfiles`): builders for WAV/RF64/BW64, Wave64, AIFF,
//! AIFF-C, DSF and DSDIFF files with audio-like content, and [`corpus`], a set of small
//! files covering the formats, odd layouts and broken files. Used by the tests of
//! wvcrosscheck and of applications built on this crate.
//!
//! Test support: the builders' signatures and the corpus may change in minor versions (this
//! module is outside the semver guarantees of the rest of the crate).

/// A tiny deterministic pseudo-random generator (64-bit LCG).
pub struct Lcg(pub u64);
impl Lcg {
    /// The next 31-bit value.
    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
}

/// Append a little-endian u16.
pub fn le16(v: &mut Vec<u8>, x: u16) {
    v.extend_from_slice(&x.to_le_bytes());
}
/// Append a little-endian u32.
pub fn le32(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_le_bytes());
}
/// Append a little-endian u64.
pub fn le64(v: &mut Vec<u8>, x: u64) {
    v.extend_from_slice(&x.to_le_bytes());
}
/// Append a big-endian u16.
pub fn be16(v: &mut Vec<u8>, x: u16) {
    v.extend_from_slice(&x.to_be_bytes());
}
/// Append a big-endian u32.
pub fn be32(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_be_bytes());
}
/// Append a big-endian u64.
pub fn be64(v: &mut Vec<u8>, x: u64) {
    v.extend_from_slice(&x.to_be_bytes());
}

/// Audio-like little-endian PCM (8-bit unsigned): a few sines plus noise, `bytes` per
/// sample, `shift` low bits zero.
pub fn pcm(frames: usize, ch: usize, bytes: usize, shift: u32, seed: u64) -> Vec<u8> {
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

/// A WAVE `fmt ` chunk payload (`ext`: WAVE_FORMAT_EXTENSIBLE with valid bits and mask).
pub fn fmt_chunk(ch: u16, rate: u32, bytes: u16, bits: u16, tag: u16, ext: Option<(u16, u32)>) -> Vec<u8> {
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

/// Append a RIFF chunk (with its pad byte).
pub fn riff_chunk(v: &mut Vec<u8>, id: &[u8; 4], p: &[u8]) {
    v.extend_from_slice(id);
    le32(v, p.len() as u32);
    v.extend_from_slice(p);
    if p.len() % 2 == 1 {
        v.push(0);
    }
}

/// A RIFF/RF64/BW64 file (`riff`: the form id): fmt, the extra chunks, data, then the
/// trailer bytes verbatim.
pub fn wav(riff: &[u8; 4], fmt: &[u8], data: &[u8], extra_before: &[(&[u8; 4], Vec<u8>)], trailer: &[u8]) -> Vec<u8> {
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

/// Wave64 GUID.
pub const W64_RIFF: [u8; 16] = [b'r', b'i', b'f', b'f', 0x2e, 0x91, 0xcf, 0x11, 0xa5, 0xd6, 0x28, 0xdb, 0x04, 0xc1, 0x00, 0x00];
/// Wave64 GUID.
pub const W64_WAVE: [u8; 16] = [b'w', b'a', b'v', b'e', 0xf3, 0xac, 0xd3, 0x11, 0x8c, 0xd1, 0x00, 0xc0, 0x4f, 0x8e, 0xdb, 0x8a];
/// Wave64 GUID.
pub const W64_FMT: [u8; 16] = [b'f', b'm', b't', b' ', 0xf3, 0xac, 0xd3, 0x11, 0x8c, 0xd1, 0x00, 0xc0, 0x4f, 0x8e, 0xdb, 0x8a];
/// Wave64 GUID.
pub const W64_DATA: [u8; 16] = [b'd', b'a', b't', b'a', 0xf3, 0xac, 0xd3, 0x11, 0x8c, 0xd1, 0x00, 0xc0, 0x4f, 0x8e, 0xdb, 0x8a];
/// Wave64 GUID.
pub const W64_JUNK: [u8; 16] = [b'j', b'u', b'n', b'k', 0xf3, 0xac, 0xd3, 0x11, 0x8c, 0xd1, 0x00, 0xc0, 0x4f, 0x8e, 0xdb, 0x8a];

/// Append a Wave64 chunk (8-byte aligned).
pub fn w64_chunk(v: &mut Vec<u8>, guid: &[u8; 16], p: &[u8]) {
    v.extend_from_slice(guid);
    le64(v, 24 + p.len() as u64);
    v.extend_from_slice(p);
    while v.len() % 8 != 0 {
        v.push(0);
    }
}

/// A Wave64 file with a junk chunk before the data and optionally one after it.
pub fn w64(fmt: &[u8], data: &[u8], trailer_junk: bool) -> Vec<u8> {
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
pub fn dsd(bytes_per_ch: usize, ch: usize, seed: u64) -> Vec<Vec<u8>> {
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

/// A DSF file (`bits_per_sample` 1 = LSB first, 8 = MSB first), optionally with ID3 metadata.
pub fn dsf(ch: usize, bits_per_sample: u32, chan_type: u32, samples_per_ch_bits: u64, seed: u64, id3: bool) -> Vec<u8> {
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

/// Append a DSDIFF chunk.
pub fn dff_chunk(v: &mut Vec<u8>, id: &[u8; 4], p: &[u8]) {
    v.extend_from_slice(id);
    be64(v, p.len() as u64);
    v.extend_from_slice(p);
    if p.len() % 2 == 1 {
        v.push(0);
    }
}

/// A DSDIFF file (`cmpr` b"DSD " or b"DST ") with a comment chunk after the sound data.
pub fn dff(ch: usize, ids: &[&[u8; 4]], bytes_per_ch: usize, cmpr: &[u8; 4], seed: u64) -> Vec<u8> {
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

/// An 80-bit IEEE extended number for an integer sample rate.
pub fn extended(rate: u32) -> [u8; 10] {
    let mut b = [0u8; 10];
    if rate == 0 {
        return b;
    }
    let e = 31 - rate.leading_zeros();
    b[..2].copy_from_slice(&((16383 + e) as u16).to_be_bytes());
    b[2..].copy_from_slice(&((rate as u64) << (63 - e)).to_be_bytes());
    b
}

/// Append an AIFF chunk (big-endian size, pad byte).
pub fn aiff_chunk(v: &mut Vec<u8>, id: &[u8; 4], p: &[u8]) {
    v.extend_from_slice(id);
    be32(v, p.len() as u32);
    v.extend_from_slice(p);
    if p.len() % 2 == 1 {
        v.push(0);
    }
}

/// An AIFF (`ctype` None) or AIFF-C file: COMM, the extra chunks, SSND (with `offset`
/// bytes before the sound data), then the trailer bytes verbatim. `data` is the sound data
/// as stored.
pub fn aiff(ctype: Option<&[u8; 4]>, ch: u16, sample_size: u16, rate: u32, data: &[u8], offset: u32, extra_before: &[(&[u8; 4], Vec<u8>)], trailer: &[u8]) -> Vec<u8> {
    let fb = ((sample_size as usize).div_ceil(8) * ch as usize).max(1);
    let mut v = b"FORM".to_vec();
    be32(&mut v, 0);
    v.extend_from_slice(if ctype.is_some() { b"AIFC" } else { b"AIFF" });
    if ctype.is_some() {
        aiff_chunk(&mut v, b"FVER", &0xA280_5140u32.to_be_bytes());
    }
    let mut comm = Vec::new();
    be16(&mut comm, ch);
    be32(&mut comm, (data.len() / fb) as u32);
    be16(&mut comm, sample_size);
    comm.extend_from_slice(&extended(rate));
    if let Some(c) = ctype {
        comm.extend_from_slice(c);
        comm.extend_from_slice(b"\x0enot compressed\x00");
    }
    aiff_chunk(&mut v, b"COMM", &comm);
    for (id, p) in extra_before {
        aiff_chunk(&mut v, id, p);
    }
    let mut ssnd = Vec::new();
    be32(&mut ssnd, offset);
    be32(&mut ssnd, 0);
    ssnd.resize(ssnd.len() + offset as usize, 0xa5);
    ssnd.extend_from_slice(data);
    aiff_chunk(&mut v, b"SSND", &ssnd);
    v.extend_from_slice(trailer);
    let n = (v.len() - 8) as u32;
    v[4..8].copy_from_slice(&n.to_be_bytes());
    v
}

/// [`pcm`] converted to AIFF conventions: big-endian (unless `little_endian`, for `sowt`),
/// 8-bit samples signed.
pub fn pcm_aiff(frames: usize, ch: usize, bytes: usize, shift: u32, seed: u64, little_endian: bool) -> Vec<u8> {
    let mut v = pcm(frames, ch, bytes, shift, seed);
    if bytes == 1 {
        for b in v.iter_mut() {
            *b ^= 0x80;
        }
    } else if !little_endian {
        for s in v.chunks_exact_mut(bytes) {
            s.reverse();
        }
    }
    v
}

/// What a file of [`corpus`] is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Expect {
    /// A file WavPack can code (the parser returns `Parsed::Audio`).
    Audio,
    /// A recognised container WavPack cannot code, or a broken one (`Parsed::Unsupported`).
    Unsupported,
    /// Not an audio container (`Parsed::NotAudio`).
    NotAudio,
}

/// Small files covering every container, sample format and odd layout the parser handles,
/// plus unsupported and broken ones: (relative path, contents, what it is).
pub fn corpus() -> Vec<(&'static str, Vec<u8>, Expect)> {
    use Expect::*;
    let mut v = Vec::new();
    let bext = vec![b'b'; 602];
    let ixml = b"<?xml version=\"1.0\"?><BWFXML><PROJECT>x</PROJECT></BWFXML>".to_vec();
    v.push(("riff_ext51_24.wav", wav(b"RIFF", &fmt_chunk(6, 48000, 3, 24, 1, Some((24, 0x3f))), &pcm(30_000, 6, 3, 0, 1), &[(b"bext", bext.clone()), (b"iXML", ixml.clone())], b"LIST\x04\x00\x00\x00INFO"), Audio));
    v.push(("riff_u8_mono.bwf", wav(b"RIFF", &fmt_chunk(1, 22050, 1, 8, 1, None), &pcm(20_001, 1, 1, 0, 2), &[(b"bext", bext.clone())], b""), Audio));
    v.push(("rf64_20in24_stereo.rf64", wav(b"RF64", &fmt_chunk(2, 96000, 3, 24, 1, Some((20, 3))), &pcm(40_000, 2, 3, 4, 3), &[(b"axml", b"<ebuCoreMain/>".to_vec()), (b"chna", vec![0; 44])], b"trailing garbage \x01\x02"), Audio));
    // valid bits 20 but the low bits are NOT zero: must be coded with all 24 bits
    v.push(("bw64_bad_padding.wav", wav(b"BW64", &fmt_chunk(2, 48000, 3, 24, 1, Some((20, 3))), &pcm(10_000, 2, 3, 0, 4), &[], b""), Audio));
    // 4676 frames of digital silence, then 1433 frames of -1: the x86-64 assembly and the
    // portable C log2buffer() of libwavpack choose different filters for this in high mode
    let mut quiet = vec![0u8; 4676 * 4];
    quiet.resize((4676 + 1433) * 4, 0xff);
    v.push(("riff_quiet_lowbits.wav", wav(b"RIFF", &fmt_chunk(2, 44100, 2, 16, 1, None), &quiet, &[], b""), Audio));
    v.push(("riff_float_odd.wav", wav(b"RIFF", &fmt_chunk(1, 44100, 4, 32, 3, None), &pcm(12_345, 1, 4, 0, 5), &[(b"odd!", b"abc".to_vec())], b"zz"), Audio));
    // a non-zero pad byte after odd-length audio (wvunpack would write a zero there)
    let mut odd = wav(b"RIFF", &fmt_chunk(1, 8000, 1, 8, 1, None), &pcm(1_001, 1, 1, 0, 15), &[], b"");
    let last = odd.len() - 1;
    odd[last] = 0x5a;
    v.push(("riff_nonzero_pad.wav", odd, Audio));
    // Wave64
    v.push(("w64_stereo24.w64", w64(&fmt_chunk(2, 48000, 3, 24, 1, None), &pcm(25_001, 2, 3, 0, 6), true), Audio));
    v.push(("w64_mono16.w64", w64(&fmt_chunk(1, 44100, 2, 16, 1, None), &pcm(9_999, 1, 2, 0, 7), false), Audio));
    // AIFF / AIFF-C
    v.push(("aiff_stereo16.aif", aiff(None, 2, 16, 44100, &pcm_aiff(22_050, 2, 2, 0, 16, false), 0, &[(b"NAME", b"take 1".to_vec()), (b"ANNO", b"odd".to_vec())], b"ID3 \x00\x00\x00\x04abcd"), Audio));
    v.push(("aiff_mono8.aiff", aiff(None, 1, 8, 22050, &pcm_aiff(10_001, 1, 1, 0, 17, false), 0, &[], b""), Audio));
    v.push(("aiff_20in24.aif", aiff(None, 2, 20, 96000, &pcm_aiff(9_000, 2, 3, 4, 18, false), 4, &[], b""), Audio));
    v.push(("aifc_none_24_51.aifc", aiff(Some(b"NONE"), 6, 24, 48000, &pcm_aiff(8_000, 6, 3, 0, 19, false), 0, &[(b"MARK", vec![0, 0])], b""), Audio));
    v.push(("aifc_sowt_16.aif", aiff(Some(b"sowt"), 2, 16, 48000, &pcm_aiff(12_000, 2, 2, 0, 20, true), 0, &[], b""), Audio));
    v.push(("aifc_fl32.aif", aiff(Some(b"fl32"), 2, 32, 48000, &pcm_aiff(7_777, 2, 4, 0, 21, false), 0, &[], b"APPL\x00\x00\x00\x02xy"), Audio));
    v.push(("aifc_ulaw.aifc", aiff(Some(b"ulaw"), 1, 8, 8000, &vec![0x55u8; 4000], 0, &[], b""), Unsupported));
    // DSF: LSB first with a partial last block and ID3 metadata; 5.1 MSB first
    v.push(("dsd64_stereo_lsb.dsf", dsf(2, 1, 2, 4096 * 8 * 3 + 1000, 8, true), Audio));
    v.push(("dsd64_51_msb.dsf", dsf(6, 8, 7, 4096 * 8 * 2, 9, false), Audio));
    // DSDIFF
    v.push(("dsd64_stereo.dff", dff(2, &[b"SLFT", b"SRGT"], 30_001, b"DSD ", 10), Audio));
    v.push(("dsd64_51.dff", dff(6, &[b"SLFT", b"SRGT", b"C   ", b"LFE ", b"LS  ", b"RS  "], 12_000, b"DSD ", 11), Audio));
    v.push(("dst.dff", dff(2, &[b"SLFT", b"SRGT"], 1000, b"DST ", 12), Unsupported));
    // sniffed by header, no audio extension
    v.push(("sub/riff_without_extension", wav(b"RIFF", &fmt_chunk(2, 48000, 2, 16, 1, None), &pcm(5_000, 2, 2, 0, 13), &[], b""), Audio));
    // broken / unsupported
    let mut trunc = wav(b"RIFF", &fmt_chunk(2, 48000, 2, 16, 1, None), &pcm(5_000, 2, 2, 0, 14), &[], b"");
    trunc.truncate(trunc.len() / 2);
    v.push(("truncated.wav", trunc, Audio));
    v.push(("float64.wav", wav(b"RIFF", &fmt_chunk(1, 48000, 8, 64, 3, None), &vec![0u8; 8000], &[], b""), Unsupported));
    v.push(("mp3_in_wav.wav", wav(b"RIFF", &fmt_chunk(2, 44100, 1, 0, 0x55, None), &vec![0xffu8; 4000], &[], b""), Unsupported));
    v.push(("no_data_chunk.wav", b"RIFF\x0c\x00\x00\x00WAVEfmt \x10\x00\x00\x00".to_vec(), Unsupported));
    v.push(("text.dsf", b"just text".to_vec(), NotAudio));
    v
}
