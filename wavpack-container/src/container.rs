// Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic)
// SPDX-License-Identifier: BSD-3-Clause

//! Container parsing: RIFF/WAVE (incl. BWF), RF64, BW64 (ds64), Sony Wave64, AIFF, AIFF-C,
//! DSF, DSDIFF.
//!
//! A file is split the way the wavpack command-line program splits it: the *header* is
//! every byte before the audio samples, the *audio* is a whole number of sample frames, the
//! *trailer* is every byte after them (chunk pad byte, chunks after the data, garbage). The
//! header and trailer are stored verbatim as WavPack wrapper metadata, so header + audio +
//! trailer is exactly the original file. The format checks follow the CLI's parsers
//! (`cli/riff.c`, `wave64.c`, `aiff.c`, `dsf.c`, `dsdiff.c` of WavPack 5.8.1); unlike the CLI
//! there is no size limit on header chunks (ADM `axml` can be tens of MB).

use std::fs::File;

use crate::io::{read_at_full, read_vec};

/// Container kinds. Kinds may be added in minor versions (`#[non_exhaustive]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Kind {
    /// Microsoft RIFF/WAVE, including BWF.
    Riff,
    /// EBU RF64 (`ds64` sizes, > 4 GB).
    Rf64,
    /// ITU BW64 (RF64 with ADM metadata).
    Bw64,
    /// Sony Wave64.
    W64,
    /// Apple AIFF (big-endian PCM).
    Aiff,
    /// Apple AIFF-C (uncompressed: `NONE`, `sowt`, `fl32`).
    Aifc,
    /// Sony DSD Stream File.
    Dsf,
    /// Philips DSDIFF (uncompressed DSD).
    Dff,
}

impl Kind {
    /// Human-readable name ("RIFF/WAVE", "RF64", ...).
    pub fn name(self) -> &'static str {
        match self {
            Kind::Riff => "RIFF/WAVE",
            Kind::Rf64 => "RF64",
            Kind::Bw64 => "BW64",
            Kind::W64 => "Wave64",
            Kind::Aiff => "AIFF",
            Kind::Aifc => "AIFF-C",
            Kind::Dsf => "DSF",
            Kind::Dff => "DSDIFF",
        }
    }
    /// libwavpack `WP_FORMAT_*` (stored in the stream; non-zero values make the wrapper go
    /// into `ID_ALT_HEADER` / `ID_ALT_TRAILER`).
    pub fn file_format(self) -> u8 {
        match self {
            Kind::Riff | Kind::Rf64 | Kind::Bw64 => 0,
            Kind::W64 => 1,
            Kind::Dff => 3,
            Kind::Dsf => 4,
            Kind::Aiff | Kind::Aifc => 5,
        }
    }
    /// The usual file extension, without the dot.
    pub fn default_ext(self) -> &'static str {
        match self {
            Kind::Riff | Kind::Rf64 | Kind::Bw64 => "wav",
            Kind::W64 => "w64",
            Kind::Aiff | Kind::Aifc => "aif",
            Kind::Dff => "dff",
            Kind::Dsf => "dsf",
        }
    }
}

/// Chunk alignment of a format as `wvunpack` 5.8.1 applies it after the audio
/// (`file_formats[].chunk_alignment` in wvunpack.c): when the audio is not a multiple of
/// it, `wvunpack` writes zero bytes to pad it and then skips up to as many leading zero
/// bytes of the stored trailer. Indexed by libwavpack `WP_FORMAT_*`.
pub fn wvunpack_chunk_alignment(file_format: u8) -> u64 {
    match file_format {
        0 => 2, // wav
        1 => 8, // w64
        3 => 2, // dff
        5 => 2, // aif
        _ => 1, // caf, dsf
    }
}

/// How the audio bytes map to WavPack samples. Formats may be added in minor versions
/// (`#[non_exhaustive]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SampleFmt {
    /// Integer PCM in `bytes` bytes per sample. 8-bit samples are unsigned (WAV) unless
    /// `signed_bytes` (AIFF); wider ones are always signed.
    Pcm {
        /// bytes per sample (1..=4)
        bytes: u32,
        /// big-endian byte order (AIFF, AIFF-C `NONE`)
        big_endian: bool,
        /// 8-bit samples are signed (AIFF)
        signed_bytes: bool,
    },
    /// IEEE-754 single precision.
    Float32 {
        /// big-endian byte order (AIFF-C `fl32`)
        big_endian: bool,
    },
    /// DSD bytes. `lsb_first`: bit order of the file (the bytes are bit-reversed to MSB
    /// first for WavPack, as the CLI does); `dsf_blocks`: 4096-byte per-channel blocks.
    Dsd {
        /// the file stores the 1-bit samples LSB first (DSF with 1 bit per sample)
        lsb_first: bool,
        /// the audio is in 4096-byte blocks per channel (DSF)
        dsf_blocks: bool,
    },
}

/// A chunk found in the file (for reports: the parser does not need all of them).
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Chunk {
    /// The chunk id (`?` for non-printable bytes; Wave64 GUIDs as their FourCC or in hex).
    pub id: String,
    /// Offset of the chunk header in the file.
    pub offset: u64,
    /// Size of the chunk payload.
    pub size: u64,
}

/// A file WavPack can code: where its audio is and how to code it. Fields may be added in
/// minor versions (`#[non_exhaustive]`).
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Layout {
    /// The container.
    pub kind: Kind,
    /// e.g. "PCM (0x0001)", "EXTENSIBLE/IEEE float", "DSD (1-bit LSB first)"
    pub codec: String,
    /// WAVE format tag (0 for the other containers).
    pub format_tag: u32,
    /// Sample format of the audio bytes.
    pub fmt: SampleFmt,
    /// Number of channels.
    pub channels: u32,
    /// Channel mask, exactly as the wavpack CLI derives it from the header (without
    /// `--channel-order`):
    ///
    /// * WAV/BWF/RF64/BW64 (`riff.c`): the `dwChannelMask` of a `WAVE_FORMAT_EXTENSIBLE`
    ///   header as it is (any popcount; **0 stays 0**), else (no such field: `fmt ` chunk
    ///   under 40 bytes or `cbSize` < 6) [`default_channel_mask`];
    /// * Wave64 (`wave64.c`): the same, the field counting as present whenever the `fmt `
    ///   chunk is 40 bytes;
    /// * AIFF/AIFF-C (`aiff.c`): always [`default_channel_mask`];
    /// * DSF (`dsf.c`): from the channel type (0x4, 0x3, 0x7, 0x33, 0xf, 0x37, 0x3f);
    /// * DSDIFF (`dsdiff.c`): the speakers named in `CHNL` (`SLFT`/`MLFT` 0x1, `SRGT`/`MRGT`
    ///   0x2, `C` 0x4, `LFE` 0x8, `LS` 0x10, `RS` 0x20), 0 when none is.
    ///
    /// A stream with more than 2 channels and mask 0 is valid WavPack, but some decoders
    /// (FFmpeg) refuse it; [`Layout::encode_channel_mask`] is the mask the encoder is given.
    pub channel_mask: u32,
    /// Valid bits per sample (32 for float, 8 for DSD); [`wavpack_rs::EncodeConfig::bits_per_sample`].
    pub bits_per_sample: u32,
    /// Sample rate in Hz (DSD: the 1-bit rate).
    pub sample_rate: u32,
    /// The rate given to WavPack (DSD: bytes per second per channel);
    /// [`wavpack_rs::EncodeConfig::sample_rate`].
    pub wavpack_sample_rate: u32,
    /// qmode bits for the encoder ([`wavpack_rs::qmode`]: byte order, signed bytes, DSD
    /// bit order and blocking), as the CLI sets them
    pub qmode: u32,
    /// header length = offset of the first audio byte
    pub audio_off: u64,
    /// length of the audio (a whole number of frames)
    pub audio_len: u64,
    /// sample frames given to WavPack (DSD: bytes per channel)
    pub frames: u64,
    /// Length of the whole file.
    pub file_len: u64,
    /// The chunks found (including those after the audio, as far as they parse).
    pub chunks: Vec<Chunk>,
    /// Remarks about irregularities (truncated data, partial frames, ...).
    pub notes: Vec<String>,
}

impl Layout {
    /// Bytes per sample frame (DSD: one byte per channel).
    pub fn frame_bytes(&self) -> u64 {
        self.bytes_per_sample() as u64 * self.channels as u64
    }
    /// Container bytes per sample.
    pub fn bytes_per_sample(&self) -> u32 {
        match self.fmt {
            SampleFmt::Pcm { bytes, .. } => bytes,
            SampleFmt::Float32 { .. } => 4,
            SampleFmt::Dsd { .. } => 1,
        }
    }
    /// The audio is 32-bit float.
    pub fn is_float(&self) -> bool {
        matches!(self.fmt, SampleFmt::Float32 { .. })
    }
    /// Offset of the trailer (the first byte after the audio).
    pub fn trailer_off(&self) -> u64 {
        self.audio_off + self.audio_len
    }
    /// Length of the trailer.
    pub fn trailer_len(&self) -> u64 {
        self.file_len - self.trailer_off()
    }
    /// The audio is DSD.
    pub fn is_dsd(&self) -> bool {
        matches!(self.fmt, SampleFmt::Dsd { .. })
    }
    /// The file has ADM metadata (an `axml` or `chna` chunk).
    pub fn has_adm(&self) -> bool {
        self.chunks.iter().any(|c| c.id == "axml" || c.id == "chna")
    }
    /// The channel mask to encode with: [`Layout::channel_mask`], except that a mask of 0
    /// with 3 to 18 channels (a `WAVE_FORMAT_EXTENSIBLE` header with `dwChannelMask` 0, a
    /// DSDIFF file without speaker names) becomes [`default_channel_mask`], the mask the
    /// CLI gives a header without the field. The stream is then the one
    /// `wavpack --channel-order=FL,FR,FC,...` (the first n of the 18 Microsoft speakers)
    /// writes, byte for byte, and it has the channel information decoders such as FFmpeg
    /// require. The CLI without that option writes mask 0. Above 18 channels the CLI cannot
    /// name every channel and the mask is left as it is.
    ///
    /// Only the stream's channel information changes; the stored header (and so the file
    /// `wvunpack` restores) is the original's either way.
    pub fn encode_channel_mask(&self) -> u32 {
        if self.channel_mask == 0 && (3..=18).contains(&self.channels) {
            default_channel_mask(self.channels)
        } else {
            self.channel_mask
        }
    }
    /// The encoder configuration for this audio, as the wavpack CLI sets it up: channels,
    /// bits and bytes per sample, float, the WavPack rate, channel mask
    /// ([`Layout::encode_channel_mask`]), qmode, file format and the CLI's order of header
    /// and configuration ([`wavpack_rs::EncodeConfig::wrapper_before_config`]); everything else at
    /// [`wavpack_rs::EncodeConfig::new`]'s defaults. The wrapper
    /// header and trailer (the file's bytes before and after the audio) are left to the
    /// caller.
    ///
    /// ```no_run
    /// use wavpack_container::{head, parse, Parsed};
    ///
    /// let f = wavpack_container::io::open_source("take1.wav".as_ref())?;
    /// if let Parsed::Audio(l) = parse(&f, f.metadata()?.len(), &head(&f)) {
    ///     let mut cfg = l.encode_config(wavpack_rs::Mode::High);
    ///     cfg.wrapper_header = Some(wavpack_container::io::read_vec(&f, 0, l.audio_off as usize)?);
    /// }
    /// # Ok::<(), std::io::Error>(())
    /// ```
    pub fn encode_config(&self, mode: wavpack_rs::Mode) -> wavpack_rs::EncodeConfig {
        let mut cfg = wavpack_rs::EncodeConfig::new(
            self.channels,
            self.bits_per_sample,
            self.bytes_per_sample(),
            self.is_float(),
            self.wavpack_sample_rate,
            mode,
        );
        cfg.channel_mask = Some(self.encode_channel_mask());
        cfg.qmode = self.qmode;
        cfg.file_format = self.kind.file_format();
        cfg.wrapper_before_config = true;
        cfg
    }
    /// Duration in seconds.
    pub fn duration(&self) -> f64 {
        if self.is_dsd() {
            self.frames as f64 * 8.0 / self.sample_rate.max(1) as f64
        } else {
            self.frames as f64 / self.sample_rate.max(1) as f64
        }
    }
}

/// Parse result.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Parsed {
    /// A file WavPack can code.
    Audio(Layout),
    /// Recognised container that WavPack cannot code (or a broken one).
    Unsupported {
        /// the container, if recognised
        kind: Option<Kind>,
        /// why it cannot be coded
        reason: String,
        /// the chunks found before the problem
        chunks: Vec<Chunk>,
    },
    /// Not an audio container at all.
    NotAudio,
}

const W64_RIFF: [u8; 16] = [b'r', b'i', b'f', b'f', 0x2e, 0x91, 0xcf, 0x11, 0xa5, 0xd6, 0x28, 0xdb, 0x04, 0xc1, 0x00, 0x00];
const W64_WAVE: [u8; 16] = [b'w', b'a', b'v', b'e', 0xf3, 0xac, 0xd3, 0x11, 0x8c, 0xd1, 0x00, 0xc0, 0x4f, 0x8e, 0xdb, 0x8a];
const W64_FMT: [u8; 16] = [b'f', b'm', b't', b' ', 0xf3, 0xac, 0xd3, 0x11, 0x8c, 0xd1, 0x00, 0xc0, 0x4f, 0x8e, 0xdb, 0x8a];
const W64_DATA: [u8; 16] = [b'd', b'a', b't', b'a', 0xf3, 0xac, 0xd3, 0x11, 0x8c, 0xd1, 0x00, 0xc0, 0x4f, 0x8e, 0xdb, 0x8a];

/// The largest number of sample frames a WavPack stream can hold.
const MAX_WAVPACK_SAMPLES: u64 = (1 << 40) - 257;
/// WAVPACK_MAX_CLI_CHANS
const MAX_CHANS: u32 = 4096;

/// Container kind from the first bytes of a file.
pub fn sniff(head: &[u8]) -> Option<Kind> {
    if head.len() >= 12 && &head[8..12] == b"WAVE" {
        match &head[0..4] {
            b"RIFF" => return Some(Kind::Riff),
            b"RF64" => return Some(Kind::Rf64),
            b"BW64" => return Some(Kind::Bw64),
            _ => {}
        }
    }
    if head.len() >= 40 && head[0..16] == W64_RIFF && head[24..40] == W64_WAVE {
        return Some(Kind::W64);
    }
    if head.len() >= 16 && &head[0..4] == b"FRM8" && &head[12..16] == b"DSD " {
        return Some(Kind::Dff);
    }
    if head.len() >= 4 && &head[0..4] == b"DSD " {
        return Some(Kind::Dsf);
    }
    if head.len() >= 12 && &head[0..4] == b"FORM" {
        match &head[8..12] {
            b"AIFF" => return Some(Kind::Aiff),
            b"AIFC" => return Some(Kind::Aifc),
            _ => {}
        }
    }
    None
}

/// The channel mask the wavpack CLI gives `channels` channels when the header names no
/// speakers (`riff.c`, `wave64.c`, `aiff.c`, and raw PCM in `wavpack.c`): mono 0x4,
/// stereo 0x3, 3 to 18 channels the first n speakers (`(1 << n) - 1`: 6 channels 0x3F,
/// 8 channels 0xFF), more than 18 channels 0x3FFFF (all 18 Microsoft speakers; the rest
/// are unassigned).
///
/// ```
/// use wavpack_container::default_channel_mask;
/// assert_eq!(default_channel_mask(1), 0x4);
/// assert_eq!(default_channel_mask(2), 0x3);
/// assert_eq!(default_channel_mask(6), 0x3f);
/// assert_eq!(default_channel_mask(8), 0xff);
/// assert_eq!(default_channel_mask(18), 0x3ffff);
/// assert_eq!(default_channel_mask(24), 0x3ffff);
/// ```
pub fn default_channel_mask(channels: u32) -> u32 {
    if channels <= 2 {
        0x5 - channels
    } else if channels <= 18 {
        (1u32 << channels) - 1
    } else {
        0x3ffff
    }
}

fn le16(b: &[u8], o: usize) -> u32 {
    u16::from_le_bytes([b[o], b[o + 1]]) as u32
}
fn le32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
fn le64(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}
fn be64(b: &[u8], o: usize) -> u64 {
    u64::from_be_bytes(b[o..o + 8].try_into().unwrap())
}
fn be32(b: &[u8], o: usize) -> u32 {
    u32::from_be_bytes(b[o..o + 4].try_into().unwrap())
}
fn be16(b: &[u8], o: usize) -> u32 {
    u16::from_be_bytes([b[o], b[o + 1]]) as u32
}

fn fourcc(b: &[u8]) -> String {
    b.iter().map(|&c| if (0x20..0x7f).contains(&c) { c as char } else { '?' }).collect()
}

fn guid_name(g: &[u8]) -> String {
    if g[4..] == W64_FMT[4..] || g == W64_RIFF || g == W64_WAVE {
        fourcc(&g[..4])
    } else {
        g.iter().map(|b| format!("{b:02x}")).collect()
    }
}

/// The audio format from a WAVE `fmt ` chunk (the checks of the CLI's riff.c).
struct WaveFmt {
    tag: u32,
    codec: String,
    channels: u32,
    rate: u32,
    block_align: u32,
    bits: u32,
    fmt: SampleFmt,
    mask: u32,
}

/// The `fmt ` chunk (`b`: its payload; Wave64: rounded up to 8 bytes, as `wave64.c` reads
/// it). RIFF/RF64/BW64 follow `riff.c`, Wave64 `wave64.c`, which ignores `cbSize`.
fn parse_fmt(b: &[u8], w64: bool) -> Result<WaveFmt, String> {
    if b.len() < 16 {
        return Err(format!("fmt chunk too small ({} bytes)", b.len()));
    }
    let tag = le16(b, 0);
    let channels = le16(b, 2);
    let rate = le32(b, 4);
    let block_align = le16(b, 12);
    let bits_per_sample = le16(b, 14);
    let cb = if b.len() >= 18 { le16(b, 16) } else { 0 };
    if !w64 && b.len() >= 18 && cb as usize > b.len() - 18 {
        return Err("fmt chunk: cbSize larger than the chunk".into());
    }
    let full = b.len() == 40;
    let ext = full && tag == 0xfffe && (w64 || cb >= 8);
    let format = if ext { le16(b, 24) } else { tag };
    let valid = if full && (w64 || cb >= 2) && le16(b, 18) != 0 { le16(b, 18) } else { bits_per_sample };
    let codec = match (tag, format) {
        (0xfffe, 1) => "EXTENSIBLE/PCM".to_string(),
        (0xfffe, 3) => "EXTENSIBLE/IEEE float".to_string(),
        (0xfffe, f) => format!("EXTENSIBLE/0x{f:04x}"),
        (1, _) => "PCM (0x0001)".to_string(),
        (3, _) => "IEEE float (0x0003)".to_string(),
        (t, _) => format!("format tag 0x{t:04x}"),
    };
    let unsupported = |why: String| Err(format!("{codec}: {why}"));
    if format != 1 && format != 3 {
        return unsupported("not PCM or float (compressed or unknown format)".into());
    }
    if format == 3 && valid != 32 {
        return unsupported(format!("{valid}-bit float (WavPack codes 32-bit float only)"));
    }
    if channels == 0 || channels > MAX_CHANS {
        return unsupported(format!("{channels} channels"));
    }
    if block_align == 0 || block_align % channels != 0 || block_align / channels > 4 || block_align / channels < valid.div_ceil(8) {
        return unsupported(format!("block align {block_align} does not fit {channels} channels of {valid} bits"));
    }
    if !(1..=32).contains(&valid) {
        return unsupported(format!("{valid} bits per sample"));
    }
    let bytes = block_align / channels;
    if format == 3 && bytes != 4 {
        return unsupported("float samples not in 4 bytes".into());
    }
    // channel mask exactly as the CLI sets it: the default for the channel count when the
    // header has no dwChannelMask field (riff.c: fmt chunk < 40 bytes or cbSize < 6;
    // wave64.c: fmt chunk < 40 bytes), else the field as it is, 0 included
    let mask = if b.len() < 40 || (!w64 && cb < 6) { default_channel_mask(channels) } else { le32(b, 20) };
    let fmt = if format == 3 { SampleFmt::Float32 { big_endian: false } } else { SampleFmt::Pcm { bytes, big_endian: false, signed_bytes: false } };
    Ok(WaveFmt { tag, codec, channels, rate, block_align, bits: if format == 3 { 32 } else { valid }, fmt, mask })
}

/// Chunk header styles.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Style {
    /// RIFF: FourCC + LE32 size, even padding
    Riff,
    /// Wave64: GUID + LE64 size (including the header), 8-byte alignment
    W64,
    /// DSDIFF: FourCC + BE64 size, even padding
    Dff,
    /// AIFF: FourCC + BE32 size, even padding
    Aiff,
}

/// Chunks after the audio (best effort, for the report): stops at anything implausible.
fn trailing_chunks(f: &File, mut pos: u64, end: u64, style: Style, chunks: &mut Vec<Chunk>, notes: &mut Vec<String>) {
    let hlen = match style {
        Style::W64 => 24,
        Style::Dff => 12,
        Style::Riff | Style::Aiff => 8,
    };
    let mut n = 0;
    while pos + hlen <= end && n < 10_000 {
        let Ok(h) = read_vec(f, pos, hlen as usize) else { break };
        let (id, total) = match style {
            Style::W64 => (guid_name(&h[..16]), le64(&h, 16).div_ceil(8) * 8),
            Style::Dff => (fourcc(&h[..4]), 12 + be64(&h, 4).div_ceil(2) * 2),
            Style::Riff => (fourcc(&h[..4]), 8 + (le32(&h, 4) as u64).div_ceil(2) * 2),
            Style::Aiff => (fourcc(&h[..4]), 8 + (be32(&h, 4) as u64).div_ceil(2) * 2),
        };
        let plausible = id.chars().all(|c| c != '?') && total >= hlen && pos + total <= end + 1;
        if !plausible {
            break;
        }
        chunks.push(Chunk { id, offset: pos, size: total - hlen });
        pos += total;
        n += 1;
    }
    if pos < end {
        notes.push(format!("{} bytes of unparsed trailing data", end - pos));
    }
}

/// Parse the container of `f` (`len` bytes) whose first bytes are `head` (see [`head`]).
///
/// The file is only read (positional reads), never modified.
pub fn parse(f: &File, len: u64, head: &[u8]) -> Parsed {
    let Some(kind) = sniff(head) else {
        return Parsed::NotAudio;
    };
    let mut chunks = Vec::new();
    let r = match kind {
        Kind::Riff | Kind::Rf64 | Kind::Bw64 => parse_riff(f, len, kind, &mut chunks),
        Kind::W64 => parse_w64(f, len, &mut chunks),
        Kind::Dsf => parse_dsf(f, len, &mut chunks),
        Kind::Dff => parse_dff(f, len, &mut chunks),
        Kind::Aiff | Kind::Aifc => parse_aiff(f, len, kind, &mut chunks),
    };
    match r {
        Ok(l) => Parsed::Audio(l),
        Err(reason) => Parsed::Unsupported { kind: Some(kind), reason, chunks },
    }
}

/// The audio region and its sanity checks, common to the PCM containers.
#[allow(clippy::too_many_arguments)]
fn pcm_layout(kind: Kind, wf: WaveFmt, data_off: u64, declared: u64, len: u64, chunks: Vec<Chunk>, mut notes: Vec<String>, f: &File, w64: bool) -> Result<Layout, String> {
    let ba = wf.block_align as u64;
    let present = len.saturating_sub(data_off);
    let mut avail = declared;
    if declared > present {
        notes.push(format!("data chunk truncated: {declared} bytes declared, {present} present"));
        avail = present;
    }
    let frames = avail / ba;
    if frames == 0 {
        return Err("no complete audio frame in the data chunk".into());
    }
    if frames > MAX_WAVPACK_SAMPLES {
        return Err(format!("{frames} frames: more than a WavPack stream can hold"));
    }
    if avail % ba != 0 {
        notes.push(format!("{} bytes of a partial frame at the end of the data (stored in the trailer)", avail % ba));
    }
    let audio_len = frames * ba;
    let mut chunks = chunks;
    // what follows the data chunk (its pad byte and later chunks) is the trailer
    let data_end = data_off + declared.min(present);
    let next = if w64 { (data_off - 24).saturating_add((declared.saturating_add(24)).div_ceil(8) * 8) } else { data_end + (declared & 1) };
    let next = next.max(data_end).min(len);
    trailing_chunks(f, next, len, if w64 { Style::W64 } else { Style::Riff }, &mut chunks, &mut notes);
    Ok(Layout {
        kind,
        codec: wf.codec,
        format_tag: wf.tag,
        fmt: wf.fmt,
        channels: wf.channels,
        channel_mask: wf.mask,
        bits_per_sample: wf.bits,
        sample_rate: wf.rate,
        wavpack_sample_rate: wf.rate,
        qmode: 0,
        audio_off: data_off,
        audio_len,
        frames,
        file_len: len,
        chunks,
        notes,
    })
}

fn parse_riff(f: &File, len: u64, kind: Kind, chunks: &mut Vec<Chunk>) -> Result<Layout, String> {
    let mut notes = Vec::new();
    let mut pos = 12u64;
    let mut ds64: Option<(u64, u64, u64)> = None;
    let mut wf: Option<WaveFmt> = None;
    loop {
        if pos + 8 > len {
            return Err(format!("{}: no data chunk (file ends at {len} inside the header)", kind.name()));
        }
        let h = read_vec(f, pos, 8).map_err(|e| e.to_string())?;
        let id = fourcc(&h[..4]);
        let size = le32(&h, 4) as u64;
        match &h[..4] {
            b"ds64" => {
                if size < 28 || pos + 8 + 28 > len {
                    return Err("ds64 chunk too small".into());
                }
                let d = read_vec(f, pos + 8, 28).map_err(|e| e.to_string())?;
                ds64 = Some((le64(&d, 0), le64(&d, 8), le64(&d, 16)));
            }
            b"fmt " => {
                if wf.is_some() {
                    return Err("two fmt chunks".into());
                }
                if !(16..=40).contains(&size) {
                    return Err(format!("fmt chunk of {size} bytes"));
                }
                if pos + 8 + size > len {
                    return Err("fmt chunk truncated".into());
                }
                let d = read_vec(f, pos + 8, size as usize).map_err(|e| e.to_string())?;
                wf = Some(parse_fmt(&d, false)?);
            }
            b"data" => {
                chunks.push(Chunk { id, offset: pos, size });
                let Some(wf) = wf else {
                    return Err("data chunk before the fmt chunk".into());
                };
                if kind == Kind::Rf64 && ds64.is_none() {
                    return Err("RF64 without ds64 chunk".into());
                }
                let mut declared = size;
                if let Some((_, data64, count)) = ds64 {
                    if size == 0xffff_ffff {
                        declared = data64;
                        chunks.last_mut().unwrap().size = data64;
                        if count != 0 && count != data64 / wf.block_align as u64 {
                            notes.push(format!("ds64 sample count {count} does not match the data size"));
                        }
                    }
                } else if size == 0xffff_ffff {
                    notes.push("data size 0xffffffff without ds64: audio runs to the end of the file".into());
                }
                return pcm_layout(kind, wf, pos + 8, declared, len, std::mem::take(chunks), notes, f, false);
            }
            _ => {}
        }
        chunks.push(Chunk { id, offset: pos, size });
        pos += 8 + size + (size & 1);
    }
}

fn parse_w64(f: &File, len: u64, chunks: &mut Vec<Chunk>) -> Result<Layout, String> {
    let mut pos = 40u64;
    let mut wf: Option<WaveFmt> = None;
    loop {
        if pos + 24 > len {
            return Err("Wave64: no data chunk".into());
        }
        let h = read_vec(f, pos, 24).map_err(|e| e.to_string())?;
        let size = le64(&h, 16);
        if size < 24 {
            return Err("Wave64: chunk size below 24".into());
        }
        let id = guid_name(&h[..16]);
        if h[..16] == W64_FMT {
            let n = size - 24;
            if !(16..=40).contains(&n) || pos + size > len {
                return Err(format!("Wave64: fmt chunk of {n} bytes"));
            }
            if wf.is_some() {
                return Err("two fmt chunks".into());
            }
            // wave64.c reads the chunk rounded up to 8 bytes (16..=40 stays within 40)
            let r = n.div_ceil(8) * 8;
            if pos + 24 + r > len {
                return Err(format!("Wave64: fmt chunk of {n} bytes"));
            }
            wf = Some(parse_fmt(&read_vec(f, pos + 24, r as usize).map_err(|e| e.to_string())?, true)?);
        } else if h[..16] == W64_DATA {
            chunks.push(Chunk { id, offset: pos, size: size - 24 });
            let Some(wf) = wf else {
                return Err("data chunk before the fmt chunk".into());
            };
            return pcm_layout(Kind::W64, wf, pos + 24, size - 24, len, std::mem::take(chunks), Vec::new(), f, true);
        }
        chunks.push(Chunk { id, offset: pos, size: size - 24 });
        pos += size.div_ceil(8) * 8;
    }
}

fn parse_dsf(f: &File, len: u64, chunks: &mut Vec<Chunk>) -> Result<Layout, String> {
    let mut notes = Vec::new();
    if len < 92 {
        return Err("DSF: file shorter than its headers".into());
    }
    let h = read_vec(f, 0, 92).map_err(|e| e.to_string())?;
    let file_size = le64(&h, 12);
    let meta = le64(&h, 20);
    chunks.push(Chunk { id: "DSD ".into(), offset: 0, size: le64(&h, 4) });
    if &h[28..32] != b"fmt " || le64(&h, 32) != 52 {
        return Err("DSF: no 52-byte fmt chunk".into());
    }
    chunks.push(Chunk { id: "fmt ".into(), offset: 28, size: 52 });
    let (version, format_id, chan_type, nch, rate, bps) = (le32(&h, 40), le32(&h, 44), le32(&h, 48), le32(&h, 52), le32(&h, 56), le32(&h, 60));
    let sample_count = le64(&h, 64);
    let block = le32(&h, 72);
    if version != 1 || format_id != 0 || block != 4096 || !(1..=6).contains(&nch) || !(1..=7).contains(&chan_type) || (bps != 1 && bps != 8) {
        return Err(format!("DSF: unsupported fmt (version {version}, format {format_id}, {nch} ch, type {chan_type}, {bps} bits, block {block})"));
    }
    if &h[80..84] != b"data" {
        return Err("DSF: no data chunk after fmt".into());
    }
    let data_size = le64(&h, 84).saturating_sub(12);
    chunks.push(Chunk { id: "data".into(), offset: 80, size: data_size });
    if file_size != 0 && file_size != len {
        notes.push(format!("DSF file size field {file_size} != actual {len}"));
    }
    let present = len - 92;
    let avail = data_size.min(present);
    let group = 4096 * nch as u64;
    let blocks = avail / group;
    if blocks == 0 {
        return Err("DSF: no complete 4096-byte block group".into());
    }
    let audio_len = blocks * group;
    let frames = blocks * 4096;
    let real = sample_count.div_ceil(8);
    if frames > real {
        notes.push(format!("DSF: {} padding bytes per channel of the last block are coded as audio", frames - real));
    }
    if avail < data_size {
        notes.push(format!("DSF data truncated: {data_size} declared, {present} present"));
    }
    if meta != 0 && meta < len {
        chunks.push(Chunk { id: "ID3 metadata".into(), offset: meta, size: len - meta });
    }
    let masks = [0x04u32, 0x03, 0x07, 0x33, 0x0f, 0x37, 0x3f];
    let lsb = bps == 1;
    Ok(Layout {
        kind: Kind::Dsf,
        codec: format!("DSD ({})", if lsb { "LSB first" } else { "MSB first" }),
        format_tag: 0,
        fmt: SampleFmt::Dsd { lsb_first: lsb, dsf_blocks: true },
        channels: nch,
        channel_mask: masks[chan_type as usize - 1],
        bits_per_sample: 8,
        sample_rate: rate,
        wavpack_sample_rate: rate.div_ceil(8),
        qmode: if lsb { wavpack_rs::qmode::DSD_LSB_FIRST } else { wavpack_rs::qmode::DSD_MSB_FIRST } | wavpack_rs::qmode::DSD_IN_BLOCKS,
        audio_off: 92,
        audio_len,
        frames,
        file_len: len,
        chunks: std::mem::take(chunks),
        notes,
    })
}

fn parse_dff(f: &File, len: u64, chunks: &mut Vec<Chunk>) -> Result<Layout, String> {
    let mut notes = Vec::new();
    let h = read_vec(f, 0, 16).map_err(|e| e.to_string())?;
    let form = be64(&h, 4);
    if form + 12 != len {
        notes.push(format!("FRM8 size {} != file size - 12", form));
    }
    chunks.push(Chunk { id: "FRM8".into(), offset: 0, size: form });
    let mut pos = 16u64;
    let (mut nch, mut rate, mut mask) = (0u32, 0u32, 0u32);
    loop {
        if pos + 12 > len {
            return Err("DSDIFF: no DSD sound data chunk".into());
        }
        let c = read_vec(f, pos, 12).map_err(|e| e.to_string())?;
        let id = fourcc(&c[..4]);
        let size = be64(&c, 4);
        chunks.push(Chunk { id: id.clone(), offset: pos, size });
        match &c[..4] {
            b"PROP" => {
                if !(4..=1 << 20).contains(&size) || pos + 12 + size > len {
                    return Err("DSDIFF: bad PROP chunk".into());
                }
                let p = read_vec(f, pos + 12, size as usize).map_err(|e| e.to_string())?;
                if &p[..4] == b"SND " {
                    let mut q = 4usize;
                    while q + 12 <= p.len() {
                        let sid = &p[q..q + 4];
                        let ss = be64(&p, q + 4) as usize;
                        let body = q + 12;
                        if ss > p.len() - body {
                            return Err("DSDIFF: bad PROP sub-chunk".into());
                        }
                        match sid {
                            b"FS  " if ss == 4 => rate = be32(&p, body),
                            b"CHNL" if ss >= 2 => {
                                nch = be16(&p, body);
                                let named = (ss - 2) / 4;
                                for k in 0..named {
                                    let o = body + 2 + 4 * k;
                                    mask |= match &p[o..o + 4] {
                                        b"SLFT" | b"MLFT" => 0x1,
                                        b"SRGT" | b"MRGT" => 0x2,
                                        b"LS  " => 0x10,
                                        b"RS  " => 0x20,
                                        b"C   " => 0x4,
                                        b"LFE " => 0x8,
                                        _ => 0,
                                    };
                                }
                            }
                            b"CMPR" if ss >= 4 => {
                                if &p[body..body + 4] != b"DSD " {
                                    return Err(format!("DSDIFF compressed with {} (only uncompressed DSD is supported)", fourcc(&p[body..body + 4])));
                                }
                            }
                            _ => {}
                        }
                        q = body + ss + (ss & 1);
                    }
                }
            }
            b"DST " => return Err("DSDIFF: DST-compressed sound data".into()),
            b"DSD " => {
                if nch == 0 || nch > MAX_CHANS || rate == 0 {
                    return Err("DSDIFF: sound data before a valid PROP chunk".into());
                }
                let data_off = pos + 12;
                let present = len - data_off;
                let avail = size.min(present);
                if size > present {
                    notes.push(format!("DSD data truncated: {size} declared, {present} present"));
                }
                let frames = avail / nch as u64;
                if frames == 0 || frames > MAX_WAVPACK_SAMPLES {
                    return Err(format!("DSDIFF: {frames} frames"));
                }
                let audio_len = frames * nch as u64;
                let mut chunks = std::mem::take(chunks);
                trailing_chunks(f, (data_off + avail + (avail & 1)).min(len), len, Style::Dff, &mut chunks, &mut notes);
                return Ok(Layout {
                    kind: Kind::Dff,
                    codec: "DSD (MSB first)".into(),
                    format_tag: 0,
                    fmt: SampleFmt::Dsd { lsb_first: false, dsf_blocks: false },
                    channels: nch,
                    channel_mask: mask,
                    bits_per_sample: 8,
                    sample_rate: rate,
                    wavpack_sample_rate: rate.div_ceil(8),
                    qmode: wavpack_rs::qmode::DSD_MSB_FIRST,
                    audio_off: data_off,
                    audio_len,
                    frames,
                    file_len: len,
                    chunks,
                    notes,
                });
            }
            _ => {}
        }
        pos += 12 + size + (size & 1);
    }
}

/// An 80-bit IEEE extended number (the AIFF sample rate) as `f64`, like the CLI's
/// `get_extended()`.
fn extended(b: &[u8]) -> f64 {
    let exp = be16(b, 0);
    let mant = u64::from_be_bytes(b[2..10].try_into().unwrap());
    let sign = if exp & 0x8000 != 0 { -1.0 } else { 1.0 };
    mant as f64 * 2f64.powi((exp & 0x7fff) as i32 - 16446) * sign
}

/// AIFF and AIFF-C, with the checks and the configuration of the CLI's aiff.c: `NONE`
/// (and AIFF without a compression type) is big-endian PCM, `sowt` little-endian PCM,
/// `fl32` / `FL32` big-endian 32-bit float; 8-bit samples are signed; any other
/// compression type is unsupported. The sound data starts after the `SSND` chunk's
/// `offset` bytes (stored in the header, as the CLI does).
fn parse_aiff(f: &File, len: u64, kind: Kind, chunks: &mut Vec<Chunk>) -> Result<Layout, String> {
    struct Comm {
        channels: u32,
        frames: u32,
        sample_size: u32,
        rate: u32,
        big_endian: bool,
        float: bool,
        codec: String,
    }
    let mut notes = Vec::new();
    let name = kind.name();
    let mut pos = 12u64;
    let mut comm: Option<Comm> = None;
    loop {
        if pos + 8 > len {
            return Err(format!("{name}: no SSND chunk (file ends at {len} inside the header)"));
        }
        let h = read_vec(f, pos, 8).map_err(|e| e.to_string())?;
        let id = fourcc(&h[..4]);
        let size = be32(&h, 4) as u64;
        match &h[..4] {
            b"COMM" => {
                if comm.is_some() {
                    return Err(format!("{name}: two COMM chunks"));
                }
                if !(18..=4096).contains(&size) || pos + 8 + size > len {
                    return Err(format!("{name}: COMM chunk of {size} bytes"));
                }
                let d = read_vec(f, pos + 8, size as usize).map_err(|e| e.to_string())?;
                let channels = be16(&d, 0);
                let frames = be32(&d, 2);
                let sample_size = be16(&d, 6);
                let rate = extended(&d[8..18]);
                let ctype: [u8; 4] = if size >= 22 { d[18..22].try_into().unwrap() } else { *b"NONE" };
                let codec = if size >= 22 { format!("{name} '{}'", fourcc(&ctype)) } else { format!("{name} PCM") };
                let unsupported = |why: String| Err(format!("{codec}: {why}"));
                let (big_endian, float) = match &ctype {
                    b"NONE" | b"none" => (true, false),
                    b"FL32" | b"fl32" => (true, true),
                    b"SOWT" | b"sowt" => (false, false),
                    _ => return unsupported("compressed or unknown compression type (only NONE, sowt and fl32 are uncompressed)".into()),
                };
                if !(rate > 0.0 && rate <= 16_777_215.0) {
                    return unsupported(format!("sample rate {rate}"));
                }
                if float && sample_size != 32 {
                    return unsupported(format!("{sample_size}-bit float (WavPack codes 32-bit float only)"));
                }
                if channels == 0 || channels > MAX_CHANS {
                    return unsupported(format!("{channels} channels"));
                }
                if !(1..=32).contains(&sample_size) {
                    return unsupported(format!("{sample_size} bits per sample"));
                }
                if rate != rate.floor() {
                    notes.push(format!("non-integral sample rate {rate} is stored rounded (as the CLI does)"));
                }
                let rate = if rate < 1.0 { 1 } else { (rate + 0.5).floor() as u32 };
                comm = Some(Comm { channels, frames, sample_size, rate, big_endian, float, codec });
            }
            b"SSND" => {
                chunks.push(Chunk { id, offset: pos, size });
                let Some(c) = comm else {
                    return Err(format!("{name}: SSND chunk before the COMM chunk"));
                };
                if size < 8 || pos + 16 > len {
                    return Err(format!("{name}: SSND chunk too small"));
                }
                let d = read_vec(f, pos + 8, 8).map_err(|e| e.to_string())?;
                let (offset, block_size) = (be32(&d, 0) as u64, be32(&d, 4) as u64);
                let bytes = c.sample_size.div_ceil(8);
                let fb = bytes as u64 * c.channels as u64;
                if offset > 65536 || (block_size != 0 && block_size != fb) {
                    return Err(format!("{}: SSND offset {offset} / block size {block_size} (unsupported alignment)", c.codec));
                }
                let data_off = pos + 16 + offset;
                if data_off > len {
                    return Err(format!("{name}: SSND offset beyond the end of the file"));
                }
                let declared = size.saturating_sub(8 + offset);
                let present = len - data_off;
                let mut avail = declared;
                if declared > present {
                    notes.push(format!("sound data truncated: {declared} bytes declared, {present} present"));
                    avail = present;
                }
                let frames = avail / fb;
                if frames == 0 {
                    return Err(format!("{name}: no complete audio frame in the SSND chunk"));
                }
                if frames != c.frames as u64 {
                    notes.push(format!("COMM says {} frames, the SSND chunk holds {frames}", c.frames));
                }
                if avail % fb != 0 {
                    notes.push(format!("{} bytes of a partial frame at the end of the sound data (stored in the trailer)", avail % fb));
                }
                let mut chunks = std::mem::take(chunks);
                let next = (pos + 8 + size + (size & 1)).max(data_off + avail).min(len);
                trailing_chunks(f, next, len, Style::Aiff, &mut chunks, &mut notes);
                let mut qmode = if c.big_endian { wavpack_rs::qmode::BIG_ENDIAN } else { 0 };
                if c.sample_size <= 8 {
                    qmode |= wavpack_rs::qmode::SIGNED_BYTES;
                }
                let n = c.channels;
                // aiff.c: always the default for the channel count
                let channel_mask = default_channel_mask(n);
                let fmt = if c.float { SampleFmt::Float32 { big_endian: true } } else { SampleFmt::Pcm { bytes, big_endian: c.big_endian, signed_bytes: true } };
                return Ok(Layout {
                    kind,
                    codec: c.codec,
                    format_tag: 0,
                    fmt,
                    channels: n,
                    channel_mask,
                    bits_per_sample: if c.float { 32 } else { c.sample_size },
                    sample_rate: c.rate,
                    wavpack_sample_rate: c.rate,
                    qmode,
                    audio_off: data_off,
                    audio_len: frames * fb,
                    frames,
                    file_len: len,
                    chunks,
                    notes,
                });
            }
            _ => {}
        }
        chunks.push(Chunk { id, offset: pos, size });
        pos += 8 + size + (size & 1);
    }
}

/// First bytes of a file (for [`sniff`] and [`parse`]).
pub fn head(f: &File) -> Vec<u8> {
    let mut b = vec![0u8; 64];
    let n = read_at_full(f, &mut b, 0).unwrap_or(0);
    b.truncate(n);
    b
}
