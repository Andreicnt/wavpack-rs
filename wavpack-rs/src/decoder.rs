// WavPack stream decoder (multi-block / multichannel assembly), ported to Rust from
// WavPack 5.8.1 (unpack_utils.c, open_utils.c, common_utils.c).
// Copyright (c) 1998 - 2013 Conifer Software. All Rights Reserved.
// Copyright (c) 1998 - 2025 David Bryant. All Rights Reserved.
// Distributed under the BSD Software License (BSD-3-Clause); see
// the LICENSE file for the full license text.
// Rust port and further development: Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic). Licensed under the same BSD-3-Clause terms.

//! Splits an in-memory WavPack stream into blocks and assembles the decoded streams into
//! interleaved multichannel samples. Unlike libwavpack (which mutes and counts errors), any
//! inconsistency is reported as an error: the caller must never get silently wrong audio.
//!
//! The checks, in order: every block header is valid and its block checksum matches
//! (`split_blocks()`); blocks of a sample group are contiguous, share index and length,
//! start with `INITIAL_BLOCK` and end with `FINAL_BLOCK`, and together carry exactly the
//! stream's channel count; block indices are continuous; the total matches the header's
//! `total_samples` when known. Memory is only allocated for groups whose blocks are
//! actually present (headers alone cannot make the decoder allocate).
//!
//! C correspondence: this replaces the block-reading loop of unpack_utils.c
//! (`WavpackUnpackSamples()`) and the stream set-up of open_utils.c
//! (`WavpackOpenFileInputEx64()`: channel count / mask defaults, sample rate from the
//! header index or `ID_SAMPLE_RATE`, DSD rate multiplier); `channel_mask = 0x5 - channels`
//! for mono/stereo streams without `ID_CHANNEL_INFO` is libwavpack's default.

use crate::unpack::{decode_block, verify_block, BlockHeader, ContextMeta};
use crate::utils::*;
use crate::{Error, Info};

/// One verified block: its parsed header and its bytes (header included).
pub(crate) struct Block<'a> {
    pub hdr: BlockHeader,
    pub data: &'a [u8],
}

/// Split a byte stream into verified WavPack blocks. Trailing APEv2 / ID3v1 tags are
/// tolerated (and ignored) only if `allow_tags`.
pub(crate) fn split_blocks(stream: &[u8], allow_tags: bool) -> Result<Vec<Block<'_>>, Error> {
    let mut blocks = Vec::new();
    let mut pos = 0usize;
    while pos < stream.len() {
        let rest = &stream[pos..];
        let hdr = match BlockHeader::parse(rest) {
            Some(h) => h,
            None => {
                if allow_tags && is_tag(rest) {
                    break;
                }
                return Err(Error::Corrupt("invalid block header"));
            }
        };
        let size = hdr.total_size();
        if size > rest.len() {
            return Err(Error::Truncated);
        }
        let data = &rest[..size];
        if !verify_block(data, true) {
            return Err(Error::Checksum);
        }
        blocks.push(Block { hdr, data });
        pos += size;
    }
    Ok(blocks)
}

/// Start of an APEv2 or ID3v1 tag.
fn is_tag(b: &[u8]) -> bool {
    b.starts_with(b"APETAGEX") || b.starts_with(b"TAG")
}

/// Full decoder. `wvc` is an optional correction stream (hybrid lossless).
pub(crate) fn decode_stream(stream: &[u8], wvc: Option<&[u8]>) -> Result<(Vec<i32>, Info), Error> {
    let blocks = split_blocks(stream, true)?;
    let wvc_blocks = match wvc {
        Some(w) => split_blocks(w, true)?.into_iter().filter(|b| b.hdr.block_samples != 0).collect::<Vec<_>>(),
        None => Vec::new(),
    };
    let mut wvc_iter = wvc_blocks.iter();
    let mut st = State::new(wvc.is_some());
    let mut out: Vec<i32> = Vec::new();
    let mut i = 0;
    while i < blocks.len() {
        i += st.unit(&blocks[i..], &mut wvc_iter, &mut out)?;
    }
    let info = st.finish()?;
    Ok((out, info))
}

/// Decoder state carried from one block (or sample group) to the next.
struct State {
    ctx: ContextMeta,
    info: Option<Info>,
    nch: usize,
    expected_index: i64,
    first_hdr: Option<BlockHeader>,
    non_audio_before: u32,
    /// metadata-only blocks accepted before the first audio block
    max_leading: u32,
    decoded: u64,
    have_wvc: bool,
}

/// Metadata-only blocks libwavpack's reader accepts before the first audio block.
pub(crate) const MAX_LEADING_METADATA_BLOCKS: u32 = 17;

impl State {
    fn new(have_wvc: bool) -> State {
        State {
            ctx: ContextMeta::new(),
            info: None,
            nch: 0,
            expected_index: 0,
            first_hdr: None,
            non_audio_before: 0,
            max_leading: MAX_LEADING_METADATA_BLOCKS,
            decoded: 0,
            have_wvc,
        }
    }

    /// Decode the unit starting at `blocks[0]`: a metadata-only block, or a whole sample
    /// group (whose blocks must all be in `blocks`). Appends the samples to `out` and
    /// returns the number of blocks used.
    fn unit<'a>(&mut self, blocks: &[Block<'a>], wvc_iter: &mut std::slice::Iter<'_, Block<'a>>, out: &mut Vec<i32>) -> Result<usize, Error> {
        let b = &blocks[0];
        if b.hdr.block_samples == 0 {
            // metadata-only block
            decode_block(b.data, None, &mut self.ctx, &b.hdr)?;
            if self.info.is_none() {
                self.non_audio_before += 1;
                if self.non_audio_before > self.max_leading {
                    return Err(Error::Corrupt("no audio blocks"));
                }
            }
            return Ok(1);
        }

        if b.hdr.flags & INITIAL_BLOCK == 0 {
            return Err(Error::Corrupt("expected initial block of a sample group"));
        }

        let group_index = b.hdr.block_index;
        let n = b.hdr.block_samples as usize;
        let is_hybrid = b.hdr.flags & HYBRID_FLAG != 0;

        if self.info.is_none() {
            self.first_hdr = Some(b.hdr);
            self.expected_index = group_index;
        }
        if group_index != self.expected_index {
            return Err(Error::Corrupt("discontinuity in block indices"));
        }

        // Structural pre-scan of the group (before allocating anything): the blocks up to the
        // FINAL block must exist and describe the same samples. This bounds memory use by the
        // amount of input actually present, whatever the headers claim.
        let mut group_chans = 0usize;
        {
            let mut k = 0;
            loop {
                let bk = blocks.get(k).ok_or(Error::Truncated)?;
                if bk.hdr.block_samples as usize != n || bk.hdr.block_index != group_index {
                    return Err(Error::Corrupt("inconsistent block in sample group"));
                }
                if k != 0 && bk.hdr.flags & INITIAL_BLOCK != 0 {
                    return Err(Error::Corrupt("unterminated sample group"));
                }
                group_chans += if bk.hdr.flags & MONO_FLAG != 0 { 1 } else { 2 };
                if bk.hdr.flags & FINAL_BLOCK != 0 {
                    break;
                }
                k += 1;
            }
        }
        if self.nch != 0 && group_chans < self.nch {
            return Err(Error::Corrupt("missing channels in sample group"));
        }

        let mut offset = 0usize;
        let mut group_out: Vec<i32> = Vec::new();
        let mut first_in_group = true;
        let mut i = 0;

        loop {
            if i >= blocks.len() {
                return Err(Error::Truncated);
            }
            let blk = &blocks[i];
            if blk.hdr.block_samples == 0 {
                // metadata block inside a group is not something libwavpack produces
                return Err(Error::Corrupt("metadata block inside sample group"));
            }
            if !first_in_group && (blk.hdr.flags & INITIAL_BLOCK != 0 || blk.hdr.block_index != group_index || blk.hdr.block_samples as usize != n) {
                return Err(Error::Corrupt("inconsistent block in sample group"));
            }

            let wvc_blk = if is_hybrid && self.have_wvc {
                Some(wvc_iter.next().ok_or(Error::Corrupt("correction stream too short"))?.data)
            } else {
                None
            };

            let dec = decode_block(blk.data, wvc_blk, &mut self.ctx, &blk.hdr)?;

            if self.info.is_none() {
                // first audio block: establish the stream configuration (WavpackOpenFileInput)
                let ctx = &mut self.ctx;
                if ctx.num_channels == 0 {
                    ctx.num_channels = if blk.hdr.flags & MONO_FLAG != 0 { 1 } else { 2 };
                    ctx.channel_mask = 0x5 - ctx.num_channels;
                }
                self.nch = ctx.num_channels as usize;
                if self.nch == 0 {
                    return Err(Error::Corrupt("zero channels"));
                }
                let flags = blk.hdr.flags;
                let srate_idx = ((flags & SRATE_MASK) >> SRATE_LSB) as usize;
                let mut sample_rate = if ctx.sample_rate != 0 {
                    ctx.sample_rate
                } else if srate_idx == 15 {
                    44100
                } else {
                    SAMPLE_RATES[srate_idx]
                };
                if let Some(p) = dec.dsd_power {
                    // DSD: rate in bytes per second per channel (native bit rate = 8x)
                    sample_rate = sample_rate.wrapping_mul(1u32 << (p & 31));
                }
                let total = self.first_hdr.map(|h| h.total_samples).unwrap_or(-1);
                let (bytes_per_sample, bits_per_sample) = if flags & DSD_FLAG != 0 {
                    (1, 8)
                } else {
                    let bytes = (flags & BYTES_STORED) + 1;
                    (bytes, bytes * 8 - ((flags & SHIFT_MASK) >> SHIFT_LSB))
                };
                self.info = Some(Info {
                    channels: ctx.num_channels,
                    channel_mask: ctx.channel_mask,
                    bits_per_sample,
                    bytes_per_sample,
                    float: flags & FLOAT_DATA != 0,
                    float_norm_exp: dec.float_norm_exp as u32,
                    sample_rate,
                    total_samples: if total >= 0 && group_index == 0 { Some(total as u64) } else { None },
                    stream_version: blk.hdr.version,
                    dsd: flags & DSD_FLAG != 0,
                    hybrid: is_hybrid,
                    lossless: !is_hybrid || self.have_wvc,
                    // as stored in the first block (finish() takes them again, with the
                    // MD5 sum, which comes at the end)
                    config_flags: ctx.config_flags,
                    qmode: ctx.qmode,
                    md5: None,
                    wrapper_header: Vec::new(),
                    wrapper_trailer: Vec::new(),
                    channel_identities: None,
                });
                if group_chans < self.nch {
                    return Err(Error::Corrupt("missing channels in sample group"));
                }
                group_out = vec![0; n * self.nch];
            } else if first_in_group {
                group_out = vec![0; n * self.nch];
            }

            let nch = self.nch;
            let bch = dec.channels as usize;
            if offset >= nch || (bch == 2 && offset == nch - 1) {
                return Err(Error::Corrupt("more channels in blocks than in stream"));
            }
            if dec.samples.len() != n * bch {
                return Err(Error::Corrupt("block decoded to wrong length"));
            }
            if bch == 1 {
                for (k, v) in dec.samples.iter().enumerate() {
                    group_out[k * nch + offset] = *v;
                }
            } else {
                for k in 0..n {
                    group_out[k * nch + offset] = dec.samples[k * 2];
                    group_out[k * nch + offset + 1] = dec.samples[k * 2 + 1];
                }
            }
            offset += bch;
            first_in_group = false;
            i += 1;

            if blk.hdr.flags & FINAL_BLOCK != 0 {
                break;
            }
        }

        if offset != self.nch {
            return Err(Error::Corrupt("missing channels in sample group"));
        }

        out.extend_from_slice(&group_out);
        self.expected_index += n as i64;
        self.decoded += n as u64;
        Ok(i)
    }

    /// The wrapper header seen so far (`ID_RIFF_HEADER` and `ID_ALT_HEADER` data).
    fn header(&self) -> &[u8] {
        if self.ctx.wrapper_header.is_empty() {
            &self.ctx.alt_header
        } else {
            &self.ctx.wrapper_header
        }
    }

    fn finish(mut self) -> Result<Info, Error> {
        let mut info = self.info.take().ok_or(Error::Corrupt("no audio blocks"))?;
        if let Some(t) = info.total_samples {
            if t != self.decoded {
                return Err(Error::Truncated);
            }
        } else {
            info.total_samples = Some(self.decoded);
        }
        let ctx = &mut self.ctx;
        info.config_flags = ctx.config_flags;
        info.qmode = ctx.qmode;
        info.md5 = ctx.md5.or(ctx.alt_md5);
        // libwavpack returns RIFF and ALT wrapper data alike (WavpackGetWrapperData() with
        // OPEN_ALT_TYPES); a stream holds one kind or the other
        let mut header = std::mem::take(&mut ctx.wrapper_header);
        header.extend_from_slice(&ctx.alt_header);
        info.wrapper_header = header;
        info.wrapper_trailer = std::mem::take(&mut ctx.wrapper_trailer);
        info.channel_identities = ctx.channel_identities.take();
        Ok(info)
    }
}

/// Incremental decoder: stream bytes in (in pieces of any size), samples out, with bounded
/// memory.
///
/// It decodes exactly what [`crate::decode`] decodes, with the same checks, one block or
/// sample group at a time: memory use is one sample group (about 0.25 s to 1 s of audio)
/// plus the wrapper header and trailer. Correction streams are not supported here.
///
/// The wrapper header is complete once the first samples have come out (it is stored in
/// the blocks before the first audio, and in the first audio block); the trailer comes at
/// the end of the stream and is returned by [`StreamDecoder::finish`].
///
/// ```
/// use wavpack_rs::{EncodeConfig, Mode, StreamDecoder};
///
/// let pcm: Vec<i32> = (0..96_000).map(|i| ((i as f64 * 0.01).sin() * 9_000.0) as i32).collect();
/// let mut cfg = EncodeConfig::new(2, 16, 2, false, 48_000, Mode::Default);
/// cfg.wrapper_header = Some(b"RIFF....WAVE".to_vec());
/// let wv = wavpack_rs::encode_with(&pcm, &cfg)?;
///
/// let mut dec = StreamDecoder::new();
/// let mut samples = Vec::new();
/// for piece in wv.chunks(1000) {
///     dec.write(piece, &mut samples)?;
/// }
/// assert_eq!(dec.wrapper_header(), b"RIFF....WAVE");
/// let info = dec.finish()?;
/// assert_eq!(samples, pcm);
/// assert_eq!(info.total_samples, Some(48_000));
/// # Ok::<(), wavpack_rs::Error>(())
/// ```
pub struct StreamDecoder {
    st: State,
    buf: Vec<u8>,
    /// start of the undecoded bytes in `buf`
    pos: usize,
    /// an APEv2 / ID3v1 tag was reached: everything after it is ignored
    tags: bool,
}

impl std::fmt::Debug for StreamDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StreamDecoder")
            .field("info", &self.st.info)
            .field("frames_decoded", &self.st.decoded)
            .finish_non_exhaustive()
    }
}

impl Default for StreamDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamDecoder {
    /// A decoder at the start of a stream.
    pub fn new() -> StreamDecoder {
        StreamDecoder { st: State::new(false), buf: Vec::new(), pos: 0, tags: false }
    }

    /// The stream parameters, once the first audio block has been decoded, including
    /// `qmode` and `config_flags` (the `wrapper_header` / `wrapper_trailer` / `md5` fields are
    /// filled in only by [`StreamDecoder::finish`]).
    pub fn info(&self) -> Option<&Info> {
        self.st.info.as_ref()
    }

    /// The wrapper header read so far (complete once samples have come out).
    pub fn wrapper_header(&self) -> &[u8] {
        self.st.header()
    }

    /// Accept up to `n` metadata-only blocks before the first audio block (default 17,
    /// libwavpack's limit, which is reached by a wrapper header of about 17 MB: the header
    /// is stored in blocks of 1,000,000 bytes). A larger limit lets this decoder read
    /// streams whose header is larger than libwavpack can read back (an encoder writes
    /// them without complaint); such streams are then decodable by wavpack-rs only. The
    /// header is held in memory, so the limit also bounds the memory a damaged or hostile
    /// stream can make the decoder use. Call it before the first [`StreamDecoder::write`].
    pub fn set_max_leading_metadata_blocks(&mut self, n: u32) {
        self.st.max_leading = n;
    }

    /// Frames (samples per channel) decoded so far.
    pub fn frames_decoded(&self) -> u64 {
        self.st.decoded
    }

    /// Length of the unit (metadata-only block or sample group) at the start of `b`, if it
    /// is complete. A unit that cannot be valid is returned as far as it goes, so that
    /// decoding it reports the error.
    fn unit_len(b: &[u8]) -> Result<Option<usize>, Error> {
        let mut pos = 0usize;
        let mut first = true;
        loop {
            let rest = &b[pos..];
            if rest.len() < 32 {
                return Ok(None);
            }
            let hdr = match BlockHeader::parse(rest) {
                Some(h) => h,
                None if first => return Err(Error::Corrupt("invalid block header")),
                // let the group decoder report the broken group
                None => return Ok(Some(pos)),
            };
            if !first && (hdr.block_samples == 0 || hdr.flags & INITIAL_BLOCK != 0) {
                return Ok(Some(pos));
            }
            let size = hdr.total_size();
            if size > rest.len() {
                return Ok(None);
            }
            pos += size;
            if hdr.block_samples == 0 || hdr.flags & FINAL_BLOCK != 0 {
                return Ok(Some(pos));
            }
            first = false;
        }
    }

    /// Feed more stream bytes; decoded samples (interleaved, as [`crate::decode`] returns
    /// them) are appended to `out`.
    ///
    /// # Errors
    ///
    /// As [`crate::decode`], as soon as the damage is seen.
    pub fn write(&mut self, data: &[u8], out: &mut Vec<i32>) -> Result<(), Error> {
        if self.tags {
            return Ok(());
        }
        self.buf.extend_from_slice(data);
        loop {
            let rest = &self.buf[self.pos..];
            if rest.len() >= 3 && BlockHeader::parse(rest).is_none() && is_tag(rest) {
                self.tags = true;
                self.buf = Vec::new();
                self.pos = 0;
                return Ok(());
            }
            let len = match Self::unit_len(rest) {
                Ok(Some(l)) => l,
                Ok(None) => break,
                // could still be the start of a tag that is not complete yet
                Err(_) if rest.len() < 8 && (b"APETAGEX".starts_with(rest) || b"TAG".starts_with(&rest[..rest.len().min(3)])) => break,
                Err(e) => return Err(e),
            };
            let blocks = split_blocks(&rest[..len], false)?;
            let mut none = [].iter();
            let used = self.st.unit(&blocks, &mut none, out)?;
            if used != blocks.len() {
                return Err(Error::Corrupt("inconsistent block in sample group"));
            }
            self.pos += len;
        }
        // keep the buffer small: drop what has been decoded
        if self.pos > 0 && self.pos * 2 >= self.buf.len() {
            self.buf.drain(..self.pos);
            self.pos = 0;
        }
        Ok(())
    }

    /// End of the stream: checks that it is complete and returns its parameters, with the
    /// wrapper header and trailer.
    ///
    /// # Errors
    ///
    /// [`Error::Truncated`] if the stream ends inside a block or sample group or holds fewer
    /// samples than announced; [`Error::Corrupt`] if it has no audio.
    pub fn finish(self) -> Result<Info, Error> {
        if !self.tags && self.pos < self.buf.len() {
            let rest = &self.buf[self.pos..];
            if BlockHeader::parse(rest).is_some() || rest.len() < 32 && rest.starts_with(b"wvpk") {
                return Err(Error::Truncated);
            }
            if !is_tag(rest) {
                return Err(Error::Corrupt("invalid block header"));
            }
        }
        self.st.finish()
    }
}
