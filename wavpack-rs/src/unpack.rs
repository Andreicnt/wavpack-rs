// WavPack block decoder, ported to Rust from WavPack 5.8.1
// (unpack.c, decorr_utils.c, unpack_floats.c and the block/metadata parsing
// parts of open_utils.c).
// Copyright (c) 1998 - 2013 Conifer Software. All Rights Reserved.
// Copyright (c) 1998 - 2025 David Bryant. All Rights Reserved.
// Distributed under the BSD Software License (BSD-3-Clause); see
// the LICENSE file for the full license text.
// Rust port and further development: Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic). Licensed under the same BSD-3-Clause terms.

//! Decoding of one WavPack block (one mono or stereo stream) into 32-bit samples.
//!
//! `decode_block()` = libwavpack's `unpack_init()` + `unpack_samples()` for a whole block:
//!
//! 1. parse every metadata sub-block (`MetaIter`, `process_metadata()`): decorrelation
//!    terms/weights/history, medians, hybrid profile, float / int32 info, file-level
//!    information (channels, sample rate, wrapper, MD5) and the bitstreams (wv, wvc, wvx,
//!    DSD); a matching correction block is parsed into the same state;
//! 2. entropy-decode the residuals (`get_words_lossless()`, or `get_word()` per sample in
//!    hybrid mode, adding the correction values when a wvc block is present);
//! 3. undo the decorrelation passes in stream order (the fused kernels of `decorr.rs` for
//!    the standard term lists, otherwise `decorr_mono_pass()` / `decorr_stereo_pass()`),
//!    undo joint stereo, and check every sample against the block's magnitude limit
//!    (libwavpack's "mute limit"; a sample beyond it is reported as corrupt, not muted);
//! 4. compute the CRC, then `fixup_samples()`: restore the int32 low bits / float values
//!    (reading the wvx stream, whose own CRC is checked too), apply the `SHIFT`, expand
//!    `FALSE_STEREO`.
//!
//! Unlike libwavpack, which mutes a bad block and counts an error, every inconsistency is
//! returned as an [`Error`].
//!
//! C correspondence: unpack.c (`unpack_samples()`, `decorr_mono_pass()`,
//! `decorr_stereo_pass()`, `fixup_samples()`), decorr_utils.c (`read_decorr_terms()`,
//! `read_decorr_weights()`, `read_decorr_samples()`, `read_shaping_info()`),
//! unpack_floats.c (`float_values()`), open_utils.c (`read_next_header()`,
//! `WavpackVerifySingleBlock()`, `read_metadata_buff()`, `process_metadata()`,
//! `init_wvx_bitstream()`, `read_channel_info()`, `read_config_info()`,
//! `read_new_config_info()`, `read_sample_rate()`).

use crate::bits::BitReader;
use crate::utils::*;
use crate::words::{get_word, get_words_lossless, read_entropy_vars, read_hybrid_profile, WORD_EOF};
use crate::Error;

/// Parsed 32-byte block header.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlockHeader {
    /// Block size minus 8 (RIFF-style chunk size).
    pub ck_size: u32,
    /// Stream version (`0x402..=0x410`).
    pub version: u16,
    /// Index of the block's first sample (40 bits).
    pub block_index: i64,
    /// Total samples of the stream, -1 if unknown (40 bits).
    pub total_samples: i64,
    /// Samples (per channel) in this block; 0 for a metadata-only block.
    pub block_samples: u32,
    /// Header flags (`MONO_FLAG`, `HYBRID_FLAG`, ...).
    pub flags: u32,
    /// CRC of the decoded samples.
    pub crc: u32,
}

impl BlockHeader {
    /// Validate and parse a block header at the start of `b` (same checks as read_next_header()).
    pub fn parse(b: &[u8]) -> Option<BlockHeader> {
        if b.len() < 32 || &b[0..4] != b"wvpk" {
            return None;
        }
        let ok = b[4] & 1 == 0
            && b[6] < 16
            && b[7] == 0
            && (b[6] != 0 || b[5] != 0 || b[4] >= 24)
            && b[9] == 4
            && b[8] >= (MIN_STREAM_VERS & 0xff) as u8
            && b[8] <= (MAX_STREAM_VERS & 0xff) as u8
            && b[22] < 3
            && b[23] == 0;
        if !ok {
            return None;
        }
        let u32le = |i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
        let ts_lo = u32le(12);
        let ts_u8 = b[11] as i64;
        let total_samples = if ts_lo == u32::MAX { -1 } else { ts_lo as i64 + (ts_u8 << 32) - ts_u8 };
        Some(BlockHeader {
            ck_size: u32le(4),
            version: u16::from_le_bytes([b[8], b[9]]),
            block_index: u32le(16) as i64 + ((b[10] as i64) << 32),
            total_samples,
            block_samples: u32le(20),
            flags: u32le(24),
            crc: u32le(28),
        })
    }

    /// Size of the whole block in bytes.
    pub fn total_size(&self) -> usize {
        self.ck_size as usize + 8
    }
}

/// WavpackVerifySingleBlock(): check metadata structure and (if present) the block checksum.
pub fn verify_block(buffer: &[u8], verify_checksum: bool) -> bool {
    if buffer.len() < 32 || &buffer[0..4] != b"wvpk" {
        return false;
    }
    let ck_size = u32::from_le_bytes([buffer[4], buffer[5], buffer[6], buffer[7]]) as usize;
    if ck_size + 8 < 32 || ck_size + 8 > buffer.len() {
        return false;
    }
    let flags = u32::from_le_bytes([buffer[24], buffer[25], buffer[26], buffer[27]]);
    let mut bcount = ck_size + 8 - 32;
    let mut dp = 32usize;
    let mut checksum_passed = 0;

    while bcount >= 2 {
        let meta_id = buffer[dp];
        let c1 = buffer[dp + 1];
        dp += 2;
        let mut meta_bc = (c1 as usize) << 1;
        bcount -= 2;

        if meta_id & ID_LARGE != 0 {
            if bcount < 2 {
                return false;
            }
            let c1 = buffer[dp] as usize;
            let c2 = buffer[dp + 1] as usize;
            dp += 2;
            meta_bc += (c1 << 9) + (c2 << 17);
            bcount -= 2;
        }

        if bcount < meta_bc {
            return false;
        }

        if verify_checksum && (meta_id & ID_UNIQUE) == ID_BLOCK_CHECKSUM {
            if (meta_id & ID_ODD_SIZE) != 0 || meta_bc < 2 || meta_bc > 4 {
                return false;
            }
            let wcount_bytes = (dp - 2) & !1;
            let mut csum = block_checksum(&buffer[..wcount_bytes]);
            let d = &buffer[dp..dp + meta_bc];
            if meta_bc == 4 {
                if d != csum.to_le_bytes() {
                    return false;
                }
            } else {
                csum ^= csum >> 16;
                if d[0] != (csum & 0xff) as u8 || d[1] != ((csum >> 8) & 0xff) as u8 {
                    return false;
                }
            }
            checksum_passed += 1;
        }

        bcount -= meta_bc;
        dp += meta_bc;
    }

    bcount == 0 && (!verify_checksum || flags & HAS_CHECKSUM == 0 || checksum_passed != 0)
}

/// Iterator over the metadata sub-blocks of a block (read_metadata_buff()).
pub struct MetaIter<'a> {
    buf: &'a [u8],
    pos: usize,
    end: usize,
}

impl<'a> MetaIter<'a> {
    /// Iterate over the sub-blocks of `block` (which starts with its 32-byte header).
    pub fn new(block: &'a [u8]) -> Self {
        let ck = u32::from_le_bytes([block[4], block[5], block[6], block[7]]) as usize;
        let end = (ck + 8).min(block.len());
        MetaIter { buf: block, pos: 32, end }
    }
}

impl<'a> Iterator for MetaIter<'a> {
    /// (id without ID_LARGE/ID_ODD_SIZE, data)
    type Item = (u8, &'a [u8]);
    fn next(&mut self) -> Option<Self::Item> {
        if self.end < self.pos + 2 {
            return None;
        }
        let mut id = self.buf[self.pos];
        let mut len = (self.buf[self.pos + 1] as usize) << 1;
        self.pos += 2;
        if id & ID_LARGE != 0 {
            id &= !ID_LARGE;
            if self.end < self.pos + 2 {
                return None;
            }
            len += ((self.buf[self.pos] as usize) << 9) + ((self.buf[self.pos + 1] as usize) << 17);
            self.pos += 2;
        }
        if id & ID_ODD_SIZE != 0 {
            if len == 0 {
                return None;
            }
            id &= !ID_ODD_SIZE;
            len -= 1;
        }
        if len != 0 {
            if self.end - self.pos < len + (len & 1) {
                return None;
            }
            let data = &self.buf[self.pos..self.pos + len];
            self.pos += len + (len & 1);
            Some((id, data))
        } else {
            Some((id, &self.buf[0..0]))
        }
    }
}

/// File-level information carried in metadata (the WavpackContext parts of process_metadata()).
#[derive(Clone, Debug, Default)]
pub struct ContextMeta {
    pub num_channels: u32,
    pub max_streams: u32,
    pub channel_mask: u32,
    pub channel_identities: Option<Vec<u8>>,
    pub config_flags: u32,
    pub xmode: u32,
    pub qmode: u32,
    pub file_format: u8,
    pub channel_layout: u32,
    pub channel_reordering: Option<Vec<u8>>,
    pub sample_rate: u32,
    pub wrapper: Vec<u8>,
    pub md5: Option<[u8; 16]>,
    pub alt_md5: Option<[u8; 16]>,
    pub version_five: bool,
    pub file_extension: String,
    pub alt_header: Vec<u8>,
    pub wrapper_header: Vec<u8>,
    pub wrapper_trailer: Vec<u8>,
}

impl ContextMeta {
    /// Empty context (`max_streams` = 8 until a WavPack 5 channel-info sub-block says
    /// otherwise).
    pub fn new() -> Self {
        ContextMeta { max_streams: OLD_MAX_STREAMS as u32, ..Default::default() }
    }

    /// Port of open_utils.c: read_channel_info().
    fn read_channel_info(&mut self, data: &[u8]) -> bool {
        let bytecnt = data.len();
        if bytecnt == 0 || bytecnt > 7 {
            return false;
        }
        if self.num_channels == 0 {
            let mut mask: u32;
            if bytecnt >= 6 {
                self.num_channels = (data[0] as u32 | ((data[2] as u32 & 0xf) << 8)) + 1;
                self.max_streams = (data[1] as u32 | ((data[2] as u32 & 0xf0) << 4)) + 1;
                if self.num_channels < self.max_streams {
                    return false;
                }
                mask = data[3] as u32 | (data[4] as u32) << 8 | (data[5] as u32) << 16;
                if bytecnt == 7 {
                    mask |= (data[6] as u32) << 24;
                }
            } else {
                self.num_channels = data[0] as u32;
                mask = 0;
                let mut shift = 0;
                for &b in &data[1..] {
                    mask |= (b as u32) << shift;
                    shift += 8;
                }
                if self.num_channels as usize > OLD_MAX_STREAMS {
                    self.max_streams = self.num_channels;
                }
            }
            if self.num_channels > self.max_streams * 2 {
                return false;
            }
            self.channel_mask = mask;
            if mask.count_ones() > self.num_channels {
                return false;
            }
        }
        true
    }

    /// Port of open_utils.c: read_config_info().
    fn read_config_info(&mut self, data: &[u8]) -> bool {
        if data.len() >= 3 {
            self.config_flags &= 0xff;
            self.config_flags |= (data[0] as u32) << 8 | (data[1] as u32) << 16 | (data[2] as u32) << 24;
            let mut p = 3;
            if data.len() > p && self.config_flags & CONFIG_EXTRA_MODE != 0 {
                self.xmode = data[p] as u32;
                p += 1;
            }
            if data.len() > p {
                self.qmode = (self.qmode & !0xff) | data[p] as u32;
                self.version_five = true;
            }
        }
        true
    }

    /// Port of open_utils.c: read_new_config_info().
    fn read_new_config_info(&mut self, data: &[u8]) -> bool {
        self.version_five = true;
        self.file_format = 0;
        self.qmode = 0;
        self.channel_layout = 0;
        self.channel_reordering = None;
        if data.len() >= 2 {
            self.file_format = data[0];
            self.qmode = (self.qmode & !0xff) | data[1] as u32;
            let mut p = 2;
            if data.len() > p {
                self.channel_layout = (data[p] as u32) << 16;
                p += 1;
                if data.len() > p {
                    let nchans = data[p] as usize;
                    self.channel_layout += nchans as u32;
                    p += 1;
                    let rest = &data[p..];
                    if !rest.is_empty() {
                        if rest.len() > nchans {
                            return false;
                        }
                        let mut r = vec![0u8; nchans];
                        for (i, slot) in r.iter_mut().enumerate() {
                            if i < rest.len() {
                                *slot = if (rest[i] as usize) >= nchans { 0 } else { rest[i] };
                            } else {
                                *slot = i as u8;
                            }
                        }
                        self.channel_reordering = Some(r);
                    }
                } else {
                    self.channel_layout += self.num_channels;
                }
            }
        }
        true
    }

    /// Port of open_utils.c: read_sample_rate().
    fn read_sample_rate(&mut self, data: &[u8]) -> bool {
        if data.len() == 3 || data.len() == 4 {
            self.sample_rate = data[0] as u32 | (data[1] as u32) << 8 | (data[2] as u32) << 16;
            if data.len() == 4 {
                self.sample_rate |= ((data[3] & 0x7f) as u32) << 24;
            }
        }
        true
    }
}

/// Decoder state for one block (the decode-relevant parts of WavpackStream).
pub struct Unpacker<'a> {
    pub flags: u32,
    pub version: u16,
    pub crc_expected: u32,
    pub block_samples: u32,
    pub w: WordsData,
    pub decorr_passes: [DecorrPass; MAX_NTERMS],
    pub num_terms: usize,
    pub wvbits: BitReader<'a>,
    pub wvcbits: BitReader<'a>,
    pub wvxbits: BitReader<'a>,
    pub crc_wvx: u32,
    pub crc_x: u32,
    pub int32_sent_bits: u8,
    pub int32_zeros: u8,
    pub int32_ones: u8,
    pub int32_dups: u8,
    pub float_flags: u8,
    pub float_shift: u8,
    pub float_max_exp: u8,
    pub float_norm_exp: u8,
    pub int32_max_width: u8,
    pub float_max_shifted_ones: u8,
    pub float_min_shifted_zeros: u8,
    pub shaping_acc: [i32; 2],
    pub shaping_delta: [i32; 2],
    pub dc_error: [i32; 2],
    pub has_wvc: bool,
    pub dsd: Option<crate::dsd::DsdUnpack<'a>>,
}

impl<'a> Unpacker<'a> {
    fn new(hdr: &BlockHeader) -> Self {
        Unpacker {
            flags: hdr.flags,
            version: hdr.version,
            crc_expected: hdr.crc,
            block_samples: hdr.block_samples,
            w: WordsData::default(),
            decorr_passes: [DecorrPass::default(); MAX_NTERMS],
            num_terms: 0,
            wvbits: BitReader::empty(),
            wvcbits: BitReader::empty(),
            wvxbits: BitReader::empty(),
            crc_wvx: 0,
            crc_x: 0xffff_ffff,
            int32_sent_bits: 0,
            int32_zeros: 0,
            int32_ones: 0,
            int32_dups: 0,
            float_flags: 0,
            float_shift: 0,
            float_max_exp: 0,
            float_norm_exp: 0,
            int32_max_width: 0,
            float_max_shifted_ones: 0,
            float_min_shifted_zeros: 0,
            shaping_acc: [0; 2],
            shaping_delta: [0; 2],
            dc_error: [0; 2],
            has_wvc: false,
            dsd: None,
        }
    }

    // ---- decorr_utils.c ----

    /// Port of decorr_utils.c: read_decorr_terms() (stored in encoder order, kept here in
    /// decoder order, i.e. reversed).
    fn read_decorr_terms(&mut self, data: &[u8]) -> bool {
        let termcnt = data.len();
        if termcnt > MAX_NTERMS {
            return false;
        }
        self.num_terms = termcnt;
        for (i, &b) in data.iter().enumerate() {
            let dpp = &mut self.decorr_passes[termcnt - 1 - i];
            dpp.term = (b & 0x1f) as i32 - 5;
            dpp.delta = ((b >> 5) & 0x7) as i32;
            if dpp.term == 0
                || dpp.term < -3
                || (dpp.term > MAX_TERM && dpp.term < 17)
                || dpp.term > 18
                || (self.flags & MONO_DATA != 0 && dpp.term < 0)
            {
                return false;
            }
        }
        true
    }

    /// Port of decorr_utils.c: read_decorr_weights().
    fn read_decorr_weights(&mut self, data: &[u8]) -> bool {
        let mono = self.flags & MONO_DATA != 0;
        let mut termcnt = data.len();
        if !mono {
            termcnt /= 2;
        }
        if termcnt > self.num_terms {
            return false;
        }
        for dpp in self.decorr_passes[..self.num_terms].iter_mut() {
            dpp.weight_a = 0;
            dpp.weight_b = 0;
        }
        let mut p = 0;
        let mut idx = self.num_terms;
        while idx > 0 && termcnt > 0 {
            idx -= 1;
            termcnt -= 1;
            let dpp = &mut self.decorr_passes[idx];
            dpp.weight_a = restore_weight(data[p] as i8);
            p += 1;
            if !mono {
                dpp.weight_b = restore_weight(data[p] as i8);
                p += 1;
            }
        }
        true
    }

    /// Port of decorr_utils.c: read_decorr_samples().
    fn read_decorr_samples(&mut self, data: &[u8]) -> bool {
        let mono = self.flags & MONO_DATA != 0;
        for dpp in self.decorr_passes[..self.num_terms].iter_mut() {
            dpp.samples_a = [0; 8];
            dpp.samples_b = [0; 8];
        }
        let end = data.len();
        let mut p = 0usize;
        let rd = |i: usize| wp_exp2s(i16::from_le_bytes([data[i], data[i + 1]]) as i32);
        let step = if mono { 2 } else { 4 };

        if self.version == 0x402 && self.flags & HYBRID_FLAG != 0 {
            if p + step > end {
                return false;
            }
            self.dc_error[0] = rd(p);
            p += 2;
            if !mono {
                self.dc_error[1] = rd(p);
                p += 2;
            }
        }

        let mut idx = self.num_terms;
        while idx > 0 && p < end {
            idx -= 1;
            let dpp = &mut self.decorr_passes[idx];
            if dpp.term > MAX_TERM {
                if p + (if mono { 4 } else { 8 }) > end {
                    return false;
                }
                dpp.samples_a[0] = rd(p);
                dpp.samples_a[1] = rd(p + 2);
                p += 4;
                if !mono {
                    dpp.samples_b[0] = rd(p);
                    dpp.samples_b[1] = rd(p + 2);
                    p += 4;
                }
            } else if dpp.term < 0 {
                if p + 4 > end {
                    return false;
                }
                dpp.samples_a[0] = rd(p);
                dpp.samples_b[0] = rd(p + 2);
                p += 4;
            } else {
                for m in 0..dpp.term as usize {
                    if p + step > end {
                        return false;
                    }
                    dpp.samples_a[m] = rd(p);
                    p += 2;
                    if !mono {
                        dpp.samples_b[m] = rd(p);
                        p += 2;
                    }
                }
            }
        }
        p == end
    }

    /// Port of decorr_utils.c: read_shaping_info().
    fn read_shaping_info(&mut self, data: &[u8]) -> bool {
        let mono = self.flags & MONO_DATA != 0;
        if data.len() == 2 {
            self.shaping_acc[0] = ((restore_weight(data[0] as i8) as u32) << 16) as i32;
            self.shaping_acc[1] = ((restore_weight(data[1] as i8) as u32) << 16) as i32;
            true
        } else if data.len() >= if mono { 4 } else { 8 } {
            let rd = |i: usize| wp_exp2s(i16::from_le_bytes([data[i], data[i + 1]]) as i32);
            self.dc_error[0] = rd(0);
            self.shaping_acc[0] = rd(2);
            let mut p = 4;
            if !mono {
                self.dc_error[1] = rd(4);
                self.shaping_acc[1] = rd(6);
                p += 4;
            }
            if data.len() == if mono { 6 } else { 12 } {
                self.shaping_delta[0] = rd(p);
                if !mono {
                    self.shaping_delta[1] = rd(p + 2);
                }
            }
            true
        } else {
            false
        }
    }

    // ---- open_utils.c metadata handlers ----

    /// Port of open_utils.c: init_wvx_bitstream(): the extension stream starts with the CRC
    /// of the original values (and, for `ID_WVX_NEW_BITSTREAM`, a 5-bit max width).
    fn init_wvx_bitstream(&mut self, id: u8, data: &'a [u8]) -> bool {
        if data.len() <= 4 || data.len() & 1 != 0 {
            return false;
        }
        self.crc_wvx = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
        self.wvxbits = BitReader::new(&data[4..]);
        if id == ID_WVX_NEW_BITSTREAM {
            if self.flags & FLOAT_DATA != 0 {
                self.float_min_shifted_zeros = (self.wvxbits.getbits(5) & 0x1f) as u8;
                self.float_max_shifted_ones = (self.wvxbits.getbits(5) & 0x1f) as u8;
            } else {
                self.int32_max_width = (self.wvxbits.getbits(5) & 0x1f) as u8;
            }
        }
        true
    }

    /// Port of open_utils.c: process_metadata() for one sub-block. Returns false on error;
    /// unknown ids are an error unless flagged `ID_OPTIONAL_DATA`.
    fn process_metadata(&mut self, ctx: &mut ContextMeta, id: u8, data: &'a [u8]) -> Result<bool, Error> {
        Ok(match id {
            ID_DUMMY => true,
            ID_DECORR_TERMS => self.read_decorr_terms(data),
            ID_DECORR_WEIGHTS => self.read_decorr_weights(data),
            ID_DECORR_SAMPLES => self.read_decorr_samples(data),
            ID_ENTROPY_VARS => read_entropy_vars(&mut self.w, self.flags, data),
            ID_HYBRID_PROFILE => read_hybrid_profile(&mut self.w, self.flags, data),
            ID_SHAPING_WEIGHTS => self.read_shaping_info(data),
            ID_FLOAT_INFO => {
                if data.len() != 4 {
                    false
                } else {
                    self.float_flags = data[0];
                    self.float_shift = data[1];
                    self.float_max_exp = data[2];
                    self.float_norm_exp = data[3];
                    true
                }
            }
            ID_INT32_INFO => {
                if data.len() != 4 {
                    false
                } else {
                    self.int32_sent_bits = data[0];
                    self.int32_zeros = data[1];
                    self.int32_ones = data[2];
                    self.int32_dups = data[3];
                    true
                }
            }
            ID_CHANNEL_INFO => ctx.read_channel_info(data),
            ID_CHANNEL_IDENTITIES => {
                if data.is_empty() || data.contains(&0) {
                    false
                } else {
                    if ctx.channel_identities.is_none() {
                        ctx.channel_identities = Some(data.to_vec());
                    }
                    true
                }
            }
            ID_CONFIG_BLOCK => ctx.read_config_info(data),
            ID_NEW_CONFIG_BLOCK => ctx.read_new_config_info(data),
            ID_SAMPLE_RATE => ctx.read_sample_rate(data),
            ID_WV_BITSTREAM => {
                if data.is_empty() || data.len() & 1 != 0 {
                    false
                } else {
                    self.wvbits = BitReader::new(data);
                    true
                }
            }
            ID_WVC_BITSTREAM => {
                if data.is_empty() || data.len() & 1 != 0 {
                    false
                } else {
                    self.wvcbits = BitReader::new(data);
                    true
                }
            }
            ID_WVX_BITSTREAM | ID_WVX_NEW_BITSTREAM => self.init_wvx_bitstream(id, data),
            ID_DSD_BLOCK => match crate::dsd::DsdUnpack::init(self.flags, self.block_samples, data) {
                Some(d) => {
                    self.dsd = Some(d);
                    true
                }
                None => false,
            },
            ID_RIFF_HEADER => {
                ctx.wrapper_header.extend_from_slice(data);
                ctx.wrapper.extend_from_slice(data);
                true
            }
            ID_RIFF_TRAILER => {
                ctx.wrapper_trailer.extend_from_slice(data);
                ctx.wrapper.extend_from_slice(data);
                true
            }
            ID_ALT_HEADER => {
                ctx.alt_header.extend_from_slice(data);
                true
            }
            ID_ALT_TRAILER => {
                ctx.wrapper_trailer.extend_from_slice(data);
                true
            }
            ID_MD5_CHECKSUM => {
                if data.len() == 16 {
                    let mut m = [0u8; 16];
                    m.copy_from_slice(data);
                    ctx.md5 = Some(m);
                    ctx.config_flags |= CONFIG_MD5_CHECKSUM;
                }
                true
            }
            ID_ALT_MD5_CHECKSUM => {
                if data.len() == 16 {
                    let mut m = [0u8; 16];
                    m.copy_from_slice(data);
                    ctx.alt_md5 = Some(m);
                }
                true
            }
            ID_ALT_EXTENSION => {
                if !data.is_empty() && data.len() < 8 {
                    ctx.file_extension =
                        data.iter().filter(|c| c.is_ascii_alphanumeric()).map(|&c| c as char).collect();
                }
                true
            }
            ID_BLOCK_CHECKSUM => {
                ctx.version_five = true;
                true
            }
            _ => id & ID_OPTIONAL_DATA != 0,
        })
    }
}

/// Result of decoding one block (one stream of a sample group).
pub struct DecodedBlock {
    /// Interleaved samples: block_samples * (1 or 2) values (FALSE_STEREO expanded to 2).
    pub samples: Vec<i32>,
    /// 1 or 2.
    pub channels: u32,
    /// From `ID_FLOAT_INFO` (0 for integer data).
    pub float_norm_exp: u8,
    /// log2 of the DSD rate multiplier (DSD blocks only)
    pub dsd_power: Option<u8>,
}

/// Initialise (unpack_init) and decode (unpack_samples) a whole block.
/// `wvc` is the matching correction block for hybrid-lossless decoding.
pub fn decode_block(
    block: &[u8],
    wvc: Option<&[u8]>,
    ctx: &mut ContextMeta,
    hdr: &BlockHeader,
) -> Result<DecodedBlock, Error> {
    let mut hdr = *hdr;
    // with a correction block, its header (flags and CRC of the lossless data) is used
    if let Some(c) = wvc {
        let ch = BlockHeader::parse(c).ok_or(Error::Corrupt("bad correction block header"))?;
        if ch.block_index != hdr.block_index || ch.block_samples != hdr.block_samples || ch.flags != hdr.flags {
            return Err(Error::Corrupt("correction block does not match"));
        }
        hdr.crc = ch.crc;
    }
    let mut u = Unpacker::new(&hdr);
    let flags = hdr.flags;

    if flags & MONO_FLAG == 0 && ctx.num_channels == 1 && hdr.block_samples != 0 {
        return Err(Error::Corrupt("stereo block in mono stream"));
    }
    if flags & MONO_DATA == MONO_DATA {
        return Err(Error::Corrupt("invalid mono flags"));
    }

    for (id, data) in MetaIter::new(block) {
        if !u.process_metadata(ctx, id, data)? {
            return Err(Error::Corrupt("bad metadata"));
        }
    }

    if let Some(c) = wvc {
        if hdr.block_samples != 0 {
            u.has_wvc = true;
            for (id, data) in MetaIter::new(c) {
                if !u.process_metadata(ctx, id, data)? {
                    return Err(Error::Corrupt("bad correction metadata"));
                }
            }
        }
    }

    let nch = if flags & MONO_FLAG != 0 { 1 } else { 2 };
    let n = hdr.block_samples as usize;

    if n == 0 {
        return Ok(DecodedBlock { samples: Vec::new(), channels: nch, float_norm_exp: u.float_norm_exp, dsd_power: None });
    }

    if flags & DSD_FLAG != 0 {
        let dsd = u.dsd.take().ok_or(Error::Corrupt("DSD block without DSD data"))?;
        let power = dsd.multiplier_power;
        let samples = crate::dsd::unpack_dsd_samples(dsd, flags, n, hdr.crc)?;
        return Ok(DecodedBlock { samples, channels: nch, float_norm_exp: 0, dsd_power: Some(power) });
    }

    if !u.wvbits.is_open() {
        if u.wvcbits.is_open() {
            return Err(Error::Corrupt("can't unpack correction files alone"));
        }
        return Err(Error::Corrupt("block has no audio bitstream"));
    }

    let samples = unpack_samples(&mut u, n)?;
    Ok(DecodedBlock { samples, channels: nch, float_norm_exp: u.float_norm_exp, dsd_power: None })
}

/// Port of unpack.c: unpack_samples() for a whole block. Returns interleaved samples (FALSE_STEREO expanded).
fn unpack_samples(u: &mut Unpacker, sample_count: usize) -> Result<Vec<i32>, Error> {
    let flags = u.flags;
    let mono_data = flags & MONO_DATA != 0;
    let mut crc: u32 = 0xffff_ffff;
    let mag = (flags & MAG_MASK) >> MAG_LSB;
    let mut mute_limit: i32 = ((1i64 << mag) + 2) as i32;
    if flags & HYBRID_FLAG != 0 && !u.has_wvc {
        mute_limit = mute_limit.wrapping_mul(2).wrapping_add(128);
    }
    let mute_limit = mute_limit as i64;

    // room for FALSE_STEREO expansion
    let mut buffer = vec![0i32; sample_count * 2];
    let mut i: usize;
    let mut m = 0usize;

    if !u.has_wvc && mono_data {
        // lossless or hybrid lossy mono
        if flags & HYBRID_FLAG != 0 {
            i = sample_count;
            for k in 0..sample_count {
                let v = get_word(&mut u.w, flags, &mut u.wvbits, None, 0, None);
                buffer[k] = v;
                if v == WORD_EOF {
                    i = k + 1;
                    break;
                }
            }
        } else {
            i = get_words_lossless(&mut u.w, flags, &mut u.wvbits, &mut buffer, sample_count);
        }

        if i != sample_count {
            return Err(Error::Corrupt("bitstream ended early"));
        }

        let buf = &mut buffer[..sample_count];
        if !crate::decorr::unpack_mono_buffer(buf, &mut u.decorr_passes[..u.num_terms]) {
            for dpp in u.decorr_passes[..u.num_terms].iter_mut() {
                decorr_mono_pass(dpp, buf);
            }
        }

        for (k, &v) in buf.iter().enumerate() {
            if (v as i64).abs() > mute_limit {
                i = k;
                break;
            }
            crc = crc.wrapping_mul(3).wrapping_add(v as u32);
        }
    } else if !u.has_wvc && !mono_data {
        // lossless or hybrid lossy stereo
        if flags & HYBRID_FLAG != 0 {
            i = sample_count;
            for k in 0..sample_count {
                let l = get_word(&mut u.w, flags, &mut u.wvbits, None, 0, None);
                buffer[k * 2] = l;
                if l == WORD_EOF {
                    i = k;
                    break;
                }
                let r = get_word(&mut u.w, flags, &mut u.wvbits, None, 1, None);
                buffer[k * 2 + 1] = r;
                if r == WORD_EOF {
                    i = k;
                    break;
                }
            }
        } else {
            i = get_words_lossless(&mut u.w, flags, &mut u.wvbits, &mut buffer, sample_count);
        }

        if i != sample_count {
            return Err(Error::Corrupt("bitstream ended early"));
        }

        let buf = &mut buffer[..sample_count * 2];
        if !crate::decorr::unpack_stereo_buffer(buf, &mut u.decorr_passes[..u.num_terms]) {
            for dpp in u.decorr_passes[..u.num_terms].iter_mut() {
                decorr_stereo_pass(dpp, buf);
            }
        }

        if flags & JOINT_STEREO != 0 {
            for p in buf.chunks_exact_mut(2) {
                p[1] = p[1].wrapping_sub(p[0] >> 1);
                p[0] = p[0].wrapping_add(p[1]);
                crc = stereo_crc(crc, p[0], p[1]);
            }
        } else {
            for p in buf.chunks_exact(2) {
                crc = stereo_crc(crc, p[0], p[1]);
            }
        }

        let mut k = 0;
        while k < sample_count * 2 {
            if (buf[k] as i64).abs() > mute_limit || (buf[k + 1] as i64).abs() > mute_limit {
                i = k / 2;
                break;
            }
            k += 16;
        }
    } else if flags & HYBRID_FLAG != 0 && mono_data {
        // hybrid lossless mono
        i = 0;
        let mut correction = [0i32; 2];
        while i < sample_count {
            let mut read_word = get_word(&mut u.w, flags, &mut u.wvbits, Some(&mut u.wvcbits), 0, Some(&mut correction[0]));
            if read_word == WORD_EOF {
                break;
            }
            for dpp in u.decorr_passes[..u.num_terms].iter_mut() {
                let sam;
                let k;
                if dpp.term > MAX_TERM {
                    sam = if dpp.term & 1 != 0 {
                        dpp.samples_a[0].wrapping_mul(2).wrapping_sub(dpp.samples_a[1])
                    } else {
                        (dpp.samples_a[0].wrapping_mul(3).wrapping_sub(dpp.samples_a[1])) >> 1
                    };
                    dpp.samples_a[1] = dpp.samples_a[0];
                    k = 0;
                } else {
                    sam = dpp.samples_a[m];
                    k = (m + dpp.term as usize) & 7;
                }
                let temp = apply_weight(dpp.weight_a, sam).wrapping_add(read_word);
                update_weight(&mut dpp.weight_a, dpp.delta, sam, read_word);
                read_word = temp;
                dpp.samples_a[k] = temp;
            }
            m = (m + 1) & 7;

            if flags & HYBRID_SHAPE != 0 {
                u.shaping_acc[0] = u.shaping_acc[0].wrapping_add(u.shaping_delta[0]);
                let shaping_weight = u.shaping_acc[0] >> 16;
                let mut temp = apply_weight(shaping_weight, u.dc_error[0]).wrapping_neg();
                if flags & NEW_SHAPING != 0 && shaping_weight < 0 && temp != 0 {
                    if temp == u.dc_error[0] {
                        temp = if temp < 0 { temp + 1 } else { temp - 1 };
                    }
                    u.dc_error[0] = temp.wrapping_sub(correction[0]);
                } else {
                    u.dc_error[0] = correction[0].wrapping_neg();
                }
                read_word = read_word.wrapping_add(correction[0].wrapping_sub(temp));
            } else {
                read_word = read_word.wrapping_add(correction[0]);
            }

            crc = crc.wrapping_mul(3).wrapping_add(read_word as u32);

            if (read_word as i64).abs() > mute_limit {
                break;
            }
            buffer[i] = read_word;
            i += 1;
        }
    } else {
        // hybrid lossless stereo
        i = 0;
        let mut correction = [0i32; 2];
        while i < sample_count {
            let (mut left_c, mut right_c) = (0i32, 0i32);
            let mut left = get_word(&mut u.w, flags, &mut u.wvbits, Some(&mut u.wvcbits), 0, Some(&mut correction[0]));
            if left == WORD_EOF {
                break;
            }
            let mut right = get_word(&mut u.w, flags, &mut u.wvbits, Some(&mut u.wvcbits), 1, Some(&mut correction[1]));
            if right == WORD_EOF {
                break;
            }

            if flags & CROSS_DECORR != 0 {
                left_c = left.wrapping_add(correction[0]);
                right_c = right.wrapping_add(correction[1]);
                for dpp in u.decorr_passes[..u.num_terms].iter() {
                    if dpp.term > 0 {
                        let (sam_a, sam_b) = if dpp.term > MAX_TERM {
                            if dpp.term & 1 != 0 {
                                (
                                    dpp.samples_a[0].wrapping_mul(2).wrapping_sub(dpp.samples_a[1]),
                                    dpp.samples_b[0].wrapping_mul(2).wrapping_sub(dpp.samples_b[1]),
                                )
                            } else {
                                (
                                    (dpp.samples_a[0].wrapping_mul(3).wrapping_sub(dpp.samples_a[1])) >> 1,
                                    (dpp.samples_b[0].wrapping_mul(3).wrapping_sub(dpp.samples_b[1])) >> 1,
                                )
                            }
                        } else {
                            (dpp.samples_a[m], dpp.samples_b[m])
                        };
                        left_c = left_c.wrapping_add(apply_weight(dpp.weight_a, sam_a));
                        right_c = right_c.wrapping_add(apply_weight(dpp.weight_b, sam_b));
                    } else if dpp.term == -1 {
                        left_c = left_c.wrapping_add(apply_weight(dpp.weight_a, dpp.samples_a[0]));
                        right_c = right_c.wrapping_add(apply_weight(dpp.weight_b, left_c));
                    } else {
                        right_c = right_c.wrapping_add(apply_weight(dpp.weight_b, dpp.samples_b[0]));
                        if dpp.term == -3 {
                            left_c = left_c.wrapping_add(apply_weight(dpp.weight_a, dpp.samples_a[0]));
                        } else {
                            left_c = left_c.wrapping_add(apply_weight(dpp.weight_a, right_c));
                        }
                    }
                }
                if flags & JOINT_STEREO != 0 {
                    right_c = right_c.wrapping_sub(left_c >> 1);
                    left_c = left_c.wrapping_add(right_c);
                }
            }

            for dpp in u.decorr_passes[..u.num_terms].iter_mut() {
                if dpp.term > 0 {
                    let (sam_a, sam_b, k);
                    if dpp.term > MAX_TERM {
                        if dpp.term & 1 != 0 {
                            sam_a = dpp.samples_a[0].wrapping_mul(2).wrapping_sub(dpp.samples_a[1]);
                            sam_b = dpp.samples_b[0].wrapping_mul(2).wrapping_sub(dpp.samples_b[1]);
                        } else {
                            sam_a = (dpp.samples_a[0].wrapping_mul(3).wrapping_sub(dpp.samples_a[1])) >> 1;
                            sam_b = (dpp.samples_b[0].wrapping_mul(3).wrapping_sub(dpp.samples_b[1])) >> 1;
                        }
                        dpp.samples_a[1] = dpp.samples_a[0];
                        dpp.samples_b[1] = dpp.samples_b[0];
                        k = 0;
                    } else {
                        sam_a = dpp.samples_a[m];
                        sam_b = dpp.samples_b[m];
                        k = (m + dpp.term as usize) & 7;
                    }
                    let left2 = apply_weight(dpp.weight_a, sam_a).wrapping_add(left);
                    let right2 = apply_weight(dpp.weight_b, sam_b).wrapping_add(right);
                    update_weight(&mut dpp.weight_a, dpp.delta, sam_a, left);
                    update_weight(&mut dpp.weight_b, dpp.delta, sam_b, right);
                    left = left2;
                    right = right2;
                    dpp.samples_a[k] = left;
                    dpp.samples_b[k] = right;
                } else if dpp.term == -1 {
                    let left2 = left.wrapping_add(apply_weight(dpp.weight_a, dpp.samples_a[0]));
                    update_weight_clip(&mut dpp.weight_a, dpp.delta, dpp.samples_a[0], left);
                    left = left2;
                    let right2 = right.wrapping_add(apply_weight(dpp.weight_b, left2));
                    update_weight_clip(&mut dpp.weight_b, dpp.delta, left2, right);
                    right = right2;
                    dpp.samples_a[0] = right;
                } else {
                    let mut right2 = right.wrapping_add(apply_weight(dpp.weight_b, dpp.samples_b[0]));
                    update_weight_clip(&mut dpp.weight_b, dpp.delta, dpp.samples_b[0], right);
                    right = right2;
                    if dpp.term == -3 {
                        right2 = dpp.samples_a[0];
                        dpp.samples_a[0] = right;
                    }
                    let left2 = left.wrapping_add(apply_weight(dpp.weight_a, right2));
                    update_weight_clip(&mut dpp.weight_a, dpp.delta, right2, left);
                    left = left2;
                    dpp.samples_b[0] = left;
                }
            }

            m = (m + 1) & 7;

            if flags & CROSS_DECORR == 0 {
                left_c = left.wrapping_add(correction[0]);
                right_c = right.wrapping_add(correction[1]);
                if flags & JOINT_STEREO != 0 {
                    right_c = right_c.wrapping_sub(left_c >> 1);
                    left_c = left_c.wrapping_add(right_c);
                }
            }

            if flags & JOINT_STEREO != 0 {
                right = right.wrapping_sub(left >> 1);
                left = left.wrapping_add(right);
            }

            if flags & HYBRID_SHAPE != 0 {
                correction[0] = left_c.wrapping_sub(left);
                u.shaping_acc[0] = u.shaping_acc[0].wrapping_add(u.shaping_delta[0]);
                let sw = u.shaping_acc[0] >> 16;
                let mut temp = apply_weight(sw, u.dc_error[0]).wrapping_neg();
                if flags & NEW_SHAPING != 0 && sw < 0 && temp != 0 {
                    if temp == u.dc_error[0] {
                        temp = if temp < 0 { temp + 1 } else { temp - 1 };
                    }
                    u.dc_error[0] = temp.wrapping_sub(correction[0]);
                } else {
                    u.dc_error[0] = correction[0].wrapping_neg();
                }
                left = left_c.wrapping_sub(temp);

                correction[1] = right_c.wrapping_sub(right);
                u.shaping_acc[1] = u.shaping_acc[1].wrapping_add(u.shaping_delta[1]);
                let sw = u.shaping_acc[1] >> 16;
                let mut temp = apply_weight(sw, u.dc_error[1]).wrapping_neg();
                if flags & NEW_SHAPING != 0 && sw < 0 && temp != 0 {
                    if temp == u.dc_error[1] {
                        temp = if temp < 0 { temp + 1 } else { temp - 1 };
                    }
                    u.dc_error[1] = temp.wrapping_sub(correction[1]);
                } else {
                    u.dc_error[1] = correction[1].wrapping_neg();
                }
                right = right_c.wrapping_sub(temp);
            } else {
                left = left_c;
                right = right_c;
            }

            if (left as i64).abs() > mute_limit || (right as i64).abs() > mute_limit {
                break;
            }

            crc = stereo_crc(crc, left, right);
            buffer[i * 2] = left;
            buffer[i * 2 + 1] = right;
            i += 1;
        }
    }

    if i != sample_count {
        return Err(Error::Corrupt("sample out of range (decode error)"));
    }

    let nvals = if mono_data { sample_count } else { sample_count * 2 };
    fixup_samples(u, &mut buffer[..nvals], sample_count);

    if flags & FALSE_STEREO != 0 {
        for k in (0..sample_count).rev() {
            let v = buffer[k];
            buffer[k * 2] = v;
            buffer[k * 2 + 1] = v;
        }
    }

    if flags & MONO_FLAG != 0 {
        buffer.truncate(sample_count);
    }

    if crc != u.crc_expected {
        return Err(Error::Crc);
    }
    if u.wvxbits.is_open() && u.crc_x != u.crc_wvx {
        return Err(Error::Crc);
    }

    Ok(buffer)
}

/// The stereo CRC step: `crc * 9 + 3 * l + r`.
#[inline(always)]
fn stereo_crc(crc: u32, l: i32, r: i32) -> u32 {
    crc.wrapping_add(crc << 3)
        .wrapping_add((l as u32) << 1)
        .wrapping_add(l as u32)
        .wrapping_add(r as u32)
}

/// Port of unpack.c: decorr_mono_pass(): undo one pass over the whole block.
pub(crate) fn decorr_mono_pass(dpp: &mut DecorrPass, buffer: &mut [i32]) {
    let delta = dpp.delta;
    let mut weight_a = dpp.weight_a;
    match dpp.term {
        17 => {
            for b in buffer.iter_mut() {
                let sam_a = dpp.samples_a[0].wrapping_mul(2).wrapping_sub(dpp.samples_a[1]);
                dpp.samples_a[1] = dpp.samples_a[0];
                dpp.samples_a[0] = apply_weight(weight_a, sam_a).wrapping_add(*b);
                update_weight(&mut weight_a, delta, sam_a, *b);
                *b = dpp.samples_a[0];
            }
        }
        18 => {
            for b in buffer.iter_mut() {
                let sam_a = (dpp.samples_a[0].wrapping_mul(3).wrapping_sub(dpp.samples_a[1])) >> 1;
                dpp.samples_a[1] = dpp.samples_a[0];
                dpp.samples_a[0] = apply_weight(weight_a, sam_a).wrapping_add(*b);
                update_weight(&mut weight_a, delta, sam_a, *b);
                *b = dpp.samples_a[0];
            }
        }
        term => {
            let mut m = 0usize;
            let mut k = (term as usize) & 7;
            for b in buffer.iter_mut() {
                let sam_a = dpp.samples_a[m];
                dpp.samples_a[k] = apply_weight(weight_a, sam_a).wrapping_add(*b);
                update_weight(&mut weight_a, delta, sam_a, *b);
                *b = dpp.samples_a[k];
                m = (m + 1) & 7;
                k = (k + 1) & 7;
            }
            if m != 0 {
                let t = dpp.samples_a;
                for (kk, s) in dpp.samples_a.iter_mut().enumerate() {
                    *s = t[(m + kk) & 7];
                }
            }
        }
    }
    dpp.weight_a = weight_a;
}

/// Port of unpack.c: decorr_stereo_pass(): undo one pass over the whole block.
pub(crate) fn decorr_stereo_pass(dpp: &mut DecorrPass, buffer: &mut [i32]) {
    match dpp.term {
        17 => {
            for p in buffer.chunks_exact_mut(2) {
                let sam = dpp.samples_a[0].wrapping_mul(2).wrapping_sub(dpp.samples_a[1]);
                dpp.samples_a[1] = dpp.samples_a[0];
                let tmp = p[0];
                dpp.samples_a[0] = apply_weight(dpp.weight_a, sam).wrapping_add(tmp);
                p[0] = dpp.samples_a[0];
                update_weight(&mut dpp.weight_a, dpp.delta, sam, tmp);

                let sam = dpp.samples_b[0].wrapping_mul(2).wrapping_sub(dpp.samples_b[1]);
                dpp.samples_b[1] = dpp.samples_b[0];
                let tmp = p[1];
                dpp.samples_b[0] = apply_weight(dpp.weight_b, sam).wrapping_add(tmp);
                p[1] = dpp.samples_b[0];
                update_weight(&mut dpp.weight_b, dpp.delta, sam, tmp);
            }
        }
        18 => {
            for p in buffer.chunks_exact_mut(2) {
                let sam = dpp.samples_a[0].wrapping_add((dpp.samples_a[0].wrapping_sub(dpp.samples_a[1])) >> 1);
                dpp.samples_a[1] = dpp.samples_a[0];
                let tmp = p[0];
                dpp.samples_a[0] = apply_weight(dpp.weight_a, sam).wrapping_add(tmp);
                p[0] = dpp.samples_a[0];
                update_weight(&mut dpp.weight_a, dpp.delta, sam, tmp);

                let sam = dpp.samples_b[0].wrapping_add((dpp.samples_b[0].wrapping_sub(dpp.samples_b[1])) >> 1);
                dpp.samples_b[1] = dpp.samples_b[0];
                let tmp = p[1];
                dpp.samples_b[0] = apply_weight(dpp.weight_b, sam).wrapping_add(tmp);
                p[1] = dpp.samples_b[0];
                update_weight(&mut dpp.weight_b, dpp.delta, sam, tmp);
            }
        }
        -1 => {
            for p in buffer.chunks_exact_mut(2) {
                let sam = p[0].wrapping_add(apply_weight(dpp.weight_a, dpp.samples_a[0]));
                update_weight_clip(&mut dpp.weight_a, dpp.delta, dpp.samples_a[0], p[0]);
                p[0] = sam;
                dpp.samples_a[0] = p[1].wrapping_add(apply_weight(dpp.weight_b, sam));
                update_weight_clip(&mut dpp.weight_b, dpp.delta, sam, p[1]);
                p[1] = dpp.samples_a[0];
            }
        }
        -2 => {
            for p in buffer.chunks_exact_mut(2) {
                let sam = p[1].wrapping_add(apply_weight(dpp.weight_b, dpp.samples_b[0]));
                update_weight_clip(&mut dpp.weight_b, dpp.delta, dpp.samples_b[0], p[1]);
                p[1] = sam;
                dpp.samples_b[0] = p[0].wrapping_add(apply_weight(dpp.weight_a, sam));
                update_weight_clip(&mut dpp.weight_a, dpp.delta, sam, p[0]);
                p[0] = dpp.samples_b[0];
            }
        }
        -3 => {
            for p in buffer.chunks_exact_mut(2) {
                let sam_a = p[0].wrapping_add(apply_weight(dpp.weight_a, dpp.samples_a[0]));
                update_weight_clip(&mut dpp.weight_a, dpp.delta, dpp.samples_a[0], p[0]);
                let sam_b = p[1].wrapping_add(apply_weight(dpp.weight_b, dpp.samples_b[0]));
                update_weight_clip(&mut dpp.weight_b, dpp.delta, dpp.samples_b[0], p[1]);
                dpp.samples_b[0] = sam_a;
                p[0] = sam_a;
                dpp.samples_a[0] = sam_b;
                p[1] = sam_b;
            }
        }
        term => {
            let mut m = 0usize;
            let mut k = (term as usize) & 7;
            for p in buffer.chunks_exact_mut(2) {
                let sam = dpp.samples_a[m];
                dpp.samples_a[k] = apply_weight(dpp.weight_a, sam).wrapping_add(p[0]);
                update_weight(&mut dpp.weight_a, dpp.delta, sam, p[0]);
                p[0] = dpp.samples_a[k];

                let sam = dpp.samples_b[m];
                dpp.samples_b[k] = apply_weight(dpp.weight_b, sam).wrapping_add(p[1]);
                update_weight(&mut dpp.weight_b, dpp.delta, sam, p[1]);
                p[1] = dpp.samples_b[k];

                m = (m + 1) & 7;
                k = (k + 1) & 7;
            }
        }
    }
}

/// Port of unpack.c: fixup_samples(): float conversion, extended-integer restoration and
/// final shift; lossy (hybrid without correction) samples are clipped to the container range.
fn fixup_samples(u: &mut Unpacker, buffer: &mut [i32], sample_count: usize) {
    let flags = u.flags;
    let lossy_flag = flags & HYBRID_FLAG != 0 && !u.has_wvc;
    let mut shift = ((flags & SHIFT_MASK) >> SHIFT_LSB) as u32;

    if flags & FLOAT_DATA != 0 {
        float_values(u, buffer);
        return;
    }

    if flags & INT32_DATA != 0 {
        let sent_bits = (u.int32_sent_bits & 0x1f) as u32;
        let mut zeros = (u.int32_zeros & 0x1f) as u32;
        let mut ones = (u.int32_ones & 0x1f) as u32;
        let mut dups = (u.int32_dups & 0x1f) as u32;
        let mask = (1u32 << sent_bits).wrapping_sub(1);

        if u.wvxbits.is_open() {
            let max_width = u.int32_max_width as i32;
            let mut crc = u.crc_x;
            for d in buffer.iter_mut() {
                if sent_bits != 0 {
                    if max_width != 0 {
                        let pvalue = if *d < 0 { !*d } else { *d };
                        let width = count_bits(pvalue as u32) as i32 + sent_bits as i32;
                        let mut bits_to_read = sent_bits as i32;
                        let cond = if width <= max_width {
                            true
                        } else {
                            bits_to_read -= width - max_width;
                            bits_to_read > 0
                        };
                        if cond {
                            let btr = bits_to_read as u32;
                            let data = u.wvxbits.getbits(btr) & (1u32 << btr).wrapping_sub(1);
                            *d = ((((*d as u32).wrapping_shl(btr)) | data).wrapping_shl(sent_bits - btr)) as i32;
                        } else {
                            *d = (*d as u32).wrapping_shl(sent_bits) as i32;
                        }
                    } else {
                        let data = u.wvxbits.getbits(sent_bits);
                        *d = ((*d as u32).wrapping_shl(sent_bits) | (data & mask)) as i32;
                    }
                }
                apply_int32_shift(d, zeros, ones, dups);
                crc = crc
                    .wrapping_mul(9)
                    .wrapping_add(((*d & 0xffff) as u32).wrapping_mul(3))
                    .wrapping_add(((*d >> 16) & 0xffff) as u32);
            }
            u.crc_x = crc;
        } else if sent_bits == 0 && (zeros + ones + dups) != 0 {
            while lossy_flag && (flags & BYTES_STORED) == 3 && shift < 8 {
                if zeros != 0 {
                    zeros -= 1;
                } else if ones != 0 {
                    ones -= 1;
                } else if dups != 0 {
                    dups -= 1;
                } else {
                    break;
                }
                shift += 1;
            }
            for d in buffer.iter_mut() {
                apply_int32_shift(d, zeros, ones, dups);
            }
        } else {
            shift += zeros + sent_bits + ones + dups;
        }
    }

    shift &= 0x1f;

    if lossy_flag {
        let (min_value, max_value): (i32, i32) = match flags & BYTES_STORED {
            0 => (-128 >> shift, 127 >> shift),
            1 => (-32768 >> shift, 32767 >> shift),
            2 => (-8388608 >> shift, 8388607 >> shift),
            _ => (i32::MIN >> shift, i32::MAX >> shift),
        };
        let min_shifted = (min_value as u32).wrapping_shl(shift) as i32;
        let max_shifted = (max_value as u32).wrapping_shl(shift) as i32;
        let _ = sample_count;
        for b in buffer.iter_mut() {
            if *b < min_value {
                *b = min_shifted;
            } else if *b > max_value {
                *b = max_shifted;
            } else {
                *b = (*b as u32).wrapping_shl(shift) as i32;
            }
        }
    } else if shift != 0 {
        for b in buffer.iter_mut() {
            *b = (*b as u32).wrapping_shl(shift) as i32;
        }
    }
}

#[inline(always)]
fn apply_int32_shift(d: &mut i32, zeros: u32, ones: u32, dups: u32) {
    if zeros != 0 {
        *d = (*d as u32).wrapping_shl(zeros) as i32;
    } else if ones != 0 {
        *d = ((d.wrapping_add(1) as u32).wrapping_shl(ones)).wrapping_sub(1) as i32;
    } else if dups != 0 {
        let lsb = *d & 1;
        *d = ((d.wrapping_add(lsb) as u32).wrapping_shl(dups)).wrapping_sub(lsb as u32) as i32;
    }
}

#[inline(always)]
fn set_mantissa(f: &mut u32, v: u32) {
    *f ^= (*f ^ v) & 0x7fffff;
}
#[inline(always)]
fn set_exponent(f: &mut u32, v: u32) {
    *f ^= (*f ^ v.wrapping_shl(23)) & 0x7f80_0000;
}
#[inline(always)]
fn set_sign(f: &mut u32, v: u32) {
    *f ^= (*f ^ v.wrapping_shl(31)) & 0x8000_0000;
}

/// Port of unpack_floats.c: float_values() / float_values_nowvx(): rebuild the float bit
/// patterns from the integers and (if present) the wvx stream, updating `crc_x`.
fn float_values(u: &mut Unpacker, values: &mut [i32]) {
    let min_shifted_zeros = u.float_min_shifted_zeros as i32;
    let max_shifted_ones = u.float_max_shifted_ones as i32;
    let ff = u.float_flags;
    let fshift = (u.float_shift & 0x1f) as u32;

    if !u.wvxbits.is_open() {
        for v in values.iter_mut() {
            let mut shift_count = 0u32;
            let mut exp = u.float_max_exp as i32;
            let mut outval = 0u32;
            if *v != 0 {
                let mut x = (*v as u32).wrapping_shl(fshift) as i32;
                if x < 0 {
                    x = x.wrapping_neg();
                    set_sign(&mut outval, 1);
                }
                if x >= 0x1000000 {
                    while x & 0xf000000 != 0 {
                        x >>= 1;
                        exp += 1;
                    }
                } else if exp != 0 {
                    loop {
                        if x & 0x800000 != 0 {
                            break;
                        }
                        exp -= 1;
                        if exp == 0 {
                            break;
                        }
                        shift_count += 1;
                        x = (x as u32).wrapping_shl(1) as i32;
                    }
                    shift_count &= 0x1f;
                    if shift_count != 0 && ff & FLOAT_SHIFT_ONES != 0 {
                        x |= ((1u32 << shift_count) - 1) as i32;
                    }
                }
                set_mantissa(&mut outval, x as u32);
                set_exponent(&mut outval, exp as u32);
            }
            *v = outval as i32;
        }
        return;
    }

    let mut crc = u.crc_x;
    let wvx = &mut u.wvxbits;
    for v in values.iter_mut() {
        let mut shift_count: i32 = 0;
        let mut exp = u.float_max_exp as i32;
        let mut outval = 0u32;

        if *v == 0 {
            if ff & FLOAT_ZEROS_SENT != 0 {
                if wvx.getbit() != 0 {
                    let temp = wvx.getbits(23);
                    set_mantissa(&mut outval, temp);
                    if exp >= 25 {
                        let temp = wvx.getbits(8);
                        set_exponent(&mut outval, temp);
                    }
                    let s = wvx.getbit();
                    set_sign(&mut outval, s);
                } else if ff & FLOAT_NEG_ZEROS != 0 {
                    let s = wvx.getbit();
                    set_sign(&mut outval, s);
                }
            }
        } else {
            let mut x = (*v as u32).wrapping_shl(fshift) as i32;
            if x < 0 {
                x = x.wrapping_neg();
                set_sign(&mut outval, 1);
            }
            if x == 0x1000000 {
                if wvx.getbit() != 0 {
                    let temp = wvx.getbits(23);
                    set_mantissa(&mut outval, temp);
                }
                set_exponent(&mut outval, 255);
            } else {
                if exp != 0 {
                    loop {
                        if x & 0x800000 != 0 {
                            break;
                        }
                        exp -= 1;
                        if exp == 0 {
                            break;
                        }
                        shift_count += 1;
                        x = (x as u32).wrapping_shl(1) as i32;
                    }
                }
                shift_count &= 0x1f;
                if shift_count != 0 {
                    if ff & FLOAT_SHIFT_ONES != 0 || (ff & FLOAT_SHIFT_SAME != 0 && wvx.getbit() != 0) {
                        x |= ((1u32 << shift_count) - 1) as i32;
                    } else if ff & FLOAT_SHIFT_SENT != 0 {
                        let mask = ((1u32 << shift_count) - 1) as i32;
                        let mut num_zeros = 0;
                        if max_shifted_ones != 0 && shift_count > max_shifted_ones {
                            num_zeros = shift_count - max_shifted_ones;
                        }
                        if min_shifted_zeros > num_zeros {
                            num_zeros = if min_shifted_zeros > shift_count { shift_count } else { min_shifted_zeros };
                        }
                        shift_count -= num_zeros;
                        if shift_count > 0 {
                            let temp = wvx.getbits(shift_count as u32);
                            x |= (temp.wrapping_shl(num_zeros as u32) as i32) & mask;
                        }
                    }
                }
                set_mantissa(&mut outval, x as u32);
                set_exponent(&mut outval, exp as u32);
            }
        }

        let mant = outval & 0x7fffff;
        let e = (outval >> 23) & 0xff;
        let sgn = outval >> 31;
        crc = crc.wrapping_mul(27).wrapping_add(mant.wrapping_mul(9)).wrapping_add(e * 3).wrapping_add(sgn);
        *v = outval as i32;
    }
    u.crc_x = crc;
}
