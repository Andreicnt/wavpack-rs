// WavPack block encoder, ported to Rust from WavPack 5.8.1 (pack.c, pack_floats.c).
// Copyright (c) 1998 - 2025 David Bryant. All Rights Reserved.
// MMX optimizations (c) 2006 Joachim Henke (not ported; plain code paths only).
// Distributed under the BSD Software License (BSD-3-Clause); see
// the LICENSE file for the full license text.
// Rust port and further development: Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic). Licensed under the same BSD-3-Clause terms.

//! Encoding of one block of one stream (mono or stereo) into a WavPack block.
//!
//! `PackStream::pack_block()` (pack.c: `pack_block()`) runs the per-block pipeline:
//!
//! 1. for the first stream, optionally shorten the block (dynamic noise shaping with a
//!    correction file, or the merge-blocks boundary search via `scan_redundancy()`);
//! 2. detect *false stereo* (both channels identical) and code such blocks as mono with
//!    `FALSE_STEREO` (stream version 0x410 only);
//! 3. remove the `SHIFT` bits, then the redundant low bits (`scan_int32_quick()`), or for
//!    float / >24-bit data split off what cannot go through the integer coder
//!    (`scan_float_data()`, `scan_int32_data()`); that part is sent later in the extension
//!    (wvx) bitstream (`send_float_data()`, `send_int32_data()`), prefixed with its CRC;
//! 4. pick the decorrelation filter when there is no history (`extra::execute_mono/stereo`);
//! 5. `pack_samples()`: write the metadata (terms, weights, history, medians, hybrid
//!    profile, float/int32 info, general metadata), decorrelate, entropy-code, and frame the
//!    block. In lossless mode the CRC is computed on the samples going in; in hybrid mode on
//!    the lossy samples the decoder will reconstruct (`crc`), and on the originals for the
//!    correction block (`crc2`).
//!
//! **Repack:** with more than 5 terms and no filter search in this block, if the residuals
//! get unexpectedly large (`max_magnitude & repack_mask`), libwavpack discards the block and
//! packs it again with only the first 5 terms (a guard against arithmetic overflow with long
//! filters). This port does the same, so the output stays identical.
//!
//! Function names follow pack.c (block framing, integer data, decorrelation driver),
//! pack_floats.c (float data) and pack_dsd.c (`pack_dsd_block()`); each is annotated.

use crate::bits::BitWriter;
use crate::tables::DecorrSpec;
use crate::utils::*;
use crate::words::*;

/// Noise-shaping / hybrid state (the `dc` struct of WavpackStream): shaping accumulators,
/// deltas and the last quantisation error per channel, noise statistics
/// (`CONFIG_CALC_NOISE`), and the dynamic shaping values computed by `dns.rs`.
#[derive(Clone, Debug, Default)]
pub struct Dc {
    pub shaping_acc: [i32; 2],
    pub shaping_delta: [i32; 2],
    pub error: [i32; 2],
    pub noise_sum: f64,
    pub noise_ave: f64,
    pub noise_max: f64,
    pub shaping_data: Option<Vec<i16>>,
    /// offset into shaping_data used as the "shaping_array" for this block (None = not used)
    pub shaping_array: Option<usize>,
    pub shaping_samples: i32,
}

/// Encoder state for one stream (the packing parts of WavpackStream). It persists from
/// block to block: decorrelation passes, coder state and the filter-search bookkeeping
/// (`best_decorr`, `mask_decorr`, `delta_decay`) carry over.
#[derive(Clone)]
pub struct PackStream {
    pub flags: u32,
    pub block_index: i64,
    pub block_samples: u32,
    pub stream_index: usize,
    pub w: WordsData,
    pub bits: u32,
    pub decorr_passes: [DecorrPass; MAX_NTERMS],
    pub num_terms: usize,
    pub decorr_specs: &'static [DecorrSpec],
    pub num_decorrs: usize,
    pub num_passes: i32,
    pub best_decorr: usize,
    pub mask_decorr: usize,
    pub extra_flags: u32,
    pub delta_decay: f32,
    pub false_stereo: bool,
    pub joint_stereo: bool,
    pub shift: i32,
    pub int32_sent_bits: u8,
    pub int32_zeros: u8,
    pub int32_ones: u8,
    pub int32_dups: u8,
    pub float_flags: u8,
    pub float_shift: u8,
    pub float_max_exp: u8,
    pub float_norm_exp: u8,
    pub crc_x: u32,
    pub dc: Dc,
    pub analysis_pass: DecorrPass,
    pub lossy_blocks: bool,
    pub sample_index: i64,
    pub dsd: crate::dsd::DsdPackState,
}

/// Context-level (file-level) settings needed while packing (subset of WavpackContext).
/// `pending_metadata` holds sub-blocks (e.g. the wrapper header) to be written into the
/// next block of the first stream.
pub struct PackCtx {
    pub config_flags: u32,
    pub xmode: u32,
    pub float_norm_exp: u32,
    pub wvc_flag: bool,
    pub num_streams: usize,
    pub num_channels: u32,
    pub channel_mask: u32,
    pub sample_rate: u32,
    pub stream_version: u16,
    pub total_samples: i64,
    pub channel_identities: Option<Vec<u8>>,
    pub file_format: u8,
    pub qmode: u32,
    pub channel_layout: u32,
    pub channel_reordering: Option<Vec<u8>>,
    pub block_samples_cfg: u32,
    pub block_boundary: u32,
    pub max_samples: u32,
    pub shaping_weight: f64,
    pub pending_metadata: Vec<(u8, Vec<u8>)>,
    pub dsd_multiplier: u32,
    pub ave_block_samples: u32,
    /// `EncodeConfig::log2_portable`: the filter search's `log2buffer()` limit behaves like
    /// libwavpack's portable C code instead of its x86-64 assembly (see `extra::log_limit`).
    pub log2_portable: bool,
    /// The buffers of the filter search (`extra.rs`), reused from block to block.
    pub search: crate::extra::Scratch,
}

/// A block under construction: 32-byte header (filled in last by `write_header()`)
/// followed by metadata sub-blocks.
pub struct BlockBuf {
    pub buf: Vec<u8>,
}

impl BlockBuf {
    fn new(cap: usize) -> Self {
        let mut buf = Vec::with_capacity(cap.max(64));
        buf.resize(32, 0);
        BlockBuf { buf }
    }

    /// Port of pack.c: copy_metadata(): append a sub-block, with the 4-byte header only when
    /// the payload exceeds 510 bytes.
    pub fn add_meta(&mut self, id: u8, data: &[u8]) {
        let len = data.len();
        let mut b0 = id | if len & 1 != 0 { ID_ODD_SIZE } else { 0 };
        let large = len > 510;
        if large {
            b0 |= ID_LARGE;
        }
        self.buf.push(b0);
        self.buf.push(((len + 1) >> 1) as u8);
        if large {
            self.buf.push(((len + 1) >> 9) as u8);
            self.buf.push(((len + 1) >> 17) as u8);
        }
        self.buf.extend_from_slice(data);
        if len & 1 != 0 {
            self.buf.push(0);
        }
    }

    /// Append a bitstream sub-block (always written in the "large" form, like pack.c).
    pub fn add_bitstream(&mut self, id: u8, data: &[u8], prefix: Option<u32>) {
        let count = data.len() + if prefix.is_some() { 4 } else { 0 };
        self.buf.push(id | ID_LARGE);
        self.buf.push((count >> 1) as u8);
        self.buf.push((count >> 9) as u8);
        self.buf.push((count >> 17) as u8);
        if let Some(crc) = prefix {
            self.buf.extend_from_slice(&crc.to_le_bytes());
        }
        self.buf.extend_from_slice(data);
    }

    /// A sub-block always written in the 4-byte ("large") header form, odd sizes padded
    /// (as pack_dsd_block() does for ID_DSD_BLOCK).
    pub fn add_large_meta(&mut self, id: u8, data: &[u8]) {
        let mut count = data.len();
        let mut b0 = id | ID_LARGE;
        if count & 1 != 0 {
            b0 |= ID_ODD_SIZE;
            count += 1;
        }
        self.buf.push(b0);
        self.buf.push((count >> 1) as u8);
        self.buf.push((count >> 9) as u8);
        self.buf.push((count >> 17) as u8);
        self.buf.extend_from_slice(data);
        if data.len() & 1 != 0 {
            self.buf.push(0);
        }
    }

    /// Fill in the 32-byte block header (WavpackHeader) for the current block size.
    /// `total_samples < 0` means unknown; values >= 2^32 - 1 are stored in the 40-bit form
    /// with the `+ total / 0xffffffff` correction of libwavpack's SET_TOTAL_SAMPLES.
    pub fn write_header(&mut self, version: u16, total_samples: i64, block_index: i64, block_samples: u32, flags: u32, crc: u32) {
        let ck_size = (self.buf.len() - 8) as u32;
        let h = &mut self.buf[..32];
        h[0..4].copy_from_slice(b"wvpk");
        h[4..8].copy_from_slice(&ck_size.to_le_bytes());
        h[8..10].copy_from_slice(&version.to_le_bytes());
        h[10] = (block_index >> 32) as u8;
        let (ts_lo, ts_u8) = if total_samples < 0 {
            (u32::MAX, 0u8)
        } else {
            let t = total_samples + total_samples / 0xffff_ffff;
            (t as u32, (t >> 32) as u8)
        };
        h[11] = ts_u8;
        h[12..16].copy_from_slice(&ts_lo.to_le_bytes());
        h[16..20].copy_from_slice(&(block_index as u32).to_le_bytes());
        h[20..24].copy_from_slice(&block_samples.to_le_bytes());
        h[24..28].copy_from_slice(&flags.to_le_bytes());
        h[28..32].copy_from_slice(&crc.to_le_bytes());
    }

    /// Port of pack.c: block_add_checksum(): append a 2- or 4-byte checksum and set
    /// HAS_CHECKSUM.
    pub fn add_checksum(&mut self, bytes: usize) {
        let mut flags = u32::from_le_bytes([self.buf[24], self.buf[25], self.buf[26], self.buf[27]]);
        flags |= HAS_CHECKSUM;
        self.buf[24..28].copy_from_slice(&flags.to_le_bytes());
        let ck_size = (self.buf.len() - 8 + 2 + bytes) as u32;
        self.buf[4..8].copy_from_slice(&ck_size.to_le_bytes());
        // the checksum covers the header with the *updated* flags and ckSize
        let mut csum = block_checksum(&self.buf);
        self.buf.push(ID_BLOCK_CHECKSUM);
        self.buf.push((bytes >> 1) as u8);
        if bytes == 4 {
            self.buf.extend_from_slice(&csum.to_le_bytes());
        } else {
            csum ^= csum >> 16;
            self.buf.push(csum as u8);
            self.buf.push((csum >> 8) as u8);
        }
    }
}

impl PackStream {
    /// A new stream with header `flags`, position `stream_index` within the sample group and
    /// hybrid bitrate `bits` (bits per sample in 8.8 fixed point; 0 when lossless).
    pub fn new(flags: u32, stream_index: usize, bits: u32) -> Self {
        PackStream {
            flags,
            block_index: 0,
            block_samples: 0,
            stream_index,
            w: WordsData::default(),
            bits,
            decorr_passes: [DecorrPass::default(); MAX_NTERMS],
            num_terms: 0,
            decorr_specs: &crate::tables::DEFAULT_SPECS,
            num_decorrs: 0,
            num_passes: 0,
            best_decorr: 0,
            mask_decorr: 0,
            extra_flags: 0,
            delta_decay: 0.0,
            false_stereo: false,
            joint_stereo: false,
            shift: 0,
            int32_sent_bits: 0,
            int32_zeros: 0,
            int32_ones: 0,
            int32_dups: 0,
            float_flags: 0,
            float_shift: 0,
            float_max_exp: 0,
            float_norm_exp: 0,
            crc_x: 0,
            dc: Dc::default(),
            analysis_pass: DecorrPass::default(),
            lossy_blocks: false,
            sample_index: 0,
            dsd: crate::dsd::DsdPackState::default(),
        }
    }

    /// init_words() for this stream's flags and bitrate.
    pub fn init_words(&mut self) {
        init_words(&mut self.w, self.flags, self.bits);
    }

    /// Port of pack.c: pack_init(): reset the stream and select the decorrelation specs and
    /// the number of filter-search passes for the configured mode / extra level.
    pub fn pack_init(&mut self, ctx: &PackCtx) {
        self.num_terms = 0;
        self.dc.error = [0, 0];
        self.decorr_passes = [DecorrPass::default(); MAX_NTERMS];
        self.dc = Dc::default();

        if self.delta_decay == 0.0 {
            self.delta_decay = 2.0;
        }

        if ctx.config_flags & CONFIG_DYNAMIC_SHAPING != 0 {
            self.dc.shaping_data = Some(vec![0i16; ctx.max_samples as usize]);
            self.analysis_pass = DecorrPass { term: 18, delta: 2, ..Default::default() };
        } else if ctx.shaping_weight != 0.0 {
            let mut weight = (ctx.shaping_weight * 1024.0 + 0.5).floor() as i32;
            if weight <= -1000 {
                weight = -1000;
            }
            self.dc.shaping_acc = [weight << 16, weight << 16];
        }

        self.num_passes = match ctx.xmode {
            0 => 0,
            1 => 2,
            2 => 4,
            _ => 9,
        };

        if ctx.config_flags & CONFIG_VERY_HIGH_FLAG != 0 {
            self.decorr_specs = &crate::tables::VERY_HIGH_SPECS;
        } else if ctx.config_flags & CONFIG_HIGH_FLAG != 0 {
            self.decorr_specs = &crate::tables::HIGH_SPECS;
        } else if ctx.config_flags & CONFIG_FAST_FLAG != 0 {
            self.decorr_specs = &crate::tables::FAST_SPECS;
        } else {
            self.decorr_specs = &crate::tables::DEFAULT_SPECS;
        }
        self.num_decorrs = self.decorr_specs.len();

        self.init_words();
    }

    // ---- metadata writers ----

    /// Port of pack.c: write_decorr_terms(): one byte per pass, `term + 5` and `delta << 5`.
    fn write_decorr_terms(&self) -> Vec<u8> {
        self.decorr_passes[..self.num_terms]
            .iter()
            .map(|d| (((d.term + 5) & 0x1f) | ((d.delta << 5) & 0xe0)) as u8)
            .collect()
    }

    /// Port of pack.c: write_decorr_weights(): trailing zero weights are omitted; the stored
    /// (quantised) weights are written back into the passes.
    fn write_decorr_weights(&mut self) -> Vec<u8> {
        let mono = self.flags & MONO_DATA != 0;
        let mut out = Vec::with_capacity(self.num_terms * 2);
        let mut i = self.num_terms as i32 - 1;
        while i >= 0 {
            let d = &self.decorr_passes[i as usize];
            if store_weight(d.weight_a) != 0 || (!mono && store_weight(d.weight_b) != 0) {
                break;
            }
            i -= 1;
        }
        let tcount = (i + 1) as usize;
        for (k, d) in self.decorr_passes[..self.num_terms].iter_mut().enumerate() {
            if k < tcount {
                let sa = store_weight(d.weight_a);
                out.push(sa as u8);
                d.weight_a = restore_weight(sa);
                if !mono {
                    let sb = store_weight(d.weight_b);
                    out.push(sb as u8);
                    d.weight_b = restore_weight(sb);
                }
            } else {
                d.weight_a = 0;
                d.weight_b = 0;
            }
        }
        out
    }

    /// Port of pack.c: write_decorr_samples(): the history of the first pass only (`wcount`
    /// = 1), as 16-bit logs; the other passes start from zero. The history is replaced by its
    /// quantised value, as the decoder will see it.
    fn write_decorr_samples(&mut self) -> Vec<u8> {
        let mono = self.flags & MONO_DATA != 0;
        let mut out = Vec::with_capacity(64);
        let mut wcount = 1;
        let put = |v: &mut i32, out: &mut Vec<u8>| {
            let temp = wp_log2s(*v);
            *v = wp_exp2s(temp);
            out.push(temp as u8);
            out.push((temp >> 8) as u8);
        };
        for d in self.decorr_passes[..self.num_terms].iter_mut() {
            if wcount != 0 {
                if d.term > MAX_TERM {
                    put(&mut d.samples_a[0], &mut out);
                    put(&mut d.samples_a[1], &mut out);
                    if !mono {
                        put(&mut d.samples_b[0], &mut out);
                        put(&mut d.samples_b[1], &mut out);
                    }
                } else if d.term < 0 {
                    put(&mut d.samples_a[0], &mut out);
                    put(&mut d.samples_b[0], &mut out);
                } else {
                    for m in 0..d.term as usize {
                        put(&mut d.samples_a[m], &mut out);
                        if !mono {
                            put(&mut d.samples_b[m], &mut out);
                        }
                    }
                }
                wcount -= 1;
            } else {
                d.samples_a = [0; 8];
                d.samples_b = [0; 8];
            }
        }
        out
    }

    /// Port of pack.c: write_shaping_info(): noise-shaping state for the correction block.
    fn write_shaping_info(&mut self) -> Vec<u8> {
        let mono = self.flags & MONO_DATA != 0;
        let mut out = Vec::with_capacity(12);
        let put = |v: &mut i32, out: &mut Vec<u8>| {
            let temp = wp_log2s(*v);
            *v = wp_exp2s(temp);
            out.push(temp as u8);
            out.push((temp >> 8) as u8);
        };
        put(&mut self.dc.error[0], &mut out);
        put(&mut self.dc.shaping_acc[0], &mut out);
        if !mono {
            put(&mut self.dc.error[1], &mut out);
            put(&mut self.dc.shaping_acc[1], &mut out);
        }
        if (self.dc.shaping_delta[0] | self.dc.shaping_delta[1]) != 0 {
            put(&mut self.dc.shaping_delta[0], &mut out);
            if !mono {
                put(&mut self.dc.shaping_delta[1], &mut out);
            }
        }
        out
    }

    /// Port of pack.c: write_channel_info(): channel count and mask (long form for more
    /// than 8 streams).
    fn write_channel_info(ctx: &PackCtx) -> Vec<u8> {
        let mut mask = ctx.channel_mask;
        let mut out = Vec::with_capacity(8);
        if ctx.num_streams > OLD_MAX_STREAMS {
            let nch = ctx.num_channels - 1;
            let nst = (ctx.num_streams - 1) as u32;
            out.push(nch as u8);
            out.push(nst as u8);
            out.push((((nst >> 4) & 0xf0) | ((nch >> 8) & 0xf)) as u8);
            out.push(mask as u8);
            out.push((mask >> 8) as u8);
            out.push((mask >> 16) as u8);
            if mask & 0xff00_0000 != 0 {
                out.push((mask >> 24) as u8);
            }
        } else {
            out.push(ctx.num_channels as u8);
            while mask != 0 {
                out.push(mask as u8);
                mask >>= 8;
            }
        }
        out
    }

    /// Port of pack.c: write_config_info(): config flags bits 8..32 (and the extra level).
    fn write_config_info(ctx: &PackCtx) -> Vec<u8> {
        let mut out = vec![(ctx.config_flags >> 8) as u8, (ctx.config_flags >> 16) as u8, (ctx.config_flags >> 24) as u8];
        if ctx.config_flags & CONFIG_EXTRA_MODE != 0 {
            out.push(ctx.xmode as u8);
        }
        out
    }

    /// Port of pack.c: write_new_config_info(): file format, qmode and channel layout
    /// (empty payload when all are zero).
    fn write_new_config_info(ctx: &PackCtx) -> Vec<u8> {
        let mut out = Vec::new();
        if ctx.file_format != 0 || (ctx.qmode & 0xff) != 0 || ctx.channel_layout != 0 {
            out.push(ctx.file_format);
            out.push(ctx.qmode as u8);
            if ctx.channel_layout != 0 {
                let nchans = (ctx.channel_layout & 0xff) as usize;
                out.push(((ctx.channel_layout & 0xff0000) >> 16) as u8);
                if ctx.channel_reordering.is_some() || nchans as u32 != ctx.num_channels {
                    out.push(nchans as u8);
                }
                if let Some(r) = &ctx.channel_reordering {
                    let mut num_to_send = 0;
                    for (i, &v) in r.iter().enumerate().take(nchans) {
                        if v as usize != i {
                            num_to_send = i + 1;
                        }
                    }
                    out.extend_from_slice(&r[..num_to_send]);
                }
            }
        }
        out
    }

    /// Port of pack.c: write_sample_rate(): for rates not in the 15-entry table.
    fn write_sample_rate(ctx: &PackCtx) -> Vec<u8> {
        let sr = ctx.sample_rate;
        let mut out = vec![sr as u8, (sr >> 8) as u8, (sr >> 16) as u8];
        if sr & 0x7f00_0000 != 0 {
            out.push(((sr >> 24) & 0x7f) as u8);
        }
        out
    }

    /// Port of pack.c: send_general_metadata().
    pub fn send_general_metadata(&self, ctx: &PackCtx, bb: &mut BlockBuf) {
        let flags = self.flags;
        if (flags & SRATE_MASK) == SRATE_MASK && ctx.sample_rate != 44100 {
            bb.add_meta(ID_SAMPLE_RATE, &Self::write_sample_rate(ctx));
        }
        if flags & INITIAL_BLOCK != 0 && (ctx.num_channels > 2 || ctx.channel_mask != 0x5 - ctx.num_channels) {
            bb.add_meta(ID_CHANNEL_INFO, &Self::write_channel_info(ctx));
            if let Some(ids) = &ctx.channel_identities {
                bb.add_meta(ID_CHANNEL_IDENTITIES, ids);
            }
        }
        if flags & INITIAL_BLOCK != 0 && self.sample_index == 0 {
            bb.add_meta(ID_CONFIG_BLOCK, &Self::write_config_info(ctx));
        }
        if flags & INITIAL_BLOCK != 0 {
            bb.add_meta(ID_NEW_CONFIG_BLOCK, &Self::write_new_config_info(ctx));
        }
    }

    // ---- integer redundancy scanning ----

    /// Port of pack.c: scan_int32_quick(): for data of at most 24 bits, find low bits that
    /// are all zero, all one, or all equal to the bit above ("dups"), shift them out and
    /// record the counts (`INT32_DATA`). Also sets the block's magnitude field.
    fn scan_int32_quick(&mut self, values: &mut [i32]) {
        let (mut magdata, mut ordata, mut xordata, mut anddata) = (0u32, 0u32, 0u32, !0u32);
        let mut total_shift = 0u32;
        self.int32_sent_bits = 0;
        self.int32_zeros = 0;
        self.int32_ones = 0;
        self.int32_dups = 0;

        for &d in values.iter() {
            magdata |= (if d < 0 { !d } else { d }) as u32;
            xordata |= (d ^ (d & 1).wrapping_neg()) as u32;
            anddata &= d as u32;
            ordata |= d as u32;
            if (ordata & 1) != 0 && (anddata & 1) == 0 && (xordata & 2) != 0 {
                return;
            }
        }

        self.flags &= !MAG_MASK;
        while magdata != 0 {
            self.flags += 1 << MAG_LSB;
            magdata >>= 1;
        }
        if self.flags & MAG_MASK == 0 {
            return;
        }

        if ordata & 1 == 0 {
            while ordata & 1 == 0 {
                self.flags -= 1 << MAG_LSB;
                self.int32_zeros += 1;
                total_shift += 1;
                ordata >>= 1;
            }
        } else if anddata & 1 != 0 {
            while anddata & 1 != 0 {
                self.flags -= 1 << MAG_LSB;
                self.int32_ones += 1;
                total_shift += 1;
                anddata >>= 1;
            }
        } else if xordata & 2 == 0 {
            while xordata & 2 == 0 {
                self.flags -= 1 << MAG_LSB;
                self.int32_dups += 1;
                total_shift += 1;
                xordata >>= 1;
            }
        }

        if total_shift != 0 {
            self.flags |= INT32_DATA;
            for d in values.iter_mut() {
                *d >>= total_shift;
            }
        }
    }

    /// Port of pack.c: scan_int32_data(): as scan_int32_quick(), and if more than 24
    /// significant bits remain, the lowest ones become `int32_sent_bits` (sent verbatim in
    /// the wvx stream). Computes `crc_x` over the original values. Returns true if a wvx
    /// stream is needed.
    fn scan_int32_data(&mut self, values: &mut [i32]) -> bool {
        let (mut magdata, mut ordata, mut xordata, mut anddata) = (0u32, 0u32, 0u32, !0u32);
        let mut crc: u32 = 0xffff_ffff;
        let mut total_shift = 0u32;
        self.int32_sent_bits = 0;
        self.int32_zeros = 0;
        self.int32_ones = 0;
        self.int32_dups = 0;

        for &d in values.iter() {
            crc = crc
                .wrapping_mul(9)
                .wrapping_add(((d & 0xffff) as u32).wrapping_mul(3))
                .wrapping_add(((d >> 16) & 0xffff) as u32);
            magdata |= (if d < 0 { !d } else { d }) as u32;
            xordata |= (d ^ (d & 1).wrapping_neg()) as u32;
            anddata &= d as u32;
            ordata |= d as u32;
        }

        self.crc_x = crc;
        self.flags &= !MAG_MASK;
        while magdata != 0 {
            self.flags += 1 << MAG_LSB;
            magdata >>= 1;
        }

        if (self.flags & MAG_MASK) >> MAG_LSB == 0 {
            self.flags &= !INT32_DATA;
            return false;
        }

        if ordata & 1 == 0 {
            while ordata & 1 == 0 {
                self.flags -= 1 << MAG_LSB;
                self.int32_zeros += 1;
                total_shift += 1;
                ordata >>= 1;
            }
        } else if anddata & 1 != 0 {
            while anddata & 1 != 0 {
                self.flags -= 1 << MAG_LSB;
                self.int32_ones += 1;
                total_shift += 1;
                anddata >>= 1;
            }
        } else if xordata & 2 == 0 {
            while xordata & 2 == 0 {
                self.flags -= 1 << MAG_LSB;
                self.int32_dups += 1;
                total_shift += 1;
                xordata >>= 1;
            }
        }

        if (self.flags & MAG_MASK) >> MAG_LSB > 23 {
            self.int32_sent_bits = (((self.flags & MAG_MASK) >> MAG_LSB) - 23) as u8;
            total_shift += self.int32_sent_bits as u32;
            self.flags &= !MAG_MASK;
            self.flags += 23 << MAG_LSB;
        }

        if total_shift != 0 {
            self.flags |= INT32_DATA;
            for d in values.iter_mut() {
                *d >>= total_shift;
            }
        }

        self.int32_sent_bits != 0
    }

    /// Port of pack.c: send_int32_data(): the bits split off by scan_int32_data(), per
    /// sample; with `CONFIG_OPTIMIZE_32BIT` only up to the block's maximum width.
    fn send_int32_data(&self, ctx: &PackCtx, values: &mut [i32], wvx: &mut BitWriter) {
        let sent_bits = self.int32_sent_bits as u32;
        let mask = ((1i64 << sent_bits) - 1) as i32;
        let pre_shift = (self.int32_zeros + self.int32_ones + self.int32_dups) as u32;

        if sent_bits != 0 {
            let mut max_width: i32 = 0;
            for d in values.iter_mut() {
                *d >>= pre_shift;
            }

            if ctx.config_flags & CONFIG_OPTIMIZE_32BIT != 0 {
                for &d in values.iter() {
                    if d != 0 {
                        let mut value = d;
                        let pvalue = if value < 0 { !value } else { value };
                        let mut width = count_bits(pvalue as u32) as i32;
                        while value & 1 == 0 {
                            value >>= 1;
                            width -= 1;
                        }
                        if width > max_width {
                            max_width = width;
                            if max_width >= sent_bits as i32 + 23 {
                                max_width = 0;
                                break;
                            }
                        }
                    }
                }
                wvx.putbits(max_width as u32, 5);
            }

            if max_width != 0 {
                for d in values.iter_mut() {
                    let pvalue = if *d < 0 { !*d } else { *d };
                    let width = count_bits(pvalue as u32) as i32;
                    let mut bits_to_send = sent_bits as i32;
                    let cond = if width <= max_width {
                        true
                    } else {
                        bits_to_send -= width - max_width;
                        bits_to_send > 0
                    };
                    if cond {
                        let bts = bits_to_send as u32;
                        *d = (*d >> (sent_bits - bts)) & ((1u32 << bts).wrapping_sub(1)) as i32;
                        wvx.putbits(*d as u32, bts);
                    }
                }
            } else {
                for &d in values.iter() {
                    wvx.putbits((d & mask) as u32, sent_bits);
                }
            }
        }
    }

    // ---- floats (pack_floats.c) ----

    /// Port of pack_floats.c: scan_float_data(): converts floats to integers in place
    /// (mantissa with the implicit 1, shifted to the block's maximum exponent, signed),
    /// classifies the bits lost by the shift (`FLOAT_SHIFT_*`), zeros and exceptions, and
    /// computes `crc_x` over the original bit patterns. Returns true if a wvx stream is
    /// needed to restore them.
    fn scan_float_data(&mut self, values: &mut [i32]) -> bool {
        let (mut shifted_ones, mut shifted_zeros, mut shifted_both) = (0, 0, 0);
        let (mut false_zeros, mut neg_zeros) = (0, 0);
        let mut ordata: u32 = 0;
        let mut crc: u32 = 0xffff_ffff;
        let mut max_mag: i32 = 0;
        let mut max_exp: i32 = 0;

        self.float_shift = 0;
        self.float_flags = 0;

        for &f in values.iter() {
            let fu = f as u32;
            crc = crc
                .wrapping_mul(27)
                .wrapping_add((fu & 0x7fffff).wrapping_mul(9))
                .wrapping_add(((fu >> 23) & 0xff) * 3)
                .wrapping_add(fu >> 31);
            if ((fu >> 23) & 0xff) < 255 && (f & 0x7fffffff) > max_mag {
                max_mag = f & 0x7fffffff;
            }
        }
        self.crc_x = crc;

        if (max_mag >> 23) & 0xff != 0 {
            max_exp = ((max_mag + 0x7F0000) >> 23) & 0xff;
        }

        for d in values.iter_mut() {
            let fu = *d as u32;
            let exp = ((fu >> 23) & 0xff) as i32;
            let mant = (fu & 0x7fffff) as i32;
            let (mut value, shift_count): (i32, i32);
            if exp == 255 {
                self.float_flags |= FLOAT_EXCEPTIONS;
                value = 0x1000000;
                shift_count = 0;
            } else if exp != 0 {
                shift_count = max_exp - exp;
                value = 0x800000 + mant;
            } else {
                shift_count = if max_exp != 0 { max_exp - 1 } else { 0 };
                value = mant;
            }

            if shift_count < 25 {
                value >>= shift_count;
            } else {
                value = 0;
            }

            if value == 0 {
                if exp != 0 || mant != 0 {
                    false_zeros += 1;
                } else if fu >> 31 != 0 {
                    neg_zeros += 1;
                }
            } else if shift_count != 0 {
                let mask = (1i32 << shift_count) - 1;
                if mant & mask == 0 {
                    shifted_zeros += 1;
                } else if mant & mask == mask {
                    shifted_ones += 1;
                } else {
                    shifted_both += 1;
                }
            }

            ordata |= value as u32;
            *d = if fu >> 31 != 0 { -value } else { value };
        }

        self.float_max_exp = max_exp as u8;

        if shifted_both != 0 {
            self.float_flags |= FLOAT_SHIFT_SENT;
        } else if shifted_ones != 0 && shifted_zeros == 0 {
            self.float_flags |= FLOAT_SHIFT_ONES;
        } else if shifted_ones != 0 && shifted_zeros != 0 {
            self.float_flags |= FLOAT_SHIFT_SAME;
        } else if ordata != 0 && ordata & 1 == 0 {
            while ordata & 1 == 0 {
                self.float_shift += 1;
                ordata >>= 1;
            }
            for d in values.iter_mut() {
                *d >>= self.float_shift;
            }
        }

        self.flags &= !MAG_MASK;
        while ordata != 0 {
            self.flags += 1 << MAG_LSB;
            ordata >>= 1;
        }

        if false_zeros != 0 || neg_zeros != 0 {
            self.float_flags |= FLOAT_ZEROS_SENT;
        }
        if neg_zeros != 0 {
            self.float_flags |= FLOAT_NEG_ZEROS;
        }

        self.float_flags & (FLOAT_EXCEPTIONS | FLOAT_ZEROS_SENT | FLOAT_SHIFT_SENT | FLOAT_SHIFT_SAME) != 0
    }

    /// Port of pack_floats.c: send_float_data(): per sample, the information
    /// scan_float_data() could not represent (NaN/inf payloads, shifted-out bits, the
    /// mantissa/exponent of values that became zero, the sign of -0.0).
    fn send_float_data(&self, values: &[i32], wvx: &mut BitWriter) {
        let max_exp = self.float_max_exp as i32;
        for &f in values {
            let fu = f as u32;
            let exp = ((fu >> 23) & 0xff) as i32;
            let mant = fu & 0x7fffff;
            let (mut value, shift_count): (i32, i32);
            if exp == 255 {
                if mant != 0 {
                    wvx.putbit_1();
                    wvx.putbits(mant, 23);
                } else {
                    wvx.putbit_0();
                }
                value = 0x1000000;
                shift_count = 0;
            } else if exp != 0 {
                shift_count = max_exp - exp;
                value = 0x800000 + mant as i32;
            } else {
                shift_count = if max_exp != 0 { max_exp - 1 } else { 0 };
                value = mant as i32;
            }

            if shift_count < 25 {
                value >>= shift_count;
            } else {
                value = 0;
            }

            if value == 0 {
                if self.float_flags & FLOAT_ZEROS_SENT != 0 {
                    if exp != 0 || mant != 0 {
                        wvx.putbit_1();
                        wvx.putbits(mant, 23);
                        if max_exp >= 25 {
                            wvx.putbits(exp as u32, 8);
                        }
                        wvx.putbit(fu >> 31);
                    } else {
                        wvx.putbit_0();
                        if self.float_flags & FLOAT_NEG_ZEROS != 0 {
                            wvx.putbit(fu >> 31);
                        }
                    }
                }
            } else if shift_count != 0 {
                if self.float_flags & FLOAT_SHIFT_SENT != 0 {
                    let data = mant & ((1u32 << shift_count) - 1);
                    wvx.putbits(data, shift_count as u32);
                } else if self.float_flags & FLOAT_SHIFT_SAME != 0 {
                    wvx.putbit(mant & 1);
                }
            }
        }
    }

    // ---- DSD (pack_dsd.c) ----

    /// Port of pack_dsd.c: pack_dsd_block(): false-stereo detection, metadata, and the
    /// `ID_DSD_BLOCK` payload from `dsd::pack_dsd_payload()`.
    pub fn pack_dsd_block(&mut self, ctx: &mut PackCtx, buffer: &mut [i32]) -> BlockBuf {
        let mut flags = self.flags;
        let sample_count = self.block_samples as usize;

        if flags & MONO_FLAG == 0 {
            let mut i = 0;
            while i < sample_count {
                if (buffer[i * 2] ^ buffer[i * 2 + 1]) & 0xff != 0 {
                    break;
                }
                i += 1;
            }
            if i == sample_count {
                flags |= FALSE_STEREO;
                self.flags = flags;
                for k in 0..sample_count {
                    buffer[k] = buffer[k * 2];
                }
            } else {
                flags &= !FALSE_STEREO;
                self.flags = flags;
            }
        }

        let hdr_flags = self.flags;
        let mut bb = BlockBuf::new(sample_count * 2 + 512);

        if self.stream_index == 0 && !ctx.pending_metadata.is_empty() {
            for (id, data) in ctx.pending_metadata.drain(..) {
                bb.add_meta(id, &data);
            }
        }

        if sample_count == 0 {
            bb.write_header(ctx.stream_version, ctx.total_samples, self.block_index, self.block_samples, hdr_flags, 0);
            return bb;
        }

        self.send_general_metadata(ctx, &mut bb);

        let mut mult = ctx.dsd_multiplier;
        let mut dsd_power = 0u8;
        loop {
            mult >>= 1;
            if mult == 0 {
                break;
            }
            dsd_power += 1;
        }

        let mono = flags & MONO_DATA != 0;
        let nvals = if mono { sample_count } else { sample_count * 2 };
        let (payload, crc) = crate::dsd::pack_dsd_payload(
            &mut self.dsd,
            &buffer[..nvals],
            mono,
            ctx.config_flags & CONFIG_HIGH_FLAG != 0,
            dsd_power,
        );
        bb.add_large_meta(ID_DSD_BLOCK, &payload);
        bb.write_header(ctx.stream_version, ctx.total_samples, self.block_index, self.block_samples, hdr_flags, crc);
        bb
    }

    // ---- block packing ----

    /// Port of pack.c: pack_block() (see the module documentation): returns (wv block,
    /// optional wvc block) without checksums. May shorten `self.block_samples`.
    pub fn pack_block(&mut self, ctx: &mut PackCtx, buffer: &mut [i32]) -> (BlockBuf, Option<BlockBuf>) {
        let sflags = self.flags;
        let mut flags = self.flags;
        let mut sample_count = self.block_samples as usize;
        let mut dynamic_shaping_done = false;

        if self.stream_index == 0 && flags & FLOAT_DATA == 0 && (flags & MAG_MASK) >> MAG_LSB < 24 {
            if ctx.config_flags & CONFIG_DYNAMIC_SHAPING != 0 && ctx.block_samples_cfg == 0 {
                crate::dns::dynamic_noise_shaping(self, ctx, buffer, true);
                sample_count = self.block_samples as usize;
                dynamic_shaping_done = true;
            } else if ctx.block_boundary != 0 && sample_count >= ctx.block_boundary as usize * 2 {
                let bb = ctx.block_boundary as usize;
                let bc = sample_count / bb;
                let chans = if flags & MONO_DATA != 0 { 1 } else { 2 };
                let res = scan_redundancy(&buffer[..bb * chans]);
                for i in 1..bc {
                    if res != scan_redundancy(&buffer[i * bb * chans..(i + 1) * bb * chans]) {
                        sample_count = bb * i;
                        self.block_samples = sample_count as u32;
                        break;
                    }
                }
            }
        }

        // stereo data that is really mono (identical channels) -> FALSE_STEREO
        if flags & MONO_FLAG == 0 && ctx.stream_version == MAX_STREAM_VERS {
            let (mut lor, mut diff) = (0i32, 0i32);
            let mut i = 0;
            while i < sample_count {
                lor |= buffer[i * 2] | buffer[i * 2 + 1];
                diff |= buffer[i * 2] ^ buffer[i * 2 + 1];
                if lor != 0 && diff != 0 {
                    break;
                }
                i += 1;
            }

            if i == sample_count && lor != 0 && diff == 0 {
                flags &= !(JOINT_STEREO | CROSS_DECORR | HYBRID_BALANCE);
                flags |= FALSE_STEREO;
                self.flags = flags;
                for k in 0..sample_count {
                    buffer[k] = buffer[k * 2];
                }
                if !self.false_stereo {
                    self.false_stereo = true;
                    self.num_terms = 0;
                    self.init_words();
                }
            } else if self.false_stereo {
                self.false_stereo = false;
                self.num_terms = 0;
                self.init_words();
            }
        }

        let nvals = if flags & MONO_DATA != 0 { sample_count } else { sample_count * 2 };

        if flags & SHIFT_MASK != 0 {
            let shift = (flags & SHIFT_MASK) >> SHIFT_LSB;
            let mag = ((flags & MAG_MASK) >> MAG_LSB) as i32;
            for v in buffer[..nvals].iter_mut() {
                *v >>= shift;
            }
            if mag - (shift as i32) < 0 {
                flags &= !MAG_MASK;
            } else {
                flags -= (1 << MAG_LSB) * shift;
            }
            self.flags = flags;
        }

        let mut orig_data: Option<Vec<i32>> = None;

        if flags & FLOAT_DATA != 0 || (flags & MAG_MASK) >> MAG_LSB >= 24 {
            if (flags & HYBRID_FLAG == 0 || ctx.wvc_flag) && ctx.config_flags & CONFIG_SKIP_WVX == 0 {
                let copy = buffer[..nvals].to_vec();
                let needed = if flags & FLOAT_DATA != 0 {
                    self.float_norm_exp = ctx.float_norm_exp as u8;
                    self.scan_float_data(&mut buffer[..nvals])
                } else {
                    self.scan_int32_data(&mut buffer[..nvals])
                };
                if needed {
                    orig_data = Some(copy);
                }
            } else if flags & FLOAT_DATA != 0 {
                self.float_norm_exp = ctx.float_norm_exp as u8;
                if self.scan_float_data(&mut buffer[..nvals]) {
                    self.lossy_blocks = true;
                }
            } else if self.scan_int32_data(&mut buffer[..nvals]) {
                self.lossy_blocks = true;
            }
            self.dc.error = [0, 0];
            self.num_terms = 0;
        } else {
            self.scan_int32_quick(&mut buffer[..nvals]);
            let s = (self.int32_zeros + self.int32_ones + self.int32_dups) as i32;
            if self.shift != s {
                self.shift = s;
                self.dc.error = [0, 0];
                self.num_terms = 0;
            }
        }

        if ctx.config_flags & CONFIG_DYNAMIC_SHAPING != 0 && !dynamic_shaping_done {
            crate::dns::dynamic_noise_shaping(self, ctx, buffer, false);
        }

        if self.num_passes == 0 && self.num_terms == 0 {
            self.num_passes = 1;
            if flags & MONO_DATA != 0 {
                crate::extra::execute_mono(self, ctx, &mut buffer[..nvals], true, false);
            } else {
                crate::extra::execute_stereo(self, ctx, &mut buffer[..nvals], true, false);
            }
            self.num_passes = 0;
        }

        let (mut bb, mut bb2) = self.pack_samples(ctx, &mut buffer[..nvals]);
        self.flags = sflags;

        // shift any unused dynamic noise shaping data down
        if let Some(sd) = self.dc.shaping_data.as_mut() {
            let ss = self.dc.shaping_samples as usize;
            if ss != sample_count && ss > sample_count {
                sd.copy_within(sample_count..ss, 0);
            }
            self.dc.shaping_samples -= sample_count as i32;
        }

        if let Some(mut orig) = orig_data {
            let mut wvx = BitWriter::with_capacity(nvals);
            if flags & FLOAT_DATA != 0 {
                self.send_float_data(&orig, &mut wvx);
            } else {
                self.send_int32_data(ctx, &mut orig, &mut wvx);
            }
            let data = wvx.close();
            if !data.is_empty() {
                let id = if ctx.config_flags & CONFIG_OPTIMIZE_32BIT != 0 && flags & FLOAT_DATA == 0 {
                    ID_WVX_NEW_BITSTREAM
                } else {
                    ID_WVX_BITSTREAM
                };
                let target = if ctx.wvc_flag { bb2.as_mut().unwrap_or(&mut bb) } else { &mut bb };
                target.add_bitstream(id, &data, Some(self.crc_x));
            }
        }

        (bb, bb2)
    }

    /// Port of pack.c: pack_samples(): metadata + entropy-coded residuals for one block.
    ///
    /// Lossless blocks without extra mode run the fast decorrelation kernels of
    /// `decorr.rs` and `send_words_lossless()`; hybrid blocks run the per-sample loop below
    /// (noise shaping, decorrelation, `send_word()`, then the weight updates with the value
    /// the decoder will reconstruct).
    fn pack_samples(&mut self, ctx: &mut PackCtx, buffer: &mut [i32]) -> (BlockBuf, Option<BlockBuf>) {
        let mut flags = self.flags;
        let sample_count = self.block_samples as usize;
        let mut crc: u32 = 0xffff_ffff;
        let mut crc2: u32 = 0xffff_ffff;

        if flags & HYBRID_FLAG == 0 && flags & MONO_DATA != 0 {
            for &v in buffer[..sample_count].iter() {
                crc = crc.wrapping_mul(3).wrapping_add(v as u32);
            }
            if self.num_passes != 0 {
                let nh = self.num_terms == 0;
                crate::extra::execute_mono(self, ctx, buffer, nh, true);
            }
        } else if flags & HYBRID_FLAG == 0 {
            for p in buffer[..sample_count * 2].chunks_exact(2) {
                crc = crc.wrapping_add(crc << 3).wrapping_add((p[0] as u32) << 1).wrapping_add(p[0] as u32).wrapping_add(p[1] as u32);
            }
            if self.num_passes != 0 {
                let nh = self.num_terms == 0;
                crate::extra::execute_stereo(self, ctx, buffer, nh, true);
                flags = self.flags;
            }
        } else if flags & MONO_DATA != 0 {
            if self.num_passes != 0 {
                let nh = self.num_terms == 0;
                crate::extra::execute_mono(self, ctx, buffer, nh, false);
            }
        } else if self.num_passes != 0 {
            let nh = self.num_terms == 0;
            crate::extra::execute_stereo(self, ctx, buffer, nh, false);
            flags = self.flags;
        }

        let hdr_flags = self.flags;
        let est = buffer.len() * 4 + 1024;
        let mut bb = BlockBuf::new(est);

        if self.stream_index == 0 && !ctx.pending_metadata.is_empty() {
            for (id, data) in ctx.pending_metadata.drain(..) {
                bb.add_meta(id, &data);
            }
        }

        if sample_count == 0 {
            bb.write_header(ctx.stream_version, ctx.total_samples, self.block_index, self.block_samples, hdr_flags, crc);
            return (bb, None);
        }

        let repack_possible = self.num_passes == 0 && self.num_terms > REPACK_SAFE_NUM_TERMS;
        let repack_mask: u32 = if (flags & MAG_MASK) >> MAG_LSB >= 16 { 0xF000_0000 } else { 0xFFF0_0000 };
        let saved_stream = self.clone();
        let saved_buffer: Option<Vec<i32>> =
            if repack_possible && flags & HYBRID_FLAG == 0 { Some(buffer.to_vec()) } else { None };

        loop {
            let mut m = 0usize;
            let mut max_magnitude: u32 = 0;
            let mut lossy = false;
            let mut noise_acc = 0.0f64;
            let mut shaping_idx = self.dc.shaping_array;

            let terms = self.write_decorr_terms();
            bb.add_meta(ID_DECORR_TERMS, &terms);
            let weights = self.write_decorr_weights();
            bb.add_meta(ID_DECORR_WEIGHTS, &weights);
            let samples = self.write_decorr_samples();
            bb.add_meta(ID_DECORR_SAMPLES, &samples);
            let ev = write_entropy_vars(&mut self.w, self.flags);
            bb.add_meta(ID_ENTROPY_VARS, &ev);
            if flags & HYBRID_FLAG != 0 {
                let hp = write_hybrid_profile(&mut self.w, self.flags, self.bits);
                bb.add_meta(ID_HYBRID_PROFILE, &hp);
            }
            if flags & FLOAT_DATA != 0 {
                bb.add_meta(ID_FLOAT_INFO, &[self.float_flags, self.float_shift, self.float_max_exp, self.float_norm_exp]);
            }
            if flags & INT32_DATA != 0 {
                bb.add_meta(ID_INT32_INFO, &[self.int32_sent_bits, self.int32_zeros, self.int32_ones, self.int32_dups]);
            }
            self.send_general_metadata(ctx, &mut bb);

            let mut wv = BitWriter::with_capacity(buffer.len() * 3);
            let mut bb2: Option<BlockBuf> = None;
            let mut wvc: Option<BitWriter> = None;

            if ctx.wvc_flag {
                let mut b2 = BlockBuf::new(1024);
                if flags & HYBRID_SHAPE != 0 {
                    let si = self.write_shaping_info();
                    b2.add_meta(ID_SHAPING_WEIGHTS, &si);
                }
                bb2 = Some(b2);
                wvc = Some(BitWriter::with_capacity(buffer.len() * 2));
            }

            if flags & HYBRID_FLAG == 0 && flags & MONO_DATA != 0 {
                if self.num_passes == 0 {
                    max_magnitude = crate::decorr::decorr_mono_buffer(buffer, &mut self.decorr_passes[..self.num_terms], sample_count);
                    m = sample_count & 7;
                }
                send_words_lossless(&mut self.w, self.flags, &mut wv, buffer, sample_count);
            } else if flags & HYBRID_FLAG == 0 {
                if self.num_passes == 0 {
                    crate::decorr::decorr_stereo_buffer(
                        &mut buffer[..sample_count * 2],
                        &mut self.decorr_passes[..self.num_terms],
                        flags & JOINT_STEREO != 0,
                    );
                    m = sample_count & 7;
                    if repack_possible {
                        max_magnitude = scan_max_magnitude(buffer);
                    }
                }
                send_words_lossless(&mut self.w, self.flags, &mut wv, buffer, sample_count);
            } else if flags & MONO_DATA != 0 {
                // lossy / hybrid mono
                for i in 0..sample_count {
                    let mut code = buffer[i];
                    crc2 = crc2.wrapping_mul(3).wrapping_add(code as u32);

                    if flags & HYBRID_SHAPE != 0 {
                        let shaping_weight = match shaping_idx {
                            Some(ix) => {
                                let v = self.dc.shaping_data.as_ref().map(|d| d[ix] as i32).unwrap_or(0);
                                shaping_idx = Some(ix + 1);
                                v
                            }
                            None => {
                                self.dc.shaping_acc[0] = self.dc.shaping_acc[0].wrapping_add(self.dc.shaping_delta[0]);
                                self.dc.shaping_acc[0] >> 16
                            }
                        };
                        let mut temp = apply_weight(shaping_weight, self.dc.error[0]).wrapping_neg();
                        if flags & NEW_SHAPING != 0 && shaping_weight < 0 && temp != 0 {
                            if temp == self.dc.error[0] {
                                temp = if temp < 0 { temp + 1 } else { temp - 1 };
                            }
                            self.dc.error[0] = code.wrapping_neg();
                            code = code.wrapping_add(temp);
                        } else {
                            code = code.wrapping_add(temp);
                            self.dc.error[0] = code.wrapping_neg();
                        }
                    }

                    let nt = self.num_terms;
                    for dpp in self.decorr_passes[..nt].iter_mut() {
                        if dpp.term > MAX_TERM {
                            dpp.samples_a[2] = if dpp.term & 1 != 0 {
                                dpp.samples_a[0].wrapping_mul(2).wrapping_sub(dpp.samples_a[1])
                            } else {
                                (dpp.samples_a[0].wrapping_mul(3).wrapping_sub(dpp.samples_a[1])) >> 1
                            };
                            dpp.aweight_a = apply_weight(dpp.weight_a, dpp.samples_a[2]);
                        } else {
                            dpp.aweight_a = apply_weight(dpp.weight_a, dpp.samples_a[m]);
                        }
                        code = code.wrapping_sub(dpp.aweight_a);
                    }

                    max_magnitude |= (if code < 0 { !code } else { code }) as u32;
                    code = send_word(&mut self.w, self.flags, &mut wv, wvc.as_mut(), code, 0);

                    for dpp in self.decorr_passes[..nt].iter_mut().rev() {
                        if dpp.term > MAX_TERM {
                            update_weight(&mut dpp.weight_a, dpp.delta, dpp.samples_a[2], code);
                            dpp.samples_a[1] = dpp.samples_a[0];
                            code = code.wrapping_add(dpp.aweight_a);
                            dpp.samples_a[0] = code;
                        } else {
                            let sam = dpp.samples_a[m];
                            update_weight(&mut dpp.weight_a, dpp.delta, sam, code);
                            code = code.wrapping_add(dpp.aweight_a);
                            dpp.samples_a[(m + dpp.term as usize) & 7] = code;
                        }
                    }

                    self.dc.error[0] = self.dc.error[0].wrapping_add(code);
                    m = (m + 1) & 7;

                    crc = crc.wrapping_mul(3).wrapping_add(code as u32);
                    if crc != crc2 {
                        lossy = true;
                    }

                    if ctx.config_flags & CONFIG_CALC_NOISE != 0 {
                        let mut noise = code as f64 - buffer[i] as f64;
                        noise *= noise;
                        noise_acc += noise;
                        self.dc.noise_ave = self.dc.noise_ave * 0.99 + noise * 0.01;
                        if self.dc.noise_ave > self.dc.noise_max {
                            self.dc.noise_max = self.dc.noise_ave;
                        }
                    }
                }
            } else {
                // lossy / hybrid stereo
                for i in 0..sample_count {
                    let mut left = buffer[i * 2];
                    let mut right = buffer[i * 2 + 1];
                    crc2 = crc2.wrapping_add(crc2 << 3).wrapping_add((left as u32) << 1).wrapping_add(left as u32).wrapping_add(right as u32);

                    if flags & HYBRID_SHAPE != 0 {
                        let mut shaping_weight = match shaping_idx {
                            Some(ix) => {
                                let v = self.dc.shaping_data.as_ref().map(|d| d[ix] as i32).unwrap_or(0);
                                shaping_idx = Some(ix + 1);
                                v
                            }
                            None => {
                                self.dc.shaping_acc[0] = self.dc.shaping_acc[0].wrapping_add(self.dc.shaping_delta[0]);
                                self.dc.shaping_acc[0] >> 16
                            }
                        };
                        let mut temp = apply_weight(shaping_weight, self.dc.error[0]).wrapping_neg();
                        if flags & NEW_SHAPING != 0 && shaping_weight < 0 && temp != 0 {
                            if temp == self.dc.error[0] {
                                temp = if temp < 0 { temp + 1 } else { temp - 1 };
                            }
                            self.dc.error[0] = left.wrapping_neg();
                            left = left.wrapping_add(temp);
                        } else {
                            left = left.wrapping_add(temp);
                            self.dc.error[0] = left.wrapping_neg();
                        }

                        if shaping_idx.is_none() {
                            self.dc.shaping_acc[1] = self.dc.shaping_acc[1].wrapping_add(self.dc.shaping_delta[1]);
                            shaping_weight = self.dc.shaping_acc[1] >> 16;
                        }
                        let mut temp = apply_weight(shaping_weight, self.dc.error[1]).wrapping_neg();
                        if flags & NEW_SHAPING != 0 && shaping_weight < 0 && temp != 0 {
                            if temp == self.dc.error[1] {
                                temp = if temp < 0 { temp + 1 } else { temp - 1 };
                            }
                            self.dc.error[1] = right.wrapping_neg();
                            right = right.wrapping_add(temp);
                        } else {
                            right = right.wrapping_add(temp);
                            self.dc.error[1] = right.wrapping_neg();
                        }
                    }

                    if flags & JOINT_STEREO != 0 {
                        left = left.wrapping_sub(right);
                        right = right.wrapping_add(left >> 1);
                    }

                    let nt = self.num_terms;
                    for dpp in self.decorr_passes[..nt].iter_mut() {
                        if dpp.term > MAX_TERM {
                            if dpp.term & 1 != 0 {
                                dpp.samples_a[2] = dpp.samples_a[0].wrapping_mul(2).wrapping_sub(dpp.samples_a[1]);
                                dpp.samples_b[2] = dpp.samples_b[0].wrapping_mul(2).wrapping_sub(dpp.samples_b[1]);
                            } else {
                                dpp.samples_a[2] = (dpp.samples_a[0].wrapping_mul(3).wrapping_sub(dpp.samples_a[1])) >> 1;
                                dpp.samples_b[2] = (dpp.samples_b[0].wrapping_mul(3).wrapping_sub(dpp.samples_b[1])) >> 1;
                            }
                            dpp.aweight_a = apply_weight(dpp.weight_a, dpp.samples_a[2]);
                            dpp.aweight_b = apply_weight(dpp.weight_b, dpp.samples_b[2]);
                        } else if dpp.term > 0 {
                            dpp.aweight_a = apply_weight(dpp.weight_a, dpp.samples_a[m]);
                            dpp.aweight_b = apply_weight(dpp.weight_b, dpp.samples_b[m]);
                        } else {
                            if dpp.term == -1 {
                                dpp.samples_b[0] = left;
                            } else if dpp.term == -2 {
                                dpp.samples_a[0] = right;
                            }
                            dpp.aweight_a = apply_weight(dpp.weight_a, dpp.samples_a[0]);
                            dpp.aweight_b = apply_weight(dpp.weight_b, dpp.samples_b[0]);
                        }
                        left = left.wrapping_sub(dpp.aweight_a);
                        right = right.wrapping_sub(dpp.aweight_b);
                    }

                    max_magnitude |= (if left < 0 { !left } else { left }) as u32 | (if right < 0 { !right } else { right }) as u32;
                    left = send_word(&mut self.w, self.flags, &mut wv, wvc.as_mut(), left, 0);
                    right = send_word(&mut self.w, self.flags, &mut wv, wvc.as_mut(), right, 1);

                    for dpp in self.decorr_passes[..nt].iter_mut().rev() {
                        if dpp.term > MAX_TERM {
                            update_weight(&mut dpp.weight_a, dpp.delta, dpp.samples_a[2], left);
                            update_weight(&mut dpp.weight_b, dpp.delta, dpp.samples_b[2], right);
                            dpp.samples_a[1] = dpp.samples_a[0];
                            dpp.samples_b[1] = dpp.samples_b[0];
                            left = left.wrapping_add(dpp.aweight_a);
                            right = right.wrapping_add(dpp.aweight_b);
                            dpp.samples_a[0] = left;
                            dpp.samples_b[0] = right;
                        } else if dpp.term > 0 {
                            let k = (m + dpp.term as usize) & 7;
                            update_weight(&mut dpp.weight_a, dpp.delta, dpp.samples_a[m], left);
                            left = left.wrapping_add(dpp.aweight_a);
                            dpp.samples_a[k] = left;
                            update_weight(&mut dpp.weight_b, dpp.delta, dpp.samples_b[m], right);
                            right = right.wrapping_add(dpp.aweight_b);
                            dpp.samples_b[k] = right;
                        } else {
                            if dpp.term == -1 {
                                dpp.samples_b[0] = left.wrapping_add(dpp.aweight_a);
                                dpp.aweight_b = apply_weight(dpp.weight_b, dpp.samples_b[0]);
                            } else if dpp.term == -2 {
                                dpp.samples_a[0] = right.wrapping_add(dpp.aweight_b);
                                dpp.aweight_a = apply_weight(dpp.weight_a, dpp.samples_a[0]);
                            }
                            update_weight_clip(&mut dpp.weight_a, dpp.delta, dpp.samples_a[0], left);
                            update_weight_clip(&mut dpp.weight_b, dpp.delta, dpp.samples_b[0], right);
                            left = left.wrapping_add(dpp.aweight_a);
                            right = right.wrapping_add(dpp.aweight_b);
                            dpp.samples_b[0] = left;
                            dpp.samples_a[0] = right;
                        }
                    }

                    if flags & JOINT_STEREO != 0 {
                        right = right.wrapping_sub(left >> 1);
                        left = left.wrapping_add(right);
                    }

                    self.dc.error[0] = self.dc.error[0].wrapping_add(left);
                    self.dc.error[1] = self.dc.error[1].wrapping_add(right);
                    m = (m + 1) & 7;

                    crc = crc.wrapping_add(crc << 3).wrapping_add((left as u32) << 1).wrapping_add(left as u32).wrapping_add(right as u32);
                    if crc != crc2 {
                        lossy = true;
                    }

                    if ctx.config_flags & CONFIG_CALC_NOISE != 0 {
                        let dl = left as f64 - buffer[i * 2] as f64;
                        let dr = right as f64 - buffer[i * 2 + 1] as f64;
                        let mut noise = dl * dl;
                        noise += dr * dr;
                        noise /= 2.0;
                        noise_acc += noise;
                        self.dc.noise_ave = self.dc.noise_ave * 0.99 + noise * 0.01;
                        if self.dc.noise_ave > self.dc.noise_max {
                            self.dc.noise_max = self.dc.noise_ave;
                        }
                    }
                }
            }

            if m != 0 {
                for dpp in self.decorr_passes[..self.num_terms].iter_mut() {
                    if dpp.term > 0 && dpp.term <= MAX_TERM {
                        let ta = dpp.samples_a;
                        let tb = dpp.samples_b;
                        let mut mm = m;
                        for k in 0..8 {
                            dpp.samples_a[k] = ta[mm];
                            dpp.samples_b[k] = tb[mm];
                            mm = (mm + 1) & 7;
                        }
                    }
                }
            }

            if ctx.config_flags & CONFIG_CALC_NOISE != 0 {
                self.dc.noise_sum += noise_acc;
            }

            flush_word(&mut self.w, &mut wv);
            let data = wv.close();
            if !data.is_empty() {
                bb.add_bitstream(ID_WV_BITSTREAM, &data, None);
            }

            bb.write_header(ctx.stream_version, ctx.total_samples, self.block_index, self.block_samples, hdr_flags, crc);

            if let (Some(b2), Some(wc)) = (bb2.as_mut(), wvc) {
                let data = wc.close();
                if !data.is_empty() {
                    b2.add_bitstream(ID_WVC_BITSTREAM, &data, None);
                }
                b2.write_header(ctx.stream_version, ctx.total_samples, self.block_index, self.block_samples, hdr_flags, crc2);
            } else if lossy {
                self.lossy_blocks = true;
            }

            if repack_possible && self.num_terms > REPACK_SAFE_NUM_TERMS && (max_magnitude & repack_mask) != 0 {
                *self = saved_stream.clone();
                self.num_terms = REPACK_SAFE_NUM_TERMS;
                bb.buf.truncate(32);
                if let Some(sb) = &saved_buffer {
                    buffer.copy_from_slice(sb);
                }
                if flags & HYBRID_FLAG != 0 {
                    crc = 0xffff_ffff;
                    crc2 = 0xffff_ffff;
                }
                continue;
            }

            if self.num_terms != saved_stream.num_terms {
                for ti in self.num_terms..saved_stream.num_terms {
                    let d = &mut self.decorr_passes[ti];
                    d.weight_a = 0;
                    d.weight_b = 0;
                    d.samples_a = [0; 8];
                    d.samples_b = [0; 8];
                }
                self.num_terms = saved_stream.num_terms;
            }

            return (bb, bb2);
        }
    }
}

/// Number of terms a block is repacked with when its residuals got too large (pack.c).
const REPACK_SAFE_NUM_TERMS: usize = 5;

/// Port of pack.c: scan_redundancy() (used by the merge-blocks feature): a signature of
/// the redundant low bits of a block section; sections with different signatures are not
/// merged into one block.
fn scan_redundancy(values: &[i32]) -> i32 {
    let (mut ordata, mut xordata, mut anddata) = (0u32, 0u32, !0u32);
    let mut redundant_bits = 0i32;
    for &d in values {
        xordata |= (d ^ (d & 1).wrapping_neg()) as u32;
        anddata &= d as u32;
        ordata |= d as u32;
        if (ordata & 1) != 0 && (anddata & 1) == 0 && (xordata & 2) != 0 {
            return 0;
        }
    }
    if ordata == 0 || anddata == !0 || xordata == 0 {
        return 0;
    }
    if ordata & 1 == 0 {
        while ordata & 1 == 0 {
            redundant_bits += 1;
            ordata >>= 1;
        }
    } else if anddata & 1 != 0 {
        while anddata & 1 != 0 {
            redundant_bits = (redundant_bits + 1) | 0x40;
            anddata >>= 1;
        }
    } else if xordata & 2 == 0 {
        while xordata & 2 == 0 {
            redundant_bits = (redundant_bits + 1) | 0x80;
            redundant_bits += 1;
            xordata >>= 1;
        }
    }
    redundant_bits
}

/// Port of pack.c: scan_max_magnitude(): OR of all magnitudes (for the repack test).
fn scan_max_magnitude(values: &[i32]) -> u32 {
    let mut magnitude = 0u32;
    for &v in values {
        magnitude |= (if v < 0 { !v } else { v }) as u32;
    }
    magnitude
}
