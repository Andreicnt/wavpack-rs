// WavPack encoder front-end, ported to Rust from WavPack 5.8.1 (pack_utils.c).
// Copyright (c) 1998 - 2025 David Bryant. All Rights Reserved.
// Distributed under the BSD Software License (BSD-3-Clause); see
// the LICENSE file for the full license text.
// Rust port and further development: Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic). Licensed under the same BSD-3-Clause terms.

//! Configuration, channel-to-stream layout, block sizing and block output.
//!
//! `encode_full()` is the Rust equivalent of the libwavpack call sequence
//! `WavpackSetConfiguration64()` + `WavpackPackInit()` + `WavpackPackSamples()` (with all
//! samples) + `WavpackFlushSamples()` from `pack_utils.c`:
//!
//! 1. validate the configuration and compute the header flags (bytes stored, shift, sample
//!    rate index, hybrid / joint-stereo / cross-decorrelation flags);
//! 2. split the channels into *streams* of one or two channels: stereo pairs are formed from
//!    the channel mask (and channel identities) using libwavpack's `stereo_pairs` table, with
//!    `CONFIG_PAIR_UNDEF_CHANS` pairing unassigned channels; one `PackStream` per stream;
//! 3. choose the block size exactly as `WavpackPackInit()` does (about 0.25 s, or 0.5 s in
//!    high mode, halved for many channels, doubled for few; DSD has its own rule);
//! 4. emulate `WavpackPackSamples()`'s buffering: blocks of `block_samples` are packed when
//!    `max_samples = 1.5 * block_samples` frames have accumulated, and the final flush splits
//!    what is left into at most two blocks, so the block boundaries (and therefore the bytes)
//!    are the same as libwavpack's;
//! 5. append a metadata-only block for the wrapper trailer and MD5 sum, if any.
//!
//! Functions are annotated with the libwavpack function they port.

use crate::pack::{PackCtx, PackStream};
use crate::utils::*;
use crate::Error;

/// Compression mode (the `-f`, default, `-h`, `-hh` switches of the wavpack CLI).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Mode {
    /// `-f`: short term lists, fastest (`CONFIG_FAST_FLAG`).
    Fast,
    /// The default mode.
    #[default]
    Default,
    /// `-h`: longer term lists, larger blocks (`CONFIG_HIGH_FLAG`).
    High,
    /// `-hh`: the longest term lists (`CONFIG_VERY_HIGH_FLAG`).
    VeryHigh,
}

/// Hybrid (lossy) settings: set [`EncodeConfig::hybrid`] to enable hybrid mode.
///
/// The main stream is then lossy at roughly the given bitrate; with `create_wvc` a
/// correction stream is produced as well, and main + correction decode losslessly
/// (see [`crate::encode_full`] and [`crate::decode_hybrid`]). Start from
/// [`HybridConfig::new`]; fields may be added in minor versions (`#[non_exhaustive]`).
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct HybridConfig {
    /// bits per sample (e.g. 3.0) or kbps if `kbps` is set
    pub bitrate: f32,
    /// `bitrate` is in kilobits per second (total for all channels), not bits per sample.
    pub kbps: bool,
    /// produce a correction (.wvc) stream so that wv + wvc is lossless
    pub create_wvc: bool,
    /// "optimize wvc" (-cc)
    pub optimize_wvc: bool,
    /// Some(weight) = fixed noise shaping (-s), Some(0.0) = no shaping; None = default/dynamic
    pub shaping: Option<f32>,
    /// calculate noise statistics (CONFIG_CALC_NOISE)
    pub calc_noise: bool,
}

impl HybridConfig {
    /// Hybrid mode at `bitrate` bits per sample (e.g. `3.0`), with libwavpack's defaults for
    /// the rest: no correction stream, default (dynamic) noise shaping, no noise statistics.
    /// Set [`HybridConfig::kbps`] to give the rate in kilobits per second instead.
    ///
    /// ```
    /// let mut h = wavpack_rs::HybridConfig::new(3.0);
    /// h.create_wvc = true;
    /// assert!(!h.kbps && h.shaping.is_none());
    /// ```
    pub fn new(bitrate: f32) -> Self {
        HybridConfig { bitrate, kbps: false, create_wvc: false, optimize_wvc: false, shaping: None, calc_noise: false }
    }
}

/// Full encoder configuration (the relevant parts of WavpackConfig).
///
/// Start from [`EncodeConfig::new`] and set the fields that differ from libwavpack's
/// defaults; fields may be added in minor versions (`#[non_exhaustive]`).
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct EncodeConfig {
    /// Number of interleaved channels (1..=4096).
    pub channels: u32,
    /// Valid bits per sample (1..=`8 * bytes_per_sample`; 32 for float). Lower values make
    /// the encoder discard the low `8 * bytes_per_sample - bits_per_sample` bits of every
    /// sample, which must therefore be zero.
    pub bits_per_sample: u32,
    /// Container bytes per sample (1..=4; 4 for float).
    pub bytes_per_sample: u32,
    /// Samples are IEEE-754 single-precision bit patterns (`f32::to_bits() as i32`).
    pub float: bool,
    /// Sample rate in Hz (for DSD: bytes per second per channel).
    pub sample_rate: u32,
    /// Compression mode.
    pub mode: Mode,
    /// "extra" processing level 0 (off) ..= 6 (-x0 .. -x6)
    pub extra: u32,
    /// Microsoft WAVEFORMATEXTENSIBLE channel mask. None = 0x4 for mono, 0x3 for stereo,
    /// 0 (all channels "unassigned") for more channels.
    pub channel_mask: Option<u32>,
    /// Channel identities for channels not covered by the mask (WavPack 5 extension).
    pub channel_identities: Option<Vec<u8>>,
    /// Encode unassigned channels in stereo pairs (CONFIG_PAIR_UNDEF_CHANS).
    pub pair_undef_chans: bool,
    /// Custom samples per block (16..=131072), None = libwavpack default.
    pub block_samples: Option<u32>,
    /// Some(true) = force joint stereo, Some(false) = force L/R, None = automatic.
    pub joint_stereo: Option<bool>,
    /// CONFIG_OPTIMIZE_32BIT (better compression of 32-bit integer audio; needs decoder >= 5.0).
    pub optimize_32bit: bool,
    /// Write stream version 0x410 (default, like the wavpack CLI) or 0x407 (compatible mode).
    pub compatible_write: bool,
    /// Hybrid (lossy) mode settings; `None` = lossless.
    pub hybrid: Option<HybridConfig>,
    /// Optional MD5 checksum to store (computed by the caller).
    pub md5: Option<[u8; 16]>,
    /// Optional wrapper header / trailer (e.g. RIFF) to store verbatim.
    pub wrapper_header: Option<Vec<u8>>,
    /// Optional wrapper trailer (data that followed the audio in the source file), stored
    /// verbatim in a metadata-only block at the end of the stream.
    pub wrapper_trailer: Option<Vec<u8>>,
    /// qmode bits (low 8 bits are stored in the file)
    pub qmode: u32,
    /// float normalization exponent (127 = +/-1.0 full scale); only for float data.
    pub float_norm_exp: u32,
    /// Source file format (libwavpack `WP_FORMAT_*`: 0 = WAV/RF64/BW64, 1 = Wave64,
    /// 2 = CAF, 3 = DSDIFF, 4 = DSF, 5 = AIFF), as `WavpackSetFileInformation()` sets it.
    /// It is stored in the stream, and a non-zero value makes the wrapper header/trailer
    /// use the `ID_ALT_HEADER` / `ID_ALT_TRAILER` sub-blocks, exactly like libwavpack.
    pub file_format: u8,
    /// Source file extension without the dot (e.g. `"wav"`, `"w64"`, `"dsf"`), stored in
    /// an `ID_ALT_EXTENSION` sub-block like `WavpackSetFileInformation()` does (only if
    /// shorter than 8 bytes, as in libwavpack). `None` = not stored.
    pub file_extension: Option<String>,
    /// Application metadata: extra sub-blocks stored right after the wrapper header (in the
    /// first block, or in the metadata-only block that ends the header when the header is
    /// large), in the order given. Every WavPack decoder skips them: each id must be in
    /// `0x30..=0x3e`, i.e. have `ID_OPTIONAL_DATA` (`0x20`) set and lie outside the ids
    /// libwavpack 5.8.1 defines (`0x20..=0x2f`). Each entry is stored whole in one
    /// sub-block: if it does not fit in the block being filled (1,000,000 bytes of
    /// metadata, as for the wrapper), that block is written first; only an entry larger
    /// than 1,000,000 bytes is split (into consecutive sub-blocks with the same id).
    /// Empty by default (the stream is then exactly libwavpack's).
    ///
    /// ```
    /// use wavpack_rs::{EncodeConfig, Mode};
    ///
    /// let mut cfg = EncodeConfig::new(1, 16, 2, false, 44_100, Mode::Default);
    /// cfg.extra_metadata = vec![(0x3e, b"my application data".to_vec())];
    /// let wv = wavpack_rs::encode_with(&[1, 2, 3, 4], &cfg)?;
    /// assert!(wv.windows(19).any(|w| w == b"my application data"));
    /// assert_eq!(wavpack_rs::decode(&wv)?.0, [1, 2, 3, 4]);
    /// # Ok::<(), wavpack_rs::Error>(())
    /// ```
    pub extra_metadata: Vec<(u8, Vec<u8>)>,
    /// Reproduce libwavpack's portable C build instead of its x86-64 assembly build
    /// (default `false`: the x86-64 assembly).
    ///
    /// libwavpack has two versions of `log2buffer()`, which the filter search of the extra
    /// modes (and the first-block filter choice) uses to rank candidate filters: the x86-64
    /// assembly (`log2buffer_x64`, in every standard x86-64 build) checks the per-sample
    /// limit on every non-zero value, the portable C code (aarch64, Apple Silicon, other
    /// CPUs, or x86-64 with `--disable-asm`) only on values of 256 and above. For blocks
    /// whose samples have at most 4 significant bits the two can pick different (equally
    /// valid) filters, so the streams differ in those blocks; everywhere else they are the
    /// same. Both decode to the same samples, with any decoder.
    ///
    /// wavpack-rs produces the x86-64 assembly build's bytes on every CPU. Set this to get
    /// the portable build's bytes instead, for example to compare byte for byte with a
    /// libwavpack built without the assembly. It does not change the speed of the encoder.
    ///
    /// ```
    /// use wavpack_rs::{EncodeConfig, Mode};
    ///
    /// let mut cfg = EncodeConfig::new(1, 16, 2, false, 44_100, Mode::High);
    /// cfg.extra = 3;
    /// cfg.log2_portable = true;
    /// let quiet: Vec<i32> = (0..20_000).map(|i| [0, 1, -2, 3, -1, 2][i % 6]).collect();
    /// let wv = wavpack_rs::encode_with(&quiet, &cfg).unwrap();
    /// assert_eq!(wavpack_rs::decode(&wv).unwrap().0, quiet);
    /// ```
    pub log2_portable: bool,
    /// Store the wrapper header the way the `wavpack` program does: it gives the header to
    /// libwavpack before the configuration (`WavpackAddWrapper()` before
    /// `WavpackSetConfiguration64()`), so the metadata-only blocks completed while the
    /// header is added (one per 1,000,000 bytes of header) carry stream version 0x407 and
    /// an unknown length, as libwavpack writes them before it knows either. Default
    /// `false`: the library order (configuration first), whose blocks carry the stream's
    /// version and length. Only a header above 1,000,000 bytes is affected. Both decode
    /// the same; `wavpack_container::Layout::encode_config` sets this so that its streams
    /// are the CLI's byte for byte.
    ///
    /// ```
    /// use wavpack_rs::{EncodeConfig, Mode};
    ///
    /// let mut cfg = EncodeConfig::new(1, 16, 2, false, 44_100, Mode::Default);
    /// cfg.wrapper_header = Some(vec![0x55; 1_500_000]);
    /// cfg.wrapper_before_config = true;
    /// let wv = wavpack_rs::encode_with(&[1, 2, 3, 4], &cfg)?;
    /// assert_eq!(u16::from_le_bytes([wv[8], wv[9]]), 0x407); // the first block
    /// assert_eq!(wavpack_rs::decode(&wv)?.1.wrapper_header.len(), 1_500_000);
    /// # Ok::<(), wavpack_rs::Error>(())
    /// ```
    pub wrapper_before_config: bool,
}

impl EncodeConfig {
    /// A configuration with libwavpack's defaults for everything not given: no extra mode,
    /// default channel mask, default block size, automatic joint stereo, lossless,
    /// stream version 0x410, `float_norm_exp` 127 for float data.
    ///
    /// ```
    /// use wavpack_rs::{EncodeConfig, Mode};
    ///
    /// let cfg = EncodeConfig::new(2, 24, 3, false, 48_000, Mode::High);
    /// assert_eq!(cfg.effective_channel_mask(), 0x3);
    /// assert!(cfg.hybrid.is_none());
    /// ```
    pub fn new(channels: u32, bits_per_sample: u32, bytes_per_sample: u32, float: bool, sample_rate: u32, mode: Mode) -> Self {
        EncodeConfig {
            channels,
            bits_per_sample,
            bytes_per_sample,
            float,
            sample_rate,
            mode,
            extra: 0,
            channel_mask: None,
            channel_identities: None,
            pair_undef_chans: false,
            block_samples: None,
            joint_stereo: None,
            optimize_32bit: false,
            compatible_write: false,
            hybrid: None,
            md5: None,
            wrapper_header: None,
            wrapper_trailer: None,
            qmode: 0,
            float_norm_exp: if float { 127 } else { 0 },
            file_format: 0,
            file_extension: None,
            extra_metadata: Vec::new(),
            log2_portable: false,
            wrapper_before_config: false,
        }
    }

    /// The channel mask that will be stored: [`EncodeConfig::channel_mask`], or the default
    /// for the channel count when it is `None`.
    pub fn effective_channel_mask(&self) -> u32 {
        match self.channel_mask {
            Some(m) => m,
            None => match self.channels {
                1 => 0x4,
                2 => 0x3,
                _ => 0,
            },
        }
    }

    /// The libwavpack `config.flags` value equivalent to this configuration.
    pub fn config_flags(&self) -> u32 {
        let mut f = 0u32;
        match self.mode {
            Mode::Fast => f |= CONFIG_FAST_FLAG,
            Mode::Default => {}
            Mode::High => f |= CONFIG_HIGH_FLAG,
            Mode::VeryHigh => f |= CONFIG_HIGH_FLAG | CONFIG_VERY_HIGH_FLAG,
        }
        if self.extra > 0 {
            f |= CONFIG_EXTRA_MODE;
        }
        if self.pair_undef_chans {
            f |= CONFIG_PAIR_UNDEF_CHANS;
        }
        if self.optimize_32bit {
            f |= CONFIG_OPTIMIZE_32BIT;
        }
        if let Some(js) = self.joint_stereo {
            f |= CONFIG_JOINT_OVERRIDE;
            if js {
                f |= CONFIG_JOINT_STEREO;
            }
        }
        if self.md5.is_some() {
            f |= CONFIG_MD5_CHECKSUM;
        }
        if self.compatible_write {
            f |= CONFIG_COMPATIBLE_WRITE;
        }
        if let Some(h) = &self.hybrid {
            f |= CONFIG_HYBRID_FLAG;
            if h.kbps {
                f |= CONFIG_BITRATE_KBPS;
            }
            if h.create_wvc {
                f |= CONFIG_CREATE_WVC;
            }
            if h.optimize_wvc {
                f |= CONFIG_OPTIMIZE_WVC;
            }
            if let Some(s) = h.shaping {
                f |= CONFIG_SHAPE_OVERRIDE;
                if s != 0.0 {
                    f |= CONFIG_HYBRID_SHAPE;
                }
            }
            if h.calc_noise {
                f |= CONFIG_CALC_NOISE;
            }
        }
        f
    }
}

/// Channel-identity pairs that are coded as one stereo stream (`stereo_pairs[]` in
/// pack_utils.c): FL/FR, BL/BR, FLC/FRC, SL/SR, TFL/TFR, TBL/TBR and pairs of the
/// extended (WavPack 5) channel identities.
static STEREO_PAIRS: [(u32, u32); 18] = [
    (1, 2),
    (5, 6),
    (7, 8),
    (10, 11),
    (13, 15),
    (16, 18),
    (30, 31),
    (33, 34),
    (35, 36),
    (38, 39),
    (127, 128),
    (138, 140),
    (141, 142),
    (200, 201),
    (202, 203),
    (204, 205),
    (206, 207),
    (221, 222),
];

/// Output of a full encode: the .wv stream and (for hybrid with create_wvc) the .wvc stream.
///
/// Fields may be added in minor versions (`#[non_exhaustive]`).
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Encoded {
    /// The main (`.wv`) stream.
    pub wv: Vec<u8>,
    /// The correction (`.wvc`) stream, for hybrid mode with `create_wvc`.
    pub wvc: Option<Vec<u8>>,
}

/// [`encode_full`], main stream only.
pub fn encode(samples: &[i32], cfg: &EncodeConfig) -> Result<Vec<u8>, Error> {
    Ok(encode_full(samples, cfg)?.wv)
}

/// Port of pack_utils.c: WavpackSetConfiguration64() + WavpackPackInit() +
/// WavpackPackSamples() + WavpackFlushSamples() (see the module documentation).
pub fn encode_full(samples: &[i32], cfg: &EncodeConfig) -> Result<Encoded, Error> {
    let num_chans = cfg.channels as usize;
    if num_chans == 0 || num_chans > WAVPACK_MAX_CHANS {
        return Err(Error::InvalidConfig("invalid channel count"));
    }
    if samples.len() % num_chans != 0 {
        return Err(Error::InvalidConfig("sample count not a multiple of channels"));
    }
    // room for the PCM size plus block overhead: lossless output practically never exceeds
    // that, so the output is not reallocated (and copied) while it grows
    let mut out = Vec::with_capacity(samples.len() * cfg.bytes_per_sample as usize + 4096);
    let p = prepare(cfg, (samples.len() / num_chans) as i64, &mut out)?;

    // Each block is de-interleaved (with sign extension exactly like WavpackPackSamples)
    // straight from `samples` into one reusable buffer per stream.
    let n = samples.len() / num_chans;
    let Prepared { mut streams, mut ctx, layout, block_samples, max_samples, wvc_flag } = p;
    let src = Source { samples, num_chans, bytes_per_sample: cfg.bytes_per_sample, layout: &layout };
    let mut bufs: Vec<Vec<i32>> = vec![Vec::new(); layout.len()];
    let mut out_wvc: Option<Vec<u8>> = if wvc_flag { Some(Vec::new()) } else { None };

    // emulate WavpackPackSamples(all) + WavpackFlushSamples()
    let mut start = 0usize; // first sample not yet packed
    let mut acc: usize = 0; // accumulated, unpacked samples
    let mut fed = 0usize;
    let max_s = max_samples as usize;
    while fed < n {
        let to_copy = (max_s - acc).min(n - fed);
        fed += to_copy;
        acc += to_copy;
        if acc == max_s {
            let used = pack_streams(&mut streams, &mut ctx, &src, &mut bufs, start, block_samples as usize, &mut out, &mut out_wvc)?;
            start += used;
            acc -= used;
        }
    }
    while acc > 0 {
        let bs = if acc > block_samples as usize { acc / 2 } else { acc };
        let used = pack_streams(&mut streams, &mut ctx, &src, &mut bufs, start, bs, &mut out, &mut out_wvc)?;
        start += used;
        acc -= used;
    }

    finish_metadata(&mut ctx, cfg, &mut out);
    Ok(Encoded { wv: out, wvc: out_wvc })
}


/// Incremental encoder: samples in, stream bytes out, with bounded memory.
///
/// The output is byte-identical to [`crate::encode_with`] on the concatenation of all the
/// samples given to [`StreamEncoder::write`], whatever the sizes of the pieces (it is the
/// libwavpack call sequence `WavpackSetConfiguration64()`, `WavpackPackInit()`, repeated
/// `WavpackPackSamples()`, `WavpackFlushSamples()`). The total number of frames must be
/// known up front (it is stored in every block header); the wrapper trailer and the MD5
/// sum, if any, are taken from the configuration when [`StreamEncoder::finish`] is called.
///
/// Memory use is about 1.5 blocks of samples (a block is 0.25 s to 1 s of audio) plus the
/// wrapper header and trailer. Correction (`.wvc`) streams are not supported here.
///
/// ```
/// use wavpack_rs::{EncodeConfig, Mode, StreamEncoder};
///
/// let pcm: Vec<i32> = (0..96_000).map(|i| ((i as f64 * 0.01).sin() * 9_000.0) as i32).collect();
/// let cfg = EncodeConfig::new(2, 16, 2, false, 48_000, Mode::Default);
///
/// let mut enc = StreamEncoder::new(&cfg, pcm.len() as u64 / 2)?;
/// let mut wv = Vec::new();
/// for piece in pcm.chunks(10_000) {        // any piece size, a whole number of frames
///     enc.write(piece, &mut wv)?;
/// }
/// enc.finish(&mut wv)?;
/// assert_eq!(wv, wavpack_rs::encode_with(&pcm, &cfg)?);
/// # Ok::<(), wavpack_rs::Error>(())
/// ```
pub struct StreamEncoder {
    cfg: EncodeConfig,
    streams: Vec<PackStream>,
    ctx: PackCtx,
    layout: Vec<(usize, usize)>,
    bufs: Vec<Vec<i32>>,
    block_samples: usize,
    max_samples: usize,
    /// interleaved frames accumulated but not packed yet (`wpc->acc_samples`)
    pending: Vec<i32>,
    /// metadata blocks written by the set-up, not handed out yet
    head: Vec<u8>,
    total_frames: u64,
    fed_frames: u64,
}

impl std::fmt::Debug for StreamEncoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StreamEncoder")
            .field("channels", &self.cfg.channels)
            .field("total_frames", &self.total_frames)
            .field("frames_written", &self.fed_frames)
            .finish_non_exhaustive()
    }
}

impl StreamEncoder {
    /// Set up an encoder for `total_frames` frames (samples per channel).
    ///
    /// # Errors
    ///
    /// [`Error::InvalidConfig`] as [`crate::encode_with`], and for a configuration that asks
    /// for a correction stream.
    pub fn new(cfg: &EncodeConfig, total_frames: u64) -> Result<StreamEncoder, Error> {
        if cfg.hybrid.as_ref().is_some_and(|h| h.create_wvc) {
            return Err(Error::InvalidConfig("StreamEncoder does not produce correction streams"));
        }
        if total_frames > i64::MAX as u64 {
            return Err(Error::InvalidConfig("too many samples"));
        }
        let mut head = Vec::new();
        let p = prepare(cfg, total_frames as i64, &mut head)?;
        let nbufs = p.layout.len();
        Ok(StreamEncoder {
            cfg: cfg.clone(),
            streams: p.streams,
            ctx: p.ctx,
            layout: p.layout,
            bufs: vec![Vec::new(); nbufs],
            block_samples: p.block_samples as usize,
            max_samples: p.max_samples as usize,
            pending: Vec::new(),
            head,
            total_frames,
            fed_frames: 0,
        })
    }

    /// Set the MD5 sum stored at the end of the stream (by [`StreamEncoder::finish`]),
    /// replacing [`EncodeConfig::md5`]. This is libwavpack's `WavpackStoreMD5Sum()`: the sum
    /// of the audio is usually known only after the last sample, while the configuration
    /// must say from the start that one will be stored (`CONFIG_MD5_CHECKSUM` is recorded
    /// in the first block). So the encoder must have been created with `md5: Some(..)` (any
    /// value, e.g. zeros); the bytes are then the same as if the final sum had been given
    /// up front.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidConfig`] if the configuration had no MD5 sum.
    ///
    /// ```
    /// use wavpack_rs::{EncodeConfig, Mode, StreamEncoder};
    ///
    /// let pcm: Vec<i32> = (0..2000).map(|i| (i % 50) * 100).collect();
    /// let mut cfg = EncodeConfig::new(1, 16, 2, false, 44_100, Mode::Default);
    /// cfg.md5 = Some([0; 16]);
    /// let mut enc = StreamEncoder::new(&cfg, 2000)?;
    /// let mut wv = Vec::new();
    /// enc.write(&pcm, &mut wv)?;
    /// enc.set_md5([7; 16])?;
    /// enc.finish(&mut wv)?;
    /// cfg.md5 = Some([7; 16]);
    /// assert_eq!(wv, wavpack_rs::encode_with(&pcm, &cfg)?);
    /// # Ok::<(), wavpack_rs::Error>(())
    /// ```
    pub fn set_md5(&mut self, md5: [u8; 16]) -> Result<(), Error> {
        match self.cfg.md5.as_mut() {
            Some(m) => {
                *m = md5;
                Ok(())
            }
            None => Err(Error::InvalidConfig("set_md5 needs an encoder configured with an MD5 sum")),
        }
    }

    /// Frames given to [`StreamEncoder::write`] so far.
    pub fn frames_written(&self) -> u64 {
        self.fed_frames
    }

    fn pack(&mut self, block_samples: usize, out: &mut Vec<u8>) -> Result<usize, Error> {
        let nch = self.cfg.channels as usize;
        let src = Source { samples: &self.pending, num_chans: nch, bytes_per_sample: self.cfg.bytes_per_sample, layout: &self.layout };
        let mut none = None;
        let used = pack_streams(&mut self.streams, &mut self.ctx, &src, &mut self.bufs, 0, block_samples, out, &mut none)?;
        self.pending.drain(..used * nch);
        Ok(used)
    }

    /// Encode more interleaved samples (a whole number of frames; same conventions as
    /// [`crate::encode_with`]), appending the finished blocks to `out`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidConfig`] if `samples` is not a whole number of frames or goes beyond
    /// the announced total.
    pub fn write(&mut self, samples: &[i32], out: &mut Vec<u8>) -> Result<(), Error> {
        let nch = self.cfg.channels as usize;
        if samples.len() % nch != 0 {
            return Err(Error::InvalidConfig("sample count not a multiple of channels"));
        }
        let frames = (samples.len() / nch) as u64;
        if self.fed_frames + frames > self.total_frames {
            return Err(Error::InvalidConfig("more samples than announced"));
        }
        out.append(&mut self.head);
        // WavpackPackSamples(): accumulate up to max_samples, then pack one block
        let mut rest = samples;
        while !rest.is_empty() {
            let acc = self.pending.len() / nch;
            let take = (self.max_samples - acc).min(rest.len() / nch);
            self.pending.extend_from_slice(&rest[..take * nch]);
            rest = &rest[take * nch..];
            if self.pending.len() / nch == self.max_samples {
                self.pack(self.block_samples, out)?;
            }
        }
        self.fed_frames += frames;
        Ok(())
    }

    /// Flush the remaining samples and write the trailing metadata (wrapper trailer and
    /// MD5 sum from the configuration), appending to `out`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidConfig`] if fewer frames than announced were written.
    pub fn finish(mut self, out: &mut Vec<u8>) -> Result<(), Error> {
        if self.fed_frames != self.total_frames {
            return Err(Error::InvalidConfig("fewer samples than announced"));
        }
        out.append(&mut self.head);
        let nch = self.cfg.channels as usize;
        // WavpackFlushSamples(): what is left goes out in at most two blocks
        loop {
            let acc = self.pending.len() / nch;
            if acc == 0 {
                break;
            }
            let bs = if acc > self.block_samples { acc / 2 } else { acc };
            self.pack(bs, out)?;
        }
        finish_metadata(&mut self.ctx, &self.cfg, out);
        Ok(())
    }
}

/// Everything `WavpackSetConfiguration64()` + `WavpackPackInit()` set up: the streams, the
/// packing context, the channel layout and the block sizes.
struct Prepared {
    streams: Vec<PackStream>,
    ctx: PackCtx,
    /// (first channel, channel count) of every stream
    layout: Vec<(usize, usize)>,
    block_samples: u32,
    max_samples: u32,
    wvc_flag: bool,
}

/// Port of pack_utils.c: WavpackSetConfiguration64() + WavpackSetFileInformation() +
/// WavpackAddWrapper() (header) + WavpackPackInit(). Metadata blocks that libwavpack writes
/// before the first audio block (a large wrapper header) are appended to `out`.
fn prepare(cfg: &EncodeConfig, total_samples: i64, out: &mut Vec<u8>) -> Result<Prepared, Error> {
    let num_chans = cfg.channels as usize;
    if cfg.sample_rate == 0 || cfg.sample_rate > 0x7fff_ffff {
        return Err(Error::InvalidConfig("sample rate"));
    }
    if num_chans == 0 || num_chans > WAVPACK_MAX_CHANS {
        return Err(Error::InvalidConfig("invalid channel count"));
    }
    if total_samples <= 0 {
        return Err(Error::InvalidConfig("no samples"));
    }
    if cfg.extra_metadata.iter().any(|(id, _)| !(0x30..=0x3e).contains(id)) {
        return Err(Error::InvalidConfig("extra metadata ids must be in 0x30..=0x3e"));
    }
    if total_samples > (1i64 << 40) - 257 {
        return Err(Error::InvalidConfig("too many samples"));
    }
    if let Some(bs) = cfg.block_samples {
        if !(16..=131072).contains(&bs) {
            return Err(Error::InvalidConfig("invalid custom block samples"));
        }
    }
    if cfg.extra > 6 {
        return Err(Error::InvalidConfig("extra mode must be 0..=6"));
    }

    let mut config_flags = cfg.config_flags();
    let stream_version = if cfg.compatible_write { CUR_STREAM_VERS } else { MAX_STREAM_VERS };

    let is_dsd = cfg.qmode & QMODE_DSD_AUDIO != 0 && cfg.bytes_per_sample == 1 && cfg.bits_per_sample == 8;
    let mut sample_rate = cfg.sample_rate;
    let mut dsd_multiplier = 0u32;
    let mut flags: u32;
    if is_dsd {
        dsd_multiplier = 1;
        flags = DSD_FLAG;
        for i in (0..15).rev() {
            if sample_rate % SAMPLE_RATES[i] == 0 {
                let divisor = sample_rate / SAMPLE_RATES[i];
                if divisor != 0 && divisor & (divisor - 1) == 0 {
                    sample_rate /= divisor;
                    dsd_multiplier = divisor;
                    break;
                }
            }
        }
        if config_flags & CONFIG_HYBRID_FLAG != 0 {
            return Err(Error::InvalidConfig("hybrid mode not available for DSD"));
        }
        config_flags &= CONFIG_HIGH_FLAG | CONFIG_MD5_CHECKSUM | CONFIG_PAIR_UNDEF_CHANS;
    } else {
        flags = cfg.bytes_per_sample.wrapping_sub(1);
        if cfg.mode == Mode::VeryHigh {
            config_flags |= CONFIG_HIGH_FLAG;
        }
    }

    let srate_idx = SAMPLE_RATES.iter().position(|&r| r == sample_rate).unwrap_or(15) as u32;
    flags |= srate_idx << SRATE_LSB;

    let mut float_norm_exp = 0;
    if is_dsd {
        // none of the PCM options apply
    } else if cfg.float {
        if cfg.bytes_per_sample != 4 || cfg.bits_per_sample != 32 {
            return Err(Error::InvalidConfig("incorrect bits/bytes configuration for float data"));
        }
        float_norm_exp = if cfg.float_norm_exp == 0 { 127 } else { cfg.float_norm_exp };
        config_flags |= CONFIG_FLOAT_DATA;
        flags |= FLOAT_DATA;
    } else {
        if !(1..=4).contains(&cfg.bytes_per_sample) {
            return Err(Error::InvalidConfig("invalid bytes per sample"));
        }
        if cfg.bits_per_sample < 1 || cfg.bits_per_sample > cfg.bytes_per_sample * 8 {
            return Err(Error::InvalidConfig("invalid bits per sample"));
        }
        flags |= ((cfg.bytes_per_sample * 8) - cfg.bits_per_sample) << SHIFT_LSB;
    }

    let mut bps: u32 = 0;
    let mut shaping_weight = 0.0f64;
    let mut wvc_flag = false;

    if is_dsd {
        // no hybrid / stereo options for DSD
    } else if let Some(h) = &cfg.hybrid {
        flags |= HYBRID_FLAG | HYBRID_BITRATE | HYBRID_BALANCE;
        if config_flags & (CONFIG_CROSS_DECORR | CONFIG_OPTIMIZE_WVC) != 0 {
            flags |= CROSS_DECORR;
        }
        if h.kbps {
            bps = (h.bitrate as f64 * 256000.0 / cfg.sample_rate as f64 / cfg.channels as f64 + 0.5).floor() as u32;
            if bps > (64 << 8) {
                bps = 64 << 8;
            }
        } else {
            bps = (h.bitrate as f64 * 256.0 + 0.5).floor() as u32;
        }
        if config_flags & CONFIG_SHAPE_OVERRIDE != 0 {
            let sw = h.shaping.unwrap_or(0.0);
            if config_flags & CONFIG_HYBRID_SHAPE != 0 && sw != 0.0 {
                shaping_weight = sw as f64;
                flags |= HYBRID_SHAPE | NEW_SHAPING;
            } else {
                shaping_weight = 0.0;
            }
        } else {
            config_flags |= 0x4000; // "FIXME: just make identical files"
            if config_flags & CONFIG_DYNAMIC_SHAPING == 0 {
                if config_flags & CONFIG_OPTIMIZE_WVC != 0 {
                    shaping_weight = -0.5;
                } else if cfg.sample_rate >= 88200 && bps >= 1152 {
                    shaping_weight = 1.0;
                } else {
                    config_flags |= CONFIG_DYNAMIC_SHAPING;
                }
            }
            flags |= HYBRID_SHAPE | NEW_SHAPING;
        }
        if h.create_wvc {
            wvc_flag = true;
        }
    } else {
        flags |= CROSS_DECORR;
    }

    if !is_dsd && (config_flags & CONFIG_JOINT_OVERRIDE == 0 || config_flags & CONFIG_JOINT_STEREO != 0) {
        flags |= JOINT_STEREO;
    }

    // channel identities
    let mut chan_mask = cfg.effective_channel_mask();
    let channel_mask_cfg = chan_mask;
    let mut chan_ids: Vec<u8> = Vec::new();
    let mut channel_identities: Option<Vec<u8>> = None;
    if let Some(ids) = &cfg.channel_identities {
        let ids: Vec<u8> = ids.iter().copied().take_while(|&c| c != 0).collect();
        if ids.len() > num_chans {
            return Err(Error::InvalidConfig("chan_ids longer than num channels"));
        }
        let mut lastchan = 0u32;
        let mut mask_copy = chan_mask;
        let mut p = 0;
        while p < ids.len() {
            let c = ids[p] as u32;
            if c <= 32 && c > lastchan && mask_copy & (1u32 << (c - 1)) != 0 {
                mask_copy &= !(1u32 << (c - 1));
                lastchan = c;
                p += 1;
            } else {
                break;
            }
        }
        chan_ids = ids[p..].to_vec();
        if chan_ids.iter().any(|&c| c != 0xff) {
            channel_identities = Some(ids[p..].to_vec());
        }
    }

    // build the streams
    let mut streams: Vec<PackStream> = Vec::new();
    let mut remaining = num_chans;
    let mut cid = 0usize; // index into chan_ids
    let mut stream_index = 0usize;
    let mut stream_chans: Vec<usize> = Vec::new();
    while remaining > 0 {
        let mut left: u32 = 0;
        let mut right: u32 = 0;
        let mut chans = 1;

        if chan_mask != 0 {
            for pos in 0..32 {
                if chan_mask & (1u32 << pos) != 0 {
                    if left != 0 {
                        right = pos + 1;
                        break;
                    } else {
                        chan_mask &= !(1u32 << pos);
                        left = pos + 1;
                    }
                }
            }
        }

        while right == 0 && cid < chan_ids.len() {
            if left != 0 {
                right = chan_ids[cid] as u32;
            } else {
                left = chan_ids[cid] as u32;
                cid += 1;
            }
        }

        if left == 0 {
            left = 0xff;
            right = 0xff;
        } else if right == 0 {
            right = 0xff;
        }

        if remaining >= 2 {
            if config_flags & CONFIG_PAIR_UNDEF_CHANS != 0 && left == 0xff && right == 0xff {
                chans = 2;
            } else {
                for &(a, b) in STEREO_PAIRS.iter() {
                    if (left == a && right == b) || (left == b && right == a) {
                        if right <= 32 && chan_mask & (1u32 << (right - 1)) != 0 {
                            chan_mask &= !(1u32 << (right - 1));
                        } else if cid < chan_ids.len() && chan_ids[cid] as u32 == right {
                            cid += 1;
                        }
                        chans = 2;
                        break;
                    }
                }
            }
        }

        remaining -= chans;
        if remaining > 0 && stream_index == NEW_MAX_STREAMS - 1 {
            return Err(Error::InvalidConfig("too many channels"));
        }

        let mut sflags = flags;
        if stream_index == 0 {
            sflags |= INITIAL_BLOCK;
        }
        if remaining == 0 {
            sflags |= FINAL_BLOCK;
        }
        if chans == 1 {
            sflags &= !(JOINT_STEREO | CROSS_DECORR | HYBRID_BALANCE);
            sflags |= MONO_FLAG;
        }
        streams.push(PackStream::new(sflags, stream_index, bps));
        stream_chans.push(chans);
        stream_index += 1;
    }

    let xmode = if cfg.extra > 0 && !is_dsd { cfg.extra } else { 0 };

    // block size (WavpackPackInit)
    let mut block_samples: u32;
    if is_dsd {
        block_samples = if sample_rate % 7 != 0 { 48000 } else { 44100 };
        if config_flags & CONFIG_HIGH_FLAG != 0 {
            block_samples /= 2;
        }
        if num_chans == 1 {
            block_samples *= 2;
        }
        while block_samples > 12000 && block_samples as i64 * num_chans as i64 > 300000 {
            block_samples /= 2;
        }
    } else {
        let mut divisor = if config_flags & CONFIG_HIGH_FLAG != 0 { 2 } else { 4 };
        while sample_rate % divisor != 0 {
            divisor -= 1;
        }
        block_samples = sample_rate / divisor;
        while block_samples > 12000 && block_samples as i64 * num_chans as i64 > 75000 {
            block_samples /= 2;
        }
        while (block_samples as i64) * (num_chans as i64) < 20000 {
            block_samples *= 2;
        }
    }
    let mut block_boundary = 0;
    if let Some(cbs) = cfg.block_samples {
        if config_flags & CONFIG_MERGE_BLOCKS != 0 && block_samples > cbs {
            block_boundary = cbs;
            block_samples /= cbs;
            block_samples *= cbs;
        } else {
            block_samples = cbs;
        }
    }
    let max_samples = block_samples + (block_samples >> 1);

    let mut ctx = PackCtx {
        config_flags,
        xmode,
        float_norm_exp,
        wvc_flag,
        num_streams: streams.len(),
        num_channels: cfg.channels,
        channel_mask: channel_mask_cfg,
        sample_rate,
        stream_version,
        total_samples,
        channel_identities,
        file_format: cfg.file_format,
        qmode: cfg.qmode,
        channel_layout: 0,
        channel_reordering: None,
        block_samples_cfg: cfg.block_samples.unwrap_or(0),
        block_boundary,
        max_samples,
        shaping_weight,
        pending_metadata: Vec::new(),
        dsd_multiplier,
        ave_block_samples: block_samples,
        log2_portable: cfg.log2_portable,
        search: Default::default(),
    };

    // WavpackSetFileInformation() and WavpackAddWrapper() (header) come before
    // WavpackPackInit(); a large header is written out in metadata-only blocks
    if let Some(ext) = &cfg.file_extension {
        if ext.len() < 8 {
            add_to_metadata(&mut ctx, ID_ALT_EXTENSION, ext.as_bytes(), out);
        }
    }
    if let Some(h) = &cfg.wrapper_header {
        let id = if cfg.file_format != 0 { ID_ALT_HEADER } else { ID_RIFF_HEADER };
        if cfg.wrapper_before_config {
            // what WavpackOpenFileOutput() leaves until WavpackSetConfiguration64()
            let known = (ctx.stream_version, ctx.total_samples);
            (ctx.stream_version, ctx.total_samples) = (CUR_STREAM_VERS, -1);
            add_to_metadata(&mut ctx, id, h, out);
            (ctx.stream_version, ctx.total_samples) = known;
        } else {
            add_to_metadata(&mut ctx, id, h, out);
        }
    }
    for (id, data) in &cfg.extra_metadata {
        // keep each entry in one sub-block: if it does not fit in the block being filled,
        // write that block first (an entry is split only if it alone exceeds the block)
        if pending_bytes(&ctx) + data.len() > MAX_METABYTES {
            write_pending_block(&mut ctx, out);
        }
        add_to_metadata(&mut ctx, *id, data, out);
    }

    // WavpackPackInit(): "16384 bytes still leaves plenty of room for audio in this block
    // (otherwise write a special one)"
    if pending_bytes(&ctx) > 16384 {
        write_pending_block(&mut ctx, out);
    }

    for s in streams.iter_mut() {
        if !is_dsd {
            s.pack_init(&ctx);
        }
    }

    let mut layout: Vec<(usize, usize)> = Vec::with_capacity(stream_chans.len());
    let mut ch = 0usize;
    for &sc in stream_chans.iter() {
        layout.push((ch, sc));
        ch += sc;
    }
    Ok(Prepared { streams, ctx, layout, block_samples, max_samples, wvc_flag })
}

/// Metadata bytes per metadata-only block (`MAX_METABYTES` in pack_utils.c).
const MAX_METABYTES: usize = 1_000_000;

/// Bytes of metadata waiting to be written (`wpc->metabytes`).
fn pending_bytes(ctx: &PackCtx) -> usize {
    ctx.pending_metadata.iter().map(|(_, d)| d.len()).sum()
}

/// Port of pack_utils.c: write_metadata_block() for the pending metadata (if any).
fn write_pending_block(ctx: &mut PackCtx, out: &mut Vec<u8>) {
    if !ctx.pending_metadata.is_empty() {
        let meta = std::mem::take(&mut ctx.pending_metadata);
        out.extend_from_slice(&write_metadata_block(&meta, ctx.stream_version, ctx.total_samples));
    }
}

/// Port of pack_utils.c: add_to_metadata(): append `data` to the pending metadata, merging
/// it into the last item if that has the same id, and write a metadata-only block whenever
/// 1,000,000 bytes are pending, so that a wrapper of any size is split exactly as
/// libwavpack splits it.
fn add_to_metadata(ctx: &mut PackCtx, id: u8, data: &[u8], out: &mut Vec<u8>) {
    let mut src = data;
    while !src.is_empty() {
        if ctx.pending_metadata.last().is_some_and(|(last, _)| *last == id) {
            let metabytes = pending_bytes(ctx);
            let bc = src.len().min(MAX_METABYTES - metabytes);
            if let Some((_, d)) = ctx.pending_metadata.last_mut() {
                d.extend_from_slice(&src[..bc]);
            }
            src = &src[bc..];
            if metabytes + bc >= MAX_METABYTES {
                write_pending_block(ctx, out);
            }
        }
        if !src.is_empty() {
            ctx.pending_metadata.push((id, Vec::new()));
        }
    }
}

/// The end of the encoder: what follows the last WavpackFlushSamples() of the audio. The
/// wrapper trailer (WavpackAddWrapper() after the audio) and the MD5 sum
/// (WavpackStoreMD5Sum()) are added as metadata and flushed in metadata-only block(s).
fn finish_metadata(ctx: &mut PackCtx, cfg: &EncodeConfig, out: &mut Vec<u8>) {
    write_pending_block(ctx, out);
    if let Some(t) = &cfg.wrapper_trailer {
        let id = if cfg.file_format != 0 { ID_ALT_TRAILER } else { ID_RIFF_TRAILER };
        add_to_metadata(ctx, id, t, out);
    }
    if let Some(md5) = &cfg.md5 {
        add_to_metadata(ctx, if cfg.qmode & 0xff != 0 { ID_ALT_MD5_CHECKSUM } else { ID_MD5_CHECKSUM }, md5, out);
    }
    write_pending_block(ctx, out);
}

/// Interleaved input and its channel-to-stream layout.
struct Source<'a> {
    samples: &'a [i32],
    num_chans: usize,
    bytes_per_sample: u32,
    /// (first channel, channel count) of every stream
    layout: &'a [(usize, usize)],
}

/// Sign extension of a `B`-byte sample, as WavpackPackSamples does it.
#[inline(always)]
fn sign_extend<const B: u32>(s: i32) -> i32 {
    match B {
        1 => s as i8 as i32,
        2 => s as i16 as i32,
        3 => ((s as u32) << 8) as i32 >> 8,
        _ => s,
    }
}

impl Source<'_> {
    /// De-interleave frames `start..start + n` of every stream into `bufs` (stream order).
    fn deinterleave(&self, start: usize, n: usize, bufs: &mut [Vec<i32>]) {
        match self.bytes_per_sample {
            1 => self.deinterleave_as::<1>(start, n, bufs),
            2 => self.deinterleave_as::<2>(start, n, bufs),
            3 => self.deinterleave_as::<3>(start, n, bufs),
            _ => self.deinterleave_as::<4>(start, n, bufs),
        }
    }

    fn deinterleave_as<const B: u32>(&self, start: usize, n: usize, bufs: &mut [Vec<i32>]) {
        let nc = self.num_chans;
        let src = &self.samples[start * nc..(start + n) * nc];
        for (b, &(_, sc)) in bufs.iter_mut().zip(self.layout) {
            b.clear();
            b.resize(n * sc, 0);
        }
        if let [buf] = bufs {
            // one stream holds every channel: a straight copy
            for (d, &s) in buf.iter_mut().zip(src) {
                *d = sign_extend::<B>(s);
            }
            return;
        }
        // Many streams: transpose in tiles of frames, so the (strided) reads of a tile stay
        // in L1 while every stream's buffer is written sequentially.
        const TILE: usize = 32;
        let mut f0 = 0;
        while f0 < n {
            let f1 = (f0 + TILE).min(n);
            let tile = &src[f0 * nc..f1 * nc];
            for (b, &(first, sc)) in bufs.iter_mut().zip(self.layout) {
                let dst = &mut b[f0 * sc..f1 * sc];
                if sc == 1 {
                    for (d, frame) in dst.iter_mut().zip(tile.chunks_exact(nc)) {
                        *d = sign_extend::<B>(frame[first]);
                    }
                } else {
                    for (d, frame) in dst.chunks_exact_mut(sc).zip(tile.chunks_exact(nc)) {
                        for (x, &s) in d.iter_mut().zip(&frame[first..first + sc]) {
                            *x = sign_extend::<B>(s);
                        }
                    }
                }
            }
            f0 = f1;
        }
    }
}

/// Port of pack_utils.c: pack_streams(): pack `block_samples` samples of every stream
/// starting at `start`. Returns the number of samples actually packed (the first stream
/// may shorten the block in hybrid mode with dynamic noise shaping, or at a
/// `block_boundary`).
#[allow(clippy::too_many_arguments)]
fn pack_streams(
    streams: &mut [PackStream],
    ctx: &mut PackCtx,
    src: &Source,
    bufs: &mut [Vec<i32>],
    start: usize,
    block_samples: usize,
    out: &mut Vec<u8>,
    out_wvc: &mut Option<Vec<u8>>,
) -> Result<usize, Error> {
    let mut block_samples = block_samples;
    src.deinterleave(start, block_samples, bufs);

    for (si, ps) in streams.iter_mut().enumerate() {
        let sc = src.layout[si].1;
        let mut flags = ps.flags;
        flags &= !MAG_MASK;
        flags += (1u32 << MAG_LSB) * ((flags & BYTES_STORED) * 8 + 7);
        ps.block_index = ps.sample_index;
        ps.block_samples = block_samples as u32;
        ps.flags = flags;

        // (the first stream may shorten the block; the others then use a prefix)
        let buffer = &mut bufs[si][..block_samples * sc];
        let (mut bb, bb2) = if ps.flags & DSD_FLAG != 0 {
            (ps.pack_dsd_block(ctx, buffer), None)
        } else {
            ps.pack_block(ctx, buffer)
        };

        if ps.block_samples as usize != block_samples {
            block_samples = ps.block_samples as usize;
        }

        if ps.decorr_passes[0].term != 0 {
            ps.delta_decay = ((ps.delta_decay as f64 * 2.0 + ps.decorr_passes[0].delta as f64) / 3.0) as f32;
        }

        bb.add_checksum(if ps.flags & HYBRID_FLAG != 0 { 2 } else { 4 });
        out.extend_from_slice(&bb.buf);
        if let Some(mut b2) = bb2 {
            b2.add_checksum(2);
            if let Some(w) = out_wvc.as_mut() {
                w.extend_from_slice(&b2.buf);
            }
        }
        ps.sample_index += ps.block_samples as i64;
    }

    ctx.ave_block_samples = (ctx.ave_block_samples.wrapping_mul(7) + block_samples as u32 + 4) >> 3;
    Ok(block_samples)
}

/// Port of pack_utils.c: write_metadata_block(): a block with no audio holding only
/// metadata (block_samples = 0, flags = 0).
fn write_metadata_block(meta: &[(u8, Vec<u8>)], version: u16, total_samples: i64) -> Vec<u8> {
    let mut bb = crate::pack::BlockBuf { buf: vec![0u8; 32] };
    for (id, data) in meta {
        // write_metadata() uses ID_LARGE only when needed, exactly like copy_metadata()
        bb.add_meta(*id, data);
    }
    bb.write_header(version, total_samples, 0, 0, 0, 0);
    bb.add_checksum(4);
    bb.buf
}
