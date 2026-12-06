// wavpack-rs: a pure-Rust port of the WavPack lossless audio codec (WavPack 5.8.1).
// Copyright (c) 1998 - 2025 David Bryant. All Rights Reserved.
// Distributed under the BSD Software License (BSD-3-Clause); see
// the LICENSE file for the full license text.
// Rust port and further development: Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic). Licensed under the same BSD-3-Clause terms.

//! In-memory WavPack encoder/decoder, bitstream-compatible with libwavpack 5.8.1.
//!
//! `wavpack-rs` is a port of David Bryant's [WavPack](https://www.wavpack.com) codec to safe
//! Rust (the only `unsafe` code is in the optional SIMD kernels). It encodes and decodes
//! complete WavPack streams held in memory:
//!
//! * lossless integer PCM (1..=32 bits, 1..=4 bytes per sample) and 32-bit float PCM,
//!   1..=4096 channels, any sample rate;
//! * every compression mode: fast, default, high, very high, plus the "extra" filter search
//!   levels `-x1` ..= `-x6`;
//! * DSD (1-bit) audio in both the fast and the high mode;
//! * hybrid (lossy) mode, optionally with a correction (`.wvc`) stream that restores the
//!   original losslessly.
//!
//! The encoder output is **byte-identical** to libwavpack 5.8.1 (as built for x86-64, or
//! as built from its portable C code with [`EncodeConfig::log2_portable`]) for the same
//! samples and settings, and the decoder returns exactly what libwavpack returns.
//! Both are checked by a differential test suite that links the C library as an oracle
//! (the `wavpack-oracle` crate in the source repository); see the README.
//!
//! # Example
//!
//! ```
//! use wavpack_rs::{decode, encode, Mode};
//!
//! // one second of interleaved 16-bit stereo
//! let pcm: Vec<i32> = (0..48_000)
//!     .flat_map(|i| {
//!         let s = ((i as f64 * 0.05).sin() * 20_000.0) as i32;
//!         [s, s / 2]
//!     })
//!     .collect();
//!
//! let wv = encode(&pcm, 2, 16, 2, false, 48_000, Mode::Default)?;
//! assert!(wv.len() < pcm.len() * 2);
//!
//! let (decoded, info) = decode(&wv)?;
//! assert_eq!(decoded, pcm);
//! assert_eq!((info.channels, info.sample_rate, info.total_samples), (2, 48_000, Some(48_000)));
//! # Ok::<(), wavpack_rs::Error>(())
//! ```
//!
//! # Sample conventions
//!
//! Samples follow libwavpack's `int32_t` interface:
//! * integer PCM is passed sign-extended in an `i32`, in the range of its
//!   `bytes_per_sample` container (8-bit WAV data must be converted from unsigned to signed
//!   by the caller: `s - 128`). When `bits_per_sample < 8 * bytes_per_sample` the valid bits
//!   are the *upper* bits of the container and the low `8 * bytes_per_sample -
//!   bits_per_sample` bits must be zero: the encoder shifts them out (as libwavpack does);
//! * 32-bit float PCM is passed as the raw IEEE-754 bit pattern (`f32::to_bits() as i32`),
//!   with `float_norm_exp = 127` semantics (i.e. +/-1.0 full scale);
//! * channels are interleaved.
//!
//! A stream produced by [`encode`] is a sequence of standard WavPack blocks that libwavpack
//! (and therefore every WavPack decoder) can decode; [`decode`] accepts any lossless PCM
//! WavPack 4/5 stream (and returns an error, never silently wrong audio, for anything else).
//!
//! # How WavPack works
//!
//! A short tour of the format and the algorithm, with pointers to the modules that implement
//! each part (the module documentation goes into the details).
//!
//! ## Blocks and metadata sub-blocks
//!
//! A stream is a sequence of *blocks*. Each block starts with a 32-byte header (`"wvpk"`,
//! block size, stream version, 40-bit block index and total sample count, sample count,
//! flags, CRC) followed by *metadata sub-blocks*: a one-byte id (bit `0x20` = "optional, a
//! decoder may skip it", `0x40` = odd payload length, `0x80` = 3-byte length field), a length
//! in 16-bit words, and the payload. Everything the decoder needs is carried this way: the
//! decorrelation terms, weights and history, the entropy coder's medians, the bitstream
//! itself (`ID_WV_BITSTREAM`), and optional data such as a RIFF header/trailer, channel
//! layout, MD5 sum.
//!
//! One block holds one mono or one stereo *stream*. A multichannel frame range is a
//! *sample group*: consecutive blocks with the same block index, the first flagged
//! `INITIAL_BLOCK`, the last `FINAL_BLOCK`. Stereo pairs follow the channel mask
//! (front L/R, rear L/R, ...); other channels are coded mono. Every block is independently
//! decodable once its group's file-level metadata is known.
//!
//! ## Bit-depth reduction (before prediction)
//!
//! Per block the encoder first removes redundancy that is visible without prediction:
//! the `SHIFT` field (container bits beyond `bits_per_sample`), then low bits that are
//! always 0, always 1 or always equal to the bit above them (`INT32_DATA`, recorded in
//! `ID_INT32_INFO`). Samples wider than 24 significant bits are split: the upper 23 bits go
//! through the normal coder, the remaining low bits are stored verbatim in an *extension*
//! bitstream (`ID_WVX_BITSTREAM`). Float samples are converted to integers aligned to the
//! block's largest exponent; whatever that conversion loses (shifted-out bits, zeros,
//! exponents of tiny values, `-0.0`, NaN/inf payloads) goes to the same extension stream,
//! so floats stay bit-exact. See `pack.rs` (`scan_int32_*`, `scan_float_data`) and
//! `unpack.rs` (`fixup_samples`, `float_values`).
//!
//! ## Decorrelation
//!
//! Each sample is predicted by a cascade of up to 16 *decorrelation passes*; each pass
//! subtracts a weighted prediction from its input and hands the residual to the next pass.
//! A pass is defined by a *term* and a *delta*:
//!
//! * term `1..=8`: predict from the sample `term` positions back;
//! * term `17`: linear extrapolation `2*s[-1] - s[-2]`;
//! * term `18`: `(3*s[-1] - s[-2]) / 2`;
//! * terms `-1`, `-2`, `-3` (stereo only, *cross-channel*): predict each channel from the
//!   other one (`-1`: left from the previous right, right from the current left; `-2`: right
//!   from the previous left, left from the current right; `-3`: each from the other's
//!   previous sample). Their weights are clipped to +/-1024.
//!
//! The prediction is `apply_weight(w, s) = (w * s + 512) >> 10`, with `w` in units of 1/1024.
//! After each sample the weight adapts by a *sign-sign LMS* step: if both the prediction
//! source and the residual are non-zero, `w += delta` when their signs agree and `w -= delta`
//! otherwise. The weights and the most recent history of every pass are written to the block
//! (quantised: weights to 8 bits, samples as 16-bit logarithms), and the encoder continues
//! from the quantised values, so encoder and decoder start every block in exactly the same
//! state. The decoder runs the passes in reverse order and adds the predictions back.
//!
//! **Joint stereo** (`JOINT_STEREO`) codes `side = L - R` and `mid = R + (side >> 1)`
//! instead of L/R before decorrelation; this is exactly invertible.
//!
//! The term lists ("decorrelation specs") come from per-mode tables (`tables.rs`). Without
//! an extra mode the encoder uses the mode's default list throughout; when a stream starts
//! (or its history is reset) the weights and history are seeded by running the passes
//! backwards over the block first. The "extra" modes try 2 (`-x1`), 4 (`-x2`) or 9
//! (`-x3`..) table entries on every block and, from `-x4` up, also build new term lists
//! recursively, tune the deltas and reorder passes (`extra.rs`). Candidates are ranked by an
//! estimate of the coded size: the sum of the 8.8 fixed-point `log2` of the residual
//! magnitudes plus a per-term overhead.
//!
//! ## Entropy coding
//!
//! Residuals are coded with an adaptive Golomb-like code (`words.rs`). Each channel keeps
//! three running *medians* that split the magnitude range into zones: `[0, m0)`,
//! `[m0, m0+m1)`, `[m0+m1, m0+m1+m2)` and then further zones of width `m2`. The zone index
//! is sent in unary (runs of 1 bits, with an escape code after 16), the offset within the
//! zone with the minimum number of bits (a truncated binary code), then a sign bit. The
//! medians move up (by about `5/DIV` of themselves) or down (by about `2/DIV`) after every
//! residual that reaches their zone, so each tracks a fixed quantile (about 5/7) of those
//! magnitudes; `DIV` is 128, 64 and 32 for the three medians.
//!
//! Two refinements save bits: the unary prefixes of consecutive residuals are merged (each
//! run of length `r` codes the current zone as `r >> 1` and, in its low bit, whether the
//! *next* residual's zone is non-zero; when it is zero, that residual needs no prefix at
//! all; the encoder and decoder carry this as `holding_one` / `holding_zero`), and when the
//! signal is very quiet (both channels' first median below 2) runs of zero residuals are
//! sent as a single Elias-gamma-like count.
//!
//! ## Hybrid (lossy) mode and correction streams
//!
//! In hybrid mode the coder is given an *error limit* per channel, derived from the target
//! bitrate and (with `HYBRID_BITRATE`) from the recent signal level. Instead of coding the
//! exact offset within its zone, a residual is narrowed by binary search until the interval
//! is no wider than the limit, and the interval midpoint is what the decoder reconstructs;
//! the encoder's predictors follow that lossy value. The exact position inside the final
//! interval is written to a separate *correction* stream (`.wvc`); a decoder given both
//! streams restores the original bit-exactly. Optional noise shaping (fixed, or dynamic as
//! computed by `dns.rs`) feeds the quantisation error back to move noise to where it is less
//! audible.
//!
//! ## DSD
//!
//! DSD (1-bit) audio is handled by a separate codec (`dsd.rs`): bytes of 8 one-bit samples
//! are stored raw, or coded by a context-modelling range coder over bytes ("fast" mode), or
//! by a bit-wise adaptive prediction filter driving a binary range coder ("high" mode).
//!
//! ## Checksums
//!
//! Every block carries a 32-bit CRC of its decoded integer samples (`crc * 3 + sample` for
//! mono, `crc * 9 + 3 * left + right` for stereo, starting at `0xffffffff`); the extension
//! stream carries its own CRC of the original values. WavPack 5 blocks also end with
//! `ID_BLOCK_CHECKSUM`, a checksum of the whole block as 16-bit words
//! (`csum = csum * 3 + word`), stored as 4 bytes, or folded to 2 bytes for hybrid and
//! correction blocks. [`decode`] verifies all of them. An MD5 sum of the whole audio may be
//! stored too ([`EncodeConfig::md5`]); it is computed by the caller.
//!
//! # Performance
//!
//! The hot loops follow the structure of libwavpack's x86-64 assembly: the default term
//! lists of each mode run in kernels with the terms baked in (const generics instead of
//! assembly), and the stereo passes run fused, sample by sample. On x86-64 the stereo
//! kernels use SSE4.1 (detected at run time), on aarch64 NEON; every SIMD kernel has a
//! scalar twin that produces bit-identical results. Setting the environment variable
//! `WAVPACK_RS_NO_SIMD=1` forces the scalar code. Independent chunks can be coded on several
//! threads with [`encode_blocks_par`] / [`decode_blocks_par`].
//!
//! The kernels form three families, each of which can be switched with an environment
//! variable (read once per process; every choice gives the same bytes):
//! `WAVPACK_RS_SIMD_STEREO=0|1` (fused stereo decorrelation), `WAVPACK_RS_SIMD_SEARCH=0|1`
//! (filter search: batched candidates, `log2buffer()`) and
//! `WAVPACK_RS_SIMD_MONO=1|fused|0|auto` (chains of mono passes in the filter search: the
//! skewed SIMD kernel, the scalar fused kernels, or pass by pass). `auto`, the default,
//! measures the mono chain choices once at first use on a fixed synthetic block and keeps
//! the fastest, since which one wins depends on the core. `WAVPACK_RS_NO_AVX2=1` limits
//! x86-64 to the SSE4.1 kernels. [`kernel_report`] describes the choices in effect.
//!
//! # Correspondence with libwavpack
//!
//! Each module names the libwavpack 5.8.1 source files it ports, and the functions say which
//! C function they correspond to, so that upstream changes can be mapped:
//!
//! | module       | libwavpack source                                                   |
//! |--------------|---------------------------------------------------------------------|
//! | `encoder.rs` | `pack_utils.c` (configuration, stream layout, block sizing)         |
//! | `pack.rs`    | `pack.c`, `pack_floats.c`, `pack_dsd.c` (block framing)             |
//! | `decorr.rs`  | `pack.c` / `unpack.c` decorrelation loops, `pack_x64.S` / `unpack_x64.S` hard-coded filters |
//! | `extra.rs`   | `extra1.c` (mono), `extra2.c` (stereo)                              |
//! | `words.rs`   | `write_words.c`, `read_words.c`, `entropy_utils.c`                  |
//! | `dns.rs`     | `pack_dns.c`                                                        |
//! | `dsd.rs`     | `pack_dsd.c`, `unpack_dsd.c`                                        |
//! | `unpack.rs`  | `unpack.c`, `unpack_floats.c`, `decorr_utils.c`, parts of `open_utils.c` |
//! | `decoder.rs` | `unpack_utils.c`, `open_utils.c`, `common_utils.c`                  |
//! | `bits.rs`    | the bitstream macros of `wavpack_local.h`, `bs_*` functions         |
//! | `utils.rs`   | `wavpack.h` / `wavpack_local.h` definitions, `entropy_utils.c`, `decorr_utils.c` |
//! | `tables.rs`  | `decorr_tables.h`                                                   |
//! | `simd/`      | `pack_x64.S`, `unpack_x64.S` (as SSE4.1 / NEON intrinsics)           |
//!
//! # Limitations
//!
//! * WavPack 3 (and older) streams are not decoded (stream versions `0x402..=0x410` are).
//! * Trailing APEv2 / ID3v1 tags are skipped by the decoder, not parsed; there is no tag
//!   writer. Container parsing (WAV, DSF, DFF, ...) is left to the caller; a wrapper header
//!   and trailer can be stored verbatim.
//! * [`encode`] / [`decode`] work on whole streams in memory; [`StreamEncoder`] /
//!   [`StreamDecoder`] work incrementally with bounded memory. There is no seeking API.

// `unsafe` is confined to the `simd` module (CPU intrinsics); everything else is safe Rust.
#![deny(unsafe_code)]
#![warn(missing_docs)]

mod bits;
mod decorr;
mod decoder;
mod dns;
mod dsd;
mod encoder;
mod extra;
mod pack;
mod search;
mod par;
#[allow(unsafe_code)]
mod simd;
#[cfg(feature = "stage-timing")]
mod stages;
mod tables;
mod unpack;
mod utils;
mod words;

pub use decoder::StreamDecoder;
pub use encoder::{EncodeConfig, Encoded, HybridConfig, Mode, StreamEncoder};
pub use par::{decode_blocks_par, encode_blocks_par};

/// A one-line description of the kernels this process runs: the instruction-set level and,
/// per kernel family (stereo decorrelation, filter search, mono chains), whether the SIMD or
/// the scalar code runs, with the timings of the mono chain calibration (see the crate
/// documentation, *Performance*). Calling it runs that calibration if it has not run yet.
/// For diagnostics and benchmarks; the format may change between versions.
pub fn kernel_report() -> String {
    simd::kernel_report()
}

// The README's examples are compiled and run as doctests (`cargo test --doc`).
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

/// Development only (feature `stage-timing`): per-kernel timings on `samples` (one channel,
/// or interleaved stereo), with `block` samples per block.
#[cfg(feature = "stage-timing")]
#[doc(hidden)]
pub fn stage_timing_report(samples: &[i32], stereo: bool, block: usize) -> String {
    stages::report(samples, stereo, block)
}

/// qmode flags (stored in the stream, meaningful to applications only).
///
/// The codec does not interpret these bits beyond storing them (the low 8 bits, in the
/// `ID_NEW_CONFIG_BLOCK` sub-block) and returning them in [`Info::qmode`]; they describe how
/// the application should lay the samples out when it writes a file.
pub mod qmode {
    /// The source file stored PCM samples big-endian.
    pub const BIG_ENDIAN: u32 = 0x1;
    /// The source file stored 8-bit samples as signed bytes.
    pub const SIGNED_BYTES: u32 = 0x2;
    /// The source file stored 16-bit or wider samples as unsigned values.
    pub const UNSIGNED_WORDS: u32 = 0x4;
    /// The channels were reordered relative to the source file.
    pub const REORDERED_CHANS: u32 = 0x8;
    /// DSD bytes, LSB first (Sony .dsf)
    pub const DSD_LSB_FIRST: u32 = 0x10;
    /// DSD bytes, MSB first (Philips .dff)
    pub const DSD_MSB_FIRST: u32 = 0x20;
    /// DSD data was blocked by channels in the source file (.dsf)
    pub const DSD_IN_BLOCKS: u32 = 0x40;
}

/// Decoding / encoding errors.
///
/// New variants may be added in minor versions (`#[non_exhaustive]`).
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// The stream is structurally invalid or inconsistent.
    Corrupt(&'static str),
    /// The stream ends in the middle of a block, or has fewer samples than announced.
    Truncated,
    /// A block checksum (WavPack 5 block checksum) does not match.
    Checksum,
    /// The decoded audio does not match the CRC stored in the block.
    Crc,
    /// A feature this build does not handle.
    Unsupported(&'static str),
    /// Invalid encoder parameters.
    InvalidConfig(&'static str),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Corrupt(s) => write!(f, "corrupt WavPack stream: {s}"),
            Error::Truncated => write!(f, "truncated WavPack stream"),
            Error::Checksum => write!(f, "WavPack block checksum mismatch"),
            Error::Crc => write!(f, "WavPack audio CRC mismatch"),
            Error::Unsupported(s) => write!(f, "unsupported WavPack feature: {s}"),
            Error::InvalidConfig(s) => write!(f, "invalid encoder configuration: {s}"),
        }
    }
}

impl std::error::Error for Error {}

/// Stream information returned by [`decode`].
///
/// Fields may be added in minor versions (`#[non_exhaustive]`).
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Info {
    /// Number of channels.
    pub channels: u32,
    /// Microsoft `WAVEFORMATEXTENSIBLE` channel mask (`0x3` = front left + right for a plain
    /// stereo stream, `0x4` = front centre for mono).
    pub channel_mask: u32,
    /// Valid bits per sample (32 for float; 8 for DSD).
    pub bits_per_sample: u32,
    /// Container bytes per sample (1..=4).
    pub bytes_per_sample: u32,
    /// Samples are IEEE-754 single-precision bit patterns.
    pub float: bool,
    /// Float normalization exponent as stored (127 = +/-1.0 full scale); 0 for integer data.
    pub float_norm_exp: u32,
    /// Sample rate in Hz (for DSD: bytes per second per channel, i.e. the 1-bit rate / 8).
    pub sample_rate: u32,
    /// Samples per channel.
    pub total_samples: Option<u64>,
    /// Stream version of the first audio block (`0x402..=0x410`).
    pub stream_version: u16,
    /// The stream holds DSD audio.
    pub dsd: bool,
    /// The stream was encoded in hybrid (lossy) mode.
    pub hybrid: bool,
    /// The decoded samples are the original audio: not hybrid, or hybrid decoded with its
    /// correction stream.
    pub lossless: bool,
    /// libwavpack `CONFIG_*` flags recorded by the encoder (`ID_CONFIG_BLOCK`), plus
    /// `CONFIG_MD5_CHECKSUM` when an MD5 sum is present.
    pub config_flags: u32,
    /// The qmode bits stored by the encoder (see [`qmode`]).
    pub qmode: u32,
    /// MD5 sum of the audio, if the encoder stored one.
    pub md5: Option<[u8; 16]>,
    /// Wrapper header (every byte of the source file before the audio, e.g. a WAV file's
    /// RIFF header), stored verbatim. [`EncodeConfig::wrapper_header`] on the encoder side.
    pub wrapper_header: Vec<u8>,
    /// Wrapper trailer (every byte of the source file after the audio), stored verbatim.
    pub wrapper_trailer: Vec<u8>,
    /// Channel identities beyond the channel mask (WavPack 5 extension), if stored.
    pub channel_identities: Option<Vec<u8>>,
}

/// Encode interleaved samples into a complete, independently decodable WavPack stream.
///
/// * `bits`: valid bits per sample (1..=bytes_per_sample*8; 32 for float),
/// * `bytes_per_sample`: 1..=4 (4 for float),
/// * `float`: samples are IEEE-754 single precision bit patterns.
///
/// This is [`encode_with`] with [`EncodeConfig::new`] and otherwise default settings
/// (default block size, automatic joint stereo, standard channel mask for 1 or 2 channels).
///
/// # Errors
///
/// [`Error::InvalidConfig`] if the parameters are inconsistent: zero or too many channels,
/// a sample count that is not a multiple of `channels`, no samples at all, a sample rate of
/// 0, or a bits/bytes combination that WavPack cannot store.
///
/// # Example
///
/// ```
/// let mono: Vec<i32> = (0..4410).map(|i| (i % 100) * 300 - 15_000).collect();
/// let wv = wavpack_rs::encode(&mono, 1, 16, 2, false, 44_100, wavpack_rs::Mode::High)?;
/// assert_eq!(&wv[..4], b"wvpk");
/// # Ok::<(), wavpack_rs::Error>(())
/// ```
pub fn encode(
    samples: &[i32],
    channels: u32,
    bits: u32,
    bytes_per_sample: u32,
    float: bool,
    sample_rate: u32,
    mode: Mode,
) -> Result<Vec<u8>, Error> {
    let cfg = EncodeConfig::new(channels, bits, bytes_per_sample, float, sample_rate, mode);
    encoder::encode(samples, &cfg)
}

/// Encode with a full configuration (channel mask, block size, extra modes, ...).
///
/// For a hybrid configuration with `create_wvc`, only the main stream is returned; use
/// [`encode_full`] to get the correction stream as well.
///
/// # Errors
///
/// [`Error::InvalidConfig`] for an inconsistent configuration (see [`encode`]; also an
/// `extra` level above 6, a custom block size outside 16..=131072, channel identities longer
/// than the channel count, hybrid mode for DSD).
///
/// # Example
///
/// ```
/// use wavpack_rs::{EncodeConfig, Mode};
///
/// let frames = 4800;
/// let pcm: Vec<i32> = (0..frames * 6).map(|i| ((i * 7919) % 65_536) as i32 - 32_768).collect();
///
/// let mut cfg = EncodeConfig::new(6, 16, 2, false, 48_000, Mode::Default);
/// cfg.channel_mask = Some(0x3f); // 5.1: FL FR FC LFE BL BR
/// cfg.extra = 2;                 // -x2 filter search
/// let wv = wavpack_rs::encode_with(&pcm, &cfg)?;
///
/// let (decoded, info) = wavpack_rs::decode(&wv)?;
/// assert_eq!(decoded, pcm);
/// assert_eq!(info.channel_mask, 0x3f);
/// # Ok::<(), wavpack_rs::Error>(())
/// ```
pub fn encode_with(samples: &[i32], cfg: &EncodeConfig) -> Result<Vec<u8>, Error> {
    encoder::encode(samples, cfg)
}

/// Decode a complete WavPack stream into interleaved samples.
///
/// For DSD streams the values are the DSD bytes (0..=255), interleaved by channel, and
/// `Info::sample_rate` is the byte rate per channel (native 1-bit rate / 8).
///
/// A hybrid stream decodes to its lossy samples (`Info::lossless == false`); use
/// [`decode_hybrid`] to supply the correction stream.
///
/// # Errors
///
/// * [`Error::Corrupt`] for an invalid block header, inconsistent blocks or metadata, or a
///   bitstream that ends early;
/// * [`Error::Truncated`] if the stream ends inside a block or holds fewer samples than its
///   header announces;
/// * [`Error::Checksum`] / [`Error::Crc`] if a block checksum or the audio CRC does not
///   match.
///
/// Input that is not a WavPack 4/5 stream at all (including WavPack 3 files) fails with
/// [`Error::Corrupt`] (`"invalid block header"`).
///
/// # Example
///
/// ```
/// let wv = wavpack_rs::encode(&[1, -1, 2, -2], 2, 16, 2, false, 44_100, wavpack_rs::Mode::Fast)?;
/// let (samples, info) = wavpack_rs::decode(&wv)?;
/// assert_eq!(samples, [1, -1, 2, -2]);
/// assert!(info.lossless);
///
/// // a damaged stream is an error, never wrong audio
/// let mut bad = wv.clone();
/// let last = bad.len() - 1;
/// bad[last] ^= 0x55;
/// assert!(wavpack_rs::decode(&bad).is_err());
/// # Ok::<(), wavpack_rs::Error>(())
/// ```
pub fn decode(stream: &[u8]) -> Result<(Vec<i32>, Info), Error> {
    decoder::decode_stream(stream, None)
}

/// Encode DSD audio.
///
/// * `bytes`: DSD bytes interleaved by channel (each byte = 8 consecutive 1-bit samples of one
///   channel, in the bit order indicated by `qmode`);
/// * `byte_rate`: bytes per second per channel (e.g. 352800 for DSD64);
/// * `qmode`: must contain `qmode::DSD_LSB_FIRST` or `qmode::DSD_MSB_FIRST` (stored, not applied);
/// * `high`: DSD "high" mode (-h) instead of the fast mode.
///
/// # Errors
///
/// [`Error::InvalidConfig`] if `qmode` specifies neither bit order, or for an invalid
/// channel count / sample count (see [`encode`]).
///
/// # Example
///
/// ```
/// use wavpack_rs::qmode;
///
/// let dsd: Vec<u8> = (0..44_100u32).map(|i| if i % 3 == 0 { 0x69 } else { 0x96 }).collect();
/// let wv = wavpack_rs::encode_dsd(&dsd, 2, 352_800, qmode::DSD_MSB_FIRST, false)?;
/// let (bytes, info) = wavpack_rs::decode_dsd(&wv)?;
/// assert_eq!(bytes, dsd);
/// assert_eq!(info.sample_rate, 352_800);
/// # Ok::<(), wavpack_rs::Error>(())
/// ```
pub fn encode_dsd(bytes: &[u8], channels: u32, byte_rate: u32, qmode: u32, high: bool) -> Result<Vec<u8>, Error> {
    if qmode & (qmode::DSD_LSB_FIRST | qmode::DSD_MSB_FIRST) == 0 {
        return Err(Error::InvalidConfig("DSD qmode must specify LSB or MSB first"));
    }
    let samples: Vec<i32> = bytes.iter().map(|&b| b as i32).collect();
    let mut cfg = EncodeConfig::new(channels, 8, 1, false, byte_rate, if high { Mode::High } else { Mode::Default });
    cfg.qmode = qmode;
    encoder::encode(&samples, &cfg)
}

/// Encode with full configuration, returning the main stream and (hybrid with
/// `create_wvc`) the correction stream.
///
/// # Errors
///
/// As [`encode_with`].
///
/// # Example
///
/// ```
/// use wavpack_rs::{EncodeConfig, HybridConfig, Mode};
///
/// let pcm: Vec<i32> = (0..44_100).map(|i| ((i as f64 * 0.01).sin() * 12_000.0) as i32).collect();
/// let mut cfg = EncodeConfig::new(1, 16, 2, false, 44_100, Mode::Default);
/// let mut hybrid = HybridConfig::new(3.0); // bits per sample
/// hybrid.create_wvc = true;
/// cfg.hybrid = Some(hybrid);
///
/// let out = wavpack_rs::encode_full(&pcm, &cfg)?;
/// let wvc = out.wvc.expect("correction stream requested");
///
/// // main stream alone: lossy; with the correction stream: the original
/// let (lossy, info) = wavpack_rs::decode_hybrid(&out.wv, None)?;
/// assert!(!info.lossless && lossy.len() == pcm.len());
/// let (exact, info) = wavpack_rs::decode_hybrid(&out.wv, Some(&wvc))?;
/// assert!(info.lossless);
/// assert_eq!(exact, pcm);
/// # Ok::<(), wavpack_rs::Error>(())
/// ```
pub fn encode_full(samples: &[i32], cfg: &EncodeConfig) -> Result<Encoded, Error> {
    encoder::encode_full(samples, cfg)
}

/// Decode a hybrid stream: lossless when the matching correction (.wvc) stream is supplied,
/// otherwise the lossy samples (`Info::lossless == false`).
///
/// # Errors
///
/// As [`decode`]; additionally [`Error::Corrupt`] if the correction stream does not belong
/// to the main stream (its blocks must match block for block).
pub fn decode_hybrid(stream: &[u8], correction: Option<&[u8]>) -> Result<(Vec<i32>, Info), Error> {
    decoder::decode_stream(stream, correction)
}

/// Decode a DSD stream into interleaved DSD bytes.
///
/// # Errors
///
/// As [`decode`]; [`Error::Unsupported`] if the stream is PCM, not DSD.
pub fn decode_dsd(stream: &[u8]) -> Result<(Vec<u8>, Info), Error> {
    let (s, info) = decoder::decode_stream(stream, None)?;
    if !info.dsd {
        return Err(Error::Unsupported("not a DSD stream"));
    }
    Ok((s.into_iter().map(|v| v as u8).collect(), info))
}
