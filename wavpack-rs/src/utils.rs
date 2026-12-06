// WavPack shared utilities, ported to Rust from WavPack 5.8.1
// (entropy_utils.c, the bit/flag definitions of wavpack.h / wavpack_local.h,
// and the decorrelation weight macros).
// Copyright (c) 1998 - 2013 Conifer Software. All Rights Reserved.
// Copyright (c) 1998 - 2025 David Bryant. All Rights Reserved.
// Distributed under the BSD Software License (BSD-3-Clause); see
// the LICENSE file for the full license text.
// Rust port and further development: Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic). Licensed under the same BSD-3-Clause terms.

//! Flag definitions, log2/exp2 helpers, weight storage and the decorrelation
//! weight arithmetic shared by the encoder and decoder.
//!
//! * The constants are those of `wavpack.h` / `wavpack_local.h` (header flags, metadata
//!   ids, float flags, `CONFIG_*` flags, limits). Names drop the C prefixes only.
//! * `wp_log2()` / `wp_exp2s()` (entropy_utils.c) work in WavPack's 8.8 fixed-point log
//!   format: the high byte is the bit count of the value (its integer `log2 + 1`), the low
//!   byte a table-driven fraction. They are used wherever the format stores a magnitude
//!   compactly (medians, decorrelation history, shaping values) and for the size estimates
//!   of the filter search (`log2buffer()`).
//! * `store_weight()` / `restore_weight()` (as in libwavpack) quantise a decorrelation weight
//!   (+/-1024 = +/-1.0) to the signed byte written in `ID_DECORR_WEIGHTS`.
//! * `apply_weight()` / `update_weight()` / `update_weight_clip()` are the macros of
//!   wavpack_local.h: the prediction and the sign-sign LMS adaptation of every pass.
//! * `update_error_limit()` (entropy_utils.c) derives the hybrid-mode quantisation limit
//!   of each channel from the bitrate accumulators and the running signal level.

// ---- header flags (wavpack.h) ----
pub const BYTES_STORED: u32 = 3;
pub const MONO_FLAG: u32 = 4;
pub const HYBRID_FLAG: u32 = 8;
pub const JOINT_STEREO: u32 = 0x10;
pub const CROSS_DECORR: u32 = 0x20;
pub const HYBRID_SHAPE: u32 = 0x40;
pub const FLOAT_DATA: u32 = 0x80;
pub const INT32_DATA: u32 = 0x100;
pub const HYBRID_BITRATE: u32 = 0x200;
pub const HYBRID_BALANCE: u32 = 0x400;
pub const INITIAL_BLOCK: u32 = 0x800;
pub const FINAL_BLOCK: u32 = 0x1000;
pub const SHIFT_LSB: u32 = 13;
pub const SHIFT_MASK: u32 = 0x1f << SHIFT_LSB;
pub const MAG_LSB: u32 = 18;
pub const MAG_MASK: u32 = 0x1f << MAG_LSB;
pub const SRATE_LSB: u32 = 23;
pub const SRATE_MASK: u32 = 0xf << SRATE_LSB;
pub const FALSE_STEREO: u32 = 0x4000_0000;
pub const NEW_SHAPING: u32 = 0x2000_0000;
pub const MONO_DATA: u32 = MONO_FLAG | FALSE_STEREO;
pub const HAS_CHECKSUM: u32 = 0x1000_0000;
pub const DSD_FLAG: u32 = 0x8000_0000;

pub const MIN_STREAM_VERS: u16 = 0x402;
pub const MAX_STREAM_VERS: u16 = 0x410;
pub const CUR_STREAM_VERS: u16 = 0x407;

// ---- metadata ids ----
pub const ID_UNIQUE: u8 = 0x3f;
pub const ID_OPTIONAL_DATA: u8 = 0x20;
pub const ID_ODD_SIZE: u8 = 0x40;
pub const ID_LARGE: u8 = 0x80;

pub const ID_DUMMY: u8 = 0x0;
#[allow(dead_code)] // defined by the format (wavpack.h); never written or needed by the decoder
pub const ID_ENCODER_INFO: u8 = 0x1;
pub const ID_DECORR_TERMS: u8 = 0x2;
pub const ID_DECORR_WEIGHTS: u8 = 0x3;
pub const ID_DECORR_SAMPLES: u8 = 0x4;
pub const ID_ENTROPY_VARS: u8 = 0x5;
pub const ID_HYBRID_PROFILE: u8 = 0x6;
pub const ID_SHAPING_WEIGHTS: u8 = 0x7;
pub const ID_FLOAT_INFO: u8 = 0x8;
pub const ID_INT32_INFO: u8 = 0x9;
pub const ID_WV_BITSTREAM: u8 = 0xa;
pub const ID_WVC_BITSTREAM: u8 = 0xb;
pub const ID_WVX_BITSTREAM: u8 = 0xc;
pub const ID_CHANNEL_INFO: u8 = 0xd;
pub const ID_DSD_BLOCK: u8 = 0xe;

pub const ID_RIFF_HEADER: u8 = ID_OPTIONAL_DATA | 0x1;
pub const ID_RIFF_TRAILER: u8 = ID_OPTIONAL_DATA | 0x2;
pub const ID_ALT_HEADER: u8 = ID_OPTIONAL_DATA | 0x3;
pub const ID_ALT_TRAILER: u8 = ID_OPTIONAL_DATA | 0x4;
pub const ID_CONFIG_BLOCK: u8 = ID_OPTIONAL_DATA | 0x5;
pub const ID_MD5_CHECKSUM: u8 = ID_OPTIONAL_DATA | 0x6;
pub const ID_SAMPLE_RATE: u8 = ID_OPTIONAL_DATA | 0x7;
pub const ID_ALT_EXTENSION: u8 = ID_OPTIONAL_DATA | 0x8;
pub const ID_ALT_MD5_CHECKSUM: u8 = ID_OPTIONAL_DATA | 0x9;
pub const ID_NEW_CONFIG_BLOCK: u8 = ID_OPTIONAL_DATA | 0xa;
pub const ID_CHANNEL_IDENTITIES: u8 = ID_OPTIONAL_DATA | 0xb;
pub const ID_WVX_NEW_BITSTREAM: u8 = ID_OPTIONAL_DATA | ID_WVX_BITSTREAM;
pub const ID_BLOCK_CHECKSUM: u8 = ID_OPTIONAL_DATA | 0xf;

// ---- float flags ----
pub const FLOAT_SHIFT_ONES: u8 = 1;
pub const FLOAT_SHIFT_SAME: u8 = 2;
pub const FLOAT_SHIFT_SENT: u8 = 4;
pub const FLOAT_ZEROS_SENT: u8 = 8;
pub const FLOAT_NEG_ZEROS: u8 = 0x10;
pub const FLOAT_EXCEPTIONS: u8 = 0x20;

// ---- config flags (subset used by the encoder) ----
pub const CONFIG_HYBRID_FLAG: u32 = 8;
pub const CONFIG_JOINT_STEREO: u32 = 0x10;
pub const CONFIG_CROSS_DECORR: u32 = 0x20;
pub const CONFIG_HYBRID_SHAPE: u32 = 0x40;
pub const CONFIG_FLOAT_DATA: u32 = 0x80;
pub const CONFIG_FAST_FLAG: u32 = 0x200;
pub const CONFIG_HIGH_FLAG: u32 = 0x800;
pub const CONFIG_VERY_HIGH_FLAG: u32 = 0x1000;
pub const CONFIG_BITRATE_KBPS: u32 = 0x2000;
pub const CONFIG_SHAPE_OVERRIDE: u32 = 0x8000;
pub const CONFIG_JOINT_OVERRIDE: u32 = 0x10000;
pub const CONFIG_DYNAMIC_SHAPING: u32 = 0x20000;
pub const CONFIG_CREATE_WVC: u32 = 0x80000;
pub const CONFIG_OPTIMIZE_WVC: u32 = 0x100000;
pub const CONFIG_COMPATIBLE_WRITE: u32 = 0x400000;
pub const CONFIG_CALC_NOISE: u32 = 0x800000;
pub const CONFIG_EXTRA_MODE: u32 = 0x2000000;
pub const CONFIG_SKIP_WVX: u32 = 0x4000000;
pub const CONFIG_MD5_CHECKSUM: u32 = 0x8000000;
pub const CONFIG_MERGE_BLOCKS: u32 = 0x1000_0000;
pub const CONFIG_PAIR_UNDEF_CHANS: u32 = 0x2000_0000;
pub const CONFIG_OPTIMIZE_32BIT: u32 = 0x4000_0000;

pub const QMODE_DSD_LSB_FIRST: u32 = 0x10;
pub const QMODE_DSD_MSB_FIRST: u32 = 0x20;
#[allow(dead_code)] // kept for parity with wavpack.h; public as `qmode::DSD_IN_BLOCKS`
pub const QMODE_DSD_IN_BLOCKS: u32 = 0x40;
pub const QMODE_DSD_AUDIO: u32 = QMODE_DSD_LSB_FIRST | QMODE_DSD_MSB_FIRST;

pub const MAX_NTERMS: usize = 16;
pub const MAX_TERM: i32 = 8;
pub const OLD_MAX_STREAMS: usize = 8;
pub const NEW_MAX_STREAMS: usize = 4096;
pub const WAVPACK_MAX_CHANS: usize = 4096;

/// Standard sample rates encoded in the SRATE field of the header flags.
pub const SAMPLE_RATES: [u32; 15] = [
    6000, 8000, 9600, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000, 64000, 88200, 96000,
    192000,
];

// entropy coder constants
pub const SLS: u32 = 8;
pub const SLO: u32 = 1 << (SLS - 1);
pub const LIMIT_ONES: u32 = 16;
pub const DIV0: u32 = 128;
pub const DIV1: u32 = 64;
pub const DIV2: u32 = 32;

pub(crate) static LOG2_TABLE: [u8; 256] = [
    0x00, 0x01, 0x03, 0x04, 0x06, 0x07, 0x09, 0x0a, 0x0b, 0x0d, 0x0e, 0x10, 0x11, 0x12, 0x14, 0x15,
    0x16, 0x18, 0x19, 0x1a, 0x1c, 0x1d, 0x1e, 0x20, 0x21, 0x22, 0x24, 0x25, 0x26, 0x28, 0x29, 0x2a,
    0x2c, 0x2d, 0x2e, 0x2f, 0x31, 0x32, 0x33, 0x34, 0x36, 0x37, 0x38, 0x39, 0x3b, 0x3c, 0x3d, 0x3e,
    0x3f, 0x41, 0x42, 0x43, 0x44, 0x45, 0x47, 0x48, 0x49, 0x4a, 0x4b, 0x4d, 0x4e, 0x4f, 0x50, 0x51,
    0x52, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a, 0x5c, 0x5d, 0x5e, 0x5f, 0x60, 0x61, 0x62, 0x63,
    0x64, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x6b, 0x6c, 0x6d, 0x6e, 0x6f, 0x70, 0x71, 0x72, 0x74, 0x75,
    0x76, 0x77, 0x78, 0x79, 0x7a, 0x7b, 0x7c, 0x7d, 0x7e, 0x7f, 0x80, 0x81, 0x82, 0x83, 0x84, 0x85,
    0x86, 0x87, 0x88, 0x89, 0x8a, 0x8b, 0x8c, 0x8d, 0x8e, 0x8f, 0x90, 0x91, 0x92, 0x93, 0x94, 0x95,
    0x96, 0x97, 0x98, 0x99, 0x9a, 0x9b, 0x9b, 0x9c, 0x9d, 0x9e, 0x9f, 0xa0, 0xa1, 0xa2, 0xa3, 0xa4,
    0xa5, 0xa6, 0xa7, 0xa8, 0xa9, 0xa9, 0xaa, 0xab, 0xac, 0xad, 0xae, 0xaf, 0xb0, 0xb1, 0xb2, 0xb2,
    0xb3, 0xb4, 0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xb9, 0xba, 0xbb, 0xbc, 0xbd, 0xbe, 0xbf, 0xc0, 0xc0,
    0xc1, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xcb, 0xcb, 0xcc, 0xcd, 0xce,
    0xcf, 0xd0, 0xd0, 0xd1, 0xd2, 0xd3, 0xd4, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd8, 0xd9, 0xda, 0xdb,
    0xdc, 0xdc, 0xdd, 0xde, 0xdf, 0xe0, 0xe0, 0xe1, 0xe2, 0xe3, 0xe4, 0xe4, 0xe5, 0xe6, 0xe7, 0xe7,
    0xe8, 0xe9, 0xea, 0xea, 0xeb, 0xec, 0xed, 0xee, 0xee, 0xef, 0xf0, 0xf1, 0xf1, 0xf2, 0xf3, 0xf4,
    0xf4, 0xf5, 0xf6, 0xf7, 0xf7, 0xf8, 0xf9, 0xf9, 0xfa, 0xfb, 0xfc, 0xfc, 0xfd, 0xfe, 0xff, 0xff,
];

/// [`LOG2_TABLE`] widened to `i32` (for table lookups by SIMD gathers).
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub(crate) static LOG2_TABLE_I32: [i32; 256] = {
    let mut t = [0i32; 256];
    let mut i = 0;
    while i < 256 {
        t[i] = LOG2_TABLE[i] as i32;
        i += 1;
    }
    t
};

static EXP2_TABLE: [u8; 256] = [
    0x00, 0x01, 0x01, 0x02, 0x03, 0x03, 0x04, 0x05, 0x06, 0x06, 0x07, 0x08, 0x08, 0x09, 0x0a, 0x0b,
    0x0b, 0x0c, 0x0d, 0x0e, 0x0e, 0x0f, 0x10, 0x10, 0x11, 0x12, 0x13, 0x13, 0x14, 0x15, 0x16, 0x16,
    0x17, 0x18, 0x19, 0x19, 0x1a, 0x1b, 0x1c, 0x1d, 0x1d, 0x1e, 0x1f, 0x20, 0x20, 0x21, 0x22, 0x23,
    0x24, 0x24, 0x25, 0x26, 0x27, 0x28, 0x28, 0x29, 0x2a, 0x2b, 0x2c, 0x2c, 0x2d, 0x2e, 0x2f, 0x30,
    0x30, 0x31, 0x32, 0x33, 0x34, 0x35, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3a, 0x3a, 0x3b, 0x3c, 0x3d,
    0x3e, 0x3f, 0x40, 0x41, 0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x48, 0x49, 0x4a, 0x4b,
    0x4c, 0x4d, 0x4e, 0x4f, 0x50, 0x51, 0x51, 0x52, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5a,
    0x5b, 0x5c, 0x5d, 0x5e, 0x5e, 0x5f, 0x60, 0x61, 0x62, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6a, 0x6b, 0x6c, 0x6d, 0x6e, 0x6f, 0x70, 0x71, 0x72, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79,
    0x7a, 0x7b, 0x7c, 0x7d, 0x7e, 0x7f, 0x80, 0x81, 0x82, 0x83, 0x84, 0x85, 0x87, 0x88, 0x89, 0x8a,
    0x8b, 0x8c, 0x8d, 0x8e, 0x8f, 0x90, 0x91, 0x92, 0x93, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9a, 0x9b,
    0x9c, 0x9d, 0x9f, 0xa0, 0xa1, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa8, 0xa9, 0xaa, 0xab, 0xac, 0xad,
    0xaf, 0xb0, 0xb1, 0xb2, 0xb3, 0xb4, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xbc, 0xbd, 0xbe, 0xbf, 0xc0,
    0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc8, 0xc9, 0xca, 0xcb, 0xcd, 0xce, 0xcf, 0xd0, 0xd2, 0xd3, 0xd4,
    0xd6, 0xd7, 0xd8, 0xd9, 0xdb, 0xdc, 0xdd, 0xde, 0xe0, 0xe1, 0xe2, 0xe4, 0xe5, 0xe6, 0xe8, 0xe9,
    0xea, 0xec, 0xed, 0xee, 0xf0, 0xf1, 0xf2, 0xf4, 0xf5, 0xf6, 0xf8, 0xf9, 0xfa, 0xfc, 0xfd, 0xff,
];

/// Number of significant bits (0 for 0), the C `count_bits()` macro.
#[inline(always)]
pub fn count_bits(v: u32) -> u32 {
    32 - v.leading_zeros()
}

/// `bitset[n]` with defined behaviour for n == 32 (C would read out of bounds there).
#[inline(always)]
pub fn bitset(n: u32) -> u32 {
    if n < 32 { 1u32 << n } else { 0 }
}

/// `bitmask[n]` as in entropy_utils.c (note `bitmask[31] == 0x7fffffff`).
#[inline(always)]
pub fn bitmask(n: u32) -> u32 {
    if n >= 31 { 0x7fff_ffff } else { (1u32 << n) - 1 }
}

/// log2 of an unsigned 32-bit value in WavPack's 8.8 fixed format (wp_log2).
#[inline]
pub fn wp_log2(avalue: u32) -> i32 {
    let avalue = avalue.wrapping_add(avalue >> 9);
    if avalue < (1 << 8) {
        let dbits = count_bits(avalue);
        ((dbits << 8) + LOG2_TABLE[((avalue << (9 - dbits)) & 0xff) as usize] as u32) as i32
    } else {
        let dbits = count_bits(avalue);
        ((dbits << 8) + LOG2_TABLE[((avalue >> (dbits - 9)) & 0xff) as usize] as u32) as i32
    }
}

/// Signed log2 (wp_log2s).
#[inline]
pub fn wp_log2s(value: i32) -> i32 {
    if value < 0 {
        -wp_log2((value as u32).wrapping_neg())
    } else {
        wp_log2(value as u32)
    }
}

/// Inverse of wp_log2s (wp_exp2s). Input range is nominally -8192..8447.
#[inline]
pub fn wp_exp2s(log: i32) -> i32 {
    if log < 0 {
        // ~((uint32_t) wp_exp2s (-log) - 1)
        let neg = log.checked_neg().unwrap_or(i32::MAX); // i32::MIN never occurs in valid use
        return !((wp_exp2s(neg) as u32).wrapping_sub(1)) as i32;
    }
    let value = EXP2_TABLE[(log & 0xff) as usize] as u32 | 0x100;
    let l = log >> 8;
    if l <= 9 {
        (value >> (9 - l)) as i32
    } else {
        value.wrapping_shl(((l - 9) & 0x1f) as u32) as i32
    }
}

/// log2 of every |sample| summed (log2buffer). Returns u32::MAX if any sample's log
/// reaches `limit` (when limit != 0).
///
/// NOTE: the limit is applied to every non-zero sample, as in libwavpack's x86-64 assembly
/// version (`log2buffer_x64`, used by the standard x86-64 builds). The portable C version
/// only checks samples >= 256, which differs when a block's magnitude is <= 4 bits (both
/// produce valid streams; this choice keeps output byte-identical to x86-64 libwavpack).
/// The portable behaviour is obtained by raising the limit instead (`extra::log_limit`,
/// `EncodeConfig::log2_portable`).
pub fn log2buffer(samples: &[i32], limit: i32) -> u32 {
    let mut result: u32 = 0;
    for &s in samples {
        // C abs() of INT_MIN is INT_MIN; as unsigned that is 0x80000000
        let avalue = s.wrapping_abs() as u32;
        let avalue = avalue.wrapping_add(avalue >> 9);
        if avalue < (1 << 8) {
            let dbits = count_bits(avalue);
            let v = (dbits << 8) + LOG2_TABLE[((avalue << (9 - dbits)) & 0xff) as usize] as u32;
            result = result.wrapping_add(v);
            if limit != 0 && avalue != 0 && v as i32 >= limit {
                return u32::MAX;
            }
        } else {
            let dbits = count_bits(avalue);
            let v = ((dbits << 8) + LOG2_TABLE[((avalue >> (dbits - 9)) & 0xff) as usize] as u32) as i32;
            result = result.wrapping_add(v as u32);
            if limit != 0 && v >= limit {
                return u32::MAX;
            }
        }
    }
    result
}

/// Weight (+/-1024) to signed 8-bit storage form (store_weight).
#[inline]
pub fn store_weight(weight: i32) -> i8 {
    let mut weight = weight.clamp(-1024, 1024);
    if weight > 0 {
        weight -= (weight + 64) >> 7;
    }
    ((weight + 4) >> 3) as i8
}

/// Inverse of store_weight (restore_weight).
#[inline]
pub fn restore_weight(weight: i8) -> i32 {
    let mut result = weight as i32 * 8;
    if result > 0 {
        result += (result + 64) >> 7;
    }
    result
}

/// apply_weight(): ((weight * sample) + 512) >> 10 with exact (64-bit) arithmetic. This is
/// identical to both C variants (apply_weight_i / apply_weight_f) for all inputs where the
/// C code does not overflow 32 bits, and to the x86-64 assembly versions.
#[inline(always)]
pub fn apply_weight(weight: i32, sample: i32) -> i32 {
    ((weight as i64 * sample as i64 + 512) >> 10) as i32
}

/// update_weight() macro: the sign-sign LMS step. If both the prediction source and the
/// residual are non-zero, add `delta` when their signs agree and subtract it otherwise
/// (`s` is 0 or -1, and `(delta ^ s) - s` is `delta` or `-delta`).
#[inline(always)]
pub fn update_weight(weight: &mut i32, delta: i32, source: i32, result: i32) {
    if source != 0 && result != 0 {
        let s = (source ^ result) >> 31;
        *weight = (delta ^ s).wrapping_add(weight.wrapping_sub(s));
    }
}

/// update_weight_clip() macro: as [`update_weight`], but the weight is clipped to
/// +/-1024 (used by the cross-channel terms -1..-3).
#[inline(always)]
pub fn update_weight_clip(weight: &mut i32, delta: i32, source: i32, result: i32) {
    if source != 0 && result != 0 {
        let s = (source ^ result) >> 31;
        let mut w = (*weight ^ s).wrapping_add(delta.wrapping_sub(s));
        if w > 1024 {
            w = 1024;
        }
        *weight = (w ^ s).wrapping_sub(s);
    }
}

/// Block checksum over 16-bit little-endian words (WavPack 5 block checksum, the loop
/// of block_add_checksum() / WavpackVerifySingleBlock()): `csum = csum * 3 + word`,
/// starting at `0xffffffff`.
pub fn block_checksum(words: &[u8]) -> u32 {
    let mut csum: u32 = 0xffff_ffff;
    for w in words.chunks_exact(2) {
        csum = csum.wrapping_mul(3).wrapping_add(u16::from_le_bytes([w[0], w[1]]) as u32);
    }
    csum
}

/// One decorrelation pass (struct decorr_pass): its term and delta, the weights of both
/// channels, the history (`samples_*`: the last 8 samples for terms 1..=8, the last two for
/// terms 17/18, the other channel's sample for negative terms), and the scratch fields of
/// the encoder (`aweight_*`: the prediction of the current sample; `sum_*`: the running
/// weight sum the filter search uses to seed delta-0 passes).
#[derive(Clone, Copy, Debug, Default)]
pub struct DecorrPass {
    pub term: i32,
    pub delta: i32,
    pub weight_a: i32,
    pub weight_b: i32,
    pub samples_a: [i32; 8],
    pub samples_b: [i32; 8],
    pub aweight_a: i32,
    pub aweight_b: i32,
    pub sum_a: i32,
    pub sum_b: i32,
}

/// Entropy coder per-channel state (struct entropy_data): the three medians (stored
/// scaled by 16, see [`EntropyData::get_med`]), the hybrid `slow_level` (running log2
/// magnitude) and `error_limit`.
#[derive(Clone, Copy, Debug, Default)]
pub struct EntropyData {
    pub median: [u32; 3],
    pub slow_level: u32,
    pub error_limit: u32,
}

// The GET_MED / INC_MED* / DEC_MED* macros of wavpack_local.h.
impl EntropyData {
    /// Width of zone `i` (median `i` / 16, plus 1).
    #[inline(always)]
    pub fn get_med(&self, i: usize) -> u32 {
        (self.median[i] >> 4).wrapping_add(1)
    }
    #[inline(always)]
    pub fn inc_med0(&mut self) {
        self.median[0] = self.median[0].wrapping_add((self.median[0].wrapping_add(DIV0) / DIV0).wrapping_mul(5));
    }
    #[inline(always)]
    pub fn dec_med0(&mut self) {
        self.median[0] = self.median[0].wrapping_sub((self.median[0].wrapping_add(DIV0 - 2) / DIV0).wrapping_mul(2));
    }
    #[inline(always)]
    pub fn inc_med1(&mut self) {
        self.median[1] = self.median[1].wrapping_add((self.median[1].wrapping_add(DIV1) / DIV1).wrapping_mul(5));
    }
    #[inline(always)]
    pub fn dec_med1(&mut self) {
        self.median[1] = self.median[1].wrapping_sub((self.median[1].wrapping_add(DIV1 - 2) / DIV1).wrapping_mul(2));
    }
    #[inline(always)]
    pub fn inc_med2(&mut self) {
        self.median[2] = self.median[2].wrapping_add((self.median[2].wrapping_add(DIV2) / DIV2).wrapping_mul(5));
    }
    #[inline(always)]
    pub fn dec_med2(&mut self) {
        self.median[2] = self.median[2].wrapping_sub((self.median[2].wrapping_add(DIV2 - 2) / DIV2).wrapping_mul(2));
    }
}

/// Entropy coder state (struct words_data): hybrid bitrate accumulators, the bits pending
/// in the encoder (`pend_data`/`pend_count`), the merged-unary state shared by consecutive
/// residuals (`holding_one`, `holding_zero`), the zero-run counter (`zeros_acc`) and the
/// per-channel [`EntropyData`].
#[derive(Clone, Copy, Debug, Default)]
pub struct WordsData {
    pub bitrate_delta: [u32; 2],
    pub bitrate_acc: [u32; 2],
    pub pend_data: u32,
    pub holding_one: u32,
    pub zeros_acc: u32,
    pub holding_zero: u32,
    pub pend_count: u32,
    pub c: [EntropyData; 2],
}

/// Port of entropy_utils.c: update_error_limit() (hybrid mode).
///
/// Advances the bitrate accumulators by their per-sample deltas and sets each channel's
/// `error_limit`: with `HYBRID_BITRATE` relative to the channel's `slow_level` (the average
/// log2 magnitude), otherwise directly from the bitrate; with `HYBRID_BALANCE` the stereo
/// bit budget is shifted between the channels according to their levels.
pub fn update_error_limit(w: &mut WordsData, flags: u32) {
    w.bitrate_acc[0] = w.bitrate_acc[0].wrapping_add(w.bitrate_delta[0]);
    let mut bitrate_0 = (w.bitrate_acc[0] >> 16) as i32;

    if flags & MONO_DATA != 0 {
        if flags & HYBRID_BITRATE != 0 {
            let slow_log_0 = (w.c[0].slow_level.wrapping_add(SLO) >> SLS) as i32;
            if slow_log_0 - bitrate_0 > -0x100 {
                w.c[0].error_limit = wp_exp2s(slow_log_0 - bitrate_0 + 0x100) as u32;
            } else {
                w.c[0].error_limit = 0;
            }
        } else {
            w.c[0].error_limit = wp_exp2s(bitrate_0) as u32;
        }
    } else {
        w.bitrate_acc[1] = w.bitrate_acc[1].wrapping_add(w.bitrate_delta[1]);
        let mut bitrate_1 = (w.bitrate_acc[1] >> 16) as i32;

        if flags & HYBRID_BITRATE != 0 {
            let slow_log_0 = (w.c[0].slow_level.wrapping_add(SLO) >> SLS) as i32;
            let slow_log_1 = (w.c[1].slow_level.wrapping_add(SLO) >> SLS) as i32;

            if flags & HYBRID_BALANCE != 0 {
                let balance = (slow_log_1 - slow_log_0 + bitrate_1 + 1) >> 1;
                if balance > bitrate_0 {
                    bitrate_1 = bitrate_0 * 2;
                    bitrate_0 = 0;
                } else if -balance > bitrate_0 {
                    bitrate_0 *= 2;
                    bitrate_1 = 0;
                } else {
                    bitrate_1 = bitrate_0 + balance;
                    bitrate_0 -= balance;
                }
            }

            if slow_log_0 - bitrate_0 > -0x100 {
                w.c[0].error_limit = wp_exp2s(slow_log_0 - bitrate_0 + 0x100) as u32;
            } else {
                w.c[0].error_limit = 0;
            }
            if slow_log_1 - bitrate_1 > -0x100 {
                w.c[1].error_limit = wp_exp2s(slow_log_1 - bitrate_1 + 0x100) as u32;
            } else {
                w.c[1].error_limit = 0;
            }
        } else {
            w.c[0].error_limit = wp_exp2s(bitrate_0) as u32;
            w.c[1].error_limit = wp_exp2s(bitrate_1) as u32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_exp_roundtrip_small() {
        for v in -300..300 {
            let e = wp_exp2s(wp_log2s(v));
            assert!((e - v).abs() <= 2, "{v} -> {e}");
        }
    }
}
