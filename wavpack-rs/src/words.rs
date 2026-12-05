// WavPack entropy coder, ported to Rust from WavPack 5.8.1
// (read_words.c, write_words.c and the metadata parts of entropy_utils.c).
// Copyright (c) 1998 - 2013 Conifer Software. All Rights Reserved.
// Copyright (c) 1998 - 2025 David Bryant. All Rights Reserved.
// Distributed under the BSD Software License (BSD-3-Clause); see
// the LICENSE file for the full license text.
// Rust port and further development: Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic). Licensed under the same BSD-3-Clause terms.

//! Adaptive Golomb-like entropy coding of residuals (with the hybrid extensions).
//!
//! # Code structure
//!
//! For each residual `v` the coder works on its magnitude `|v|` (as `!v` for negative
//! values, so that -1 maps to 0) and the channel's three medians `m0, m1, m2` (see
//! `EntropyData::get_med`):
//!
//! * the *zone* (`ones_count`): 0 if `|v| < m0`, 1 if `< m0 + m1`, 2 if `< m0 + m1 + m2`,
//!   otherwise `2 + (|v| - m0 - m1) / m2`; the medians of the zones passed through are
//!   raised and the one of the final zone is lowered (zones beyond 2 raise `m2`);
//! * the zone is sent as a unary run of 1 bits; runs of 16 or more use an escape
//!   (`LIMIT_ONES`): 16 ones, then the excess as an Elias-gamma-like count;
//! * the offset within the zone, `0..=high-low`, as a truncated binary code (`read_code()`:
//!   `bitcount - 1` bits, plus one more bit for the upper part of the range);
//! * the sign bit.
//!
//! The unary prefixes of consecutive residuals are merged: a run of `r` ones codes the
//! current zone as `r >> 1` (plus one carried over from the previous run) and, in its low
//! bit, whether the next residual's zone is non-zero. When it is zero (`holding_zero`) the
//! next residual is sent without any prefix. The encoder therefore delays every residual's
//! bits until the next one is known (`holding_one`, `holding_zero`, `pend_data`,
//! `pend_count`), and `flush_word()` writes them out.
//!
//! When the signal is very quiet (`median[0] < 2` for both channels, nothing held) the
//! coder sends the number of zero residuals that follow as one Elias-gamma-like count
//! (`zeros_acc`; a single 0 bit when there are none) before the next non-zero residual; a
//! run of zeros resets the medians.
//!
//! # Hybrid mode
//!
//! `send_word()` / `get_word()` additionally handle a per-channel `error_limit`
//! (`update_error_limit()`): instead of the exact offset, the encoder narrows the zone by
//! binary search (one bit per halving) until it is no wider than the limit and the decoder
//! reconstructs its midpoint; the exact offset within the final interval goes to the
//! correction stream. `slow_level` tracks the average log2 magnitude for `HYBRID_BITRATE`.
//!
//! # C correspondence
//!
//! Decoder: read_words.c (`get_words_lossless()`, `get_word()`, `read_code()`, and the
//! inlined `getbits` loops for the escape codes); encoder: write_words.c (`send_word()`,
//! `send_words_lossless()`, `flush_word()`, `nosend_word()`, `scan_word()`,
//! `word_set_bitrate()`); metadata: entropy_utils.c (`init_words()`,
//! `read/write_entropy_vars()`, `read/write_hybrid_profile()`).

use crate::bits::{BitReader, BitWriter};
use crate::utils::*;

// ------------------------------------------------------------------------------------------
// decoder
// ------------------------------------------------------------------------------------------

/// Port of read_words.c: read_code(): read a value 0..=maxcode with the minimum number of
/// bits (truncated binary: values below `extras` use `bitcount - 1` bits).
#[inline(always)]
pub fn read_code(bs: &mut BitReader, maxcode: u32) -> u32 {
    if maxcode < 2 {
        return if maxcode != 0 { bs.getbit() } else { 0 };
    }
    let bitcount = count_bits(maxcode);
    let extras = ((1u64 << bitcount) - maxcode as u64 - 1) as u32;
    bs.fill(bitcount);
    let sr = bs.peek();
    let mut code = (sr as u32) & bitmask(bitcount - 1);
    if code >= extras {
        code = (code << 1).wrapping_sub(extras).wrapping_add(((sr >> (bitcount - 1)) & 1) as u32);
        bs.consume(bitcount);
    } else {
        bs.consume(bitcount - 1);
    }
    code
}

/// Read an Elias-gamma-like count (used for zero runs and long ones runs).
/// Returns None for the "33 ones" error condition.
#[inline]
fn read_escape_count(bs: &mut BitReader) -> Option<u32> {
    let mut cbits = 0u32;
    while cbits < 33 && bs.getbit() != 0 {
        cbits += 1;
    }
    if cbits == 33 {
        return None;
    }
    if cbits < 2 {
        Some(cbits)
    } else {
        let mut mask = 1u32;
        let mut v = 0u32;
        cbits -= 1;
        while cbits > 0 {
            if bs.getbit() != 0 {
                v |= mask;
            }
            mask = mask.wrapping_shl(1);
            cbits -= 1;
        }
        Some(v | mask)
    }
}

/// Count of ones before the next zero, with the LIMIT_ONES escape. None means EOF/error.
#[inline(always)]
fn read_ones_count(bs: &mut BitReader) -> Option<u32> {
    bs.fill(LIMIT_ONES + 1);
    let ones = (!bs.peek()).trailing_zeros();
    if ones < LIMIT_ONES {
        bs.consume(ones + 1);
        return Some(ones);
    }
    bs.consume(LIMIT_ONES);
    let mut ones_count = LIMIT_ONES;
    while ones_count < LIMIT_ONES + 1 && bs.getbit() != 0 {
        ones_count += 1;
    }
    if ones_count == LIMIT_ONES + 1 {
        return None;
    }
    // ones_count == LIMIT_ONES: escape code follows
    let c = read_escape_count(bs)?;
    Some(c.wrapping_add(LIMIT_ONES))
}

/// Port of read_words.c: get_words_lossless(): decode `nsamples` (mono) or `nsamples` pairs
/// (stereo) of residuals.
/// Returns the number of complete samples decoded (less than requested means error).
pub fn get_words_lossless(w: &mut WordsData, flags: u32, bs: &mut BitReader, buffer: &mut [i32], nsamples: usize) -> usize {
    let mono = flags & MONO_DATA != 0;
    let total = if mono { nsamples } else { nsamples * 2 };
    let mut csamples = 0usize;

    if total > 0 && !bs.is_open() {
        for v in buffer[..total].iter_mut() {
            *v = 0;
        }
        return nsamples;
    }

    while csamples < total {
        let mut ci = if mono { 0 } else { csamples & 1 };

        if w.holding_zero != 0 {
            w.holding_zero = 0;
            let low = read_code(bs, w.c[ci].get_med(0).wrapping_sub(1));
            w.c[ci].dec_med0();
            buffer[csamples] = if bs.getbit() != 0 { !(low as i32) } else { low as i32 };
            csamples += 1;
            if csamples == total {
                break;
            }
            if !mono {
                ci = csamples & 1;
            }
        }

        if w.c[0].median[0] < 2 && w.holding_one == 0 && w.c[1].median[0] < 2 {
            if w.zeros_acc != 0 {
                w.zeros_acc -= 1;
                if w.zeros_acc != 0 {
                    buffer[csamples] = 0;
                    csamples += 1;
                    continue;
                }
            } else {
                match read_escape_count(bs) {
                    None => break,
                    Some(z) => w.zeros_acc = z,
                }
                if w.zeros_acc != 0 {
                    w.c[0].median = [0; 3];
                    w.c[1].median = [0; 3];
                    buffer[csamples] = 0;
                    csamples += 1;
                    continue;
                }
            }
        }

        let mut ones_count = match read_ones_count(bs) {
            None => break,
            Some(o) => o,
        };

        let low_h = w.holding_one;
        w.holding_one = ones_count & 1;
        w.holding_zero = !ones_count & 1;
        ones_count = (ones_count >> 1).wrapping_add(low_h);

        let c = &mut w.c[ci];
        let (mut low, high);
        if ones_count == 0 {
            low = 0;
            high = c.get_med(0).wrapping_sub(1);
            c.dec_med0();
        } else {
            low = c.get_med(0);
            c.inc_med0();
            if ones_count == 1 {
                high = low.wrapping_add(c.get_med(1)).wrapping_sub(1);
                c.dec_med1();
            } else {
                low = low.wrapping_add(c.get_med(1));
                c.inc_med1();
                if ones_count == 2 {
                    high = low.wrapping_add(c.get_med(2)).wrapping_sub(1);
                    c.dec_med2();
                } else {
                    low = low.wrapping_add((ones_count - 2).wrapping_mul(c.get_med(2)));
                    high = low.wrapping_add(c.get_med(2)).wrapping_sub(1);
                    c.inc_med2();
                }
            }
        }

        low = low.wrapping_add(read_code(bs, high.wrapping_sub(low)));
        buffer[csamples] = if bs.getbit() != 0 { !(low as i32) } else { low as i32 };
        csamples += 1;
    }

    if mono { csamples } else { csamples / 2 }
}

/// Sentinel returned by get_word() on end-of-data / error.
pub const WORD_EOF: i32 = i32::MIN;

/// Port of read_words.c: get_word(): general (hybrid capable) single-word decoder. `wvc` is the correction stream
/// (if any); the correction value is written to `correction`.
pub fn get_word(
    w: &mut WordsData,
    flags: u32,
    bs: &mut BitReader,
    wvc: Option<&mut BitReader>,
    chan: usize,
    correction: Option<&mut i32>,
) -> i32 {
    if !bs.is_open() {
        return WORD_EOF;
    }
    let mut corr_out = 0i32;

    if w.c[0].median[0] & !1 == 0 && w.holding_zero == 0 && w.holding_one == 0 && w.c[1].median[0] & !1 == 0 {
        if w.zeros_acc != 0 {
            w.zeros_acc -= 1;
            if w.zeros_acc != 0 {
                let c = &mut w.c[chan];
                c.slow_level = c.slow_level.wrapping_sub(c.slow_level.wrapping_add(SLO) >> SLS);
                if let Some(cr) = correction {
                    *cr = 0;
                }
                return 0;
            }
        } else {
            match read_escape_count(bs) {
                None => return WORD_EOF,
                Some(z) => w.zeros_acc = z,
            }
            if w.zeros_acc != 0 {
                let c = &mut w.c[chan];
                c.slow_level = c.slow_level.wrapping_sub(c.slow_level.wrapping_add(SLO) >> SLS);
                w.c[0].median = [0; 3];
                w.c[1].median = [0; 3];
                if let Some(cr) = correction {
                    *cr = 0;
                }
                return 0;
            }
        }
    }

    let mut ones_count;
    if w.holding_zero != 0 {
        ones_count = 0;
        w.holding_zero = 0;
    } else {
        ones_count = match read_ones_count(bs) {
            None => return WORD_EOF,
            Some(o) => o,
        };
        if w.holding_one != 0 {
            w.holding_one = ones_count & 1;
            ones_count = (ones_count >> 1).wrapping_add(1);
        } else {
            w.holding_one = ones_count & 1;
            ones_count >>= 1;
        }
        w.holding_zero = !w.holding_one & 1;
    }

    if flags & HYBRID_FLAG != 0 && chan == 0 {
        update_error_limit(w, flags);
    }

    let c = &mut w.c[chan];
    let (mut low, mut high);
    if ones_count == 0 {
        low = 0;
        high = c.get_med(0).wrapping_sub(1);
        c.dec_med0();
    } else {
        low = c.get_med(0);
        c.inc_med0();
        if ones_count == 1 {
            high = low.wrapping_add(c.get_med(1)).wrapping_sub(1);
            c.dec_med1();
        } else {
            low = low.wrapping_add(c.get_med(1));
            c.inc_med1();
            if ones_count == 2 {
                high = low.wrapping_add(c.get_med(2)).wrapping_sub(1);
                c.dec_med2();
            } else {
                low = low.wrapping_add((ones_count - 2).wrapping_mul(c.get_med(2)));
                high = low.wrapping_add(c.get_med(2)).wrapping_sub(1);
                c.inc_med2();
            }
        }
    }

    low &= 0x7fff_ffff;
    high &= 0x7fff_ffff;
    if low > high {
        high = low;
    }

    let mut mid = (high.wrapping_add(low).wrapping_add(1)) >> 1;

    if c.error_limit == 0 {
        mid = read_code(bs, high - low).wrapping_add(low);
    } else {
        while high - low > c.error_limit {
            if bs.getbit() != 0 {
                low = mid;
                mid = (high.wrapping_add(low).wrapping_add(1)) >> 1;
            } else {
                high = mid.wrapping_sub(1);
                mid = (high.wrapping_add(low).wrapping_add(1)) >> 1;
            }
        }
    }

    let sign = bs.getbit();

    if let Some(wvc) = wvc {
        if wvc.is_open() && c.error_limit != 0 {
            let value = read_code(wvc, high - low).wrapping_add(low);
            corr_out = if sign != 0 { mid.wrapping_sub(value) as i32 } else { value.wrapping_sub(mid) as i32 };
        }
    }

    if flags & HYBRID_BITRATE != 0 {
        c.slow_level = c.slow_level.wrapping_sub(c.slow_level.wrapping_add(SLO) >> SLS);
        c.slow_level = c.slow_level.wrapping_add(wp_log2(mid) as u32);
    }

    if let Some(cr) = correction {
        *cr = corr_out;
    }

    if sign != 0 { !(mid as i32) } else { mid as i32 }
}

/// Port of entropy_utils.c: read_entropy_vars(): the medians from `ID_ENTROPY_VARS`
/// (16-bit log2 values). Returns false for a payload of the wrong size.
pub fn read_entropy_vars(w: &mut WordsData, flags: u32, data: &[u8]) -> bool {
    let expect = if flags & MONO_DATA != 0 { 6 } else { 12 };
    if data.len() != expect {
        return false;
    }
    let rd = |i: usize| wp_exp2s(data[i] as i32 + ((data[i + 1] as i32) << 8)) as u32;
    w.c[0].median = [rd(0), rd(2), rd(4)];
    if flags & MONO_DATA == 0 {
        w.c[1].median = [rd(6), rd(8), rd(10)];
    }
    true
}

/// Port of entropy_utils.c: read_hybrid_profile(): slow levels, bitrate accumulators and
/// (optional) bitrate deltas from `ID_HYBRID_PROFILE`. Returns false if malformed.
pub fn read_hybrid_profile(w: &mut WordsData, flags: u32, data: &[u8]) -> bool {
    let mono = flags & MONO_DATA != 0;
    let step = if mono { 2 } else { 4 };
    let mut p = 0usize;
    let end = data.len();
    let rd = |i: usize| data[i] as i32 + ((data[i + 1] as i32) << 8);

    if flags & HYBRID_BITRATE != 0 {
        if p + step > end {
            return false;
        }
        w.c[0].slow_level = wp_exp2s(rd(p)) as u32;
        p += 2;
        if !mono {
            w.c[1].slow_level = wp_exp2s(rd(p)) as u32;
            p += 2;
        }
    }

    if p + step > end {
        return false;
    }
    w.bitrate_acc[0] = (rd(p) as u32) << 16;
    p += 2;
    if !mono {
        w.bitrate_acc[1] = (rd(p) as u32) << 16;
        p += 2;
    }

    if p < end {
        if p + step > end {
            return false;
        }
        w.bitrate_delta[0] = wp_exp2s(rd(p) as i16 as i32) as u32;
        p += 2;
        if !mono {
            w.bitrate_delta[1] = wp_exp2s(rd(p) as i16 as i32) as u32;
            p += 2;
        }
        if p < end {
            return false;
        }
    } else {
        w.bitrate_delta = [0, 0];
    }
    true
}

// ------------------------------------------------------------------------------------------
// encoder
// ------------------------------------------------------------------------------------------

/// Port of entropy_utils.c: word_set_bitrate() (hybrid): split the target bits per sample
/// (8.8 fixed point) into the per-channel bitrate accumulators.
pub fn word_set_bitrate(w: &mut WordsData, flags: u32, bits: u32) {
    let (mut bitrate_0, mut bitrate_1): (i32, i32);
    let bits = bits as i32;
    if flags & HYBRID_BITRATE != 0 {
        if flags & FALSE_STEREO != 0 {
            bitrate_0 = if (bits * 2 - 512) < 568 { 0 } else { (bits * 2 - 512) - 568 };
        } else {
            bitrate_0 = if bits < 568 { 0 } else { bits - 568 };
        }
        if flags & MONO_DATA == 0 {
            if flags & HYBRID_BALANCE != 0 {
                bitrate_1 = if flags & JOINT_STEREO != 0 { 256 } else { 0 };
            } else {
                bitrate_1 = bitrate_0;
                if flags & JOINT_STEREO != 0 {
                    if bitrate_0 < 128 {
                        bitrate_1 += bitrate_0;
                        bitrate_0 = 0;
                    } else {
                        bitrate_0 -= 128;
                        bitrate_1 += 128;
                    }
                }
            }
        } else {
            bitrate_1 = 0;
        }
    } else {
        bitrate_0 = 0;
        bitrate_1 = 0;
    }
    w.bitrate_acc[0] = (bitrate_0 << 16) as u32;
    w.bitrate_acc[1] = (bitrate_1 << 16) as u32;
}

/// Port of entropy_utils.c: init_words(): reset the coder state (and set the bitrate in
/// hybrid mode).
pub fn init_words(w: &mut WordsData, flags: u32, bits: u32) {
    *w = WordsData::default();
    if flags & HYBRID_FLAG != 0 {
        word_set_bitrate(w, flags, bits);
    }
}

/// Port of entropy_utils.c: write_entropy_vars(): returns the metadata payload, and re-reads
/// it like the C code so the encoder continues with the quantised medians the decoder will
/// see.
pub fn write_entropy_vars(w: &mut WordsData, flags: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(12);
    let chans = if flags & MONO_DATA != 0 { 1 } else { 2 };
    for ch in 0..chans {
        for m in 0..3 {
            let temp = wp_log2(w.c[ch].median[m]);
            out.push(temp as u8);
            out.push((temp >> 8) as u8);
        }
    }
    read_entropy_vars(w, flags, &out);
    out
}

/// Port of entropy_utils.c: write_hybrid_profile() (re-read, like write_entropy_vars()).
pub fn write_hybrid_profile(w: &mut WordsData, flags: u32, bits: u32) -> Vec<u8> {
    word_set_bitrate(w, flags, bits);
    let mono = flags & MONO_DATA != 0;
    let mut out = Vec::with_capacity(12);
    let put = |v: i32, out: &mut Vec<u8>| {
        out.push(v as u8);
        out.push((v >> 8) as u8);
    };
    if flags & HYBRID_BITRATE != 0 {
        put(wp_log2s(w.c[0].slow_level as i32), &mut out);
        if !mono {
            put(wp_log2s(w.c[1].slow_level as i32), &mut out);
        }
    }
    put((w.bitrate_acc[0] >> 16) as i32, &mut out);
    if !mono {
        put((w.bitrate_acc[1] >> 16) as i32, &mut out);
    }
    if (w.bitrate_delta[0] | w.bitrate_delta[1]) != 0 {
        put(wp_log2s(w.bitrate_delta[0] as i32), &mut out);
        if !mono {
            put(wp_log2s(w.bitrate_delta[1] as i32), &mut out);
        }
    }
    read_hybrid_profile(w, flags, &out);
    out
}

/// Port of write_words.c: flush_word(): write the held ones / zero and the pending code bits.
#[inline(always)]
pub fn flush_word(w: &mut WordsData, bs: &mut BitWriter) {
    if w.zeros_acc != 0 || w.holding_one >= LIMIT_ONES {
        // by value, so that a caller's local state never has its address taken
        let (nw, nb) = flush_word_long(*w, std::mem::take(bs));
        *w = nw;
        *bs = nb;
        return;
    }
    // Common case: fewer than LIMIT_ONES ones, then the held zero (if any), as one putbits
    // (bitmask(n) has bit n clear, so the zero comes for free), then the pending code bits.
    let nbits = w.holding_one + (w.holding_zero != 0) as u32;
    if nbits != 0 {
        if bs.is_dirty() {
            bs.putbits(bitmask(w.holding_one), nbits);
        } else {
            bs.append(bitmask(w.holding_one) as u64, nbits);
        }
        w.holding_one = 0;
        w.holding_zero = 0;
    }
    if w.pend_count != 0 {
        bs.putbits(w.pend_data, w.pend_count);
        w.pend_data = 0;
        w.pend_count = 0;
    }
}

/// flush_word() for the rare cases: pending zero runs and long runs of ones.
#[cold]
#[inline(never)]
fn flush_word_long(mut w: WordsData, mut bs: BitWriter) -> (WordsData, BitWriter) {
    flush_word_long_ref(&mut w, &mut bs);
    (w, bs)
}

fn flush_word_long_ref(w: &mut WordsData, bs: &mut BitWriter) {
    if w.zeros_acc != 0 {
        let mut cbits = count_bits(w.zeros_acc);
        while cbits > 0 {
            bs.putbit_1();
            cbits -= 1;
        }
        bs.putbit_0();
        while w.zeros_acc > 1 {
            bs.putbit(w.zeros_acc & 1);
            w.zeros_acc >>= 1;
        }
        w.zeros_acc = 0;
    }

    if w.holding_one != 0 {
        if w.holding_one >= LIMIT_ONES {
            bs.putbits((1u32 << LIMIT_ONES) - 1, LIMIT_ONES + 1);
            w.holding_one -= LIMIT_ONES;
            let mut cbits = count_bits(w.holding_one);
            while cbits > 0 {
                bs.putbit_1();
                cbits -= 1;
            }
            bs.putbit_0();
            while w.holding_one > 1 {
                bs.putbit(w.holding_one & 1);
                w.holding_one >>= 1;
            }
            w.holding_zero = 0;
        } else {
            bs.putbits(bitmask(w.holding_one), w.holding_one);
        }
        w.holding_one = 0;
    }

    if w.holding_zero != 0 {
        bs.putbit_0();
        w.holding_zero = 0;
    }

    if w.pend_count != 0 {
        bs.putbits(w.pend_data, w.pend_count);
        w.pend_data = 0;
        w.pend_count = 0;
    }
}

/// Common median-zone classification for the encoder. Returns (ones_count, low, high).
#[inline(always)]
fn encode_zone(c: &mut EntropyData, value: i32) -> (u32, u32, u32) {
    let ones_count;
    let mut low;
    let high;
    if value < c.get_med(0) as i32 {
        ones_count = 0;
        low = 0;
        high = c.get_med(0).wrapping_sub(1);
        c.dec_med0();
    } else {
        low = c.get_med(0);
        c.inc_med0();
        if (value as u32).wrapping_sub(low) < c.get_med(1) {
            ones_count = 1;
            high = low.wrapping_add(c.get_med(1)).wrapping_sub(1);
            c.dec_med1();
        } else {
            low = low.wrapping_add(c.get_med(1));
            c.inc_med1();
            if (value as u32).wrapping_sub(low) < c.get_med(2) {
                ones_count = 2;
                high = low.wrapping_add(c.get_med(2)).wrapping_sub(1);
                c.dec_med2();
            } else {
                ones_count = 2 + (value as u32).wrapping_sub(low) / c.get_med(2);
                low = low.wrapping_add((ones_count - 2).wrapping_mul(c.get_med(2)));
                high = low.wrapping_add(c.get_med(2)).wrapping_sub(1);
                c.inc_med2();
            }
        }
    }
    (ones_count, low, high)
}

/// Port of write_words.c: send_words_lossless(): encode a buffer of mono samples or
/// interleaved stereo pairs.
///
/// The coder state and the bit writer are worked on as local copies, so that (with every
/// rare path taking its arguments by value) their hot fields stay in registers instead of
/// being reloaded and stored for every residual. A branch-free formulation of the zone
/// selection was tried as well; it executes more instructions than the mispredictions it
/// saves (the zones are equiprobable by design, but the branchy code is short), so the
/// per-residual logic stays a line-by-line port of write_words.c.
pub fn send_words_lossless(w: &mut WordsData, flags: u32, bs: &mut BitWriter, buffer: &[i32], nsamples: usize) {
    let mut ww = *w;
    let mut b = std::mem::take(bs);
    if flags & MONO_DATA != 0 {
        for &v in &buffer[..nsamples] {
            send_word_lossless::<0>(&mut ww, &mut b, v);
        }
    } else {
        for p in buffer[..nsamples * 2].chunks_exact(2) {
            send_word_lossless::<0>(&mut ww, &mut b, p[0]);
            send_word_lossless::<1>(&mut ww, &mut b, p[1]);
        }
    }
    *w = ww;
    *bs = b;
}

/// One residual of send_words_lossless() for channel `CH` (write_words.c's loop body).
#[inline(always)]
fn send_word_lossless<const CH: usize>(w: &mut WordsData, bs: &mut BitWriter, v: i32) {
    let mut value = v;
    let sign = (value < 0) as u32;

    if w.c[0].median[0] < 2 && w.holding_zero == 0 && w.c[1].median[0] < 2 {
        if w.zeros_acc != 0 {
            if value != 0 {
                flush_word(w, bs);
            } else {
                w.zeros_acc += 1;
                return;
            }
        } else if value != 0 {
            bs.putbit_0();
        } else {
            w.c[0].median = [0; 3];
            w.c[1].median = [0; 3];
            w.zeros_acc = 1;
            return;
        }
    }

    if sign != 0 {
        value = !value;
    }

    let (mut ones_count, low, high) = encode_zone(&mut w.c[CH], value);

    if w.holding_zero != 0 {
        if ones_count != 0 {
            w.holding_one += 1;
        }
        flush_word(w, bs);
        if ones_count != 0 {
            w.holding_zero = 1;
            ones_count -= 1;
        } else {
            w.holding_zero = 0;
        }
    } else {
        w.holding_zero = 1;
    }

    w.holding_one = ones_count.wrapping_mul(2);

    if high != low {
        let maxcode = high.wrapping_sub(low);
        let code = (value as u32).wrapping_sub(low);
        let bitcount = count_bits(maxcode);
        let extras = bitset(bitcount).wrapping_sub(maxcode).wrapping_sub(1);
        if code < extras {
            w.pend_data |= code.wrapping_shl(w.pend_count);
            w.pend_count += bitcount - 1;
        } else {
            w.pend_data |= (code.wrapping_add(extras) >> 1).wrapping_shl(w.pend_count);
            w.pend_count += bitcount - 1;
            w.pend_data |= (code.wrapping_add(extras) & 1).wrapping_shl(w.pend_count);
            w.pend_count += 1;
        }
    }

    w.pend_data |= sign.wrapping_shl(w.pend_count);
    w.pend_count += 1;

    if w.holding_zero == 0 {
        flush_word(w, bs);
    }
}

/// Port of write_words.c: send_word(): general (hybrid capable) single-word encoder. Returns the value actually
/// stored (used as predictor feedback in lossy mode).
pub fn send_word(
    w: &mut WordsData,
    flags: u32,
    bs: &mut BitWriter,
    wvc: Option<&mut BitWriter>,
    mut value: i32,
    chan: usize,
) -> i32 {
    let sign = (value < 0) as u32;

    if w.c[0].median[0] < 2 && w.holding_zero == 0 && w.c[1].median[0] < 2 {
        if w.zeros_acc != 0 {
            if value != 0 {
                flush_word(w, bs);
            } else {
                let c = &mut w.c[chan];
                c.slow_level = c.slow_level.wrapping_sub(c.slow_level.wrapping_add(SLO) >> SLS);
                w.zeros_acc += 1;
                return 0;
            }
        } else if value != 0 {
            bs.putbit_0();
        } else {
            let c = &mut w.c[chan];
            c.slow_level = c.slow_level.wrapping_sub(c.slow_level.wrapping_add(SLO) >> SLS);
            w.c[0].median = [0; 3];
            w.c[1].median = [0; 3];
            w.zeros_acc = 1;
            return 0;
        }
    }

    if sign != 0 {
        value = !value;
    }

    if flags & HYBRID_FLAG != 0 && chan == 0 {
        update_error_limit(w, flags);
    }

    let (mut ones_count, mut low, mut high) = encode_zone(&mut w.c[chan], value);
    let mut mid = (high.wrapping_add(low).wrapping_add(1)) >> 1;

    if w.holding_zero != 0 {
        if ones_count != 0 {
            w.holding_one += 1;
        }
        flush_word(w, bs);
        if ones_count != 0 {
            w.holding_zero = 1;
            ones_count -= 1;
        } else {
            w.holding_zero = 0;
        }
    } else {
        w.holding_zero = 1;
    }

    w.holding_one = ones_count.wrapping_mul(2);
    let error_limit = w.c[chan].error_limit;

    if error_limit == 0 {
        if high != low {
            let maxcode = high.wrapping_sub(low);
            let code = (value as u32).wrapping_sub(low);
            let bitcount = count_bits(maxcode);
            let extras = bitset(bitcount).wrapping_sub(maxcode).wrapping_sub(1);
            if code < extras {
                w.pend_data |= code.wrapping_shl(w.pend_count);
                w.pend_count += bitcount - 1;
            } else {
                w.pend_data |= (code.wrapping_add(extras) >> 1).wrapping_shl(w.pend_count);
                w.pend_count += bitcount - 1;
                w.pend_data |= (code.wrapping_add(extras) & 1).wrapping_shl(w.pend_count);
                w.pend_count += 1;
            }
        }
        mid = value as u32;
    } else {
        while high.wrapping_sub(low) > error_limit {
            if value < mid as i32 {
                high = mid.wrapping_sub(1);
                mid = (high.wrapping_add(low).wrapping_add(1)) >> 1;
                w.pend_count += 1;
            } else {
                low = mid;
                mid = (high.wrapping_add(low).wrapping_add(1)) >> 1;
                w.pend_data |= bitset(w.pend_count);
                w.pend_count += 1;
            }
        }
    }

    w.pend_data |= sign.wrapping_shl(w.pend_count);
    w.pend_count += 1;

    if w.holding_zero == 0 {
        flush_word(w, bs);
    }

    if let Some(wvc) = wvc {
        if error_limit != 0 {
            let code = (value as u32).wrapping_sub(low);
            let maxcode = high.wrapping_sub(low);
            let bitcount = count_bits(maxcode);
            let extras = bitset(bitcount).wrapping_sub(maxcode).wrapping_sub(1);
            if bitcount != 0 {
                if code < extras {
                    wvc.putbits(code, bitcount - 1);
                } else {
                    wvc.putbits(code.wrapping_add(extras) >> 1, bitcount - 1);
                    wvc.putbit(code.wrapping_add(extras) & 1);
                }
            }
        }
    }

    if flags & HYBRID_BITRATE != 0 {
        let c = &mut w.c[chan];
        c.slow_level = c.slow_level.wrapping_sub(c.slow_level.wrapping_add(SLO) >> SLS);
        c.slow_level = c.slow_level.wrapping_add(wp_log2(mid) as u32);
    }

    if sign != 0 { !(mid as i32) } else { mid as i32 }
}

/// Port of write_words.c: nosend_word(): like send_word() but writes nothing (used to
/// estimate hybrid noise).
pub fn nosend_word(w: &mut WordsData, flags: u32, mut value: i32, chan: usize) -> i32 {
    let sign = value < 0;
    if sign {
        value = !value;
    }
    if flags & HYBRID_FLAG != 0 && chan == 0 {
        update_error_limit(w, flags);
    }
    let c = &mut w.c[chan];
    let (mut low, mut high);
    if value < c.get_med(0) as i32 {
        low = 0;
        high = c.get_med(0).wrapping_sub(1);
        c.dec_med0();
    } else {
        low = c.get_med(0);
        c.inc_med0();
        if (value as u32).wrapping_sub(low) < c.get_med(1) {
            high = low.wrapping_add(c.get_med(1)).wrapping_sub(1);
            c.dec_med1();
        } else {
            low = low.wrapping_add(c.get_med(1));
            c.inc_med1();
            if (value as u32).wrapping_sub(low) < c.get_med(2) {
                high = low.wrapping_add(c.get_med(2)).wrapping_sub(1);
                c.dec_med2();
            } else {
                let ones_count = 2 + (value as u32).wrapping_sub(low) / c.get_med(2);
                low = low.wrapping_add((ones_count - 2).wrapping_mul(c.get_med(2)));
                high = low.wrapping_add(c.get_med(2)).wrapping_sub(1);
                c.inc_med2();
            }
        }
    }
    let mut mid = (high.wrapping_add(low).wrapping_add(1)) >> 1;
    if c.error_limit == 0 {
        mid = value as u32;
    } else {
        while high.wrapping_sub(low) > c.error_limit {
            if value < mid as i32 {
                high = mid.wrapping_sub(1);
                mid = (high.wrapping_add(low).wrapping_add(1)) >> 1;
            } else {
                low = mid;
                mid = (high.wrapping_add(low).wrapping_add(1)) >> 1;
            }
        }
    }
    c.slow_level = c.slow_level.wrapping_sub(c.slow_level.wrapping_add(SLO) >> SLS);
    c.slow_level = c.slow_level.wrapping_add(wp_log2(mid) as u32);
    if sign { !(mid as i32) } else { mid as i32 }
}

/// The median updates of one residual (the body of write_words.c: scan_word()).
#[inline(always)]
fn scan_one(c: &mut EntropyData, value: u32) {
    if value < c.get_med(0) {
        c.dec_med0();
    } else {
        let mut low = c.get_med(0);
        c.inc_med0();
        if value.wrapping_sub(low) < c.get_med(1) {
            c.dec_med1();
        } else {
            low = low.wrapping_add(c.get_med(1));
            c.inc_med1();
            if value.wrapping_sub(low) < c.get_med(2) {
                c.dec_med2();
            } else {
                c.inc_med2();
            }
        }
    }
}

fn scan_word_pass(w: &mut WordsData, flags: u32, samples: &[i32], num_samples: usize, dir: i32) {
    let mono = flags & MONO_DATA != 0;
    let stride = if mono { 1 } else { 2 };
    for n in 0..num_samples {
        let i = if dir < 0 { num_samples - 1 - n } else { n };
        let base = i * stride;
        let value = (samples[base] as i64).unsigned_abs() as u32;
        if flags & HYBRID_BITRATE != 0 {
            let c = &mut w.c[0];
            c.slow_level = c.slow_level.wrapping_sub(c.slow_level.wrapping_add(SLO) >> SLS);
            c.slow_level = c.slow_level.wrapping_add(wp_log2(value) as u32);
        }
        scan_one(&mut w.c[0], value);
        if !mono {
            let value = (samples[base + 1] as i64).unsigned_abs() as u32;
            if flags & HYBRID_BITRATE != 0 {
                let c = &mut w.c[1];
                c.slow_level = c.slow_level.wrapping_sub(c.slow_level.wrapping_add(SLO) >> SLS);
                c.slow_level = c.slow_level.wrapping_add(wp_log2(value) as u32);
            }
            scan_one(&mut w.c[1], value);
        }
    }
}

/// Port of write_words.c: scan_word(): initialise the medians (and slow_level) by scanning
/// the residuals (repeatedly, until at least 2048 have been seen); `dir < 0` scans backwards.
pub fn scan_word(w: &mut WordsData, flags: u32, bits: u32, samples: &[i32], num_samples: usize, dir: i32) {
    init_words(w, flags, bits);
    if num_samples > 0 {
        let mut passes = 2048usize.div_ceil(num_samples);
        while passes > 0 {
            scan_word_pass(w, flags, samples, num_samples, dir);
            passes -= 1;
        }
    }
}
