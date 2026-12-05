// WavPack DSD (1-bit audio) codec, ported to Rust from WavPack 5.8.1
// (unpack_dsd.c, pack_dsd.c: "DSDPACK").
// Copyright (c) 2013 - 2024 David Bryant. All Rights Reserved.
// Distributed under the BSD Software License (BSD-3-Clause); see
// the LICENSE file for the full license text.
// Rust port and further development: Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic). Licensed under the same BSD-3-Clause terms.

//! DSD samples are bytes (8 consecutive 1-bit samples of one channel, in whatever bit order
//! the source used; the qmode flags record that order but the codec does not transform it).
//! Three block encodings exist: 0 = raw bytes, 1 = "fast" (context-modelled range coder over
//! bytes), 3 = "high" (bit-wise adaptive filter + range coder).
//!
//! The `ID_DSD_BLOCK` payload is: one byte with the `log2` of the rate multiplier (the
//! header's sample-rate field holds the base rate), one mode byte, then the mode's data:
//!
//! * **raw (0)**: the bytes as they are (the encoder's fallback when neither coder helps);
//! * **fast (1)**: a table of byte probabilities per context, where the context is the low
//!   `history_bits` bits of the channel's previous byte (the table is sent compactly:
//!   `rle_encode()` of the scaled probabilities), followed by a range-coded byte stream;
//! * **high (3)**: per channel, a cascade of one-pole low-pass filters over the bit history
//!   (with an adaptive gain, `factor`) predicts the next bit; the prediction selects an
//!   adaptive probability from `ptable` (256 bins, updated with
//!   `UP` / `DOWN` / `DECAY`), and each bit is coded with a binary range coder. Filter
//!   state and table persist from block to block (`DsdPackState`). In high mode the encoder
//!   codes each block both ways and keeps the smaller result, as pack_dsd.c does.
//!
//! The block CRC for DSD is `crc = crc * 3 + byte` over the bytes in coding order.
//!
//! C correspondence: unpack_dsd.c (`init_dsd_block()`, `decode_fast()`, `decode_high()`,
//! `unpack_dsd_samples()`), pack_dsd.c (`pack_dsd_block()`, `encode_buffer_fast()`,
//! `encode_buffer_high()`, `calculate_probabilities()`, `rle_encode()`,
//! `normalize_ptable()`, `init_ptable()`).

use crate::utils::*;
use crate::Error;

const MAX_HISTORY_BITS: u32 = 5;
const MAX_BYTES_PER_BIN: usize = 1280;

const PTABLE_BITS: u32 = 8;
const PTABLE_BINS: usize = 1 << PTABLE_BITS;
const PTABLE_MASK: i32 = (PTABLE_BINS - 1) as i32;
const INITIAL_TERM: i32 = 1536 / PTABLE_BINS as i32;
const UP: i32 = 0x010000fe;
const DOWN: i32 = 0x00010000;
const DECAY: i32 = 8;
const PRECISION: i32 = 20;
const VALUE_ONE: i32 = 1 << PRECISION;
const PRECISION_USE: i32 = 12;
const RATE_S: i32 = 20;
const MAX_PROBABILITY: i32 = 0xa0;

#[inline(always)]
fn byte_ready(high: u32, low: u32) -> bool {
    (high ^ low) & 0xff00_0000 == 0
}

/// Filter state for one channel (DSDfilters).
#[derive(Clone, Copy, Debug, Default)]
pub struct DsdFilters {
    pub value: i32,
    pub filter0: i32,
    pub filter1: i32,
    pub filter2: i32,
    pub filter3: i32,
    pub filter4: i32,
    pub filter5: i32,
    pub filter6: i32,
    pub factor: i32,
    pub byte: u32,
}

fn init_ptable(table: &mut [i32; PTABLE_BINS], rate_i: i32, rate_s: i32) {
    let mut value: i32 = 0x808000;
    let mut rate = rate_i << 8;
    let mut c = (rate + 128) >> 8;
    while c > 0 {
        value += (DOWN - value) >> DECAY;
        c -= 1;
    }
    for i in 0..PTABLE_BINS / 2 {
        table[i] = value;
        table[PTABLE_BINS - 1 - i] = 0x100ffff - value;
        if value > 0x010000 {
            rate += (rate * rate_s + 128) >> 8;
            let mut c = (rate + 64) >> 7;
            while c > 0 {
                value += (DOWN - value) >> DECAY;
                c -= 1;
            }
        }
    }
}

/// One step of the "high" mode adaptive filter after the bit has been coded.
#[inline(always)]
fn filter_update(sp: &mut DsdFilters) {
    sp.value = sp.value.wrapping_add(sp.filter6.wrapping_mul(8));
    sp.factor = sp.factor.wrapping_add(
        (((sp.value ^ sp.filter0) >> 31) | 1) & ((sp.value ^ sp.value.wrapping_sub(sp.filter6.wrapping_mul(16))) >> 31),
    );
    sp.filter1 = sp.filter1.wrapping_add(((sp.filter0 & VALUE_ONE).wrapping_sub(sp.filter1)) >> 6);
    sp.filter2 = sp.filter2.wrapping_add(((sp.filter0 & VALUE_ONE).wrapping_sub(sp.filter2)) >> 4);
    sp.filter3 = sp.filter3.wrapping_add((sp.filter2.wrapping_sub(sp.filter3)) >> 4);
    sp.filter4 = sp.filter4.wrapping_add((sp.filter3.wrapping_sub(sp.filter4)) >> 4);
    sp.value = (sp.filter4.wrapping_sub(sp.filter5)) >> 4;
    sp.filter5 = sp.filter5.wrapping_add(sp.value);
    sp.filter6 = sp.filter6.wrapping_add((sp.value.wrapping_sub(sp.filter6)) >> 3);
    sp.value = predict(sp);
}

#[inline(always)]
fn predict(sp: &DsdFilters) -> i32 {
    sp.filter1.wrapping_sub(sp.filter5).wrapping_add((sp.filter6.wrapping_mul(sp.factor)) >> 2)
}

// =========================================================================================
// decoder
// =========================================================================================

/// Per-block DSD decoder state (the `dsd` part of WavpackStream).
pub struct DsdUnpack<'a> {
    data: &'a [u8],
    pos: usize,
    mode: u8,
    pub multiplier_power: u8,
    // fast mode
    history_bins: usize,
    probabilities: Vec<[u8; 256]>,
    summed: Vec<[u16; 256]>,
    lookup: Vec<u8>,
    lookup_start: Vec<Option<usize>>,
    p0: usize,
    p1: usize,
    // range coder
    low: u32,
    high: u32,
    value: u32,
    // high mode
    ptable: [i32; PTABLE_BINS],
    filters: [DsdFilters; 2],
}

impl<'a> DsdUnpack<'a> {
    /// init_dsd_block()
    /// Port of unpack_dsd.c: init_dsd_block(): parse the `ID_DSD_BLOCK` header and set up
    /// the mode's decoder; None if malformed.
    pub fn init(flags: u32, block_samples: u32, data: &'a [u8]) -> Option<Self> {
        if data.len() < 2 || data[0] > 31 {
            return None;
        }
        let mut d = DsdUnpack {
            data,
            pos: 2,
            mode: data[1],
            multiplier_power: data[0],
            history_bins: 0,
            probabilities: Vec::new(),
            summed: Vec::new(),
            lookup: Vec::new(),
            lookup_start: Vec::new(),
            p0: 0,
            p1: 0,
            low: 0,
            high: 0xffff_ffff,
            value: 0,
            ptable: [0; PTABLE_BINS],
            filters: [DsdFilters::default(); 2],
        };
        let chans = if flags & MONO_DATA != 0 { 1 } else { 2 };
        match d.mode {
            0 => {
                if data.len() - d.pos != block_samples as usize * chans {
                    return None;
                }
                Some(d)
            }
            1 => d.init_fast().then_some(d),
            3 => d.init_high(flags).then_some(d),
            _ => None,
        }
    }

    fn next_byte(&mut self) -> Option<u8> {
        let b = *self.data.get(self.pos)?;
        self.pos += 1;
        Some(b)
    }

    fn init_fast(&mut self) -> bool {
        let Some(history_bits) = self.next_byte() else { return false };
        if self.pos == self.data.len() || history_bits as u32 > MAX_HISTORY_BITS {
            return false;
        }
        self.history_bins = 1 << history_bits;
        let bins = self.history_bins;
        let mut probs = vec![[0u8; 256]; bins];
        let max_probability = match self.next_byte() {
            Some(b) => b,
            None => return false,
        };
        if max_probability < 0xff {
            let total = 256 * bins;
            let mut outp = 0usize;
            while outp < total && self.pos < self.data.len() {
                let code = self.data[self.pos];
                self.pos += 1;
                if code > max_probability {
                    let mut zcount = (code - max_probability) as usize;
                    while outp < total && zcount > 0 {
                        probs[outp / 256][outp % 256] = 0;
                        outp += 1;
                        zcount -= 1;
                    }
                } else if code != 0 {
                    probs[outp / 256][outp % 256] = code;
                    outp += 1;
                } else {
                    break;
                }
            }
            if outp < total {
                return false;
            }
            if self.pos < self.data.len() {
                let b = self.data[self.pos];
                self.pos += 1;
                if b != 0 {
                    return false;
                }
            }
        } else if self.data.len() - self.pos > 256 * bins {
            for (b, p) in probs.iter_mut().enumerate() {
                p.copy_from_slice(&self.data[self.pos + b * 256..self.pos + b * 256 + 256]);
            }
            self.pos += 256 * bins;
        } else {
            return false;
        }

        let mut summed = vec![[0u16; 256]; bins];
        let mut lookup_start = vec![None; bins];
        let mut lookup = Vec::new();
        let mut total_summed: usize = 0;
        for bi in 0..bins {
            let mut sum_values: i32 = 0;
            for i in 0..256 {
                sum_values += probs[bi][i] as i32;
                summed[bi][i] = sum_values as u16;
            }
            if sum_values != 0 {
                total_summed += sum_values as usize;
                if total_summed > bins * MAX_BYTES_PER_BIN {
                    return false;
                }
                lookup_start[bi] = Some(lookup.len());
                for i in 0..256 {
                    for _ in 0..probs[bi][i] {
                        lookup.push(i as u8);
                    }
                }
            }
        }
        if self.data.len() - self.pos < 4 || total_summed > bins * MAX_BYTES_PER_BIN {
            return false;
        }
        for _ in 0..4 {
            self.value = (self.value << 8) | self.data[self.pos] as u32;
            self.pos += 1;
        }
        self.probabilities = probs;
        self.summed = summed;
        self.lookup = lookup;
        self.lookup_start = lookup_start;
        self.p0 = 0;
        self.p1 = 0;
        self.low = 0;
        self.high = 0xffff_ffff;
        true
    }

    fn init_high(&mut self, flags: u32) -> bool {
        let mono = flags & MONO_DATA != 0;
        if self.data.len() - self.pos < if mono { 13 } else { 20 } {
            return false;
        }
        let rate_i = self.data[self.pos] as i32;
        let rate_s = self.data[self.pos + 1] as i32;
        self.pos += 2;
        if rate_s != RATE_S {
            return false;
        }
        init_ptable(&mut self.ptable, rate_i, rate_s);
        for ch in 0..if mono { 1 } else { 2 } {
            let b = &self.data[self.pos..self.pos + 7];
            let sp = &mut self.filters[ch];
            sp.filter1 = (b[0] as i32) << (PRECISION - 8);
            sp.filter2 = (b[1] as i32) << (PRECISION - 8);
            sp.filter3 = (b[2] as i32) << (PRECISION - 8);
            sp.filter4 = (b[3] as i32) << (PRECISION - 8);
            sp.filter5 = (b[4] as i32) << (PRECISION - 8);
            sp.filter6 = 0;
            sp.factor = (b[5] as i32 & 0xff) | ((b[6] as i32) << 8 & 0xff00);
            sp.factor = ((sp.factor as u32) << 16) as i32 >> 16;
            self.pos += 7;
        }
        self.high = 0xffff_ffff;
        self.low = 0;
        for _ in 0..4 {
            self.value = (self.value << 8) | self.data[self.pos] as u32;
            self.pos += 1;
        }
        true
    }

    #[inline(always)]
    fn renorm(&mut self) {
        while byte_ready(self.high, self.low) && self.pos < self.data.len() {
            self.value = (self.value << 8) | self.data[self.pos] as u32;
            self.pos += 1;
            self.high = (self.high << 8) | 0xff;
            self.low <<= 8;
        }
    }

    fn decode_fast(&mut self, out: &mut [i32], mono: bool, crc: &mut u32) -> bool {
        let mask = self.history_bins - 1;
        for o in out.iter_mut() {
            let total = self.summed[self.p0][255] as u32;
            if total == 0 {
                return false;
            }
            let mut mult = (self.high.wrapping_sub(self.low)) / total;
            if mult == 0 {
                if self.data.len() - self.pos >= 4 {
                    for _ in 0..4 {
                        self.value = (self.value << 8) | self.data[self.pos] as u32;
                        self.pos += 1;
                    }
                }
                self.low = 0;
                self.high = 0xffff_ffff;
                mult = self.high / total;
                if mult == 0 {
                    return false;
                }
            }
            let index = (self.value.wrapping_sub(self.low)) / mult;
            if index >= total {
                return false;
            }
            let start = match self.lookup_start[self.p0] {
                Some(s) => s,
                None => return false,
            };
            let code = self.lookup[start + index as usize] as usize;
            *o = code as i32;
            if code != 0 {
                self.low = self.low.wrapping_add((self.summed[self.p0][code - 1] as u32).wrapping_mul(mult));
            }
            self.high = self.low.wrapping_add((self.probabilities[self.p0][code] as u32).wrapping_mul(mult)).wrapping_sub(1);
            *crc = crc.wrapping_add(*crc << 1).wrapping_add(code as u32);
            if mono {
                self.p0 = code & mask;
            } else {
                self.p0 = self.p1;
                self.p1 = code & mask;
            }
            self.renorm();
        }
        true
    }

    fn decode_high(&mut self, out: &mut [i32], mono: bool, crc: &mut u32) -> bool {
        let stereo = !mono;
        let frames = if stereo { out.len() / 2 } else { out.len() };
        for f in 0..frames {
            self.filters[0].value = predict(&self.filters[0]);
            if stereo {
                self.filters[1].value = predict(&self.filters[1]);
            }
            for _ in 0..8 {
                for ch in 0..if stereo { 2 } else { 1 } {
                    let idx = ((self.filters[ch].value >> (PRECISION - PRECISION_USE)) & PTABLE_MASK) as usize;
                    let p = self.ptable[idx];
                    let split = self.low.wrapping_add(((self.high.wrapping_sub(self.low)) >> 8).wrapping_mul((p >> 16) as u32));
                    if self.value <= split {
                        self.high = split;
                        self.ptable[idx] = p + ((UP - p) >> DECAY);
                        self.filters[ch].filter0 = -1;
                    } else {
                        self.low = split.wrapping_add(1);
                        self.ptable[idx] = p + ((DOWN - p) >> DECAY);
                        self.filters[ch].filter0 = 0;
                    }
                    self.renorm();
                    let sp = &mut self.filters[ch];
                    sp.byte = (sp.byte << 1) | (sp.filter0 & 1) as u32;
                    filter_update(sp);
                }
            }
            let b0 = self.filters[0].byte & 0xff;
            *crc = crc.wrapping_add(*crc << 1).wrapping_add(b0);
            let f0 = &mut self.filters[0];
            f0.factor = f0.factor.wrapping_sub((f0.factor.wrapping_add(512)) >> 10);
            if stereo {
                out[f * 2] = b0 as i32;
                let b1 = self.filters[1].byte & 0xff;
                out[f * 2 + 1] = b1 as i32;
                *crc = crc.wrapping_add(*crc << 1).wrapping_add(b1);
                let f1 = &mut self.filters[1];
                f1.factor = f1.factor.wrapping_sub((f1.factor.wrapping_add(512)) >> 10);
            } else {
                out[f] = b0 as i32;
            }
        }
        true
    }
}

/// Port of unpack_dsd.c: unpack_dsd_samples() for a whole block. Returns interleaved bytes as i32 (FALSE_STEREO expanded).
pub fn unpack_dsd_samples(mut d: DsdUnpack, flags: u32, n: usize, expected_crc: u32) -> Result<Vec<i32>, Error> {
    let mono = flags & MONO_DATA != 0;
    let nvals = if mono { n } else { n * 2 };
    let mut buf = vec![0i32; n * 2];
    let mut crc: u32 = 0xffff_ffff;
    let ok = match d.mode {
        0 => {
            let avail = d.data.len() - d.pos;
            if avail < nvals {
                false
            } else {
                for v in buf[..nvals].iter_mut() {
                    let b = d.data[d.pos];
                    d.pos += 1;
                    *v = b as i32;
                    crc = crc.wrapping_add(crc << 1).wrapping_add(b as u32);
                }
                true
            }
        }
        1 => d.decode_fast(&mut buf[..nvals], mono, &mut crc),
        _ => d.decode_high(&mut buf[..nvals], mono, &mut crc),
    };
    if !ok {
        return Err(Error::Corrupt("DSD decode error"));
    }
    if crc != expected_crc {
        return Err(Error::Crc);
    }
    if flags & FALSE_STEREO != 0 {
        for k in (0..n).rev() {
            let v = buf[k];
            buf[k * 2] = v;
            buf[k * 2 + 1] = v;
        }
    }
    if flags & MONO_FLAG != 0 {
        buf.truncate(n);
    }
    Ok(buf)
}

// =========================================================================================
// encoder
// =========================================================================================

/// Persistent per-stream DSD encoder state (ptable + filters continue across blocks).
#[derive(Clone)]
pub struct DsdPackState {
    pub ptable: Option<[i32; PTABLE_BINS]>,
    pub filters: [DsdFilters; 2],
}

impl Default for DsdPackState {
    fn default() -> Self {
        DsdPackState { ptable: None, filters: [DsdFilters::default(); 2] }
    }
}

fn rle_encode(src: &[u8], out: &mut Vec<u8>) {
    let max_rle_zeros = 0xff - MAX_PROBABILITY;
    let mut zcount = 0;
    let flush = |zcount: &mut i32, out: &mut Vec<u8>| {
        while *zcount != 0 {
            let z = (*zcount).min(max_rle_zeros);
            out.push((MAX_PROBABILITY + z) as u8);
            *zcount -= z;
        }
    };
    for &b in src {
        if b != 0 {
            flush(&mut zcount, out);
            out.push(b);
        } else {
            zcount += 1;
        }
    }
    flush(&mut zcount, out);
    out.push(0);
}

fn calculate_probabilities(hist: &[i32; 256], probs: &mut [u8; 256], prob_sums: &mut [u16; 256]) {
    let mut min_hits = i32::MAX;
    let mut max_hits = 0;
    for &h in hist.iter() {
        min_hits = min_hits.min(h);
        max_hits = max_hits.max(h);
    }
    let _ = min_hits;
    if max_hits == 0 {
        *probs = [0; 256];
        *prob_sums = [0; 256];
        return;
    }
    let mut divisor = if max_hits > MAX_PROBABILITY { ((max_hits << 8) + (MAX_PROBABILITY >> 1)) / MAX_PROBABILITY } else { 0 };
    loop {
        let mut max_value = 0;
        let mut sum_values: i32 = 0;
        for i in 0..256 {
            let value = if hist[i] != 0 {
                let v = if divisor != 0 {
                    let v = ((hist[i] << 8) + (divisor >> 1)) / divisor;
                    if v == 0 {
                        1
                    } else {
                        v
                    }
                } else {
                    hist[i]
                };
                max_value = max_value.max(v);
                v
            } else {
                0
            };
            sum_values += value;
            prob_sums[i] = sum_values as u16;
            probs[i] = value as u8;
        }
        if max_value > MAX_PROBABILITY {
            divisor += 1;
            continue;
        }
        break;
    }
}

/// Port of pack_dsd.c: encode_buffer_fast(): returns encoded bytes (starting with the mode byte) or None.
fn encode_buffer_fast(buffer: &[i32], mono: bool, crc_out: &mut u32) -> Option<Vec<u8>> {
    let num_samples = buffer.len();
    let mut crc: u32 = 0xffff_ffff;
    if num_samples < 280 {
        return None;
    }
    let mut history_bits: u32 = if num_samples < 560 {
        0
    } else if num_samples < 1725 {
        1
    } else if num_samples < 5000 {
        2
    } else if num_samples < 14000 {
        3
    } else if num_samples < 28000 {
        4
    } else if num_samples < 76000 {
        5
    } else if num_samples < 130000 {
        6
    } else if num_samples < 300000 {
        7
    } else {
        8
    };
    if history_bits > MAX_HISTORY_BITS {
        history_bits = MAX_HISTORY_BITS;
    }
    let bins = 1usize << history_bits;
    let mask = bins - 1;
    let mut histogram = vec![[0i32; 256]; bins];
    let mut probabilities = vec![[0u8; 256]; bins];
    let mut summed = vec![[0u16; 256]; bins];

    let (mut p0, mut p1) = (0usize, 0usize);
    for &v in buffer {
        let b = (v & 0xff) as usize;
        crc = crc.wrapping_add(crc << 1).wrapping_add(b as u32);
        histogram[p0][b] += 1;
        if mono {
            p0 = (v as usize) & mask;
        } else {
            p0 = p1;
            p1 = (v as usize) & mask;
        }
    }

    let mut total_summed: i32 = 0;
    for p in 0..bins {
        calculate_probabilities(&histogram[p], &mut probabilities[p], &mut summed[p]);
        total_summed += summed[p][255] as i32;
    }
    *crc_out = crc;

    while total_summed > (bins * MAX_BYTES_PER_BIN) as i32 {
        let mut max_sum = 0;
        let mut largest_bin = 0;
        for p in 0..bins {
            if summed[p][255] as i32 > max_sum {
                max_sum = summed[p][255] as i32;
                largest_bin = p;
            }
        }
        total_summed -= max_sum;
        let p = largest_bin;
        let mut sum_values: i32 = 0;
        for k in 0..256 {
            probabilities[p][k] = ((probabilities[p][k] as u32 + 1) >> 1) as u8;
            sum_values += probabilities[p][k] as i32;
            summed[p][k] = sum_values as u16;
        }
        total_summed += summed[p][255] as i32;
    }

    // ep = destination + num_samples - 10 (destination includes the leading mode byte)
    let limit = num_samples as isize - 10;
    let mut dp: Vec<u8> = Vec::with_capacity(num_samples);
    dp.push(1);
    dp.push(history_bits as u8);
    dp.push(MAX_PROBABILITY as u8);
    let flat: Vec<u8> = probabilities.iter().flat_map(|p| p.iter().copied()).collect();
    rle_encode(&flat, &mut dp);

    let (mut low, mut high): (u32, u32) = (0, 0xffff_ffff);
    let (mut p0, mut p1) = (0usize, 0usize);
    let mut idx = 0usize;
    while (dp.len() as isize) < limit && idx < num_samples {
        let v = buffer[idx];
        idx += 1;
        let total = summed[p0][255] as u32;
        let mut mult = (high.wrapping_sub(low)) / total;
        if mult == 0 {
            high = low;
            while byte_ready(high, low) {
                dp.push((high >> 24) as u8);
                high = (high << 8) | 0xff;
                low <<= 8;
            }
            mult = (high.wrapping_sub(low)) / total;
        }
        let b = (v & 0xff) as usize;
        if b != 0 {
            low = low.wrapping_add((summed[p0][b - 1] as u32).wrapping_mul(mult));
        }
        high = low.wrapping_add((probabilities[p0][b] as u32).wrapping_mul(mult)).wrapping_sub(1);
        while byte_ready(high, low) {
            dp.push((high >> 24) as u8);
            high = (high << 8) | 0xff;
            low <<= 8;
        }
        if mono {
            p0 = (v as usize) & mask;
        } else {
            p0 = p1;
            p1 = (v as usize) & mask;
        }
    }
    high = low;
    while byte_ready(high, low) {
        dp.push((high >> 24) as u8);
        high = (high << 8) | 0xff;
        low <<= 8;
    }
    if (dp.len() as isize) < limit {
        Some(dp)
    } else {
        None
    }
}

fn normalize_ptable(ptable: &[i32; PTABLE_BINS]) -> i32 {
    let mut rate = 0;
    let mut ntable = [0i32; PTABLE_BINS];
    init_ptable(&mut ntable, rate, RATE_S);
    let mut min_error: i32 = 0;
    for i in 0..PTABLE_BINS {
        min_error += (ptable[i] - ntable[i]).abs() >> 8;
    }
    loop {
        rate += 1;
        init_ptable(&mut ntable, rate, RATE_S);
        let mut error_sum: i32 = 0;
        for i in 0..PTABLE_BINS {
            error_sum += (ptable[i] - ntable[i]).abs() >> 8;
        }
        if error_sum < min_error {
            min_error = error_sum;
        } else {
            break;
        }
    }
    rate - 1
}

/// Port of pack_dsd.c: encode_buffer_high(): returns encoded bytes (starting with mode byte 3) or None.
fn encode_buffer_high(st: &mut DsdPackState, buffer: &[i32], mono: bool, crc_out: &mut u32) -> Option<Vec<u8>> {
    let stereo = !mono;
    let nch = if stereo { 2 } else { 1 };
    let num_samples = buffer.len() / nch;
    let mut crc: u32 = 0xffff_ffff;
    let (mut high, mut low): (u32, u32) = (0xffff_ffff, 0);
    if num_samples * nch < 280 {
        return None;
    }
    let limit = (num_samples * nch) as isize - 10;
    let mut dp: Vec<u8> = Vec::with_capacity(num_samples * nch);
    dp.push(3);

    match st.ptable.as_mut() {
        None => {
            let mut t = [0i32; PTABLE_BINS];
            init_ptable(&mut t, INITIAL_TERM, RATE_S);
            st.ptable = Some(t);
            for sp in st.filters.iter_mut() {
                sp.filter1 = VALUE_ONE / 2;
                sp.filter2 = VALUE_ONE / 2;
                sp.filter3 = VALUE_ONE / 2;
                sp.filter4 = VALUE_ONE / 2;
                sp.filter5 = VALUE_ONE / 2;
                sp.filter6 = 0;
                sp.factor = 0;
            }
            dp.push(INITIAL_TERM as u8);
            dp.push(RATE_S as u8);
        }
        Some(t) => {
            let rate = normalize_ptable(t);
            init_ptable(t, rate, RATE_S);
            dp.push(rate as u8);
            dp.push(RATE_S as u8);
        }
    }

    for ch in 0..nch {
        let sp = &mut st.filters[ch];
        let q = |f: &mut i32, dp: &mut Vec<u8>| {
            let b = (*f >> (PRECISION - 8)) as u8;
            dp.push(b);
            *f = (b as i32) << (PRECISION - 8);
        };
        q(&mut sp.filter1, &mut dp);
        q(&mut sp.filter2, &mut dp);
        q(&mut sp.filter3, &mut dp);
        q(&mut sp.filter4, &mut dp);
        q(&mut sp.filter5, &mut dp);
        dp.push(sp.factor as u8);
        dp.push((sp.factor >> 8) as u8);
        sp.filter6 = 0;
        sp.factor = ((sp.factor as u32) << 16) as i32 >> 16;
    }

    let ptable = st.ptable.as_mut().unwrap();
    let mut bi = 0usize;
    let mut remaining = num_samples;
    while (dp.len() as isize) < limit && remaining > 0 {
        remaining -= 1;
        st.filters[0].byte = (buffer[bi] & 0xff) as u32;
        bi += 1;
        crc = crc.wrapping_add(crc << 1).wrapping_add(st.filters[0].byte);
        st.filters[0].value = predict(&st.filters[0]);
        if stereo {
            st.filters[1].byte = (buffer[bi] & 0xff) as u32;
            bi += 1;
            crc = crc.wrapping_add(crc << 1).wrapping_add(st.filters[1].byte);
            st.filters[1].value = predict(&st.filters[1]);
        }
        for _ in 0..8 {
            for ch in 0..nch {
                let sp = &mut st.filters[ch];
                let idx = ((sp.value >> (PRECISION - PRECISION_USE)) & PTABLE_MASK) as usize;
                let p = ptable[idx];
                if sp.byte & 0x80 != 0 {
                    high = low.wrapping_add(((high.wrapping_sub(low)) >> 8).wrapping_mul((p >> 16) as u32));
                    ptable[idx] = p + ((UP - p) >> DECAY);
                    sp.filter0 = -1;
                } else {
                    low = low.wrapping_add(1).wrapping_add(((high.wrapping_sub(low)) >> 8).wrapping_mul((p >> 16) as u32));
                    ptable[idx] = p + ((DOWN - p) >> DECAY);
                    sp.filter0 = 0;
                }
                while byte_ready(high, low) {
                    dp.push((high >> 24) as u8);
                    high = (high << 8) | 0xff;
                    low <<= 8;
                }
                filter_update(sp);
                sp.byte <<= 1;
            }
        }
        let f0 = &mut st.filters[0];
        f0.factor = f0.factor.wrapping_sub((f0.factor.wrapping_add(512)) >> 10);
        if stereo {
            let f1 = &mut st.filters[1];
            f1.factor = f1.factor.wrapping_sub((f1.factor.wrapping_add(512)) >> 10);
        }
    }
    *crc_out = crc;
    high = low;
    while byte_ready(high, low) {
        dp.push((high >> 24) as u8);
        high = (high << 8) | 0xff;
        low <<= 8;
    }
    if (dp.len() as isize) < limit {
        Some(dp)
    } else {
        None
    }
}

/// Port of pack_dsd.c: the payload part of pack_dsd_block(): returns (DSD metadata payload, crc). `buffer` holds the block's
/// samples (mono or interleaved stereo bytes as i32; already reduced for FALSE_STEREO).
pub fn pack_dsd_payload(st: &mut DsdPackState, buffer: &[i32], mono: bool, high_mode: bool, dsd_power: u8) -> (Vec<u8>, u32) {
    let mut out = vec![dsd_power];
    let mut crc_fast = 0u32;
    let mut crc_high = 0u32;
    let res: Option<(Vec<u8>, u32)> = if high_mode {
        let fast = encode_buffer_fast(buffer, mono, &mut crc_fast);
        let high = encode_buffer_high(st, buffer, mono, &mut crc_high);
        match (fast, high) {
            (Some(f), Some(h)) => {
                if h.len() > f.len() {
                    Some((f, crc_fast))
                } else {
                    Some((h, crc_high))
                }
            }
            (Some(f), None) => Some((f, crc_fast)),
            (None, Some(h)) => Some((h, crc_high)),
            (None, None) => None,
        }
    } else {
        encode_buffer_fast(buffer, mono, &mut crc_fast).map(|f| (f, crc_fast))
    };
    match res {
        Some((enc, crc)) => {
            out.extend_from_slice(&enc);
            (out, crc)
        }
        None => {
            let mut crc: u32 = 0xffff_ffff;
            out.push(0);
            for &v in buffer {
                let b = v as u8; // value of `*dsd_encoding++ = *buffer++` is the unsigned byte
                out.push(b);
                crc = crc.wrapping_add(crc << 1).wrapping_add(b as u32);
            }
            (out, crc)
        }
    }
}
