// WavPack bitstream I/O, ported to Rust from WavPack 5.8.1 (the Bitstream
// macros of wavpack_local.h and bs_* functions of open_utils.c / pack.c).
// Copyright (c) 1998 - 2013 Conifer Software. All Rights Reserved.
// Copyright (c) 1998 - 2025 David Bryant. All Rights Reserved.
// Distributed under the BSD Software License (BSD-3-Clause); see
// the LICENSE file for the full license text.
// Rust port and further development: Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic). Licensed under the same BSD-3-Clause terms.

//! Bitstreams are sequences of 16-bit little-endian words, LSB first.
//!
//! The reader reproduces libwavpack's behaviour when reading past the end of the
//! buffer (it wraps to the start of the buffer, so the bit sequence is periodic); this
//! never matters for valid streams but keeps malformed-input behaviour close to the
//! reference and, more importantly, never panics.
//!
//! C correspondence: `BitReader::new` = `bs_open_read()`, `getbit` / `getbits` = the
//! `getbit()` / `getbits()` macros (the decoder's `read_code()` and the unary reader peek at
//! the buffered bits directly instead, with the same result); `BitWriter` = `bs_open_write()`
//! + the `putbit()` / `putbits()` macros, `BitWriter::close` = `bs_close_write()`.
//!
//! Byte-identity note: the writer reproduces even the C macros' behaviour for "invalid"
//! calls (value bits above `nbits`), see [`BitWriter`].

/// Bit reader over a buffer of 16-bit LE words. `overrun` is set once the reader has
/// wrapped around (i.e. read past the end of the data).
#[derive(Clone)]
pub struct BitReader<'a> {
    data: &'a [u8],
    nwords: usize,
    idx: usize,
    sr: u64,
    bc: u32,
    pub overrun: bool,
}

impl<'a> BitReader<'a> {
    /// Read `data` (an odd trailing byte is ignored, as in bs_open_read()).
    pub fn new(data: &'a [u8]) -> Self {
        BitReader { data, nwords: data.len() / 2, idx: 0, sr: 0, bc: 0, overrun: false }
    }

    /// A reader with no data ("not open"); reads return zeros.
    pub fn empty() -> BitReader<'static> {
        BitReader { data: &[], nwords: 0, idx: 0, sr: 0, bc: 0, overrun: false }
    }

    /// True if the reader has data (the C code tests `bs->ptr != NULL`).
    pub fn is_open(&self) -> bool {
        self.nwords != 0
    }

    #[inline(always)]
    fn load_word(&mut self) {
        let w = if self.nwords == 0 {
            0
        } else {
            let i = self.idx * 2;
            let w = u16::from_le_bytes([self.data[i], self.data[i + 1]]);
            self.idx += 1;
            if self.idx == self.nwords {
                self.idx = 0;
                self.overrun = true;
            }
            w
        };
        self.sr |= (w as u64) << self.bc;
        self.bc += 16;
    }

    /// Make sure at least `n` (<= 48) bits are buffered.
    #[inline(always)]
    pub fn fill(&mut self, n: u32) {
        while self.bc < n {
            self.load_word();
        }
    }

    /// Read one bit (getbit() macro).
    #[inline(always)]
    pub fn getbit(&mut self) -> u32 {
        if self.bc == 0 {
            self.load_word();
        }
        let b = (self.sr & 1) as u32;
        self.sr >>= 1;
        self.bc -= 1;
        b
    }

    /// Read `n` bits (0..=32), LSB first; returns them in the low bits.
    #[inline(always)]
    pub fn getbits(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        self.fill(n);
        let v = (self.sr & ((1u64 << n) - 1)) as u32;
        self.sr >>= n;
        self.bc -= n;
        v
    }

    /// Peek at the buffered bits (at least `fill`ed count are valid).
    #[inline(always)]
    pub fn peek(&self) -> u64 {
        self.sr
    }

    /// Drop `n` buffered bits (at most the number made available by [`BitReader::fill`]).
    #[inline(always)]
    pub fn consume(&mut self, n: u32) {
        self.sr >>= n;
        self.bc -= n;
    }
}

/// Bit writer producing 16-bit LE words.
///
/// The output is bit-for-bit what libwavpack's putbit/putbits macros produce. Internally the
/// pending bits live in a 64-bit accumulator; every append stores the whole accumulator
/// (8 bytes) at the write position and then advances by the number of *complete* 16-bit
/// words, so there is no data-dependent branch per word (the bytes past the complete words
/// are rewritten by the next append). The output buffer therefore keeps a few bytes of slack
/// beyond the write position; `close()` trims it.
///
/// The C macros have a corner case: `putbits(value, nbits)` with bits set in `value` at or
/// above `nbits` (or with `nbits > 32`) leaves stray bits in the C shift register `sr` that
/// leak into later output. The encoder never does that for valid data, but to stay exact for
/// *every* input such calls (and every call after them while stray bits remain) take a slow
/// path that runs the original word-at-a-time algorithm ("dirty" mode).
#[derive(Clone, Default)]
pub struct BitWriter {
    buf: Vec<u8>,
    /// bytes of complete words written
    pos: usize,
    /// Pending bits, LSB first, always fewer than 16 (`bc < 16`): this is exactly the C `sr`
    /// register. Clean mode: no bits set at or above `bc`.
    acc: u64,
    bc: u32,
    dirty: bool,
}

impl BitWriter {
    /// An empty writer (unit tests only; the encoder always sizes its writers).
    #[cfg(test)]
    pub fn new() -> Self {
        Self::with_capacity(0)
    }

    /// A writer with room for about `n` bytes (it grows as needed).
    pub fn with_capacity(n: usize) -> Self {
        BitWriter { buf: vec![0; n + 16], pos: 0, acc: 0, bc: 0, dirty: false }
    }

    /// Make sure `bytes` bytes can be stored at the write position.
    #[inline(always)]
    pub fn reserve(&mut self, bytes: usize) {
        if self.pos + bytes > self.buf.len() {
            self.grow(bytes);
        }
    }

    #[cold]
    #[inline(never)]
    fn grow(&mut self, bytes: usize) {
        let n = (self.buf.len() * 2).max(self.pos + bytes + 64);
        self.buf.resize(n, 0);
    }

    /// True while in the exact (slow) emulation mode; see the type documentation.
    #[inline(always)]
    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    /// Append `n <= 48` bits (clean mode only; `v` must have no bits at or above `n`).
    #[inline(always)]
    pub fn append(&mut self, v: u64, n: u32) {
        debug_assert!(!self.dirty && n <= 48 && (n == 64 || v >> n == 0));
        self.reserve(8);
        let acc = self.acc | (v << self.bc);
        let bc = self.bc + n;
        self.buf[self.pos..self.pos + 8].copy_from_slice(&acc.to_le_bytes());
        let words = bc >> 4;
        self.pos += 2 * words as usize;
        self.acc = acc >> (16 * words);
        self.bc = bc & 15;
    }

    /// putbit() macro: append one bit (any non-zero `bit` is a 1).
    #[inline(always)]
    pub fn putbit(&mut self, bit: u32) {
        if self.dirty {
            self.putbit_slow(bit);
            return;
        }
        self.append((bit != 0) as u64, 1);
    }

    /// putbit_0() macro.
    #[inline(always)]
    pub fn putbit_0(&mut self) {
        self.putbit(0)
    }

    /// putbit_1() macro.
    #[inline(always)]
    pub fn putbit_1(&mut self) {
        self.putbit(1)
    }

    /// putbits(value, nbits): same semantics as the C macro, including what happens with
    /// stray high bits in `value` (see the type documentation).
    #[inline(always)]
    pub fn putbits(&mut self, value: u32, nbits: u32) {
        if self.dirty || nbits > 32 || (value as u64) >> nbits != 0 {
            self.putbits_slow(value, nbits);
            return;
        }
        self.append(value as u64, nbits);
    }

    #[inline(always)]
    fn push_word(&mut self, w: u16) {
        self.reserve(2);
        self.buf[self.pos..self.pos + 2].copy_from_slice(&w.to_le_bytes());
        self.pos += 2;
    }

    /// Recompute the mode after a slow-path operation.
    fn settle(&mut self, sr: u32) {
        self.acc = sr as u64;
        self.dirty = (sr >> self.bc) != 0;
    }

    /// Exact port of the C putbit macro.
    #[cold]
    #[inline(never)]
    fn putbit_slow(&mut self, bit: u32) {
        let mut sr = self.acc as u32;
        if bit != 0 {
            sr |= 1u32 << self.bc;
        }
        self.bc += 1;
        if self.bc == 16 {
            self.push_word(sr as u16);
            sr = 0;
            self.bc = 0;
        }
        self.settle(sr);
    }

    /// Exact port of the C putbits macro (16-bit words).
    ///
    /// Byte-identity quirk, kept on purpose: `value` is OR-ed in unmasked, so bits at or
    /// above `nbits` stay in `sr` and end up in later words, and for `nbits > 16` the
    /// refill `value >> (nbits - bc)` re-reads bits of `value` exactly as the C macro does.
    #[cold]
    #[inline(never)]
    fn putbits_slow(&mut self, value: u32, nbits: u32) {
        let mut sr = self.acc as u32;
        sr |= value.wrapping_shl(self.bc);
        self.bc += nbits;
        if self.bc >= 16 {
            loop {
                self.push_word(sr as u16);
                sr >>= 16;
                self.bc -= 16;
                if self.bc > 16 {
                    sr |= value.wrapping_shr(nbits - self.bc);
                }
                if self.bc < 16 {
                    break;
                }
            }
        }
        self.settle(sr);
    }

    /// bs_close_write(): pad with 1 bits to a word boundary; returns the bytes written.
    pub fn close(mut self) -> Vec<u8> {
        if self.dirty {
            while self.bc != 0 {
                self.putbit_slow(1);
            }
        } else if self.bc != 0 {
            let pad = 16 - self.bc;
            self.append((1u64 << pad) - 1, pad);
        }
        self.buf.truncate(self.pos);
        self.buf
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reference: the original word-at-a-time port of the C macros.
    struct RefWriter {
        out: Vec<u8>,
        sr: u32,
        bc: u32,
    }

    impl RefWriter {
        fn putbit(&mut self, bit: u32) {
            if bit != 0 {
                self.sr |= 1u32 << self.bc;
            }
            self.bc += 1;
            if self.bc == 16 {
                self.out.extend_from_slice(&(self.sr as u16).to_le_bytes());
                self.sr = 0;
                self.bc = 0;
            }
        }
        fn putbits(&mut self, value: u32, nbits: u32) {
            self.sr |= value.wrapping_shl(self.bc);
            self.bc += nbits;
            if self.bc >= 16 {
                loop {
                    self.out.extend_from_slice(&(self.sr as u16).to_le_bytes());
                    self.sr >>= 16;
                    self.bc -= 16;
                    if self.bc > 16 {
                        self.sr |= value.wrapping_shr(nbits - self.bc);
                    }
                    if self.bc < 16 {
                        break;
                    }
                }
            }
        }
        fn close(mut self) -> Vec<u8> {
            while self.bc != 0 {
                self.putbit(1);
            }
            self.out
        }
    }

    #[test]
    fn writer_matches_c_macros() {
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for round in 0..4000 {
            let mut a = BitWriter::new();
            let mut b = RefWriter { out: Vec::new(), sr: 0, bc: 0 };
            let n = (rnd() % 300) as usize;
            // mostly clean calls; every 4th round also has stray-bit / oversize calls
            let allow_dirty = round % 4 == 0;
            for _ in 0..n {
                let r = rnd();
                if r % 3 == 0 {
                    let bit = (r >> 8) as u32 & 3;
                    a.putbit(bit);
                    b.putbit(bit);
                } else {
                    let nbits = if allow_dirty && r % 17 == 0 { 33 } else { ((r >> 8) % 33) as u32 };
                    let mut value = (r >> 16) as u32;
                    if !(allow_dirty && r % 5 == 0) && nbits < 32 {
                        value &= (1u32 << nbits) - 1;
                    }
                    a.putbits(value, nbits);
                    b.putbits(value, nbits);
                }
            }
            assert_eq!(a.close(), b.close(), "round {round}");
        }
    }
}
