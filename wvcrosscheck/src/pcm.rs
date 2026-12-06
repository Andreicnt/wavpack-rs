// Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic)
// SPDX-License-Identifier: BSD-3-Clause

//! Audio bytes <-> WavPack samples (from wavpack-container), and the
//! verification of rebuilt files (SHA-256 plus per-MiB hashes that locate the first
//! differing byte without re-reading the whole source).

use std::fs::File;

use sha2::{Digest, Sha256};


pub use wavpack_container::samples::{frame_granule, from_samples, to_samples};

/// Size of the pieces the per-MiB hashes are taken over.
pub const PIECE: usize = 1 << 20;

/// Fast 64-bit hash of a piece (not cryptographic: it only locates a difference that the
/// SHA-256 has already established).
pub fn piece_hash(b: &[u8]) -> u64 {
    let mut h: u64 = 0x243f_6a88_85a3_08d3 ^ b.len() as u64;
    let mut it = b.chunks_exact(8);
    for c in &mut it {
        h = (h ^ u64::from_le_bytes(c.try_into().unwrap())).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(29);
    }
    for &x in it.remainder() {
        h = (h ^ x as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(29);
    }
    h ^ (h >> 31)
}

/// Hashes a byte stream: SHA-256 of everything, plus [`piece_hash`] of every [`PIECE`].
pub struct StreamHash {
    sha: Sha256,
    piece: Vec<u8>,
    pub pieces: Vec<u64>,
    pub len: u64,
}

impl Default for StreamHash {
    fn default() -> Self {
        StreamHash { sha: Sha256::new(), piece: Vec::with_capacity(PIECE), pieces: Vec::new(), len: 0 }
    }
}

impl StreamHash {
    pub fn update(&mut self, mut b: &[u8]) {
        self.sha.update(b);
        self.len += b.len() as u64;
        while !b.is_empty() {
            let k = (PIECE - self.piece.len()).min(b.len());
            self.piece.extend_from_slice(&b[..k]);
            b = &b[k..];
            if self.piece.len() == PIECE {
                self.pieces.push(piece_hash(&self.piece));
                self.piece.clear();
            }
        }
    }
    pub fn finish(mut self) -> (String, Vec<u64>, u64) {
        if !self.piece.is_empty() {
            self.pieces.push(piece_hash(&self.piece));
        }
        (hex(&self.sha.finalize()), self.pieces, self.len)
    }
}

pub fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// Checks a rebuilt file against the original: SHA-256, length, and the offset of the first
/// differing byte (found from the per-MiB hashes, then confirmed byte by byte against the
/// source).
pub struct Verifier<'a> {
    sha: Sha256,
    piece: Vec<u8>,
    idx: usize,
    len: u64,
    orig: &'a [u64],
    orig_len: u64,
    src: &'a File,
    pub first_diff: Option<u64>,
}

impl<'a> Verifier<'a> {
    pub fn new(orig: &'a [u64], orig_len: u64, src: &'a File) -> Self {
        Verifier { sha: Sha256::new(), piece: Vec::with_capacity(PIECE), idx: 0, len: 0, orig, orig_len, src, first_diff: None }
    }

    fn check_piece(&mut self) {
        if self.first_diff.is_none() && (self.orig.get(self.idx) != Some(&piece_hash(&self.piece))) {
            let off = self.idx as u64 * PIECE as u64;
            let mut o = vec![0u8; self.piece.len()];
            let n = crate::io::read_at_full(self.src, &mut o, off).unwrap_or(0);
            let k = self.piece.iter().zip(&o[..n]).position(|(a, b)| a != b).unwrap_or(n.min(self.piece.len()));
            if k < self.piece.len() || n != self.piece.len() {
                self.first_diff = Some(off + k as u64);
            }
        }
        self.idx += 1;
        self.piece.clear();
    }

    pub fn update(&mut self, mut b: &[u8]) {
        self.sha.update(b);
        self.len += b.len() as u64;
        while !b.is_empty() {
            let k = (PIECE - self.piece.len()).min(b.len());
            self.piece.extend_from_slice(&b[..k]);
            b = &b[k..];
            if self.piece.len() == PIECE {
                self.check_piece();
            }
        }
    }

    /// (SHA-256, length, first differing offset or None if identical in length and content).
    pub fn finish(mut self) -> (String, u64, Option<u64>) {
        if !self.piece.is_empty() {
            self.check_piece();
        }
        if self.first_diff.is_none() && self.len != self.orig_len {
            self.first_diff = Some(self.len.min(self.orig_len));
        }
        (hex(&self.sha.finalize()), self.len, self.first_diff)
    }
}
