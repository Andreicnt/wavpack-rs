// Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic)
// SPDX-License-Identifier: BSD-3-Clause

//! Audio bytes <-> WavPack samples: the conversions the wavpack CLI makes before encoding
//! (`load_samples()` in cli/wavpack.c) and `wvunpack` makes after decoding
//! (`store_samples()`), so that bytes -> samples -> bytes is the identity.

use crate::container::SampleFmt;

/// Bytes per channel in a DSF block.
pub const DSF_BLOCK: usize = 4096;

/// Audio bytes (a whole number of frames; for DSF a whole number of 4096-byte block groups)
/// to interleaved samples in libwavpack's conventions (sign-extended integers; float bit
/// patterns; DSD bytes MSB first). `out` is cleared first.
///
/// ```
/// use wavpack_container::{samples, SampleFmt};
///
/// let mut s = Vec::new();
/// // 16-bit big-endian (AIFF), one stereo frame
/// samples::to_samples(SampleFmt::Pcm { bytes: 2, big_endian: true, signed_bytes: true }, 2, &[0x80, 0x00, 0x00, 0x01], &mut s);
/// assert_eq!(s, [-32768, 1]);
/// ```
pub fn to_samples(fmt: SampleFmt, channels: usize, bytes: &[u8], out: &mut Vec<i32>) {
    out.clear();
    match fmt {
        SampleFmt::Pcm { bytes: 1, signed_bytes, .. } => {
            if signed_bytes {
                out.extend(bytes.iter().map(|&b| b as i8 as i32))
            } else {
                out.extend(bytes.iter().map(|&b| b as i32 - 128))
            }
        }
        SampleFmt::Pcm { bytes: 2, big_endian: false, .. } => out.extend(bytes.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as i32)),
        SampleFmt::Pcm { bytes: 2, big_endian: true, .. } => out.extend(bytes.chunks_exact(2).map(|c| i16::from_be_bytes([c[0], c[1]]) as i32)),
        SampleFmt::Pcm { bytes: 3, big_endian: false, .. } => out.extend(bytes.chunks_exact(3).map(|c| i32::from_le_bytes([0, c[0], c[1], c[2]]) >> 8)),
        SampleFmt::Pcm { bytes: 3, big_endian: true, .. } => out.extend(bytes.chunks_exact(3).map(|c| i32::from_be_bytes([c[0], c[1], c[2], 0]) >> 8)),
        SampleFmt::Pcm { big_endian: false, .. } | SampleFmt::Float32 { big_endian: false } => {
            out.extend(bytes.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])))
        }
        SampleFmt::Pcm { big_endian: true, .. } | SampleFmt::Float32 { big_endian: true } => {
            out.extend(bytes.chunks_exact(4).map(|c| i32::from_be_bytes([c[0], c[1], c[2], c[3]])))
        }
        SampleFmt::Dsd { lsb_first, dsf_blocks: false } => out.extend(bytes.iter().map(|&b| (if lsb_first { b.reverse_bits() } else { b }) as i32)),
        SampleFmt::Dsd { lsb_first, dsf_blocks: true } => {
            // per-channel 4096-byte blocks -> interleaved bytes
            let g = DSF_BLOCK * channels;
            out.reserve(bytes.len());
            for grp in bytes.chunks_exact(g) {
                for i in 0..DSF_BLOCK {
                    for c in 0..channels {
                        let b = grp[c * DSF_BLOCK + i];
                        out.push((if lsb_first { b.reverse_bits() } else { b }) as i32);
                    }
                }
            }
        }
    }
}

/// The inverse of [`to_samples`]: appends the bytes of `samples` to `out`. For DSF,
/// `samples` must be a whole number of 4096-frame groups ([`frame_granule`]).
pub fn from_samples(fmt: SampleFmt, channels: usize, samples: &[i32], out: &mut Vec<u8>) {
    match fmt {
        SampleFmt::Pcm { bytes: 1, signed_bytes, .. } => {
            if signed_bytes {
                out.extend(samples.iter().map(|&s| s as u8))
            } else {
                out.extend(samples.iter().map(|&s| (s + 128) as u8))
            }
        }
        SampleFmt::Pcm { bytes: 2, big_endian, .. } => {
            out.reserve(samples.len() * 2);
            for &s in samples {
                out.extend_from_slice(&if big_endian { (s as i16).to_be_bytes() } else { (s as i16).to_le_bytes() });
            }
        }
        SampleFmt::Pcm { bytes: 3, big_endian, .. } => {
            out.reserve(samples.len() * 3);
            for &s in samples {
                if big_endian {
                    out.extend_from_slice(&s.to_be_bytes()[1..]);
                } else {
                    out.extend_from_slice(&s.to_le_bytes()[..3]);
                }
            }
        }
        SampleFmt::Pcm { big_endian, .. } | SampleFmt::Float32 { big_endian } => {
            out.reserve(samples.len() * 4);
            for &s in samples {
                out.extend_from_slice(&if big_endian { s.to_be_bytes() } else { s.to_le_bytes() });
            }
        }
        SampleFmt::Dsd { lsb_first, dsf_blocks: false } => out.extend(samples.iter().map(|&s| if lsb_first { (s as u8).reverse_bits() } else { s as u8 })),
        SampleFmt::Dsd { lsb_first, dsf_blocks: true } => {
            let g = DSF_BLOCK * channels;
            for grp in samples.chunks_exact(g) {
                let base = out.len();
                out.resize(base + g, 0);
                for i in 0..DSF_BLOCK {
                    for c in 0..channels {
                        let b = grp[i * channels + c] as u8;
                        out[base + c * DSF_BLOCK + i] = if lsb_first { b.reverse_bits() } else { b };
                    }
                }
            }
        }
    }
}

/// Frames that [`from_samples`] needs together (4096 for DSF blocks, else 1).
pub fn frame_granule(fmt: SampleFmt) -> usize {
    match fmt {
        SampleFmt::Dsd { dsf_blocks: true, .. } => DSF_BLOCK,
        _ => 1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips() {
        let mut bytes: Vec<u8> = (0..DSF_BLOCK * 2 * 3).map(|i| (i * 7919 % 251) as u8).collect();
        bytes.truncate(DSF_BLOCK * 2 * 3);
        let fmts = [
            SampleFmt::Pcm { bytes: 1, big_endian: false, signed_bytes: false },
            SampleFmt::Pcm { bytes: 1, big_endian: true, signed_bytes: true },
            SampleFmt::Pcm { bytes: 2, big_endian: false, signed_bytes: false },
            SampleFmt::Pcm { bytes: 2, big_endian: true, signed_bytes: true },
            SampleFmt::Pcm { bytes: 3, big_endian: false, signed_bytes: false },
            SampleFmt::Pcm { bytes: 3, big_endian: true, signed_bytes: true },
            SampleFmt::Pcm { bytes: 4, big_endian: false, signed_bytes: false },
            SampleFmt::Pcm { bytes: 4, big_endian: true, signed_bytes: true },
            SampleFmt::Float32 { big_endian: false },
            SampleFmt::Float32 { big_endian: true },
            SampleFmt::Dsd { lsb_first: true, dsf_blocks: true },
            SampleFmt::Dsd { lsb_first: false, dsf_blocks: false },
        ];
        for fmt in fmts {
            let mut s = Vec::new();
            to_samples(fmt, 2, &bytes, &mut s);
            let mut back = Vec::new();
            from_samples(fmt, 2, &s, &mut back);
            assert_eq!(back, bytes, "{fmt:?}");
        }
    }
}
