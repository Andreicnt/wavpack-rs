// Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic).
// SPDX-License-Identifier: BSD-3-Clause

//! Block-parallel encoding and decoding for callers that hold many independent chunks.
//!
//! Every chunk is encoded exactly as [`crate::encode_with`] would encode it on its own: a
//! complete, standard, independently decodable WavPack stream (its own first block, its own
//! decorrelation start-up, no state shared with the other chunks). The output for each chunk
//! is therefore byte-identical to the sequential call, whatever the thread count or schedule;
//! parallelism only changes *when* each chunk is processed.
//!
//! Uses `std::thread::scope` and an atomic work index (no thread pool, no dependencies). The
//! work is pulled one chunk at a time, so chunks of different sizes balance themselves.

use crate::{EncodeConfig, Error, Info};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Threads to use for `threads == 0`: the available parallelism (at least 1).
fn resolve(threads: usize, items: usize) -> usize {
    let t = if threads == 0 { std::thread::available_parallelism().map_or(1, |n| n.get()) } else { threads };
    t.clamp(1, items.max(1))
}

/// `items.iter().map(f).collect()`, on up to `threads` threads, results in input order.
fn par_map<T: Sync, R: Send>(items: &[T], threads: usize, f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let threads = resolve(threads, items.len());
    if threads == 1 {
        return items.iter().map(f).collect();
    }
    let next = AtomicUsize::new(0);
    let mut parts: Vec<Vec<(usize, R)>> = std::thread::scope(|s| {
        let workers: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(|| {
                    let mut done = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= items.len() {
                            break;
                        }
                        done.push((i, f(&items[i])));
                    }
                    done
                })
            })
            .collect();
        // a panic in `f` is propagated to the caller, as in the sequential version
        workers.into_iter().map(|w| w.join().unwrap_or_else(|e| std::panic::resume_unwind(e))).collect()
    });
    let mut out: Vec<Option<R>> = (0..items.len()).map(|_| None).collect();
    for (i, r) in parts.drain(..).flatten() {
        out[i] = Some(r);
    }
    out.into_iter().map(|r| r.expect("every chunk is processed exactly once")).collect()
}

/// Encode independent chunks of interleaved samples (each a whole number of frames) on up to
/// `threads` threads (0 = all available cores). Result `i` is exactly
/// `encode_with(chunks[i], cfg)`.
pub fn encode_blocks_par(chunks: &[&[i32]], cfg: &EncodeConfig, threads: usize) -> Vec<Result<Vec<u8>, Error>> {
    par_map(chunks, threads, |c| crate::encode_with(c, cfg))
}

/// Decode independent WavPack streams on up to `threads` threads (0 = all available cores).
/// Result `i` is exactly `decode(streams[i])`.
pub fn decode_blocks_par(streams: &[&[u8]], threads: usize) -> Vec<Result<(Vec<i32>, Info), Error>> {
    par_map(streams, threads, |s| crate::decode(s))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Mode;

    #[test]
    fn parallel_equals_sequential() {
        let mut seed = 1u64;
        let mut rnd = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as i32) >> 12
        };
        let cfg = EncodeConfig::new(2, 24, 3, false, 48000, Mode::Default);
        let data: Vec<Vec<i32>> = (0..23).map(|k| (0..(k * 997 + 2) * 2).map(|_| rnd()).collect()).collect();
        let chunks: Vec<&[i32]> = data.iter().map(|v| v.as_slice()).collect();
        let seq: Vec<Vec<u8>> = chunks.iter().map(|c| crate::encode_with(c, &cfg).unwrap()).collect();
        for threads in [0, 1, 2, 3, 8] {
            let par: Vec<Vec<u8>> = encode_blocks_par(&chunks, &cfg, threads).into_iter().map(|r| r.unwrap()).collect();
            assert_eq!(par, seq, "threads={threads}");
            let streams: Vec<&[u8]> = par.iter().map(|v| v.as_slice()).collect();
            for (d, c) in decode_blocks_par(&streams, threads).into_iter().zip(&chunks) {
                assert_eq!(&d.unwrap().0, c);
            }
        }
        assert!(encode_blocks_par(&[], &cfg, 4).is_empty());
    }
}
