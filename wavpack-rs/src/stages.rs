// Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic).
// SPDX-License-Identifier: BSD-3-Clause

//! Per-stage timing of the encoder hot loops (feature `stage-timing`, development only).
//!
//! The production profile tools (perf) are not always available; this runs the individual
//! kernels on realistic data and reports ns/sample for each, which is what the
//! optimization work needs to see.

use crate::bits::BitWriter;
use crate::utils::*;
use crate::words::{scan_word, send_words_lossless};
use std::time::Instant;

fn time<F: FnMut()>(iters: usize, mut f: F) -> f64 {
    let mut best = f64::MAX;
    for _ in 0..iters {
        let t = Instant::now();
        f();
        best = best.min(t.elapsed().as_secs_f64());
    }
    best
}

/// `samples`: one channel (mono) or interleaved stereo; returns a printable report.
pub fn report(samples: &[i32], stereo: bool, block: usize) -> String {
    let n = samples.len();
    let frames = if stereo { n / 2 } else { n };
    let flags = if stereo { JOINT_STEREO } else { MONO_FLAG };
    let terms: &[i32] = &[18, 18, 2, 17, 3];
    let mut out = String::new();
    let per = |t: f64| t * 1e9 / n as f64;

    // decorrelation (default terms), block by block
    let mut resid = samples.to_vec();
    let t_dec = time(5, || {
        resid.copy_from_slice(samples);
        let mut passes: Vec<DecorrPass> =
            terms.iter().map(|&t| DecorrPass { term: t, delta: 2, ..Default::default() }).collect();
        let chans = if stereo { 2 } else { 1 };
        for chunk in resid.chunks_mut(block * chans) {
            if stereo {
                crate::decorr::decorr_stereo_buffer(chunk, &mut passes, true);
            } else {
                let len = chunk.len();
                crate::decorr::decorr_mono_buffer(chunk, &mut passes, len);
            }
        }
    });
    out += &format!("decorr          {:6.2} ns/sample\n", per(t_dec));

    // entropy coding
    let mut bytes = 0;
    let t_words = time(5, || {
        let mut w = WordsData::default();
        bytes = 0;
        let chans = if stereo { 2 } else { 1 };
        for (k, chunk) in resid.chunks(block * chans).enumerate() {
            let ns = chunk.len() / chans;
            if k == 0 {
                scan_word(&mut w, flags, 0, chunk, ns, -1);
            }
            let mut bw = BitWriter::with_capacity(chunk.len() * 3);
            send_words_lossless(&mut w, flags, &mut bw, chunk, ns);
            crate::words::flush_word(&mut w, &mut bw);
            bytes += bw.close().len();
        }
    });
    out += &format!("send_words      {:6.2} ns/sample  ({:.2} bits/sample)\n", per(t_words), bytes as f64 * 8.0 / n as f64);

    let t_scan = time(5, || {
        let mut w = WordsData::default();
        scan_word(&mut w, flags, 0, &resid, frames, -1);
        std::hint::black_box(&w);
    });
    out += &format!("scan_word(1x)   {:6.2} ns/sample\n", per(t_scan));

    let bytes_v: Vec<u8> = resid.iter().flat_map(|v| v.to_le_bytes()).collect();
    let t_ck = time(5, || {
        std::hint::black_box(block_checksum(&bytes_v));
    });
    out += &format!("block_checksum  {:6.2} ns/sample (of 4-byte data)\n", per(t_ck));

    let t_log = time(5, || {
        std::hint::black_box(log2buffer(&resid, 0));
    });
    out += &format!("log2buffer      {:6.2} ns/sample\n", per(t_log));

    let t_crc = time(5, || {
        let mut crc: u32 = 0xffff_ffff;
        for &v in samples {
            crc = crc.wrapping_mul(3).wrapping_add(v as u32);
        }
        std::hint::black_box(crc);
    });
    out += &format!("crc (mono form) {:6.2} ns/sample\n", per(t_crc));
    out
}
