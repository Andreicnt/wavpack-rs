// aarch64 NEON kernels for the filter search of the extra modes (extra1.c, extra2.c): the
// kernels of `search_x86.rs` expressed with NEON intrinsics.
// Copyright (c) 1998 - 2015 Conifer Software. All Rights Reserved.
// Copyright (c) 1998 - 2025 David Bryant. All Rights Reserved.
// Distributed under the BSD Software License (BSD-3-Clause); see
// the LICENSE file for the full license text.
// Rust port and further development: Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic). Licensed under the same BSD-3-Clause terms.

//! `log2buffer()` with four values per step.
//!
//! With `a = |x| + (|x| >> 9)`, `dbits = 32 - clz(a)` (`vclzq_u32`) and the table index is
//! `a` shifted left by `9 - dbits` (a negative count shifts right, `vshlq_u32`), masked to 8
//! bits, exactly the two branches of `wp_log2()`. The 256-byte `LOG2_TABLE` is looked up with
//! four 64-byte `tbl`/`tbx` lookups on the index bytes: the three upper bytes of every lane
//! are 0 and `LOG2_TABLE[0]` is 0, so each 32-bit lane receives exactly `LOG2_TABLE[idx]`.
//! `a == 0` gives `dbits = 0`, index 0 and log 0, as in the scalar code. Limit semantics as in
//! `utils::log2buffer()` (see `search_x86.rs`).

use crate::utils::LOG2_TABLE;
use std::arch::aarch64::*;

/// Values per early-exit check.
const CHUNK: usize = 256;

/// NEON `log2buffer()`.
pub fn log2buffer(samples: &[i32], limit: i32) -> u32 {
    // SAFETY: NEON is a mandatory part of the aarch64 target (enabled in its baseline
    // features), which is the only requirement of the target_feature function; it reads
    // memory through slices only.
    unsafe { log2buffer_k(samples, limit) }
}

/// The four 64-byte quarters of `LOG2_TABLE`.
///
/// # Safety
/// NEON (aarch64 baseline).
#[inline]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn log2_table() -> [uint8x16x4_t; 4] {
    let q = |k: usize| {
        let t = &LOG2_TABLE[k * 64..k * 64 + 64];
        // SAFETY (loads): each 16-byte load reads a 16-element subslice of `t`
        uint8x16x4_t(
            vld1q_u8(t[0..16].as_ptr()),
            vld1q_u8(t[16..32].as_ptr()),
            vld1q_u8(t[32..48].as_ptr()),
            vld1q_u8(t[48..64].as_ptr()),
        )
    };
    [q(0), q(1), q(2), q(3)]
}

/// Logs of four values (`wp_log2(|x|)` per lane, 0 for 0).
///
/// # Safety
/// NEON (aarch64 baseline).
#[inline]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn log2_4(x: int32x4_t, tab: &[uint8x16x4_t; 4]) -> int32x4_t {
    let abs = vreinterpretq_u32_s32(vabsq_s32(x)); // |INT_MIN| = 0x80000000, as C's abs()
    let a = vaddq_u32(abs, vshrq_n_u32::<9>(abs));
    let dbits = vsubq_s32(vdupq_n_s32(32), vreinterpretq_s32_u32(vclzq_u32(a)));
    let idx = vandq_u32(vshlq_u32(a, vsubq_s32(vdupq_n_s32(9), dbits)), vdupq_n_u32(0xff));
    let i = vreinterpretq_u8_u32(idx);
    let mut t = vqtbl4q_u8(tab[0], i);
    t = vqtbx4q_u8(t, tab[1], vsubq_u8(i, vdupq_n_u8(64)));
    t = vqtbx4q_u8(t, tab[2], vsubq_u8(i, vdupq_n_u8(128)));
    t = vqtbx4q_u8(t, tab[3], vsubq_u8(i, vdupq_n_u8(192)));
    vaddq_s32(vshlq_n_s32::<8>(dbits), vreinterpretq_s32_u8(t))
}

/// Lanes of `v` that reach the limit, for non-zero `x`: `v >= limit && x != 0`.
///
/// # Safety
/// NEON (aarch64 baseline).
#[inline]
#[target_feature(enable = "neon")]
pub(crate) unsafe fn over_4(v: int32x4_t, x: int32x4_t, lim: int32x4_t) -> uint32x4_t {
    vandq_u32(vcgeq_s32(v, lim), vtstq_s32(x, x))
}

/// # Safety
/// NEON (aarch64 baseline).
#[target_feature(enable = "neon")]
unsafe fn log2buffer_k(samples: &[i32], limit: i32) -> u32 {
    let tab = log2_table();
    let lim = vdupq_n_s32(limit);
    let mut sum = 0u32;
    let mut over = vdupq_n_u32(0);
    let mut acc = vdupq_n_s32(0);
    for (k, q) in samples.chunks_exact(4).enumerate() {
        // SAFETY (load): `q` has exactly 4 elements
        let x = vld1q_s32(q.as_ptr());
        let v = log2_4(x, &tab);
        acc = vaddq_s32(acc, v);
        over = vorrq_u32(over, over_4(v, x, lim));
        if k % (CHUNK / 4) == CHUNK / 4 - 1 {
            if limit != 0 && vmaxvq_u32(over) != 0 {
                return u32::MAX;
            }
            sum = sum.wrapping_add(vaddvq_s32(acc) as u32);
            acc = vdupq_n_s32(0);
        }
    }
    sum = sum.wrapping_add(vaddvq_s32(acc) as u32);
    let mut tail_over = false;
    for &s in samples.chunks_exact(4).remainder() {
        let a = s.wrapping_abs() as u32;
        let a = a.wrapping_add(a >> 9);
        let dbits = 32 - a.leading_zeros();
        let idx = if dbits <= 9 { (a << (9 - dbits)) & 0xff } else { (a >> (dbits - 9)) & 0xff };
        let v = ((dbits << 8) + LOG2_TABLE[idx as usize] as u32) as i32;
        sum = sum.wrapping_add(v as u32);
        tail_over |= a != 0 && v >= limit;
    }
    if limit != 0 && (vmaxvq_u32(over) != 0 || tail_over) {
        return u32::MAX;
    }
    sum
}
