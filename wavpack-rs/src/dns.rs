// WavPack dynamic noise shaping (hybrid mode), ported to Rust from WavPack 5.8.1 (pack_dns.c).
// Copyright (c) 1998 - 2025 David Bryant. All Rights Reserved.
// Distributed under the BSD Software License (BSD-3-Clause); see
// the LICENSE file for the full license text.
// Rust port and further development: Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic). Licensed under the same BSD-3-Clause terms.

//! Dynamic noise shaping for hybrid mode (pack_dns.c).
//!
//! For every sample a shaping weight is derived from the ratio of high- to low-frequency
//! energy around it: a 15-tap low-pass FIR splits the signal, both bands are smoothed by a
//! 101-sample RMS window, and the ratio is converted to a weight in 1/1024 units (in dB
//! scaled by 100, clipped to `min_value..=1024`). Noise is thus pushed up in frequency where
//! the signal has high-frequency content to mask it.
//!
//! Without a correction file the per-sample values are used directly (`shaping_array`).
//! With one, the block's values are approximated by a straight line (`best_floating_line()`)
//! that is sent as start value + per-sample delta; if the line fits badly the block may be
//! shortened (binary search on the length) so that it fits.
//!
//! Float/double evaluation order follows the C code exactly (float vs double intermediates)
//! so that the hybrid encoder output stays byte-identical to libwavpack.

use crate::pack::{PackCtx, PackStream};
use crate::utils::*;

const FILTER_LENGTH: usize = 15;
const WINDOW_LENGTH: usize = 101;
const SETTLE_DISTANCE: i32 = ((WINDOW_LENGTH >> 1) + (FILTER_LENGTH >> 1) + 1) as i32;
const MIN_BLOCK_SAMPLES: i32 = 16;

/// Port of pack_dns.c: dynamic_noise_shaping(): compute (or extend) the shaping values for
/// the current block, and with a correction file set the linear shaping parameters (and
/// possibly shorten the block, when `shortening_allowed`).
pub fn dynamic_noise_shaping(ps: &mut PackStream, ctx: &mut PackCtx, buffer: &[i32], shortening_allowed: bool) {
    let num_chans = if ps.flags & MONO_DATA != 0 { 1 } else { 2 };
    let mut sample_count = ps.block_samples as i32;
    let sample_rate = ctx.sample_rate as i32;
    let bits = ps.bits as i32;
    let min_value: i16 = if bits < 768 {
        let mut mv = -768 - ((768 - bits) * 16 / 25);
        if mv < -896 {
            mv = -896;
        }
        mv as i16
    } else {
        -768
    };

    if ps.dc.shaping_data.is_none() {
        ps.dc.shaping_data = Some(vec![0i16; ctx.max_samples as usize]);
    }

    if sample_count > ps.dc.shaping_samples {
        let existing_values_to_use = if ps.dc.shaping_samples > SETTLE_DISTANCE { ps.dc.shaping_samples - SETTLE_DISTANCE } else { 0 };
        let new_values_to_use = sample_count - existing_values_to_use;
        let mut new_values_to_generate = new_values_to_use + SETTLE_DISTANCE;
        if new_values_to_generate > sample_count {
            new_values_to_generate = sample_count;
        }
        let values_to_skip = sample_count - new_values_to_generate;
        let mut new_values = vec![0i16; sample_count as usize];
        let start = values_to_skip as usize * num_chans;
        generate_dns_values(&buffer[start..], new_values_to_generate as usize, num_chans, sample_rate, &mut new_values, min_value);
        let sd = ps.dc.shaping_data.as_mut().unwrap();
        if sd.len() < sample_count as usize {
            sd.resize(sample_count as usize, 0);
        }
        let from = (new_values_to_generate - new_values_to_use) as usize;
        sd[existing_values_to_use as usize..(existing_values_to_use + new_values_to_use) as usize]
            .copy_from_slice(&new_values[from..from + new_values_to_use as usize]);
        ps.dc.shaping_samples = sample_count;
    }

    if ctx.wvc_flag {
        let mut max_allowed_error = 1_000_000 / ctx.ave_block_samples as i32;
        if max_allowed_error < 128 {
            max_allowed_error = 128;
        }
        let sd = ps.dc.shaping_data.as_ref().unwrap();
        let (mut initial_y, mut final_y, mut max_error) = best_floating_line(&sd[..sample_count as usize]);

        if shortening_allowed && (max_error as i32) > max_allowed_error && sample_count > MIN_BLOCK_SAMPLES {
            let (mut min_samples, mut max_samples) = (0i32, sample_count);
            loop {
                let mut trial_count = (min_samples + max_samples) / 2;
                if trial_count < MIN_BLOCK_SAMPLES {
                    trial_count = MIN_BLOCK_SAMPLES;
                }
                let (ti, tf, te) = best_floating_line(&sd[..trial_count as usize]);
                if trial_count == MIN_BLOCK_SAMPLES || (te as i32) < max_allowed_error {
                    max_error = te;
                    min_samples = trial_count;
                    initial_y = ti;
                    final_y = tf;
                } else {
                    max_samples = trial_count;
                }
                if min_samples > 10000 || max_samples - min_samples < 2 {
                    break;
                }
            }
            sample_count = min_samples;
        }
        let _ = max_error;

        let mv = min_value as f64;
        if initial_y < mv {
            initial_y = mv;
        } else if initial_y > 1024.0 {
            initial_y = 1024.0;
        }
        if final_y < mv {
            final_y = mv;
        } else if final_y > 1024.0 {
            final_y = 1024.0;
        }

        if sample_count as u32 != ps.block_samples {
            ps.block_samples = sample_count as u32;
        }

        let acc = c_f64_to_i32((initial_y * 65536.0 + 0.5).floor());
        let delta = c_f64_to_i32(((final_y - initial_y) / (sample_count - 1) as f64 * 65536.0 + 0.5).floor());
        ps.dc.shaping_acc = [acc.wrapping_sub(delta), acc.wrapping_sub(delta)];
        ps.dc.shaping_delta = [delta, delta];
        ps.dc.shaping_array = None;
    } else {
        ps.dc.shaping_array = Some(0);
    }
}

/// Port of pack_dns.c: win_average_buffer(): true RMS box filter.
fn win_average_buffer(samples: &mut [f32], half_width: usize) {
    let n_s = samples.len();
    let mut output = vec![0f32; n_s];
    let mut sum = 0.0f64;
    let (mut m, mut n) = (0usize, 0usize);
    for i in 0..n_s {
        let k = (i + half_width + 1).min(n_s);
        let j = i.saturating_sub(half_width);
        while m < j {
            sum -= (samples[m] * samples[m]) as f64;
            if sum < 0.0 {
                sum = 0.0;
            }
            m += 1;
        }
        while n < k {
            sum += (samples[n] * samples[n]) as f64;
            n += 1;
        }
        output[i] = (sum / (n - m) as f64).sqrt() as f32;
    }
    samples.copy_from_slice(&output);
}

/// Port of pack_dns.c: generate_dns_values().
fn generate_dns_values(samples: &[i32], sample_count: usize, num_chans: usize, sample_rate: i32, values: &mut [i16], min_value: i16) {
    let db_scaler: f32 = 100.0;
    let mut db_offset: f32 = 0.0;
    for v in values[..sample_count].iter_mut() {
        *v = 0;
    }
    if sample_count < FILTER_LENGTH {
        return;
    }
    let filtered_count = sample_count - FILTER_LENGTH + 1;
    let mut low_freq = vec![0f32; filtered_count];
    let mut high_freq = vec![0f32; filtered_count];

    if num_chans == 1 {
        for i in 0..filtered_count {
            let s = &samples[i..i + FILTER_LENGTH];
            let filter_sum = ((s[0].wrapping_add(s[14])) as f64 * 0.00150031
                + (s[2].wrapping_add(s[12])) as f64 * -0.01703392
                + (s[3].wrapping_add(s[11])) as f64 * -0.03449186
                + (s[5].wrapping_add(s[9])) as f64 * 0.11776258
                + (s[6].wrapping_add(s[8])) as f64 * 0.26543272
                + s[7] as f64 * 0.33366033) as f32;
            high_freq[i] = s[FILTER_LENGTH >> 1] as f32 - filter_sum;
            low_freq[i] = filter_sum;
        }
    } else {
        for i in 0..filtered_count {
            let s = &samples[i * 2..i * 2 + 30];
            let a = |x: usize, y: usize, z: usize, w: usize| s[x].wrapping_add(s[y]).wrapping_add(s[z]).wrapping_add(s[w]) as f64;
            let filter_sum = (a(0, 1, 28, 29) * 0.00150031
                + a(4, 5, 24, 25) * -0.01703392
                + a(6, 7, 22, 23) * -0.03449186
                + a(10, 11, 18, 19) * 0.11776258
                + a(12, 13, 16, 17) * 0.26543272
                + (s[14].wrapping_add(s[15])) as f64 * 0.33366033) as f32;
            high_freq[i] = s[FILTER_LENGTH & !1].wrapping_add(s[FILTER_LENGTH]) as f32 - filter_sum;
            low_freq[i] = filter_sum;
        }
    }

    let mut i = filtered_count - 1;
    while i > 0 {
        low_freq[i] -= low_freq[i - 1];
        i -= 1;
    }
    // Deliberate deviation for exactly FILTER_LENGTH (15) samples: then filtered_count == 1
    // and the C code reads low_freq[1], one element past its 1-element array (undefined
    // behaviour; the value read depends on the C heap). We skip the copy. Only hybrid
    // blocks of exactly 15 samples are affected, and the stream is valid either way; this
    // is the one known case where the encoder output may differ from libwavpack's.
    if filtered_count > 1 {
        low_freq[0] = low_freq[1];
    }

    win_average_buffer(&mut low_freq, WINDOW_LENGTH >> 1);
    win_average_buffer(&mut high_freq, WINDOW_LENGTH >> 1);

    if sample_rate < 44100 {
        if sample_rate > 22050 {
            db_offset = (sample_rate - 44100) as f32 / 2534.0f32;
        } else {
            db_offset = -8.7f32;
        }
    }

    let max_db: f32 = 1024.0f32 / db_scaler - db_offset;
    let min_db: f32 = min_value as f32 / db_scaler - db_offset;
    let max_ratio = 10.0f64.powf(max_db as f64 / 20.0) as f32;
    let min_ratio = 10.0f64.powf(min_db as f64 / 20.0) as f32;

    for i in 0..filtered_count {
        if high_freq[i] > 1.0 && low_freq[i] > 1.0 {
            let ratio: f32 = high_freq[i] / low_freq[i];
            let shaping_value: i32 = if ratio >= max_ratio {
                1024
            } else if ratio <= min_ratio {
                min_value as i32
            } else {
                (((ratio as f64).log10() * 20.0 + db_offset as f64) * db_scaler as f64 + 0.5).floor() as i32
            };
            values[i + (FILTER_LENGTH >> 1)] = shaping_value as i16;
        }
    }

    for i in 0..FILTER_LENGTH >> 1 {
        values[i] = values[FILTER_LENGTH >> 1];
    }
    for i in filtered_count + (FILTER_LENGTH >> 1)..sample_count {
        values[i] = values[(FILTER_LENGTH >> 1) + filtered_count - 1];
    }
}

/// Port of pack_dns.c: best_floating_line(): least-squares line through `values`; returns
/// (initial_y, final_y, max_error).
fn best_floating_line(values: &[i16]) -> (f64, f64, i16) {
    let num_values = values.len();
    let (mut left_sum, mut right_sum) = (0.0f64, 0.0f64);
    let center_x = (num_values as f64 - 1.0) / 2.0;
    for i in 0..num_values >> 1 {
        right_sum += values[num_values - i - 1] as f64;
        left_sum += values[i] as f64;
    }
    if num_values & 1 != 0 {
        right_sum += values[num_values >> 1] as f64 * 0.5;
        left_sum += values[num_values >> 1] as f64 * 0.5;
    }
    let center_y = (right_sum + left_sum) / num_values as f64;
    let m = (right_sum - left_sum) / (num_values as f64 * num_values as f64) * 4.0;
    let initial_y = center_y - m * center_x;
    let final_y = center_y + m * center_x;
    let mut max = 0.0f64;
    for (i, &v) in values.iter().enumerate() {
        let e = (v as f64 - (center_y + (i as f64 - center_x) * m)).abs();
        if e > max {
            max = e;
        }
    }
    (initial_y, final_y, (max + 0.5).floor() as i16)
}

/// (int32_t) cast of a double as x86-64 performs it (cvttsd2si): out-of-range and NaN give
/// INT32_MIN. (Rust's `as` saturates instead.)
fn c_f64_to_i32(x: f64) -> i32 {
    if x.is_nan() || x >= 2147483648.0 || x < -2147483648.0 {
        i32::MIN
    } else {
        x as i32
    }
}
