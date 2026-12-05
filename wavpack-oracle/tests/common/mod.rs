// Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic).
// SPDX-License-Identifier: BSD-3-Clause

//! Deterministic test corpus shared by the differential tests (std only).
#![allow(dead_code)]

/// SplitMix64 PRNG (deterministic, seedable).
#[derive(Clone)]
pub struct Rng(pub u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    pub fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }
    pub fn below(&mut self, n: u64) -> u64 {
        if n == 0 {
            0
        } else {
            self.next_u64() % n
        }
    }
    pub fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    /// uniform in [-1, 1)
    pub fn sym(&mut self) -> f64 {
        self.unit() * 2.0 - 1.0
    }
    pub fn gauss(&mut self) -> f64 {
        let u1 = self.unit().max(1e-300);
        let u2 = self.unit();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

/// PCM sample format in libwavpack int32 conventions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fmt {
    pub bits: u32,
    pub bytes: u32,
    pub float: bool,
}

impl Fmt {
    pub const fn int(bits: u32, bytes: u32) -> Self {
        Fmt { bits, bytes, float: false }
    }
    pub const fn f32() -> Self {
        Fmt { bits: 32, bytes: 4, float: true }
    }
    pub fn max(&self) -> i64 {
        (1i64 << (self.bytes * 8 - 1)) - 1
    }
    pub fn min(&self) -> i64 {
        -(1i64 << (self.bytes * 8 - 1))
    }
    /// Container-scale value with the (bytes*8 - bits) low bits cleared.
    pub fn quantize(&self, v: i64) -> i32 {
        let v = v.clamp(self.min(), self.max());
        let shift = self.bytes * 8 - self.bits;
        ((v >> shift) << shift) as i32
    }
    /// Map a real value in [-1, 1] to a sample.
    pub fn from_unit(&self, x: f64) -> i32 {
        if self.float {
            (x as f32).to_bits() as i32
        } else {
            self.quantize((x * self.max() as f64).round() as i64)
        }
    }
    pub fn name(&self) -> String {
        if self.float {
            "f32".into()
        } else {
            format!("i{}/{}", self.bits, self.bytes * 8)
        }
    }
}

pub const FORMATS: [Fmt; 8] = [
    Fmt::int(8, 1),
    Fmt::int(16, 2),
    Fmt::int(24, 3),
    Fmt::int(32, 4),
    Fmt::f32(),
    Fmt::int(12, 2),
    Fmt::int(20, 3),
    Fmt::int(24, 4),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Signal {
    Silence,
    FullNoise,
    Gaussian,
    Sine,
    Chirp,
    Dialogue,
    DcOffset,
    Clipped,
    AltExtremes,
    Ramp,
    SparseImpulses,
    Correlated,
    FloatSpecials,
    LowBitsNoise,
}

pub const SIGNALS: [Signal; 14] = [
    Signal::Silence,
    Signal::FullNoise,
    Signal::Gaussian,
    Signal::Sine,
    Signal::Chirp,
    Signal::Dialogue,
    Signal::DcOffset,
    Signal::Clipped,
    Signal::AltExtremes,
    Signal::Ramp,
    Signal::SparseImpulses,
    Signal::Correlated,
    Signal::FloatSpecials,
    Signal::LowBitsNoise,
];

/// Special float bit patterns (+/-0, denormals, +/-inf, NaNs with payloads, extremes).
pub const FLOAT_SPECIALS: [u32; 16] = [
    0x0000_0000, // +0
    0x8000_0000, // -0
    0x0000_0001, // smallest denormal
    0x8000_0001,
    0x007f_ffff, // largest denormal
    0x807f_ffff,
    0x0080_0000, // smallest normal
    0x7f7f_ffff, // FLT_MAX
    0xff7f_ffff, // -FLT_MAX
    0x7f80_0000, // +inf
    0xff80_0000, // -inf
    0x7fc0_0000, // quiet NaN
    0xffc0_0001, // negative NaN with payload
    0x7f80_0001, // signalling NaN
    0x7fbf_ffff, // NaN max payload
    0x3f80_0000, // 1.0
];

/// Generate `frames` x `channels` interleaved samples.
pub fn generate(sig: Signal, fmt: Fmt, channels: u32, frames: usize, rate: u32, seed: u64) -> Vec<i32> {
    let mut rng = Rng::new(seed ^ (sig as u64) << 32 ^ (channels as u64) << 16 ^ fmt.bits as u64);
    let nch = channels as usize;
    let mut out = vec![0i32; frames * nch];
    let rate = rate as f64;
    for c in 0..nch {
        let mut crng = Rng::new(rng.next_u64());
        let freq = 50.0 + 2000.0 * crng.unit();
        let amp = 0.1 + 0.89 * crng.unit();
        let phase = crng.unit() * 6.283;
        let dc = crng.sym() * 0.5;
        let mut state = 0.0f64;
        for f in 0..frames {
            let t = f as f64 / rate;
            let v: i32 = match sig {
                Signal::Silence => fmt.from_unit(0.0),
                Signal::FullNoise => {
                    if fmt.float {
                        (crng.sym() as f32).to_bits() as i32
                    } else {
                        let r = crng.next_u64() as i64;
                        let span = fmt.max() - fmt.min() + 1;
                        fmt.quantize(fmt.min() + r.rem_euclid(span))
                    }
                }
                Signal::Gaussian => fmt.from_unit((crng.gauss() * 0.15 * amp).clamp(-1.0, 1.0)),
                Signal::Sine => fmt.from_unit(amp * (2.0 * std::f64::consts::PI * freq * t + phase).sin()),
                Signal::Chirp => {
                    let k = 20000.0 / (frames as f64 / rate).max(1e-3);
                    fmt.from_unit(0.9 * (2.0 * std::f64::consts::PI * (20.0 * t + 0.5 * k * t * t)).sin())
                }
                Signal::Dialogue => {
                    // bursts of band-limited noise / voiced harmonics separated by digital silence
                    let seg = ((t * 3.0) as u64 + c as u64) % 3;
                    if seg == 2 {
                        fmt.from_unit(0.0)
                    } else {
                        state = state * 0.97 + crng.gauss() * 0.03;
                        let voiced = 0.3 * (2.0 * std::f64::consts::PI * 140.0 * t).sin()
                            + 0.15 * (2.0 * std::f64::consts::PI * 280.0 * t).sin();
                        let env = (std::f64::consts::PI * (t * 3.0).fract()).sin();
                        fmt.from_unit(((voiced + state * 4.0) * env * amp).clamp(-1.0, 1.0))
                    }
                }
                Signal::DcOffset => fmt.from_unit((dc + 0.05 * crng.sym()).clamp(-1.0, 1.0)),
                Signal::Clipped => fmt.from_unit((2.5 * (2.0 * std::f64::consts::PI * freq * t + phase).sin()).clamp(-1.0, 1.0)),
                Signal::AltExtremes => {
                    if fmt.float {
                        (if f & 1 == 0 { 1.0f32 } else { -1.0f32 }).to_bits() as i32
                    } else if f & 1 == 0 {
                        fmt.quantize(fmt.max())
                    } else {
                        fmt.quantize(fmt.min())
                    }
                }
                Signal::Ramp => fmt.from_unit(((f % 4096) as f64 / 2048.0) - 1.0),
                Signal::SparseImpulses => {
                    if crng.below(97) == 0 {
                        fmt.from_unit(crng.sym())
                    } else {
                        fmt.from_unit(0.0)
                    }
                }
                Signal::Correlated => {
                    // all channels share a common component (stereo/joint redundancy)
                    let base = 0.6 * (2.0 * std::f64::consts::PI * 440.0 * t).sin();
                    fmt.from_unit((base + 0.05 * crng.sym() * (c as f64 + 1.0) / nch as f64).clamp(-1.0, 1.0))
                }
                Signal::FloatSpecials => {
                    if fmt.float {
                        if crng.below(3) == 0 {
                            FLOAT_SPECIALS[crng.below(16) as usize] as i32
                        } else {
                            (crng.sym() as f32 * 0.5).to_bits() as i32
                        }
                    } else {
                        let picks = [fmt.max(), fmt.min(), 0, 1, -1];
                        fmt.quantize(picks[crng.below(5) as usize])
                    }
                }
                Signal::LowBitsNoise => {
                    if fmt.float {
                        // tiny values / denormal-range noise
                        f32::from_bits((crng.next_u32() & 0x807f_ffff) | ((crng.below(3) as u32) << 23)).to_bits() as i32
                    } else {
                        fmt.quantize((crng.next_u64() % 7) as i64 - 3)
                    }
                }
            };
            out[f * nch + c] = v;
        }
    }
    out
}

/// Canonical form for comparing decoded output with the input (8-bit and other ints are
/// already sign-extended by the generator; floats compare by bit pattern).
pub fn first_mismatch(a: &[i32], b: &[i32]) -> Option<usize> {
    if a.len() != b.len() {
        return Some(a.len().min(b.len()));
    }
    a.iter().zip(b.iter()).position(|(x, y)| x != y)
}
