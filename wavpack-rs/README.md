# wavpack-rs

A pure-Rust port of David Bryant's [WavPack](https://www.wavpack.com) lossless audio
codec. The encoder output is byte-identical to libwavpack 5.8.1, and the decoder returns
exactly what libwavpack returns.

* No C, no FFI, no dependencies. The only `unsafe` code is in the optional SIMD kernels;
  the rest of the crate is `#![deny(unsafe_code)]`.
* In-memory API: samples in, a complete standard `.wv` stream out, and back.
* Single-thread throughput on par with or faster than libwavpack's x86-64 assembly (see
  [Performance](#performance)), plus a block-parallel API for many independent chunks.

It was developed as the codec of an audio storage engine that keeps every WAV file as
WavPack and must give every byte back exactly.

## Scope

| Feature | Encode | Decode |
|---|---|---|
| Integer PCM, 1..=32 bits, 1..=4 bytes per sample | yes | yes |
| 32-bit float PCM (bit-exact, including NaN payloads, denormals, -0.0) | yes | yes |
| Modes: fast (`-f`), default, high (`-h`), very high (`-hh`) | yes | yes |
| Extra filter search `-x1` ..= `-x6` | yes | yes |
| 1..=4096 channels, channel masks, WavPack 5 channel identities | yes | yes |
| DSD (1-bit), fast and high modes | yes | yes |
| Hybrid (lossy) mode, kbps or bits/sample, noise shaping | yes | yes |
| Correction (`.wvc`) streams: lossy + correction = lossless | yes | yes |
| 32-bit optimisation (`CONFIG_OPTIMIZE_32BIT`), custom block sizes | yes | yes |
| Wrapper header/trailer (e.g. RIFF) and MD5 stored verbatim | yes | yes |
| Block checksums (WavPack 5) and audio CRCs | written | verified |

Every damaged or inconsistent stream is reported as an `Err`; the decoder never returns
silently wrong audio (libwavpack instead mutes the bad block and counts an error).

## Usage

```rust
use wavpack_rs::{decode, encode, Mode};

// interleaved 16-bit stereo, sign-extended in i32
let pcm: Vec<i32> = (0..44_100)
    .flat_map(|i| {
        let s = ((i as f64 * 0.03).sin() * 16_000.0) as i32;
        [s, -s / 3]
    })
    .collect();

let wv: Vec<u8> = encode(&pcm, 2, 16, 2, false, 44_100, Mode::Default)?;
let (decoded, info) = decode(&wv)?;
assert_eq!(decoded, pcm);
assert_eq!(info.bits_per_sample, 16);
# Ok::<(), wavpack_rs::Error>(())
```

Full configuration (channel mask, extra mode, block size, wrapper, MD5, hybrid):

```rust
use wavpack_rs::{EncodeConfig, Mode};

let frames: usize = 48_000;
let pcm: Vec<i32> = (0..frames * 6).map(|i| ((i * 7919) % 16_777_216) as i32 - 8_388_608).collect();

let mut cfg = EncodeConfig::new(6, 24, 3, false, 48_000, Mode::High);
cfg.channel_mask = Some(0x3f);              // 5.1
cfg.extra = 3;                              // -x3
cfg.wrapper_header = Some(b"RIFF....WAVE".to_vec());
let wv = wavpack_rs::encode_with(&pcm, &cfg)?;

let (decoded, info) = wavpack_rs::decode(&wv)?;
assert_eq!(decoded, pcm);
assert_eq!(info.wrapper_header, b"RIFF....WAVE");
# Ok::<(), wavpack_rs::Error>(())
```

Float samples are passed as their IEEE-754 bit patterns:

```rust
let x: Vec<f32> = vec![0.0, -0.0, 0.5, -1.0, 1.0e-40, f32::INFINITY, f32::NAN];
let bits: Vec<i32> = x.iter().map(|f| f.to_bits() as i32).collect();
let wv = wavpack_rs::encode(&bits, 1, 32, 4, true, 48_000, wavpack_rs::Mode::Default)?;
let (back, info) = wavpack_rs::decode(&wv)?;
assert!(info.float);
assert_eq!(back, bits); // bit-exact, including -0.0 and the NaN payload
# Ok::<(), wavpack_rs::Error>(())
```

Hybrid with a correction stream:

```rust
use wavpack_rs::{EncodeConfig, HybridConfig, Mode};

let pcm: Vec<i32> = (0..44_100).map(|i| ((i as f64 * 0.02).sin() * 20_000.0) as i32).collect();
let mut cfg = EncodeConfig::new(1, 16, 2, false, 44_100, Mode::Default);
let mut hybrid = HybridConfig::new(4.0); // bits per sample
hybrid.create_wvc = true;
cfg.hybrid = Some(hybrid);
let out = wavpack_rs::encode_full(&pcm, &cfg)?;
let (exact, _) = wavpack_rs::decode_hybrid(&out.wv, out.wvc.as_deref())?;
assert_eq!(exact, pcm);
# Ok::<(), wavpack_rs::Error>(())
```

DSD bytes (8 one-bit samples per byte, interleaved by channel):

```rust
use wavpack_rs::qmode;

let dsd: Vec<u8> = (0..88_200u32).map(|i| [0x69u8, 0x96, 0x5a, 0xa5][(i % 4) as usize]).collect();
let wv = wavpack_rs::encode_dsd(&dsd, 2, 352_800, qmode::DSD_LSB_FIRST, true)?;
assert_eq!(wavpack_rs::decode_dsd(&wv)?.0, dsd);
# Ok::<(), wavpack_rs::Error>(())
```

Independent chunks on several threads (each result identical to the sequential call):

```rust
use wavpack_rs::{decode_blocks_par, encode_blocks_par, EncodeConfig, Mode};

let audio: Vec<i32> = (0..96_000 * 2).map(|i| (i % 3000) - 1500).collect();
let chunks: Vec<&[i32]> = audio.chunks(48_000 * 2).collect(); // 1 s each
let cfg = EncodeConfig::new(2, 16, 2, false, 48_000, Mode::Default);

let streams: Vec<Vec<u8>> = encode_blocks_par(&chunks, &cfg, 0) // 0 = all cores
    .into_iter()
    .collect::<Result<_, _>>()?;
let refs: Vec<&[u8]> = streams.iter().map(|s| s.as_slice()).collect();
for (decoded, chunk) in decode_blocks_par(&refs, 0).into_iter().zip(&chunks) {
    assert_eq!(&decoded?.0, chunk);
}
# Ok::<(), wavpack_rs::Error>(())
```

Sample conventions: integer samples are sign-extended in `i32` within the range of their
container (8-bit WAV data must be converted from unsigned: `s - 128`); if `bits_per_sample`
is smaller than the container, the valid bits are the upper ones and the low bits must be
zero. Channels are interleaved. See the crate documentation for details.

## Byte-identical to libwavpack, and how that is proven

The port follows libwavpack 5.8.1 function by function (every ported function names its C
counterpart, e.g. `Port of pack.c: pack_samples()`), and is checked against the C library
by a differential test suite (the `wavpack-oracle` crate in this repository, which links
the system libwavpack through a thin FFI layer; it is test-only and never a dependency of
`wavpack-rs`). The suite runs, among others:

| Test | Cases | Checked |
|---|---|---|
| Decoder vs libwavpack (`decoder_diff`) | 4212 streams made by libwavpack: 8..32-bit int, float, 1..128 channels, all modes incl. `-x1..-x6`, 8 kHz..384 kHz, custom block sizes, 32-bit optimisation, compatible (0x407) streams | samples and stream parameters identical |
| Encoder vs libwavpack (`encoder_diff`) | 3294 configurations, fast/default/high/very high | output byte-identical, lossless through both decoders |
| Extra modes (`encoder_extra`) | 2160 (`-x1..-x6` in every base mode) | byte-identical |
| DSD (`dsd_diff`) | 1520 (fast/high, DSD64/128/256, 44.1k and 48k families, LSB/MSB first, mono..6 ch) | byte-identical, lossless both ways |
| Hybrid / correction (`hybrid_diff`) | 1486 (int 8..32, float, mono/stereo/6 ch, all modes, 2.25..16 bits/sample and kbps) | wv+wvc lossless; lossy decode identical to libwavpack's; encoder byte-identical (see the one exception below) |
| Random configurations (`fuzz_property`) | 600 random configs and signals | byte-identical, lossless |
| Corrupted streams (`fuzz_property`) | 4000 bit flips, overwrites, truncations, splices (with and without fixed-up checksums) | never panics; anything accepted equals libwavpack's error-free decode |
| Float bit patterns (`float_bits`) | every exponent with edge/random mantissas, +/-0, denormals, inf, NaN payloads, a ~1.05 M-pattern sweep of the 2^32 space | bit-exact |
| Command-line interop (`cli_interop`, if `wavpack`/`wvunpack` are installed) | 360 cases | `wavpack` -> wavpack-rs and wavpack-rs -> `wvunpack` exact, RIFF header recovered |
| Golden hashes (`golden`, `golden_vs_c`) | hashes of encoder output | equal to libwavpack's; used to check other architectures without the oracle |
| Wrappers and streaming (`stream_wrapper`) | wrapper headers/trailers of 0 B .. 5 MB (PCM, DSD, WAV/W64/DSF/DFF file information); `StreamEncoder` / `StreamDecoder` with pieces of 1 sample .. whole stream; damaged streams | byte-identical, wrappers recovered; streaming = whole-stream results and errors |

Run it with `cargo test --release` in the repository root (libwavpack 5.8.1 must be
installed, see `wavpack-oracle/README.md` in the repository). Run it again with
`WAVPACK_RS_NO_SIMD=1` to check the scalar code paths.

CI runs the suite on x86-64 Linux, aarch64 Linux and Apple Silicon (real hardware), with
and without the SIMD kernels. Every release also carries prebuilt, self-contained test
bundles (`wavpack-rs-tests-<target>.tar.gz`: all test executables with libwavpack linked
statically, the `wavpack` / `wvunpack` programs, and `run-tests.sh`) for machines without
a Rust toolchain or network; see `wvcrosscheck/README.md`. `wvcrosscheck` (in the same
repository) runs the comparison on real audio files: WAV/BWF/RF64/BW64/Wave64/DSF/DSDIFF,
whole files rebuilt bit-exactly through both decoders.

Reference quirks reproduced on purpose (each is commented where it happens):

* `extra1.c` computes the initial weight of a delta-0 mono pass as an *unsigned* division
  (`int32_t / uint32_t`); the port does the same.
* `log2buffer()` applies its limit to every non-zero sample, as libwavpack's x86-64
  assembly (`log2buffer_x64`) does; the portable C version only checks values >= 256. Output
  is therefore identical to the x86-64 build of libwavpack; a libwavpack build without the
  assembly (aarch64, Apple Silicon, x86-64 with `--disable-asm`) can produce different
  (equally valid) streams for blocks whose samples have at most 4 significant bits. Set
  `EncodeConfig::log2_portable` to get that build's output instead (the filter search's
  limit is raised to `9 << 8`, which makes the two versions agree; no effect on speed).
  The differential suite detects which build it is linked with and requires byte identity
  with either.
* The C bit writer's behaviour for stray value bits above `nbits` is emulated exactly
  (never triggered by valid encoder state, but kept so the output is identical for every
  input).

The one known deviation: in hybrid mode with dynamic noise shaping, a block of exactly 15
samples makes `pack_dns.c` read one element past a 1-element array (undefined behaviour in
the C code). wavpack-rs does not read out of bounds, so its output can differ from
libwavpack's in that case only (4 of the 1486 hybrid test cases); the stream is valid and
decodes the same either way.

Related, CPU-dependent: in hybrid mode with a correction stream and dynamic noise shaping, a
block of a single sample makes `pack_dns.c` divide by zero and convert the infinite or NaN
result to `int32_t` (undefined behaviour). x86-64 gives `INT32_MIN`, and wavpack-rs
reproduces that on every CPU; libwavpack built for aarch64 saturates instead, so there its
stream differs in that case (the test suite allows exactly this on non-x86-64 hosts).

## Validation

### Real audio files (`wvcrosscheck`)

Every file is encoded by wavpack-rs and by libwavpack, and each `.wv` is decoded both ways.
The streams of the two encoders are compared byte for byte; every rebuilt file (wrapper
header + decoded audio + trailer) is compared with the original by whole-file SHA-256.

**x86-64, Intel Core i3-12100** — AVX2 / SSE4.1 kernels, libwavpack 5.8.1 with its x86-64
assembly, Ubuntu 26.04, wvcrosscheck 0.1.0:

| Run | Material | Modes | Result |
|---|---|---|---|
| Sample | 322 production audio files, 245.7 GB, two per folder from two volumes: 5.1 and stereo masters, stems, dialogue, M&E; ADM BW64/RF64 up to 10.7 GB | default and high on every file, `-x4` on 29 | streams byte-identical Rust vs C for every file and mode; every wavpack-rs decode rebuilt the original exactly; 59 records (29 files) `limit` (see below); 2 files unsupported (not audio) |
| Large files | 13 files over 4 GB, 78 GB | same | same results; 8 of them hit the trailer limit |
| **Total** | **335 files, 323.7 GB** | | **0 codec mismatches** |

`limit`: for wrapper trailers above 17 MB (here 18–26 MB: Pro Tools `DGDA` and XMP `_PMX`
chunks after the audio) libwavpack's reader returns only the first 17,000,000 bytes, while wavpack-rs
rebuilds the file exactly; wvcrosscheck reports these as `limit` (since 0.1.1), not as a
mismatch. See [Known C-side limits](#known-c-side-limits).

| Compressed / original | Median | p10 | p90 |
|---|---:|---:|---:|
| default | 0.440 | 0.236 | 0.590 |
| high | 0.438 | 0.234 | 0.585 |
| `-x4` | 0.404 | 0.181 | 0.584 |

| Real-file speed, MB/s, one thread per file (Rust / C) | Encode | Decode |
|---|---:|---:|
| default | 141 / 129 | 148 / 136 |
| high | 111 / 96 | 119 / 97 |

(`-x4` was made 1.7–1.85× faster than C afterwards, in 0.1.2; see [Performance](#performance).)

**aarch64, NVIDIA DGX Spark (GB10: Cortex-X925 + Cortex-A725)** — NEON kernels, libwavpack
5.8.1 portable C, Ubuntu 24.04, wavpack-rs / wvcrosscheck / test bundle 0.1.2:

* Offline test bundle: 30 of 30 test executables passed, with the NEON kernels and with
  the scalar code.
* 205 production audio files, 35.8 GB (RF64 120, RIFF 85; mono 193, stereo 12; 24-bit 201,
  float32 4; 48 kHz). Default and high on every file, `-x4` on 50: **0 FATAL, 0 stream
  differences**, 0 limits, 0 unsupported.

| Compressed / original | Median | p10 | p90 |
|---|---:|---:|---:|
| default | 0.510 | 0.394 | 0.637 |
| high | 0.508 | | |
| `-x4` | 0.500 | | |

| Real-file speed, median MB/s (Rust / C) | Encode | Decode |
|---|---:|---:|
| default | 217 / 125 | 214 / 120 |
| high | 176 | 181 |

**Apple M1** — NEON kernels, libwavpack 5.8.1 portable C, macOS 15.7, test bundle and
wvcrosscheck 0.1.2:

* Offline test bundle: 30 of 30 test executables passed, with the NEON kernels and with
  the scalar code.
* 201 production audio files, 216.9 GB (RF64 31, RIFF 170; 1 ch 159, 2 ch 4, 6 ch 14,
  8 ch 17, 12 ch 6, 48 ch 1; 24-bit 192, float32 9; 48 kHz; 7 files with ADM metadata,
  51.8 GB). Default and high on every file, `-x4` on 50: **0 FATAL, 0 stream
  differences**, 0 unsupported, 0 errors; 48 `limit` records on 21 files (141.1 GB), all
  wrapper trailers of 23.2–50.7 MB (Pro Tools `DGDA`, XMP `_PMX`), each rebuilt exactly
  by wavpack-rs; no header or `axml` limits.

| Compressed / original | Median | p10 | p90 |
|---|---:|---:|---:|
| default | 0.506 | 0.248 | 0.631 |
| high | 0.502 | | |
| `-x4` | 0.496 | | |

| Real-file speed, MB/s, one thread per file (Rust / C) | Encode | Decode |
|---|---:|---:|
| default | 155 / 93 | 146 / 66 |
| high | 125 | 117 |

Trailers over 17 MB occurred in 0 of 205 files of one set and in 21 of 201 files (65% of
the bytes) of another: in long-form material with Pro Tools metadata they are common, and
only wavpack-rs restores those files exactly.

### Synthetic benchmark on ARM (`wvbench`, 0.1.2)

Single thread, MB/s of PCM, Rust / C (portable-C libwavpack 5.8.1); output byte-identical.

| Material | Mode | DGX Spark encode | DGX Spark decode | M1 encode | M1 decode |
|---|---|---:|---:|---:|---:|
| stereo 24-bit 48 kHz | default | 236.9 / 124.2 | 223.7 / 146.5 | 164.8 / 92.4 | 161.7 / 86.6 |
| stereo 24-bit 48 kHz | high | 177.4 / 74.4 | 179.6 / 89.2 | 129.4 / 57.6 | 132.5 / 55.4 |
| 128 ch 24-bit 48 kHz | default | 196.8 / 113.6 | 200.5 / 103.3 | 125.3 / 70.7 | 120.4 / 55.8 |

Parallel blocks (`encode_blocks_par` / `decode_blocks_par`, stereo 24-bit 48 kHz, MB/s
encode / decode):

| Threads | 1 | 2 | 4 | 6 |
|---|---:|---:|---:|---:|
| DGX Spark | 193 / 218 | 291 / 319 | 469 / 560 | 723 / 857 |
| Apple M1 (4 performance cores) | 146 / 160 | | 380 / 423 | 419 / 384 |

128 channels, 6 threads on the DGX Spark: 978 MB/s decode.

### Synthetic differential suite

The `wavpack-oracle` tests against libwavpack 5.8.1: 4212 decoder streams, 3294 encoder
configurations, 2160 extra-mode cases, 1520 DSD cases, 1486 hybrid / correction cases,
600 random configurations, 4000 corrupted streams, a ~1.05 M-pattern float sweep, 360
command-line interop cases, golden hashes, wrappers and streaming (details in
[the table above](#byte-identical-to-libwavpack-and-how-that-is-proven)).

### Continuous integration

On every push: the whole suite on x86-64 Linux, aarch64 Linux and Apple Silicon (real
hardware), each with the SIMD kernels and with the scalar code (`WAVPACK_RS_NO_SIMD=1`);
the codec's tests with every per-family kernel override; the published crates with the
minimum supported Rust version; `cargo doc` with warnings as errors.

### Known C-side limits

Behaviour of libwavpack 5.8.1 found during the cross-checks (a trailer cut to
17,000,000 bytes on decoding, and two others) is written up in
[docs/upstream-notes.md](https://github.com/Andreicnt/wavpack-rs/blob/main/docs/upstream-notes.md).

## Performance

Single thread, MB/s of PCM, best of 3 (`cargo run --release -p wavpack-oracle --bin wvbench -- 10`).
CPU: Intel Core i5-8500B @ 3.00 GHz (x86-64, SSE4.1 kernels active). The C numbers are
libwavpack 5.8.1 with its x86-64 assembly, called through an in-memory reader/writer shim.
Output was byte-identical in every case.

| Material | Mode | Encode Rust | Encode C | Decode Rust | Decode C | Ratio |
|---|---|---:|---:|---:|---:|---:|
| mono 24-bit 48 kHz | default | 91.1 | 93.4 | 101.9 | 105.1 | 0.794 |
| mono 24-bit 48 kHz | high | 79.9 | 74.6 | 77.0 | 77.7 | 0.794 |
| stereo 16-bit 44.1 kHz | default | 78.5 | 61.0 | 86.4 | 81.9 | 0.729 |
| stereo 16-bit 44.1 kHz | high | 62.4 | 45.3 | 71.4 | 59.1 | 0.700 |
| stereo 24-bit 48 kHz | default | 118.2 | 89.4 | 123.8 | 113.4 | 0.819 |
| stereo 24-bit 48 kHz | high | 90.6 | 64.9 | 98.8 | 85.6 | 0.800 |
| 5.1 24-bit 48 kHz | default | 95.2 | 97.6 | 100.6 | 100.0 | 0.796 |
| 5.1 24-bit 48 kHz | high | 81.7 | 77.8 | 74.3 | 76.0 | 0.796 |
| stereo float32 48 kHz | default | 67.7 | 62.8 | 103.3 | 90.9 | 0.742 |
| stereo float32 48 kHz | high | 54.5 | 48.2 | 90.4 | 77.2 | 0.728 |
| stereo 24-bit 192 kHz | default | 120.4 | 93.3 | 123.7 | 117.1 | 0.817 |
| stereo 24-bit 192 kHz | high | 95.7 | 68.6 | 101.5 | 87.3 | 0.799 |
| 128 ch 24-bit 48 kHz | default | 87.0 | 81.8 | 87.8 | 89.0 | 0.828 |
| 128 ch 24-bit 48 kHz | high | 71.1 | 64.3 | 67.6 | 67.4 | 0.826 |

Extra modes (`WVBENCH_MODES=x4,x6 cargo run --release -p wavpack-oracle --bin wvbench -- 4`:
default mode plus `-x4` / `-x6`,
same CPU, same C library; output byte-identical in every case). The AVX2 column is the
default on this CPU; SSE4.1 is `WAVPACK_RS_NO_AVX2=1`, scalar `WAVPACK_RS_NO_SIMD=1`:

| Material | Extra | Encode Rust AVX2 | Rust SSE4.1 | Rust scalar | Encode C | AVX2 / C |
|---|---|---:|---:|---:|---:|---:|
| mono 24-bit 48 kHz | -x4 | 11.9 | 8.7 | 6.7 | 6.9 | ×1.72 |
| mono 24-bit 48 kHz | -x6 | 5.3 | 3.4 | 2.4 | 2.6 | ×2.04 |
| stereo 16-bit 44.1 kHz | -x4 | 7.8 | 5.2 | 3.8 | 4.3 | ×1.81 |
| stereo 16-bit 44.1 kHz | -x6 | 2.9 | 1.5 | 1.1 | 1.2 | ×2.42 |
| stereo 24-bit 48 kHz | -x4 | 12.2 | 8.0 | 6.8 | 6.6 | ×1.85 |
| stereo 24-bit 48 kHz | -x6 | 4.5 | 2.3 | 1.9 | 1.9 | ×2.37 |
| 5.1 24-bit 48 kHz | -x4 | 9.2 | 6.7 | 5.2 | 5.4 | ×1.70 |
| 5.1 24-bit 48 kHz | -x6 | 4.8 | 3.0 | 2.2 | 2.3 | ×2.09 |
| stereo float32 48 kHz | -x4 | 14.8 | 9.7 | 8.3 | 8.2 | ×1.80 |
| stereo float32 48 kHz | -x6 | 5.6 | 2.9 | 2.5 | 2.5 | ×2.24 |
| stereo 24-bit 192 kHz | -x4 | 10.4 | 6.9 | 5.8 | 5.7 | ×1.82 |
| stereo 24-bit 192 kHz | -x6 | 3.8 | 1.9 | 1.7 | 1.7 | ×2.24 |
| 128 ch 24-bit 48 kHz | -x4 | 7.8 | 5.9 | 4.6 | 4.7 | ×1.66 |
| 128 ch 24-bit 48 kHz | -x6 | 4.1 | 2.7 | 1.9 | 2.0 | ×2.05 |

Parallel scaling of `encode_blocks_par` / `decode_blocks_par` on the same CPU (6 cores,
`cargo run --release -p wavpack-rs --example par`), stereo 24-bit 48 kHz in 1 s chunks:
1 thread 90 / 114 MB/s (encode / decode), 6 threads 475 / 549 MB/s (x5.3 / x4.8).

How the speed is obtained: the default term list of each mode runs in a kernel with the
terms baked in (const generics, the same idea as libwavpack's hard-coded assembly filters);
stereo passes run fused, sample by sample, so the weight-update chains of all passes are in
flight at once; the bit writer uses a 64-bit accumulator with branch-free word spills.

### SIMD

* x86-64: SSE4.1 stereo kernels (encoder and decoder), selected at run time with
  `is_x86_feature_detected!`; `pmuldq` gives the exact 64-bit products the weight
  arithmetic needs. The filter search of the extra modes has SSE4.1 and AVX2 kernels
  (AVX2 detected at run time; `WAVPACK_RS_NO_AVX2=1` limits it to SSE4.1).
* aarch64: NEON kernels mirroring the SSE4.1 / AVX2 ones (NEON is part of the aarch64
  baseline).
* Everything else, or `WAVPACK_RS_NO_SIMD=1` in the environment: the scalar code.

The extra modes spend their time in the filter search, which tries many candidate
filters on every block. The C code (and its assembly) runs one candidate pass at a time and
waits for its weight-update chain at every sample. wavpack-rs evaluates the independent
candidates of the recursive search together, one SIMD lane each, scoring their residuals
on the fly; runs the passes of a candidate filter fused (one lane per pass) once each pass
has been seeded from the start of its input; and uses SIMD kernels for `log2buffer()`. The
candidates, the order in which their results are compared and all tie-breaking are C's, so
the chosen filters and the bytes are the same.

Every SIMD kernel has a scalar twin and must produce bit-identical results; unit tests
compare them on random data and state, and the whole differential suite can be run with
`WAVPACK_RS_NO_SIMD=1`.

### Kernel selection

The kernels form three families, chosen once per process. Any choice gives the same output
bytes; only the speed differs, so the environment variables below are safe to set:

| Variable | Effect |
|---|---|
| `WAVPACK_RS_NO_SIMD=1` | every family scalar (the reference code paths) |
| `WAVPACK_RS_NO_AVX2=1` | x86-64: SSE4.1 kernels only |
| `WAVPACK_RS_SIMD_STEREO=0` / `1` | fused stereo decorrelation, encoder and decoder (default on) |
| `WAVPACK_RS_SIMD_SEARCH=0` / `1` | filter search of the extra modes and the first block: batched candidates, `log2buffer()` (default on) |
| `WAVPACK_RS_SIMD_MONO=1` / `fused` / `0` / `auto` | a chain of mono passes in the filter search: the skewed SIMD kernel, the scalar fused kernels, or every pass over the block one after the other (default `auto`) |

`auto` for the mono chains measures the three choices once, at first use, on a fixed
synthetic block (well under a millisecond on current CPUs; separately for chains of up to
4, 8, 12 and 16 passes) and keeps the fastest for the life of the process. The skewed SIMD
kernel runs one pass per vector lane, so its speed is bounded by the latency of the vector
weight update (one step per sample), while the scalar fused kernels are bounded by
throughput; which one wins depends on the core. With `WAVPACK_RS_NO_SIMD=1`
the mono chains always run pass by pass.

`wavpack_rs::kernel_report()` describes what a process runs (including the calibration
timings). To measure every choice on a machine, run the benchmark in kernel mode (wavpack-rs
only, one child process per choice; on CPUs with big and little cores, pin it to one core
type, e.g. `taskset -c 0`):

```sh
cargo run --release -p wavpack-oracle --bin wvbench -- --kernels 2
```

## Limitations

* WavPack 3 (and older) streams are not decoded; WavPack 4 and 5 streams (stream versions
  0x402..0x410) are.
* APEv2 / ID3v1 tags at the end of a file are skipped by the decoder, not parsed, and there
  is no tag writer. Container formats (WAV/RF64/W64, DSF, DFF, ...) are not parsed: the
  caller provides samples and may store the container's header and trailer verbatim.
* No seeking API. Incremental (streaming) encoding and decoding with bounded memory is
  available through `StreamEncoder` / `StreamDecoder`; correction streams are whole-stream
  only.
* The NEON kernels are tested in CI on aarch64 Linux and Apple Silicon, and were validated
  on an NVIDIA DGX Spark and an Apple M1 (see [Validation](#validation)).
* Byte-identity is with libwavpack 5.8.1 as built for x86-64 by default, and with its
  portable C build when `EncodeConfig::log2_portable` is set (see the quirks above).

## Upstream synchronisation

wavpack-rs tracks libwavpack releases. Each ported file names the C sources it comes from,
and each ported function names its C function, so an upstream release is synchronised by:

1. diffing libwavpack between the two releases;
2. mapping every changed C function to its Rust counterpart via those annotations, and
   porting the change (keeping the documented quirks unless upstream changed them);
3. updating the oracle to the new libwavpack and running the full differential suite, with
   and without `WAVPACK_RS_NO_SIMD=1`, plus the golden test on aarch64 (regenerating the
   golden hashes only if the format output intentionally changed);
4. recording the libwavpack version in this README, the crate documentation and the
   CHANGELOG.

Bug fixes that would make the output differ from libwavpack are not made silently: they
are either sent upstream first or documented here as deviations.

## Licence and authors

BSD-3-Clause, the licence of WavPack itself; see [LICENSE](LICENSE). WavPack is
Copyright (c) 1998 - 2025 David Bryant (and Conifer Software); the Rust port and further
development are Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic). See
[AUTHORS](AUTHORS).
