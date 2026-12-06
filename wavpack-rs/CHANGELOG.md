# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [0.2.0] - unreleased

### Added

- `EncodeConfig::extra_metadata`: application sub-blocks (ids `0x30..=0x3e`, i.e.
  `ID_OPTIONAL_DATA` and outside libwavpack's ids) stored right after the wrapper header;
  every decoder skips them. Empty by default (the stream is then exactly libwavpack's). A new
  public field: code that builds `EncodeConfig` with a struct literal must add it.
- `StreamEncoder::set_md5()`: the MD5 sum known only after the last sample
  (`WavpackStoreMD5Sum()`); byte-identical to giving it up front.
- `StreamDecoder::set_max_leading_metadata_blocks()`: read streams whose wrapper header
  needs more than libwavpack's 17 metadata-only blocks (about 17 MB).
- New crate `wavpack-container`: the container parser of wvcrosscheck as a library (WAV,
  BWF, RF64, BW64, Wave64, DSF, DSDIFF), plus **AIFF and AIFF-C** (`NONE`, `sowt`, `fl32`, as
  `cli/aiff.c`: big-endian and signed 8-bit samples, `QMODE_BIG_ENDIAN` /
  `QMODE_SIGNED_BYTES`, `WP_FORMAT_AIF`), sample conversions both ways, read-only I/O
  helpers, and synthetic test files (feature `testfiles`).
- New crate `wavpack-cffi`: wvcrosscheck's libwavpack build (from `WAVPACK_SRC`, now also
  `WAVPACK_STATIC_LIB_DIR`, or the system library) and streaming bindings, shared.
- Tests: `extra_metadata` skipped by libwavpack and wavpack-rs (samples, wrapper, MD5;
  small and multi-block headers; invalid ids refused), `set_md5` against libwavpack, the
  leading-metadata limit; wvcrosscheck's corpus now has AIFF / AIFF-C files (16-bit, signed
  8-bit, 20-in-24-bit with an `SSND` offset, 5.1 24-bit, `sowt`, `fl32`, `ulaw` refused)
  whose streams must be byte-identical to libwavpack's.

### Changed

- `StreamDecoder::info()` now has `qmode` and `config_flags` as soon as the first audio
  block is decoded (they were filled in only by `finish()`).
- wvcrosscheck uses both new crates and checks AIFF / AIFF-C files too.

## [0.1.2] - unreleased

### Changed

- The extra modes (`-x1` ..= `-x6`) encode much faster; every stream stays byte-identical
  to libwavpack 5.8.1 (x86-64 assembly build, and the portable build with
  `EncodeConfig::log2_portable`). The filter search keeps C's candidates, order and
  comparisons, but:
  - `recurse_*()` evaluates all candidate terms of a depth together, one SIMD lane per
    candidate (and channel), with their residuals scored on the fly;
  - candidate filters (`execute_*()`, `sort_*()`, `delta_*()`) run as chains: each pass is
    seeded from the first 2048 samples of its input in turn, then all passes run fused over
    the rest of the block (AVX2 / NEON: one lane per pass);
  - `log2buffer()` is an SSE4.1 / AVX2 / NEON kernel (same limit semantics);
  - backward passes run on the fast forward loops (over a reversed copy);
  - the search buffers are kept in the encoder and reused (no allocations per block).
  Single thread on an i5-8500B, against libwavpack with its x86-64 assembly: `-x4`
  1.7..1.85 times, `-x6` 2.0..2.4 times the C speed (it was 0.95..1.0); SSE4.1 only about
  1.2..1.3 times; without SIMD unchanged (the search then runs the C order of loops).
  Default and high modes are unchanged.
- x86-64: AVX2 is detected at run time (`WAVPACK_RS_NO_AVX2=1` limits the kernels to
  SSE4.1, for testing); AVX2 kernels are used for the filter search only.

### Added

- Tests: every `log2buffer()` kernel against the scalar function (random buffers and
  limits, blocks of <= 4 significant bits, both log2 behaviours); the batched candidate
  evaluation and the chained passes against the one-candidate C order (seeded state,
  scores, residuals); the chain kernels against `crate::decorr`. `encode_extra_modes` now
  requires byte identity (it allowed differences of up to 1 %).
- wvbench: `WVBENCH_MODES` (e.g. `default,high,x1,x4,x6`) and `WVBENCH_CASES`.

## [0.1.1] - 2026-12-05

### Added

- `EncodeConfig::log2_portable` (default `false`): produce the output of libwavpack's
  portable C build instead of its x86-64 assembly build. The two `log2buffer()` versions
  can choose different (equally valid) filters for blocks with at most 4 significant
  bits; the option raises the filter search's limit to `9 << 8`, which makes wavpack-rs
  reproduce the portable version exactly. The encoder's speed is unchanged. (A new public
  field: code that builds `EncodeConfig` with a struct literal must add it; code using
  `EncodeConfig::new` is unaffected.)
- wavpack-oracle: `lib_build()` detects at run time whether the linked libwavpack has the
  x86-64 assembly (a probe encode, cross-checked against `log2buffer_x64` in a static
  library), and `for_oracle()` sets `log2_portable` to match; every C comparison now
  demands byte identity on aarch64 Linux and Apple Silicon too. `fuzz_property` also checks
  the other setting (lossless; differs only from a block of <= 4 significant bits on).
- wvcrosscheck: the same detection (also for a system library, which used to be
  "unknown"); wavpack-rs runs with the matching `log2_portable`, so the streams must be
  identical on every CPU.
- `docs/upstream-notes.md`: the trailer limit and the asm / portable difference of
  libwavpack 5.8.1, with reproducers.

### Fixed

- CI: every oracle test that demanded byte identity failed on aarch64 Linux and Apple
  Silicon, where libwavpack is the portable C build (first: `fuzz_property`'s
  `property_random_configs`).
- `hybrid_diff` on aarch64: a hybrid block of one sample with a correction stream hits
  undefined behaviour in libwavpack's `pack_dns.c` (division by zero, then an infinite /
  NaN double converted to `int32_t`), which x86-64 and aarch64 resolve differently;
  wavpack-rs follows x86-64. The test now allows that difference (still lossless, same
  lossy decode) off x86-64 only.
- wvcrosscheck: a trailer above libwavpack's reader limit (pieces of up to 1,000,000 bytes
  are added only while less than 16 MiB are held, so at most 17,000,000 bytes come back)
  was reported as FATAL. It is now predicted from the stream and classified as `limit`
  when libwavpack's rebuild is exactly the original cut there and every wavpack-rs decode
  is exact; anything else is still FATAL. `wvunpack` silently drops the rest of such a
  trailer (see `docs/upstream-notes.md`).
- wvcrosscheck memory: the header and trailer are no longer copied into each mode's
  configuration, libwavpack's wrapper data is verified in place, the two encoders' final
  blocks are written out one after the other, and on Linux (glibc) allocations of 1 MiB
  or more are returned to the OS when freed. Peak RSS with three threads over files with
  18 to 26 MB trailers: 535 MB before, about 260 MB now.

## [0.1.0] - 2026-12-05

First release: a pure-Rust port of the WavPack 5.8.1 codec, byte-identical to libwavpack
5.8.1 (x86-64 build).

### Added

- Decoder for WavPack 4/5 streams: integer PCM (1..32 bits), 32-bit float, 1..4096
  channels, every compression and extra mode, DSD (fast and high), hybrid streams with or
  without their correction stream. Every block checksum and audio CRC is verified; damaged
  or inconsistent input is an error, never silently wrong audio.
- Encoder with the same coverage: fast/default/high/very high, `-x1`..`-x6`, DSD,
  hybrid (bits per sample or kbps, fixed or dynamic noise shaping, correction streams),
  32-bit optimisation, custom block sizes, channel masks and identities, wrapper
  header/trailer and MD5 storage.
- Block-parallel API: `encode_blocks_par`, `decode_blocks_par` (results identical to the
  sequential calls).
- Hard-coded-filter kernels for the default term lists, fused stereo passes, SSE4.1
  (x86-64, run-time detected) and NEON (aarch64) stereo kernels with scalar twins;
  `WAVPACK_RS_NO_SIMD=1` forces the scalar code.
- Differential test suite against libwavpack (`wavpack-oracle`), corruption fuzzing,
  float bit-pattern sweep, CLI interop, golden-output test for other architectures.
- Documentation of the format and the algorithm, with every ported function mapped to its
  libwavpack counterpart.
- Incremental API with bounded memory: `StreamEncoder` (samples in pieces of any size,
  output byte-identical to `encode_with`) and `StreamDecoder` (stream bytes in pieces of any
  size, same samples, parameters and checks as `decode`).
- `EncodeConfig::file_format` / `EncodeConfig::file_extension`, the equivalent of
  libwavpack's `WavpackSetFileInformation()` (stored in the stream; a non-zero file format
  selects the `ID_ALT_HEADER` / `ID_ALT_TRAILER` wrapper sub-blocks, as in libwavpack).

### Fixed

- Wrapper headers and trailers are split into metadata blocks exactly as libwavpack does
  (a separate metadata-only block for more than 16384 bytes of header, 1,000,000-byte
  metadata blocks): streams with large wrappers (e.g. BWF files with big `iXML`/`axml`
  chunks) are now byte-identical to libwavpack's, and wrappers above 32 MB no longer
  overflow the 24-bit sub-block length.
- The wrapper sub-block id follows the file format (as libwavpack), not the qmode.
- `decode` returns an `ID_ALT_HEADER` wrapper (DSF, DSDIFF, Wave64, ... sources) in
  `Info::riff_header`; it was dropped.

### Known deviations

- Hybrid mode with dynamic noise shaping, blocks of exactly 15 samples: libwavpack reads
  out of bounds there (undefined behaviour); wavpack-rs does not, so the output may differ
  in that case.
