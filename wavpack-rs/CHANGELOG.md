# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [0.1.0] - unreleased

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
