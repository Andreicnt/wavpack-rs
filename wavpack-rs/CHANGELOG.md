# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [1.0.1] - 2026-12-12

Multichannel streams now carry the channel mask the official `wavpack` program writes, and
streams are byte-identical to the program's for headers above 1 MB too. The audio coding
is unchanged. All crates of the repository move to 1.0.1 together.

### Fixed

- **Multichannel streams whose source header names no speakers were written with
  `channel_mask` 0; the mask is now derived as the official `wavpack` CLI derives it, so
  decoders such as FFmpeg accept the streams.** `wavpack_container::Layout::encode_config`
  gave the encoder mask 0 for 3 to 18 channels when the header had a mask field set to
  0. FFmpeg (6.1 and 8.0 tested) refuses a WavPack stream with more than 2 channels and
  mask 0 in short form ("Insufficient channel information"). The rules now (CLI 5.8.1,
  `cli/riff.c`, `wave64.c`, `aiff.c`, `dsf.c`, `dsdiff.c`):

  | Source | Mask |
  |---|---|
  | WAV / RF64 / BW64 without a mask field (`fmt ` chunk under 40 bytes or `cbSize` < 6; Wave64: under 40 bytes) | default: mono 0x4, stereo 0x3, 3..=18 channels `(1 << n) - 1`, more 0x3FFFF |
  | `WAVE_FORMAT_EXTENSIBLE` with a non-zero `dwChannelMask` | that mask, unchanged (any number of speakers) |
  | `WAVE_FORMAT_EXTENSIBLE` with `dwChannelMask` 0, 3..=18 channels | **new:** the default `(1 << n) - 1` (was 0) |
  | `WAVE_FORMAT_EXTENSIBLE` with `dwChannelMask` 0, 1-2 or more than 18 channels | 0, as the CLI |
  | AIFF / AIFF-C | the default |
  | DSF | from the channel type (0x4, 0x3, 0x7, 0x33, 0xF, 0x37, 0x3F) |
  | DSDIFF | the speakers named in `CHNL`; **new:** none named, 3..=18 channels: the default (was 0) |

  The CLI itself writes 0 for an extensible header with mask 0; the new stream is the one
  `wavpack --channel-order=FL,FR,FC,...` (the first n speakers) writes, byte for byte.
  `Layout::channel_mask` still holds the CLI's header-derived value.
- **Headers above 1 MB** (an ADM `axml` of a few MB, say) are stored exactly as the
  `wavpack` program stores them: it hands the header to libwavpack before the
  configuration, so the metadata-only blocks completed meanwhile carry stream version
  0x407 and an unknown length. `Layout::encode_config` now sets the new
  `EncodeConfig::wrapper_before_config`; such streams used to differ from the CLI's in
  those block headers only.
- **Wave64:** the `fmt ` chunk is read as `wave64.c` reads it (rounded up to 8 bytes,
  `cbSize` ignored), so mask, sub-format and valid bits follow the CLI for every chunk size.

### Who is affected

Streams of 3 to 18 channels made with `Layout::encode_config` (wavpack-container 0.2.0 to
1.0.0) from a `WAVE_FORMAT_EXTENSIBLE` WAV / BWF / RF64 / BW64 / Wave64 whose
`dwChannelMask` is 0, or from a DSDIFF file without speaker names. Non-extensible PCM
files already got the default mask. The audio and the stored header were always lossless:
every such file decodes and restores bit for bit; only some players refuse it. The same
applies to `.wv` files the official `wavpack` made from such sources.

### Repairing existing files

No re-encoding is needed. The mask lives in the `ID_CHANNEL_INFO` (0x0D) sub-block of
every block that starts a frame (`INITIAL_BLOCK`): one byte with the channel count followed
by up to four mask bytes, little-endian, or, above 8 streams, a 6- or 7-byte form whose
bytes 3..=5 (and 6) are the mask. A repair rewrites that sub-block in each such block,
updates the block size (`ckSize`) when the sub-block's length changes, and recomputes the
block's `ID_BLOCK_CHECKSUM`; every other byte stays as it is, and decoding before and after
gives the same samples and wrapper (check the stored MD5, or a whole-file hash).
`wvcrosscheck` now also compares every mode with the `wavpack` program: the channel mask
must be the CLI's, otherwise the file is FATAL.

### Added

- wavpack-rs: `EncodeConfig::wrapper_before_config` (default `false`, the library order;
  `EncodeConfig` is `#[non_exhaustive]`). wavpack-cffi's `CEncoder` and the oracle follow
  it.
- wavpack-container: `default_channel_mask(channels)` and `Layout::encode_channel_mask()`.
- wvcrosscheck: `--cli PATH` / `--no-cli` (default: `wavpack` on the PATH when it is
  5.8.1), run with `--no-threads` (see below); per mode a `cli` record (bytes identical,
  both masks) and a summary section.

### Tests

- `wavpack-oracle/tests/channel_mask_cli.rs`, byte identity with `wavpack --no-threads`
  5.8.1 plus an exact restore by the official `wvunpack`: WAV of 1..=20, 24, 32, 48, 64,
  128, 255 and 256 channels (non-extensible, and extensible with mask 0); extensible masks
  with fewer or more speakers than channels; ADM BW64 / RF64 (`axml` + `chna` + `dbmd`,
  PCM format tag and extensible, 2 to 256 channels, `axml` up to 2 MB); Wave64, AIFF /
  AIFF-C, DSF, DSDIFF. 257 to 4096 channels, which the CLI takes only as raw PCM, against
  `wavpack --raw-pcm-ex`. 175 encodes and 8 raw streams, all byte-identical.
- FFmpeg acceptance (same file, CI on Linux with the distribution's FFmpeg): every stream
  whose mask names exactly its channels decodes to the exact samples (56 files of 1 to 18
  channels, among them ADM files of 2 to 16 channels).
- `WAVPACK_TEST_MANY_CHANNELS=1`: files of several blocks per count, and wvcrosscheck's
  `many_channels_vs_libwavpack` (1 to 4096 channels, ADM up to 4096 channels, `axml` of 2,
  15 and 17 MB) against libwavpack and the CLI.

### Found in the CLI (5.8.1), kept for byte identity

- Above 18 channels the mask is 0x3FFFF and the other channels are unassigned; nothing
  else is stored (`QMODE_CHANS_UNASSIGNED` is never written to a stream, and the CLI
  passes channel identities only for CAF). FFmpeg refuses these streams (mask and channel
  count disagree); it does read extensible-mask-0 streams of 19 to 64 channels, and
  refuses 128 channels and more whatever the mask. The CLI takes at most 256 channels from
  a file, 4096 from raw PCM; wavpack-container takes up to 4096 from any container.
- An extensible mask with fewer speakers than channels is kept (FFmpeg refuses the
  stream); with more speakers than channels, neither libwavpack nor wavpack-rs reads the
  CLI's stream back ("not compatible with this version of WavPack file").
- 4096 channels at 48 kHz: 12,000 frames per block (the block shrinks with the channel
  count, never below 12,000); libwavpack buffers up to 1.5 blocks.
- By default the CLI packs mono and stereo files on worker threads, each block starting
  without the previous block's state, so its `.wv` of such a file depends on the number of
  CPUs. `--no-threads` gives the single-threaded stream that libwavpack's API and
  wavpack-rs produce; multichannel files are the same either way.

### Upgrading

Drop-in. Code that builds `EncodeConfig` with `EncodeConfig::new` is unaffected. Streams
from `Layout::encode_config` change only for the affected inputs above (mask, and with it
the stereo pairing of the channels) and for headers above 1 MB (block headers); files
written by earlier versions stay valid and can be repaired as described.

## [1.0.0] - 2026-12-06

The first semver-stable release. All crates of the repository are version 1.0.0; the
published ones (`wavpack-rs`, `wavpack-container`) declare a minimum supported Rust version
of 1.79. Audio streams are byte-identical to 0.2.0's (and libwavpack 5.8.1's); only where
an `extra_metadata` entry meets a metadata block boundary did the layout change (see
*Fixed*).

### Changed (breaking)

wavpack-rs:

- `Error`, `Info`, `EncodeConfig`, `HybridConfig` and `Encoded` are `#[non_exhaustive]`, so
  that fields and error variants can be added in minor versions. Build an `EncodeConfig`
  with `EncodeConfig::new(..)` and set fields on it, a `HybridConfig` with the new
  `HybridConfig::new(bitrate)`; a `match` on `Error` needs a wildcard arm.
- `Info::riff_header` / `Info::riff_trailer` are now `Info::wrapper_header` /
  `Info::wrapper_trailer`, the names `EncodeConfig` and `StreamDecoder::wrapper_header()`
  use (the wrapper of a Wave64, AIFF, DSF or DSDIFF file is not RIFF).
- `EncodeConfig::channel_ids` is now `EncodeConfig::channel_identities`, as in `Info`.
- `EncodeConfig::new`'s second parameter is named `bits_per_sample`, like the field.

wavpack-container:

- `Kind` and `SampleFmt` are `#[non_exhaustive]` (formats can be added, e.g. CAF); `Layout`
  and `Chunk` are `#[non_exhaustive]`.
- `Layout::bits`, `Layout::rate` and `Layout::wv_rate` are now `bits_per_sample`,
  `sample_rate` and `wavpack_sample_rate`; `Layout::adm()` is now `Layout::has_adm()`.
- The `testfiles` feature is documented as test support outside the semver guarantees.

### Added

- `HybridConfig::new(bitrate)`.
- `Debug` for `StreamEncoder` and `StreamDecoder`; `Clone`, `Debug`, `PartialEq`, `Eq` for
  `Encoded`; `Clone`, `Debug`, `PartialEq`, `Eq` for `wavpack_container::Parsed`, and
  `PartialEq`, `Eq` for `Layout`.
- `wavpack_container::Layout::encode_config(mode)`: the `EncodeConfig` for a parsed file
  (channels, bits, bytes, float, rate, channel mask, qmode, file format), as the CLI sets
  it up.
- Per-family kernel selection, read once per process: `WAVPACK_RS_SIMD_STEREO=0|1`,
  `WAVPACK_RS_SIMD_SEARCH=0|1`, `WAVPACK_RS_SIMD_MONO=1|fused|0|auto` (see the README,
  *Kernel selection*). `wavpack_rs::kernel_report()` describes the choices in effect.
- `wvbench --kernels [secs]`: wavpack-rs alone, once per kernel choice (one child process
  each), encode and decode tables, so the owner of a CPU can see which kernels pay off
  there in one run.
- CI: an MSRV job (Rust 1.79, published crates) and the codec's tests with every
  per-family kernel override.
- README: a *Validation* section (real-file cross-checks on x86-64, aarch64 Linux and
  Apple M1, ARM benchmarks, the synthetic suite, CI).

### Fixed

- aarch64, mono default mode on an NVIDIA DGX Spark: wvbench 0.1.2 measured mono 24-bit
  default encoding at 103.7 MB/s with NEON against 188.3 MB/s with the scalar code, while on
  the same machine NEON was faster in mono high mode (168.0 against 146.4) and an Apple M1
  was faster with NEON in both modes. The only code of a mono default encode that depends on
  the SIMD setting is the first block's filter choice (a chain of the 5 default passes over
  the block, and one `log2buffer()`); mono high runs the same NEON chain with 10 passes. The
  C encoder in the same row was unchanged (118.8 / 118.7 MB/s), and that row is the first
  timed case of the process, so the most likely cause is the measurement itself: the first
  case ran on a Cortex-A725 core or during a clock ramp (103.7 / 188.3 is about the
  A725 / X925 performance ratio) and the process was moved before the C timing. Changes:
  - wvbench runs about 0.5 s of warm-up work before the first timed case
    (`WVBENCH_WARMUP_MS`), and `wvbench --kernels` measures every kernel choice in one run
    (pin it to one core type on big.LITTLE CPUs);
  - the NEON mono chain kernel no longer builds each pass's `sam` from four dependent
    single-lane loads (`ldr s` + `ld1 {v.s}[n]`) of 16-byte rows stored one or two steps
    earlier, on the step-to-step dependency chain (a pattern that store-to-load forwarding
    handles differently from core to core): it reads only whole rows, at the addresses of
    earlier 16-byte stores, merged by lane masks; the start-up steps run in a loop of their
    own; the output lane stays in registers; the weight update is two operations shorter;
  - a skewed SIMD chain is bounded by the latency of the vector weight update, the scalar
    fused kernels by throughput, so which is faster depends on the core: the choice (and
    the pass-by-pass loops) is now measured once per process on a fixed synthetic block
    (`WAVPACK_RS_SIMD_MONO=auto`, every CPU), with per-family overrides.
- `extra_metadata`: an entry is never split across metadata blocks unless it alone exceeds
  one (it could be split at a block boundary before).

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
