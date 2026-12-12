# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [1.0.1] - 2026-12-12

A fix for multichannel files whose header names no speakers, and byte identity with the
`wavpack` program for headers above 1 MB. The audio coding is unchanged; all crates move
to 1.0.1 together.

### Fixed

wavpack-container:

- `Layout::encode_config` no longer gives the encoder channel mask 0 for 3 to 18 channels.
  A `WAVE_FORMAT_EXTENSIBLE` header with `dwChannelMask` 0 (WAV, BWF, RF64, BW64, Wave64)
  or a DSDIFF file without speaker names used to make a stream with mask 0, which is valid
  WavPack but which FFmpeg refuses ("Insufficient channel information"). Such files are now
  encoded with the mask the `wavpack` CLI gives a header without the field, `(1 << n) - 1`
  (6 channels 0x3F, 8 channels 0xFF): the stream is byte-identical to the one
  `wavpack --channel-order=FL,FR,FC,...` (the first n speakers) writes. The stored header,
  and so the file `wvunpack` restores, is unchanged. Above 18 channels the mask is left as
  the CLI derives it.
- `Layout::encode_config` sets the new `EncodeConfig::wrapper_before_config`, so that a
  header above 1,000,000 bytes (an ADM `axml` of a few MB, say) is stored exactly as the
  `wavpack` program stores it: the CLI gives the header to libwavpack before the
  configuration, and the metadata-only blocks completed meanwhile carry stream version
  0x407 and an unknown length. Such streams used to differ from the CLI's in those block
  headers only.
- Wave64: the `fmt ` chunk is read as `wave64.c` reads it (rounded up to 8 bytes, `cbSize`
  ignored), so the channel mask, the extensible sub-format and the valid bits are the CLI's
  for every `fmt ` chunk size.

### Added

wavpack-rs:

- `EncodeConfig::wrapper_before_config` (default `false`, the library order): store the
  wrapper header as the `wavpack` program does (see above). wavpack-cffi's `CEncoder` and
  the oracle follow it.

wavpack-container:

- `default_channel_mask(channels)`: the CLI's mask for a header that names no speakers
  (mono 0x4, stereo 0x3, 3..=18 channels `(1 << n) - 1`, more 0x3FFFF).
- `Layout::encode_channel_mask()`: the mask `encode_config` uses. `Layout::channel_mask`
  is still exactly the mask the CLI derives from the header (documented per container).

wavpack-oracle, wvcrosscheck (test tools):

- `wavpack-oracle/tests/channel_mask_cli.rs`: WAV files of 1..=20, 24, 32, 48, 64, 128,
  255 and 256 channels (non-extensible, and extensible with mask 0), extensible headers
  with a real mask / fewer / more speakers than channels, ADM BW64 / RF64 files (`axml` +
  `chna` + `dbmd`, PCM format tag and extensible, 2 to 256 channels, `axml` up to 2 MB),
  Wave64, AIFF/AIFF-C, DSF and DSDIFF are encoded with wavpack-container's configuration
  and with the `wavpack` 5.8.1 program (`--no-threads`): the `.wv` files must be
  byte-identical, decode to the same channel mask, and `wvunpack` must restore ours
  exactly. Above 256 channels, where the CLI takes raw PCM only, 257 to 4096 channels are
  compared with `wavpack --raw-pcm-ex` (the RIFF header it makes up included). A third test
  decodes the files with FFmpeg when it is installed (CI: Ubuntu's FFmpeg 6.1.1) and
  requires the exact samples for every stream whose mask names its channels.
  `WAVPACK_TEST_MANY_CHANNELS=1` makes every file long enough for several blocks.
- wvcrosscheck's `many_channels_vs_libwavpack` (with `WAVPACK_TEST_MANY_CHANNELS=1`): 1 to
  4096 channels and ADM files with `axml` of 2, 15 and 17 MB against libwavpack and the CLI.
- wvcrosscheck compares every mode with the `wavpack` program as well (`--cli PATH`; by
  default `wavpack` on the PATH when it is 5.8.1; `--no-cli`): byte identity, and the
  channel mask, a difference in which is FATAL. Until now it compared wavpack-rs only with
  libwavpack given the same configuration, so a wrong configuration could not show.

### Found in the CLI (5.8.1), kept for byte identity

- Above 18 channels without speakers named (non-extensible header, AIFF, raw PCM) the mask
  is 0x3FFFF and the other channels are unassigned; nothing else is stored (no
  `QMODE_CHANS_UNASSIGNED`, which is never written to a stream, no channel identities: the
  CLI passes identities only for CAF files). The CLI takes at most 256 channels from a
  file (`WAVPACK_MAX_CLI_CHANS`), 4096 from raw PCM (`--raw-pcm-ex`); wavpack-container
  takes up to 4096 from any container.
- Samples per block: 12,000 at 48 kHz once `rate / 4 * channels` exceeds 75,000 (the block
  is halved down to 12,000, never below), so a 4096-channel block holds 12,000 frames
  (libwavpack buffers up to 1.5 blocks, 73.7 million samples, about 295 MB as 32-bit
  integers; wavpack-rs the same).
- By default the CLI packs mono and stereo files on worker threads, one block each, every
  block starting without the previous block's encoder state: its `.wv` of a mono or stereo
  file longer than a block depends on the number of CPUs. `--no-threads` gives the
  single-threaded stream, which libwavpack's API and wavpack-rs produce. Multichannel files
  come out the same either way.
- An extensible header's `dwChannelMask` is used as it is. With fewer speakers than channels
  (8 channels, mask 0x3F) the stream is valid and FFmpeg refuses it ("Channel mask does not
  match"); with more speakers than channels (4 channels, mask 0x3F) neither libwavpack's
  reader nor wavpack-rs reads the stream back ("not compatible with this version of WavPack
  file"), so a verifying writer refuses it.
- More than 18 channels without speakers named get mask 0x3FFFF (18 speakers), which FFmpeg
  refuses as well.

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
