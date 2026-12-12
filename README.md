# wavpack-rs

A pure-Rust port of David Bryant's
[WavPack](https://www.wavpack.com) lossless audio codec, byte-identical to libwavpack 5.8.1
and as fast as or faster than its hand-written x86-64 assembly.

| Crate | What it is |
|---|---|
| [`wavpack-rs`](wavpack-rs/) | The codec: lossless int/float PCM, high/extra modes, DSD, hybrid + `.wvc`, up to 4096 channels; SSE4.1 / AVX2 / NEON kernels with a scalar fallback; block-parallel API. No C, no dependencies. |
| [`wavpack-container`](wavpack-container/) | Audio containers: WAV/BWF, RF64/BW64, Wave64, AIFF/AIFF-C, DSF/DSDIFF split into wrapper header + audio + trailer exactly as the `wavpack` CLI does (header and trailer stored verbatim, so every byte comes back), sample conversions both ways, synthetic test files. Pure Rust. |
| [`wavpack-cffi`](wavpack-cffi/) | Minimal streaming bindings to libwavpack 5.8.1 (C), compiled from source and linked statically, for cross-checks. |
| [`wavpack-oracle`](wavpack-oracle/) | Test-only: differential tests against libwavpack (C) — every stream must be byte-identical. |
| [`wvcrosscheck`](wvcrosscheck/) | Test tool: runs Rust↔C encode/decode over real audio files (WAV, BWF/BW64/ADM, RF64, W64, AIFF/AIFF-C, DSF, DFF) and proves every rebuilt file is identical to the original. |

```sh
cargo test --release                        # needs libwavpack 5.8.1 for the oracle tests
WAVPACK_RS_NO_SIMD=1 cargo test --release   # same, scalar code paths
cargo test --release -p wavpack-rs          # codec only, no C needed
```

Prebuilt `wvcrosscheck` / `wvbench` binaries and offline test bundles for Linux x86-64,
Linux aarch64 and macOS arm64 are attached to each [release](../../releases).

## Channel layouts

WavPack stores up to 4096 channels and a Microsoft channel mask (18 named speakers,
`FL FR FC LFE BL BR FLC FRC BC SL SR TC TFL TFC TFR TBL TBC TBR`). `wavpack-container`
gives the encoder the mask the official `wavpack` 5.8.1 program derives from the source:

* a WAV / RF64 / BW64 / Wave64 header without a mask field, and AIFF: mono 0x4, stereo
  0x3, 3 to 18 channels `(1 << n) - 1` (6 channels 0x3F, 8 channels 0xFF), more than 18
  channels 0x3FFFF (the first 18 channels named, the others unassigned);
* `WAVE_FORMAT_EXTENSIBLE`: its `dwChannelMask` as it is; a mask of 0 with 3 to 18
  channels becomes `(1 << n) - 1` (what `wavpack --channel-order=FL,FR,...` writes; the
  program without that option writes 0, which FFmpeg refuses), otherwise it stays 0;
* DSF: from the channel type; DSDIFF: the speakers named in `CHNL` (none named, 3 to 18
  channels: `(1 << n) - 1`).

No channel identities are written for these containers (the CLI writes them only for
CAF). Every channel count from 1 to 4096 is supported; the CLI itself takes up to 256
channels from a file and 4096 from raw PCM. FFmpeg reads streams whose mask names exactly
their channels; it refuses streams above 18 channels with mask 0x3FFFF and, in the
versions tested (6.1, 8.0), any stream of 128 channels or more. See
[CHANGELOG 1.0.1](wavpack-rs/CHANGELOG.md).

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

(`-x4` was made 1.7–1.85× faster than C afterwards, in 0.1.2; see [Performance](https://github.com/Andreicnt/wavpack-rs/blob/main/wavpack-rs/README.md#performance).)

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
[wavpack-rs/README.md](wavpack-rs/README.md#byte-identical-to-libwavpack-and-how-that-is-proven)).

### Channel layouts against the `wavpack` program (1.0.1)

`wavpack-oracle/tests/channel_mask_cli.rs` and wvcrosscheck's `many_channels_vs_libwavpack`
(opt-in, `WAVPACK_TEST_MANY_CHANNELS=1`), on x86-64 with libwavpack 5.8.1 (assembly build):

| Material | Channels | `.wv` vs `wavpack --no-threads` | Official `wvunpack` | FFmpeg 6.1 / 8.0 (CI) |
|---|---|---|---|---|
| WAV, non-extensible | 1..=20, 24, 32, 48, 64, 128, 255, 256 | byte-identical | exact | exact up to 18 ch; refused above (mask 0x3FFFF, as the CLI writes it) |
| WAV, extensible, mask 0 | same counts | byte-identical to `--channel-order` up to 18 ch, to plain `wavpack` above | exact | exact up to 64 ch; refused at 128 and more |
| WAV, extensible masks (fewer / more speakers than channels) | 3..=128 | byte-identical | exact / unreadable by both libraries (more speakers) | refused |
| ADM BW64 / RF64 (`axml` + `chna` + `dbmd`), PCM tag and extensible | 2, 6, 10, 16, 64, 118, 128, 256 | byte-identical (`axml` up to 2 MB) | exact | exact up to 16 ch; refused at 64 and more |
| ADM, `axml` 15 MB / 17 MB | 128 | CLI refuses header chunks above 4 MB; Rust = C stream | exact / beyond libwavpack's 17-block header limit | - |
| Wave64, AIFF / AIFF-C, DSF, DSDIFF | 2..=256 | byte-identical | exact | as WAV |
| Raw PCM (`--raw-pcm-ex`) | 1, 256, 257, 512, 1024, 2048, 4095, 4096 | byte-identical | exact (`--raw`) | - |
| WAV and ADM through wvcrosscheck | 1 to 4096 | Rust = C stream for every file; CLI identical wherever it takes the file | every rebuild exact | - |

### Continuous integration

On every push: the whole suite on x86-64 Linux, aarch64 Linux and Apple Silicon (real
hardware), each with the SIMD kernels and with the scalar code (`WAVPACK_RS_NO_SIMD=1`);
the codec's tests with every per-family kernel override; the channel-layout tests against
the `wavpack` program and, on Linux, FFmpeg; the published crates with the
minimum supported Rust version; `cargo doc` with warnings as errors.

### Known C-side limits

Behaviour of libwavpack 5.8.1 found during the cross-checks (a trailer cut to
17,000,000 bytes on decoding, and two others) is written up in
[docs/upstream-notes.md](docs/upstream-notes.md).

## Authors and licence

WavPack: Copyright (c) 1998-2025 David Bryant. Rust port: Copyright (c) 2026 Andrei
Constantinescu and Claude (Anthropic). BSD-3-Clause — see [LICENSE](LICENSE) and
[AUTHORS](AUTHORS).
