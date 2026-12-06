# wavpack-rs

ADDA WavPack Rust implementation — a pure-Rust port of David Bryant's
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

## Authors and licence

WavPack: Copyright (c) 1998-2025 David Bryant. Rust port: Copyright (c) 2026 Andrei
Constantinescu and Claude (Anthropic). BSD-3-Clause — see [LICENSE](LICENSE) and
[AUTHORS](AUTHORS).
