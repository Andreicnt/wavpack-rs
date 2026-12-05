# wavpack-oracle

**Test-only.** The differential test suite and benchmark of `wavpack-rs`: a thin FFI layer
over the system **libwavpack** (the C reference implementation) used as an oracle. Every
test encodes and decodes the same material with both implementations and requires
identical results (byte-identical streams, identical samples and stream parameters).

`wavpack-rs` itself has no dependency on this crate or on any C code; this crate is
`publish = false`.

## Installing libwavpack

The tests expect **libwavpack 5.8.1** (the version wavpack-rs is byte-identical to). The
library and its development files must be installed so that `-lwavpack` links:

| System | Command |
|---|---|
| Debian / Ubuntu | `sudo apt install libwavpack-dev` (and `wavpack` for the CLI interop test) |
| macOS (Homebrew) | `brew install wavpack` |
| Fedora | `sudo dnf install wavpack-devel wavpack` |
| From source | <https://www.wavpack.com> / <https://github.com/dbry/WavPack> (CMake commands below) |

On macOS with Homebrew the library is not on the default linker path; point Cargo at it:

```sh
export LIBRARY_PATH="$(brew --prefix)/lib:$LIBRARY_PATH"
```

Check the installed version with `pkg-config --modversion wavpack`. Some distributions
ship an older 5.x release; with another version, byte-identity checks can fail wherever
libwavpack's output changed between releases. In that case build 5.8.1 from source (as the
CI workflow does):

```sh
curl -L https://github.com/dbry/WavPack/archive/refs/tags/5.8.1.tar.gz | tar xz
cmake -S WavPack-5.8.1 -B wavpack-build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON
cmake --build wavpack-build && sudo cmake --install wavpack-build && sudo ldconfig
```

libwavpack's x86-64 assembly build and its portable C build (aarch64, Apple Silicon, x86-64
with `--disable-asm`) make different, equally valid, choices for blocks whose samples have
at most 4 significant bits (`log2buffer()`, see the wavpack-rs README). The oracle finds out
at run time which build it is linked with (`wavpack_oracle::lib_build()`: libwavpack
encodes a probe signal on which the two differ; for a static library, build.rs also looks
for `log2buffer_x64` in it and both answers must agree), and the tests encode with
`EncodeConfig::log2_portable` set to match (`wavpack_oracle::for_oracle()`), so every
comparison demands byte identity with either build. `fuzz_property` also encodes every case
with the *other* setting: that stream must decode losslessly through both decoders and may
differ from libwavpack's only from a block with at most 4 significant bits on (counted and
printed as benign).

## Running

From the repository root:

```sh
cargo test --release -p wavpack-rs -p wavpack-oracle                        # SIMD kernels active
WAVPACK_RS_NO_SIMD=1 cargo test --release -p wavpack-rs -p wavpack-oracle   # scalar code paths
cargo run --release -p wavpack-oracle --bin wvbench -- 10   # throughput vs libwavpack
```

`--release` matters: the suites run tens of thousands of encode/decode cases.

To link a static `libwavpack.a` instead of the installed library (so that the test
executables run on machines without libwavpack), set `WAVPACK_STATIC_LIB_DIR` to the
directory that holds it, e.g. after `ci/build-libwavpack.sh $HOME/wavpack` (which builds
5.8.1 from the release tarball the way upstream does by default, checks that the x86-64
assembly is in it, and installs the `wavpack` / `wvunpack` programs too):

```sh
WAVPACK_STATIC_LIB_DIR=$HOME/wavpack/lib PATH=$HOME/wavpack/bin:$PATH cargo test --release
ci/package-tests.sh linux-x86_64 $HOME/wavpack dist   # the self-contained test bundle
```

`cli_interop` needs `wavpack` and `wvunpack` on `PATH`; without them it prints
`SKIPPED: no wavpack CLI` and passes. Its scratch directory is `$WAVPACK_TEST_TMPDIR` if
set.

## Tests

| File | What it checks |
|---|---|
| `decoder_diff.rs` | streams made by libwavpack decode with wavpack-rs to libwavpack's samples and parameters |
| `encoder_diff.rs` | wavpack-rs output is byte-identical to libwavpack's and lossless through both decoders |
| `encoder_extra.rs` | the same for the extra modes `-x1..-x6` |
| `dsd_diff.rs` | DSD, fast and high modes, all rate families and bit orders |
| `hybrid_diff.rs` | hybrid (lossy) and correction streams |
| `float_bits.rs` | float32 bit patterns, including NaN payloads, denormals and -0.0 |
| `fuzz_property.rs` | random configurations; corrupted streams (no panic, never different audio) |
| `cli_interop.rs` | interop with the `wavpack` / `wvunpack` command-line tools (skipped if not installed) |
| `golden_vs_c.rs` | the golden cases of `wavpack-rs/tests/golden.rs` are byte-identical to libwavpack (with `log2_portable` matching the build) |
| `stream_wrapper.rs` | large wrapper headers/trailers split exactly like libwavpack; `StreamEncoder` / `StreamDecoder` equal the whole-stream API |
| `debug_dump.rs` | (ignored by default) block metadata dump for debugging differences |

## Licence

BSD-3-Clause. Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic).
