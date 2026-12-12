# wvcrosscheck

Proves, on real audio files, that [wavpack-rs](../wavpack-rs) (pure Rust) and libwavpack
5.8.1 (the C reference) agree.

For every audio file under the given paths and every requested mode it

1. splits the file the way the `wavpack` command-line program does: the **header** (every
   byte before the samples), the **audio** (whole sample frames) and the **trailer** (every
   byte after them: the data chunk's pad byte, chunks after the data, trailing garbage);
2. encodes it with wavpack-rs (`StreamEncoder`) into `.wv(R)` and with libwavpack (same
   configuration: block size, flags, channel mask, file format and extension, header and
   trailer stored as wrapper metadata) into `.wv(C)`;
3. compares `.wv(R)` and `.wv(C)` block by block, and, with the official `wavpack` program
   (`--cli`, by default `wavpack` on the PATH if it is version 5.8.1), compares `.wv(R)`
   with the `.wv` the program writes for the same file and mode: the bytes and the channel
   mask (see *The wavpack program* below);
4. decodes `.wv(R)` with wavpack-rs and with libwavpack, and `.wv(C)` with both, and
   rebuilds the whole file from each (wrapper header from the stream + decoded audio +
   wrapper trailer from the stream). Each rebuilt file must have the original's SHA-256.

Everything is streamed: memory stays bounded whatever the file size (50 MB peak for a
4.4 GB RF64 file), plus up to three copies of the header and trailer for each file in
progress (the source's; the wavpack-rs encoder's and then the encoded final blocks, or a
decoder's). On
Linux (glibc) every allocation of 1 MiB or more is returned to the OS when freed, so large
wrappers do not pile up in the heaps of the worker threads: three threads over files with
26 MB trailers peak at about 260 MB. The source is only read (opened read-only, with
`O_NOATIME` on Linux when permitted; nothing is ever written next to it).

Formats: RIFF/WAVE and BWF (`.wav`, `.bwf`), RF64 and BW64 (`ds64`, > 4 GB), Sony Wave64
(`.w64`), AIFF and AIFF-C (`.aif`, `.aiff`, `.aifc`; `NONE`, `sowt`, `fl32`), DSF and
DSDIFF (`.dsf`, `.dff`; DSD), plus any file whose first bytes are one of these containers.
The parser is the [wavpack-container](../wavpack-container) crate; libwavpack is linked by
[wavpack-cffi](../wavpack-cffi). 8/16/24/32-bit integer PCM (including `WAVE_FORMAT_EXTENSIBLE` with fewer
valid bits) and 32-bit float. `bext`, `iXML`, `axml` (ADM), `chna`, `dbmd`, `cue `,
`LIST`, `JUNK`, unknown chunks, odd sizes and garbage are carried verbatim. `.wv` files are
listed in the report but not checked. Compressed formats in WAV (MP3, ADPCM, ...), 64-bit
float, DST-compressed DSDIFF and broken headers are reported as *unsupported* with the
reason; they never stop the run.

## The rule: FATAL, stream difference, limit

* **FATAL**: a rebuilt file differs from the original (any of the 4 paths, any mode). The
  report gives the path (`wv(R) -> Rust`, `wv(R) -> C`, `wv(C) -> Rust`, `wv(C) -> C`), the
  mode, the first differing byte offset and whether it is in the header, the audio (frame
  number) or the trailer. **The FATAL count must be 0.** The exit status is 1 if it is not.
* **Stream difference**: `.wv(R)` and `.wv(C)` differ but every rebuilt file is exact. The
  report gives the first differing block, its first frame and the largest number of
  significant bits of the samples in it. There should be none, on any CPU: libwavpack has
  two versions of `log2buffer()`, the x86-64 assembly (x86-64 builds) and the portable C
  code (aarch64 Linux, Apple Silicon, x86-64 built without asm), which can choose different
  (equally valid) filters for blocks with at most 4 significant bits. At start-up
  wvcrosscheck finds out which one the linked libwavpack uses (it encodes a short probe
  signal for which the two differ, and checks the answer against the build) and sets
  wavpack-rs's `EncodeConfig::log2_portable` to match, so the streams must be byte-identical
  either way. Not fatal (the audio is safe), but report it. (wvcrosscheck 0.1.0 compared a
  portable-C libwavpack with wavpack-rs's default, the assembly behaviour, and classified
  such differences as *benign*.)
* **Limit** (not fatal): a wrapper larger than libwavpack can read back.
  * *Header*: libwavpack's reader accepts at most 17 metadata-only blocks (of 1 MB) before
    the first audio block and keeps at most 16 MiB of wrapper data; wavpack-rs mirrors the
    17-block rule. A header above about 16 MB (for example an ADM `axml` chunk of 20 MB
    placed *before* the audio) can be encoded but not decoded by either library; the
    `wavpack` CLI refuses such files (it rejects header chunks above 4 MB). The encoders are
    still compared byte for byte.
  * *Trailer*: the trailer is stored in pieces of at most 1,000,000 bytes, and libwavpack's
    reader adds a piece to the wrapper data only while it holds less than 16 MiB
    (`MAX_WRAPPER_BYTES`; `read_wrapper_data()` in open_utils.c, `WavpackUnpackSamples()` in
    unpack_utils.c). After the header has been taken, as `wvunpack` and wvcrosscheck do,
    it therefore returns at most the first 17,000,000 bytes of the trailer: a trailer of
    17,000,000 bytes or less comes back whole, a larger one (Pro Tools `DGDA` chunks after
    the audio reach 18 to 26 MB) is cut to 17,000,000 bytes. wvcrosscheck predicts the
    cut from the stream's trailer pieces and classifies a libwavpack rebuild as `limit`
    ("libwavpack's reader keeps only N of the M bytes of the wrapper trailer; wavpack-rs
    rebuilds it exactly") when it is exactly the original cut there and every wavpack-rs
    decode rebuilt the file exactly. Anything else is FATAL.

    The `wavpack` CLI refuses to compress a WAV file with more than 16 MB of non-audio data
    ("this .WAV file has over 16 MB of extra RIFF data, probably is corrupt!"), so it never
    makes such a `.wv`. Given one (made with the library), `wvunpack` 5.8.1 **silently**
    writes the shortened file: no warning, exit status 0, `wvunpack -v` reports it as
    verified; only `wvunpack -ss` shows the full trailer size. Re-encoding the `.wv` with
    `wavpack` keeps the shortened trailer. wavpack-rs's decoder returns the whole trailer.
    Details and a reproducer: [docs/upstream-notes.md](../docs/upstream-notes.md).

## Building

The program needs libwavpack. Two ways:

**Static, from source (recommended; nothing to install on the target machine).** Point
`WAVPACK_SRC` at an unpacked libwavpack 5.8.1 source tree (the release tarball
<https://github.com/dbry/WavPack/releases/download/5.8.1/wavpack-5.8.1.tar.xz>, or a git
checkout of the tag). `build.rs` compiles it with the system C compiler and links it into
the binary, with the same files and defines as upstream's default build: on x86-64 the
assembly files `pack_x64.S` / `unpack_x64.S` (`OPT_ASM_X64`), on other CPUs the portable C
code. (`WAVPACK_NO_ASM=1` leaves the assembly out, for testing the portable code on x86-64.)

```sh
curl -LO https://github.com/dbry/WavPack/releases/download/5.8.1/wavpack-5.8.1.tar.xz
tar xf wavpack-5.8.1.tar.xz
WAVPACK_SRC=$PWD/wavpack-5.8.1 cargo build --release -p wvcrosscheck
ldd target/release/wvcrosscheck          # no libwavpack in the list
target/release/wvcrosscheck --version    # libwavpack: 5.8.1 (static, ...), x86-64 asm: yes
```

This works the same on x86-64 Linux, aarch64 Linux (e.g. NVIDIA DGX Spark) and macOS.

**Static library.** Without `WAVPACK_SRC`, `WAVPACK_STATIC_LIB_DIR=/prefix/lib` links the
`libwavpack.a` there (as built by `ci/build-libwavpack.sh`).

**System library (dynamic).** Without either, the installed libwavpack is found with
`pkg-config` (Homebrew's `/opt/homebrew/lib` and `/usr/local/lib` are tried too):

```sh
sudo apt install libwavpack-dev        # Debian / Ubuntu (check: pkg-config --modversion wavpack)
brew install wavpack pkg-config        # macOS
cargo build --release -p wvcrosscheck
```

A system library does not say whether it was built with the x86-64 assembly; wvcrosscheck
finds out with its `log2buffer()` probe (see above) and reports it as `yes (system
library; found by a log2buffer() probe)` or `no (...)`.

**Prebuilt binaries.** Every release of the repository (tags `v*`) has
`wvcrosscheck-<tag>-<target>.tar.gz` for `linux-x86_64` (glibc 2.35 or newer, e.g. Ubuntu
22.04 to 26.04), `linux-aarch64` and `macos-arm64`, with libwavpack 5.8.1 linked statically,
plus `SHA256SUMS`. For machines without internet, download on a connected machine and copy:

```sh
gh release download v0.1.1 -R Andreicnt/wavpack-rs -p 'wvcrosscheck-*-linux-aarch64.tar.gz' -p SHA256SUMS
# or: curl -LO https://github.com/Andreicnt/wavpack-rs/releases/download/v0.1.1/wvcrosscheck-v0.1.1-linux-aarch64.tar.gz
sha256sum -c --ignore-missing SHA256SUMS      # macOS: shasum -a 256 -c --ignore-missing SHA256SUMS
scp wvcrosscheck-v0.1.1-linux-aarch64.tar.gz aarch64-host:
```

On macOS, a binary copied from elsewhere may need `xattr -d com.apple.quarantine wvcrosscheck`.

## Usage

```
wvcrosscheck [--modes default,high] [--extra-sample N] [--threads N] [--nice]
             --tmp DIR --report FILE.json --summary FILE.md
             [--max-files N] [--max-gb N] [--sample-per-dir N]
             [--include-glob G] [--exclude-glob G] [--resume] [--all-decodes]
             [--cli PATH | --no-cli] PATH...
```

| option | meaning |
|---|---|
| `--modes` | comma-separated: `fast`, `default`, `high`, `very-high`, each optionally with an extra level, e.g. `high-x4` (the `wavpack` switches `-f`, -, `-h`, `-hh`, `-xN`). Default `default,high`. |
| `--extra-sample N` | additionally run `default-x4` on N files spread evenly over the list (the extra modes are slow) |
| `--threads N` | files checked in parallel (default 2). Each file uses one thread, so the speeds in the report are single-thread speeds. |
| `--nice` | lowest CPU priority; on Linux also the idle I/O class (`ioprio_set`), so a production server is not slowed down |
| `--tmp DIR` | where the temporary `.wv` files go (required). They are unlinked as soon as they are created, so nothing is left behind even after Ctrl-C, a panic or `kill -9`. Before each file the free space is checked: two `.wv` of one mode at a time, at most 2 x the file size (in practice about 1.4 x). |
| `--report FILE.json` | the per-file report (required); written as files finish |
| `--summary FILE.md` | the Markdown summary (required); rewritten every 30 s and at the end |
| `--max-files N`, `--max-gb N` | stop after that many files / gigabytes |
| `--sample-per-dir N` | at most N files from each directory (a quick survey of a large collection) |
| `--include-glob G`, `--exclude-glob G` | filter paths (`*` and `?` within a path component, `**` across; a pattern without `/` matches the file name). Repeatable. |
| `--resume` | keep the records already in `--report` whose path, size and mtime still match, and check only the other files. Stop a long run with Ctrl-C (files in progress are abandoned, not recorded) and continue it later with the same command plus `--resume`. A second Ctrl-C quits at once. |
| `--all-decodes` | also decode `.wv(C)` when it is byte-identical to `.wv(R)` (by default those two decodes are skipped as they would decode the very same bytes) |
| `--cli PATH` | the official `wavpack` 5.8.1 program to compare with (see *The wavpack program*); by default `wavpack` on the PATH when it is 5.8.1. Its `.wv` goes to `--tmp` for the time of the comparison (free space: 3 x the file size). |
| `--no-cli` | no comparison with the `wavpack` program |

Symbolic links are never followed. Progress (files, GB, FATAL count, ETA) goes to stderr
every 5 seconds. Exit status: 0 = no FATAL, 1 = FATAL found (including a channel mask that
differs from the `wavpack` program's), 130 = interrupted, 2 = usage.

### Examples

x86-64 Linux server (run as root, at low priority; temp space on a disk with room for twice
the largest file):

```sh
./wvcrosscheck --nice --threads 2 --modes default,high --extra-sample 20 \
    --tmp /srv/scratch/wvx --report /root/wvx/x86.json --summary /root/wvx/x86.md \
    /srv/audio/vol1 /srv/audio/vol2
# later, to continue after a stop:
./wvcrosscheck --nice --threads 2 --modes default,high --extra-sample 20 \
    --tmp /srv/scratch/wvx --report /root/wvx/x86.json --summary /root/wvx/x86.md --resume \
    /srv/audio/vol1 /srv/audio/vol2
```

Apple M1 and NVIDIA DGX Spark (portable-C libwavpack; more threads):

```sh
./wvcrosscheck --threads 6  --modes default,high,fast,very-high --extra-sample 50 \
    --tmp /tmp/wvx --report m1.json --summary m1.md ~/corpus
./wvcrosscheck --threads 16 --modes default,high,fast,very-high --extra-sample 50 \
    --tmp /scratch/wvx --report spark.json --summary spark.md /data/corpus
```

Run the same files with `WAVPACK_RS_NO_SIMD=1` to check the scalar code paths too.

## The report

`FILE.json` is `{"tool", "version", "environment", "files": [...]}` with one record per
file, each on its own line (so the file stays valid JSON while it grows, and a report cut
short still yields every complete record). A record has:

* `path`, `size`, `mtime_ns`, `status`: `ok`, `fatal`, `limit`, `unsupported` (with
  `unsupported`: the reason), `error` (with `error`: I/O errors, not enough temp space),
  `skipped-wv`;
* the file: `container`, `codec`, `format_tag`, `channels`, `channel_mask`, `bits`,
  `bytes_per_sample`, `float`, `dsd`, `rate`, `frames`, `duration_s`, `header_bytes`,
  `audio_bytes`, `trailer_bytes`, `adm` (an `axml` or `chna` chunk), `chunks` (id, offset,
  size of every chunk found, including those after the audio), `notes` (truncated data,
  partial frames, ...), `sha256`, `elapsed_s`;
* `modes`: per mode `wv_rust_bytes`, `wv_c_bytes`, `ratio_rust` / `ratio_c` (`.wv` size /
  original file size), `streams_identical`, `stream_diff` (block, byte offset, frame,
  `max_significant_bits`, `class`: unexplained), `encode` (seconds and MB/s of
  audio for Rust and C), `decodes` (per path: `ok`, `sha256`, `rebuilt_bytes`, seconds, MB/s,
  and on failure `first_diff_offset`, `first_diff_region`, `error`, `limit`),
  `leading_metadata_blocks`, `fatal`.

`FILE.md` has the environment (CPU, cores, SIMD in use, OS, rustc, libwavpack version and
whether it has the x86-64 assembly), the FATAL count and list, the stream differences
(there should be none), the limits, the unsupported files, totals by container, channel
count, bit depth, sample rate, ADM and DSD, compression ratios and speeds (Rust vs C;
median, p10, p90), the slowest and the largest files, and the peak memory of the run.

Speeds count the time spent inside the codec calls only (MB/s of PCM). The libwavpack
decoder reads the temporary `.wv` through its reader callbacks, so its time includes those
(page-cached) reads.

## The wavpack program

The comparison with libwavpack uses wavpack-rs's own encoder configuration on both sides,
so it cannot show a configuration that differs from the CLI's (the channel mask, for
instance). With `--cli`, every mode is also encoded by the `wavpack` program itself:

    wavpack -q -y --no-threads [-f | -h | -hh] [-xN] [--channel-order=FL,FR,...] FILE -o TMP.wv

`--no-threads`: by default the program packs mono and stereo files on worker threads, one
block per thread, each block starting without the previous one's encoder state, so its
`.wv` depends on the number of CPUs; single-threaded is the reference that wavpack-rs and
libwavpack's API reproduce. (Multichannel files come out the same either way: there the
threads split the channels.)

`--channel-order` (the first n of the 18 speakers) is given when wavpack-container fills in
a mask the header does not give (3 to 18 channels, extensible header with `dwChannelMask`
0, DSDIFF without speaker names; see wavpack-container's `Layout::encode_channel_mask`);
then the program is also run without it, and the mask it writes must be
`Layout::channel_mask`. The record of each mode has a `cli` object: `args`, `identical`,
`first_diff_block`, `channel_mask_rust`, `channel_mask_cli` (`channel_mask_cli_plain`),
`mask_match`, or `refused` with the program's message. **A different channel mask is
FATAL.** Different bytes with the same mask are reported, not fatal: they are expected
where the container is split differently on purpose (next section). The CLI refuses some
files the crate takes (header chunks above 4 MB, more than 16 MB of non-audio data, plain
RIFF above 4 GB, a file without an extension, a truncated file): `refused`, not fatal.

## How the file is stored (and how this differs from the wavpack CLI)

Like the CLI: the header and the trailer are stored as `ID_RIFF_HEADER` /
`ID_RIFF_TRAILER` (WAV, RF64, BW64) or `ID_ALT_HEADER` / `ID_ALT_TRAILER` (Wave64, AIFF, DSF,
DSDIFF, with the file format and extension stored as by `WavpackSetFileInformation()`), the
channel mask is the one the CLI derives, DSF data is de-blocked and LSB-first bytes are
bit-reversed, 8-bit samples are converted from unsigned. Deliberate differences, all so
that every byte of any file comes back:

* the data chunk's pad byte is part of the trailer (the CLI skips it and `wvunpack` writes a
  zero byte back, which would change a non-zero pad byte);
* bytes of a partial last frame, and audio beyond a declared data size, are trailer;
* DSF: the zero padding of the last 4096-byte block is coded as audio (the CLI drops it and
  `wvunpack` regenerates zeros);
* a channel mask of 0 for 3 to 18 channels is encoded as `(1 << n) - 1`, as
  `wavpack --channel-order=FL,FR,...` would (see *The wavpack program*);
* `WAVE_FORMAT_EXTENSIBLE` with fewer valid bits whose unused low bits are *not* zero: coded
  with all container bits (the CLI would lose those bits); noted as `valid_bits_padding`;
* no limit on header chunk sizes (the CLI rejects chunks above 4 MB and files with more than
  16 MB of non-audio data), and plain RIFF files above 4 GB are accepted;
* libwavpack gets the header after `WavpackSetConfiguration64()` (the CLI adds it before;
  only for headers above 1 MB does that change the first metadata blocks' header fields).

## Tests

* `cargo test --release -p wvcrosscheck`: writes (with `wavpack_container::testfiles`)
  WAV/BWF/RF64/BW64 (incl. 20-in-24-bit with and without zero padding, 8-bit, float, odd
  chunks, a non-zero pad byte, a very quiet file on which the two `log2buffer()` versions
  differ), Wave64, AIFF / AIFF-C (big-endian 16-bit, signed 8-bit, 20-in-24-bit with an
  `SSND` offset, 5.1 24-bit, `sowt`, `fl32`; `ulaw` unsupported), DSF (LSB and MSB first, partial last block,
  ID3 metadata) and DSDIFF (stereo, 5.1, DST) files by hand plus broken ones, runs the
  binary and checks the report (0 FATAL, statuses, identical streams, empty temp
  directory, `--resume`); a WAV with a 20 MB chunk after the audio must be a `limit` with
  libwavpack's rebuild cut at 17,000,000 trailer bytes and wavpack-rs's exact; and the
  trailer-cut prediction is compared with what libwavpack really returns for trailers
  around the limit.
* Before the first release it was also run over a 102-file synthetic corpus (incl. a 20 MB
  ADM `axml`, RF64/BW64, `bext`/`iXML`/`chna`/`dbmd`, broken files) and a 4.4 GB RF64 file
  (peak RSS 50 MB): 0 FATAL, 0 stream differences.

The wavpack-rs differential suite itself is in `wavpack-oracle`. For machines without a
Rust toolchain or libwavpack, each release also has `wavpack-rs-tests-<target>.tar.gz`: all
test executables of wavpack-rs and wavpack-oracle (libwavpack 5.8.1 linked statically),
static `wavpack` / `wvunpack` for the command-line interop test, and `run-tests.sh`, which
runs every executable with the SIMD kernels and with `WAVPACK_RS_NO_SIMD=1` and prints a
pass/fail summary:

```sh
tar xzf wavpack-rs-tests-macos-arm64.tar.gz && cd wavpack-rs-tests-macos-arm64 && ./run-tests.sh
```

The tests read no files at run time (all data is generated or embedded); doctests are not
part of the bundle.

## Licence

BSD-3-Clause. Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic).
