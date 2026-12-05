# Notes for upstream WavPack (draft)

Three observations about libwavpack 5.8.1 made while cross-checking
[wavpack-rs](../wavpack-rs) against it. Everything below was verified with the 5.8.1 release
tarball (`wavpack-5.8.1.tar.xz`, SHA-256
`7322775498602c8850afcfc1ae38f99df4cbcd51386e873d6b0f8047e55c0c26`), built with
`./configure --disable-shared --enable-static`, with and without `--disable-asm`, with GCC
14.2 on x86-64 Linux. Nothing else (other platforms, other versions, other build systems)
was tested, except the aarch64 cross build (run under qemu) of section 3.

## 1. Trailing wrapper data above 16 MiB is cut short on decoding, without a warning

### What happens

A `.wv` file whose trailing wrapper (`ID_RIFF_TRAILER`, the bytes that followed the audio
in the source file) is larger than about 16 MiB decodes with only the first 17,000,000
bytes of that trailer. `wvunpack` writes the shortened file, prints no warning and exits
with status 0. `wvunpack -v` reports the file as verified (it checks the audio only).
`wvunpack -ss` reports the full trailer size. Re-encoding the `.wv` with `wavpack`
(`wavpack in.wv -o out.wv`) stores the shortened trailer, so the rest is lost from the new
file.

Such files are uncommon but real: Pro Tools writes chunks such as `DGDA` after the `data`
chunk, and we have seen trailers of 18 to 26 MB in production audio files. The `wavpack` CLI
does not create such `.wv` files from WAV input (it refuses a WAV with more than 16 MB of
non-audio data: "this .WAV file has over 16 MB of extra RIFF data, probably is corrupt!"),
but `WavpackAddWrapper()` accepts them, so programs using the library can create them, and
libwavpack itself then decodes them in shortened form.

### Why (5.8.1 sources)

* `WavpackAddWrapper()` stores the trailer in metadata blocks of at most 1,000,000 bytes
  each (`add_to_metadata()`, src/pack_utils.c, around line 1435).
* While decoding, `read_wrapper_data()` (src/open_utils.c, around line 702) appends a
  wrapper sub-block only if `wpc->wrapper_bytes < MAX_WRAPPER_BYTES` (16777216,
  src/wavpack_local.h, line 258), and `WavpackUnpackSamples()` (src/unpack_utils.c, around
  line 140) stops reading blocks once `wrapper_bytes >= MAX_WRAPPER_BYTES`.
* `wvunpack` writes the header, calls `WavpackFreeWrapper()`, unpacks, and then writes
  whatever wrapper data the context holds as the trailer. With the header already freed,
  pieces of 1,000,000 bytes are added while fewer than 16,777,216 bytes are held: 17 pieces,
  17,000,000 bytes.
* `WavpackSeekTrailingWrapper()` (used by `wvunpack -ss`) reads trailer sub-blocks through
  `seek_eof_information()` (src/open_utils.c, around line 1226) without that limit, which is
  why the info listing shows the full size.

`WavpackGetNumErrors()` is 0 after such a decode; nothing tells the caller that wrapper data
was dropped.

In our tests the number of trailer bytes returned is exactly what this rule predicts
(pieces of up to 1,000,000 bytes, each added while less than 16,777,216 bytes are held), for
trailers of 14,200,000, 16,000,001, 16,777,216, 17,000,000, 17,000,001, 20,000,008 and
26,000,000 bytes: everything up to 17,000,000, otherwise 17,000,000.

### Reproducer

`trailer_repro.c` below writes `big_trailer.wav` (44-byte RIFF header, 1 s of stereo 16-bit
audio, then a 20,000,008-byte `DGDA` chunk) and `big_trailer.wv`, made by libwavpack's own
encoder the way the CLI stores a WAV file (header added before `WavpackPackInit()`, trailer
added after the last samples).

```c
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wavpack/wavpack.h>

#define FRAMES 48000
#define TRAILER_DATA 20000000u

static int write_block (void *id, void *data, int32_t bcount)
{
    return fwrite (data, 1, bcount, (FILE *) id) == (size_t) bcount;
}

static void le32 (unsigned char *p, uint32_t v) { p [0] = v; p [1] = v >> 8; p [2] = v >> 16; p [3] = v >> 24; }
static void le16 (unsigned char *p, uint16_t v) { p [0] = v; p [1] = v >> 8; }

int main (void)
{
    uint32_t data_bytes = FRAMES * 4, trailer_bytes = 8 + TRAILER_DATA, i;
    unsigned char header [44], *trailer = malloc (trailer_bytes);
    int32_t *samples = malloc (FRAMES * 2 * sizeof (int32_t));
    unsigned char *pcm = malloc (data_bytes);
    WavpackConfig config;
    WavpackContext *wpc;
    FILE *wav = fopen ("big_trailer.wav", "wb"), *wv = fopen ("big_trailer.wv", "wb");

    if (!trailer || !samples || !pcm || !wav || !wv)
        return 1;

    memcpy (header, "RIFF", 4); le32 (header + 4, 36 + data_bytes + trailer_bytes);
    memcpy (header + 8, "WAVEfmt ", 8); le32 (header + 16, 16);
    le16 (header + 20, 1); le16 (header + 22, 2); le32 (header + 24, 48000);
    le32 (header + 28, 48000 * 4); le16 (header + 32, 4); le16 (header + 34, 16);
    memcpy (header + 36, "data", 4); le32 (header + 40, data_bytes);

    for (i = 0; i < FRAMES * 2; ++i) {
        samples [i] = (int32_t) (8000.0 * sin (i * 0.01));
        le16 (pcm + i * 2, (uint16_t) samples [i]);
    }

    memcpy (trailer, "DGDA", 4); le32 (trailer + 4, TRAILER_DATA);
    for (i = 0; i < TRAILER_DATA; ++i)
        trailer [8 + i] = (unsigned char) (i * 7 + 3);

    fwrite (header, 1, sizeof (header), wav);
    fwrite (pcm, 1, data_bytes, wav);
    fwrite (trailer, 1, trailer_bytes, wav);
    fclose (wav);

    memset (&config, 0, sizeof (config));
    config.bytes_per_sample = 2;
    config.bits_per_sample = 16;
    config.num_channels = 2;
    config.channel_mask = 3;
    config.sample_rate = 48000;

    wpc = WavpackOpenFileOutput (write_block, wv, NULL);

    if (!WavpackSetConfiguration64 (wpc, &config, FRAMES, NULL) ||
        !WavpackAddWrapper (wpc, header, sizeof (header)) ||
        !WavpackPackInit (wpc) ||
        !WavpackPackSamples (wpc, samples, FRAMES) ||
        !WavpackFlushSamples (wpc) ||
        !WavpackAddWrapper (wpc, trailer, trailer_bytes) ||
        !WavpackFlushSamples (wpc)) {
            fprintf (stderr, "libwavpack: %s\n", WavpackGetErrorMessage (wpc));
            return 1;
    }

    WavpackCloseFile (wpc);
    fclose (wv);
    return 0;
}
```

```sh
cc -O2 trailer_repro.c -I$PREFIX/include -L$PREFIX/lib -lwavpack -lm -o trailer_repro
./trailer_repro
wvunpack -y big_trailer.wv -o out.wav; echo "exit $?"   # no warning, exit 0
ls -l big_trailer.wav out.wav                          # 20192052 vs 17192044 bytes
cmp big_trailer.wav out.wav                            # "EOF on out.wav after byte 17192044"
wvunpack -ss big_trailer.wv | grep wrapper             # "44 + 20000008 bytes (RIFF, DGDA)"
wavpack -y big_trailer.wv -o re.wv && wvunpack -ss re.wv | grep wrapper
                                                       # "44 + 17000000 bytes (RIFF, DGDA)"
```

`out.wav` is byte-identical to the first 17,192,044 bytes of `big_trailer.wav` (header,
audio, first 17,000,000 trailer bytes); its RIFF and `DGDA` sizes still describe the full
file. The results are the same with and without `--disable-asm`.

## 2. The x86-64 assembly and the portable C `log2buffer()` can give different streams

`log2buffer()` (src/entropy_utils.c) ranks candidate decorrelation filters. The x86-64
assembly version (`log2buffer_x64`, src/pack_x64.S) compares every non-zero sample's log
with the limit; the portable C version only samples of 256 and above (after rounding). For
a block whose samples have at most 4 significant bits the limit (`(magnitude + 4) * 256`)
can then be exceeded in one version and not in the other, so the filter search can choose
differently, and the same input and options give different (valid) `.wv` files depending
on how libwavpack was built.

Reproducer: a 16-bit stereo 44.1 kHz WAV of 4676 frames of zeros followed by 1433 frames of
-1 on both channels (24,476 bytes):

```sh
python3 -c '
import struct
d = b"\0" * (4676 * 4) + b"\xff" * (1433 * 4)
f = struct.pack("<HHIIHH", 1, 2, 44100, 44100 * 4, 4, 16)
b = b"WAVEfmt " + struct.pack("<I", 16) + f + b"data" + struct.pack("<I", len(d)) + d
open("quiet.wav", "wb").write(b"RIFF" + struct.pack("<I", len(b)) + b)'
wavpack -h quiet.wav -o asm.wv          # with the default (x86-64 assembly) build
wavpack -h quiet.wav -o portable.wv     # with a --disable-asm build
cmp asm.wv portable.wv                  # 202 and 210 bytes, differ from byte 5
```

Both files decode to `quiet.wav` exactly, with either build. In the default mode (no `-h`)
the two builds give the same file for this input. Builds for CPUs other than x86 (for
example aarch64 Linux and Apple Silicon) use the portable C `log2buffer()` (configure.ac,
src/wavpack_local.h); we have not run this reproducer on those machines.

## 3. One-sample hybrid block with a correction stream: float-to-int conversion of inf / NaN

In `dynamic_noise_shaping()` (src/pack_dns.c, line 119) with a correction stream,

```c
wps->dc.shaping_delta [0] = wps->dc.shaping_delta [1] =
    (int32_t) floor ((final_y - initial_y) / (sample_count - 1) * 65536.0 + 0.5);
```

divides by zero when the block has one sample, and converting the resulting infinity or
NaN to `int32_t` is undefined behaviour in C; x86-64 (`cvttsd2si`) gives `INT32_MIN`,
aarch64 (`fcvtzs`) saturates and gives 0 for NaN.

What we observed: a one-sample 16-bit file (mono, and stereo), encoded through the library
API in hybrid mode at 3.0 bits per sample with a correction stream and default (dynamic)
noise shaping, gives the same `.wv` with the x86-64 build as wavpack-rs (which emulates the
x86-64 conversion), and a different `.wv` with libwavpack 5.8.1 built for aarch64 (GCC 14
cross compiler, run under qemu user-mode emulation; not tested on real ARM hardware).
