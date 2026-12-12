# wavpack-container

Audio containers for [wavpack-rs](../wavpack-rs): splits a file into what the WavPack
stream stores as *wrapper* and what it stores as *audio*, the way the `wavpack`
command-line program does, and converts the audio bytes to WavPack samples and back.

* **header**: every byte before the audio samples;
* **audio**: a whole number of sample frames;
* **trailer**: every byte after them (the data chunk's pad byte, chunks after the data, a
  partial last frame, trailing garbage).

header + audio + trailer is the original file, so a decoder that returns the wrapper and
the samples rebuilds it bit for bit. `parse()` also gives what the encoder needs: sample
format, channel mask (exactly as the CLI derives it, `Layout::channel_mask`), qmode, the
libwavpack file format for `EncodeConfig::file_format`.

Channel mask: `Layout::encode_config` uses `Layout::encode_channel_mask()`, which is the
CLI's mask except for 3 to 18 channels with mask 0 (a `WAVE_FORMAT_EXTENSIBLE` header with
`dwChannelMask` 0, DSDIFF without speaker names). Those get `default_channel_mask(n)` =
`(1 << n) - 1`, as the CLI does for a header without the field, so that decoders such as
FFmpeg (which refuse a multichannel WavPack stream with mask 0) can read the stream; it is
byte-identical to what `wavpack --channel-order=FL,FR,FC,...` writes.

| container | notes |
|---|---|
| RIFF/WAVE, BWF | 8..32-bit PCM (8-bit unsigned), `WAVE_FORMAT_EXTENSIBLE` with fewer valid bits, 32-bit float |
| RF64, BW64 | `ds64` sizes (> 4 GB); ADM `axml` / `chna` reported |
| Sony Wave64 | |
| AIFF, AIFF-C | as `cli/aiff.c`: `NONE` (and AIFF) big-endian PCM, `sowt` little-endian, `fl32` / `FL32` big-endian float; 8-bit signed; the `SSND` offset bytes belong to the header |
| DSF, DSDIFF | uncompressed DSD; DSF blocks de-interleaved and LSB-first bytes bit-reversed as the CLI does |

Compressed formats (MP3, ADPCM, AIFF-C `ulaw`, ...), 64-bit float, DST-compressed DSDIFF
and broken headers are `Parsed::Unsupported` with the reason. Deliberate differences from
the CLI, so that every byte of any file comes back: the pad byte after odd-length audio is
trailer (the CLI drops it and `wvunpack` writes a zero byte); a partial last frame is
trailer; DSF padding is coded as audio; no limit on chunk sizes.
`wvunpack_chunk_alignment()` gives the rule `wvunpack` 5.8.1 applies instead, for tools that
need to predict what the official decoder writes.

Feature `testfiles`: builders for every container (WAV/RF64/BW64, Wave64, AIFF/AIFF-C,
DSF, DSDIFF) with audio-like content, and `testfiles::corpus()`, a set of small files
covering the formats, odd layouts and broken files (used by wvcrosscheck's tests).

The file is only ever read (`io::open_source()` opens it read-only, without following a
symbolic link, with `O_NOATIME` on Linux where permitted).

BSD-3-Clause. Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic).
