// Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic)
// SPDX-License-Identifier: BSD-3-Clause

//! Audio containers for WavPack.
//!
//! A WavPack stream stores audio samples; everything else of the source file (the chunks
//! before the audio, the chunks after it) can be stored verbatim as *wrapper* metadata. This
//! crate splits a file the way the `wavpack` command-line program does:
//!
//! * the **header**: every byte before the audio samples;
//! * the **audio**: a whole number of sample frames;
//! * the **trailer**: every byte after them (the data chunk's pad byte, chunks after the
//!   data, a partial last frame, trailing garbage).
//!
//! header + audio + trailer is exactly the original file, so a decoder that returns the
//! wrapper and the samples can rebuild it bit for bit. [`parse`] also says how to configure
//! the encoder (format, channel mask exactly as the CLI derives it, qmode, the libwavpack
//! file format code for [`wavpack_rs::EncodeConfig::file_format`]), and [`samples`]
//! converts the audio bytes to WavPack samples and back.
//!
//! Formats: RIFF/WAVE and BWF, RF64 and BW64 (`ds64`, > 4 GB), Sony Wave64, AIFF and
//! AIFF-C (`NONE`, `sowt`, `fl32`), DSF and DSDIFF (uncompressed DSD). 8..32-bit integer
//! PCM (including `WAVE_FORMAT_EXTENSIBLE` with fewer valid bits) and 32-bit float.
//! Compressed formats, 64-bit float, DST-compressed DSDIFF and broken headers are
//! [`Parsed::Unsupported`], with the reason.
//!
//! The checks follow the CLI's parsers (`cli/riff.c`, `wave64.c`, `aiff.c`, `dsf.c`,
//! `dsdiff.c` of WavPack 5.8.1) with deliberate differences, all so that every byte of
//! any file comes back:
//!
//! * the data chunk's pad byte is part of the trailer (the CLI skips it and `wvunpack`
//!   writes a zero byte back);
//! * bytes of a partial last frame, and audio beyond a declared data size, are trailer;
//! * DSF: the zero padding of the last 4096-byte block is coded as audio (the CLI drops it
//!   and `wvunpack` regenerates zeros);
//! * no limit on header chunk sizes (the CLI rejects chunks above 4 MB and files with more
//!   than 16 MB of non-audio data), and plain RIFF files above 4 GB are accepted.
//!
//! ```no_run
//! use wavpack_container::{head, parse, Parsed};
//!
//! let f = wavpack_container::io::open_source("take1.wav".as_ref())?;
//! let len = f.metadata()?.len();
//! match parse(&f, len, &head(&f)) {
//!     Parsed::Audio(l) => println!("{}: {} ch, {} frames, header {} B, trailer {} B", l.kind.name(), l.channels, l.frames, l.audio_off, l.trailer_len()),
//!     Parsed::Unsupported { reason, .. } => println!("unsupported: {reason}"),
//!     Parsed::NotAudio => println!("not an audio container"),
//! }
//! # Ok::<(), std::io::Error>(())
//! ```

#![warn(missing_docs)]

mod container;
pub mod io;
pub mod samples;
#[cfg(feature = "testfiles")]
pub mod testfiles;

pub use container::{default_channel_mask, head, parse, sniff, wvunpack_chunk_alignment, Chunk, Kind, Layout, Parsed, SampleFmt};
