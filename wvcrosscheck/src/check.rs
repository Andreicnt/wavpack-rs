// Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic)
// SPDX-License-Identifier: BSD-3-Clause

//! The per-file check: parse, then for every mode encode with wavpack-rs and libwavpack,
//! compare the two streams, and rebuild the whole file from each stream with each decoder.

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

use serde_json::{json, Value};
use wavpack_rs::{EncodeConfig, Mode, StreamDecoder, StreamEncoder};

use crate::container::{self, Layout, Parsed, SampleFmt};
use crate::ffi::{CDecoder, CEncoder};
use crate::io;
use crate::pcm::{self, StreamHash, Verifier};

/// A compression mode as given on the command line: `fast`, `default`, `high`,
/// `very-high`, optionally with an extra level: `default-x4`, `high-x6`, `x4` (= default-x4).
#[derive(Clone, Debug)]
pub struct ModeSpec {
    pub name: String,
    pub mode: Mode,
    pub extra: u32,
}

impl ModeSpec {
    pub fn parse(s: &str) -> Result<ModeSpec, String> {
        let s = s.trim().to_ascii_lowercase();
        let (base, extra) = match s.rfind('x') {
            Some(p) if s[p + 1..].chars().all(|c| c.is_ascii_digit()) && p + 1 < s.len() => {
                let x: u32 = s[p + 1..].parse().map_err(|_| format!("bad mode {s}"))?;
                let b = s[..p].trim_end_matches('-');
                (if b.is_empty() { "default" } else { b }, x)
            }
            _ => (s.as_str(), 0),
        };
        if extra > 6 {
            return Err(format!("mode {s}: extra level must be 1..6"));
        }
        let mode = match base {
            "fast" | "f" => Mode::Fast,
            "default" | "normal" => Mode::Default,
            "high" | "h" => Mode::High,
            "very-high" | "veryhigh" | "hh" => Mode::VeryHigh,
            _ => return Err(format!("unknown mode '{s}' (fast, default, high, very-high, optionally -xN)")),
        };
        let mut name = match mode {
            Mode::Fast => "fast",
            Mode::Default => "default",
            Mode::High => "high",
            Mode::VeryHigh => "very-high",
        }
        .to_string();
        if extra > 0 {
            name.push_str(&format!("-x{extra}"));
        }
        Ok(ModeSpec { name, mode, extra })
    }
}

/// Shared run settings and state.
pub struct Ctx {
    pub tmp: PathBuf,
    pub all_decodes: bool,
    /// libwavpack is the portable C build (no x86-64 assembly `log2buffer()`): wavpack-rs
    /// is then run with `EncodeConfig::log2_portable`, so the streams must still be
    /// byte-identical
    pub log2_portable: bool,
    /// The official `wavpack` program (5.8.1): every mode is also encoded with it and its
    /// `.wv` compared with wv(R) (bytes and channel mask)
    pub cli: Option<PathBuf>,
    pub stop: AtomicBool,
    /// temp space promised to files in progress
    pub reserved: AtomicU64,
    /// progress in "byte units" (each file counts its size once over all passes)
    pub work_done: AtomicU64,
}

/// Bytes of audio read per step (rounded to whole frames / DSF block groups).
const STEP: u64 = 4 << 20;
/// Leading metadata-only blocks libwavpack's reader (and wavpack-rs, which mirrors it)
/// accept before the first audio block.
const MAX_LEADING_META_BLOCKS: u32 = 17;
/// libwavpack keeps at most this much wrapper data when reading (MAX_WRAPPER_BYTES is
/// 16 MiB, checked before each up-to-1 MB piece is added).
const C_WRAPPER_LIMIT: u64 = 16_000_000;
/// libwavpack's `MAX_WRAPPER_BYTES` (wavpack_local.h). Its reader adds a wrapper sub-block
/// to the wrapper data only while it holds less than this (`read_wrapper_data()` in
/// open_utils.c), and `WavpackUnpackSamples()` stops reading blocks once it holds this
/// much (unpack_utils.c).
const MAX_WRAPPER_BYTES: u64 = 16_777_216;

fn err<E: std::fmt::Display>(e: E) -> String {
    e.to_string()
}

fn interrupted(ctx: &Ctx) -> Result<(), String> {
    if ctx.stop.load(Ordering::Relaxed) {
        Err("interrupted".into())
    } else {
        Ok(())
    }
}

/// Outcome of [`check_file`]: a report record, or nothing (not an audio file, or
/// interrupted: the file is not recorded and will be redone by `--resume`).
pub enum Outcome {
    Record(Value),
    Ignore,
    Interrupted,
}

/// Base record fields for a file.
pub fn base_record(path: &Path, size: u64, mtime_ns: i128) -> serde_json::Map<String, Value> {
    let mut m = serde_json::Map::new();
    m.insert("path".into(), json!(path.to_string_lossy()));
    m.insert("size".into(), json!(size));
    m.insert("mtime_ns".into(), json!(mtime_ns.to_string()));
    m
}

/// Check one file. `listed_ext`: the file has one of the audio extensions (then a file
/// that is not an audio container is reported as unsupported instead of ignored).
pub fn check_file(ctx: &Ctx, path: &Path, size: u64, mtime_ns: i128, modes: &[ModeSpec], listed_ext: bool) -> Outcome {
    let t0 = Instant::now();
    let mut rec = base_record(path, size, mtime_ns);
    let f = match io::open_source(path) {
        Ok(f) => f,
        Err(e) => {
            rec.insert("status".into(), json!("error"));
            rec.insert("error".into(), json!(format!("open: {e}")));
            return Outcome::Record(Value::Object(rec));
        }
    };
    io::advise(&f, true);
    let head = container::head(&f);
    let layout = match container::parse(&f, size, &head) {
        Parsed::NotAudio => {
            if !listed_ext {
                return Outcome::Ignore;
            }
            rec.insert("status".into(), json!("unsupported"));
            rec.insert("unsupported".into(), json!("not a RIFF/RF64/BW64/Wave64/DSF/DSDIFF file"));
            ctx.work_done.fetch_add(size, Ordering::Relaxed);
            return Outcome::Record(Value::Object(rec));
        }
        Parsed::Unsupported { kind, reason, chunks } => {
            rec.insert("status".into(), json!("unsupported"));
            rec.insert("container".into(), json!(kind.map(|k| k.name())));
            rec.insert("unsupported".into(), json!(reason));
            rec.insert("chunks".into(), chunks_json(&chunks));
            ctx.work_done.fetch_add(size, Ordering::Relaxed);
            return Outcome::Record(Value::Object(rec));
        }
        Parsed::Audio(l) => l,
    };
    describe(&mut rec, &layout);

    let result = run_modes(ctx, path, &f, &layout, modes, &mut rec);
    io::advise(&f, false);
    match result {
        Ok(()) => {}
        Err(e) if e == "interrupted" => return Outcome::Interrupted,
        Err(e) => {
            rec.insert("status".into(), json!("error"));
            rec.insert("error".into(), json!(e));
        }
    }
    rec.insert("elapsed_s".into(), json!(round3(t0.elapsed().as_secs_f64())));
    Outcome::Record(Value::Object(rec))
}

fn round3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

fn chunks_json(chunks: &[container::Chunk]) -> Value {
    Value::Array(chunks.iter().map(|c| json!({"id": c.id, "offset": c.offset, "size": c.size})).collect())
}

fn describe(rec: &mut serde_json::Map<String, Value>, l: &Layout) {
    rec.insert("container".into(), json!(l.kind.name()));
    rec.insert("codec".into(), json!(l.codec));
    rec.insert("format_tag".into(), json!(format!("0x{:04x}", l.format_tag)));
    rec.insert("channels".into(), json!(l.channels));
    rec.insert("channel_mask".into(), json!(format!("0x{:x}", l.channel_mask)));
    rec.insert("bits".into(), json!(l.bits_per_sample));
    rec.insert("bytes_per_sample".into(), json!(l.bytes_per_sample()));
    rec.insert("float".into(), json!(l.is_float()));
    rec.insert("dsd".into(), json!(l.is_dsd()));
    rec.insert("rate".into(), json!(l.sample_rate));
    rec.insert("frames".into(), json!(l.frames));
    rec.insert("duration_s".into(), json!(round3(l.duration())));
    rec.insert("header_bytes".into(), json!(l.audio_off));
    rec.insert("audio_bytes".into(), json!(l.audio_len));
    rec.insert("trailer_bytes".into(), json!(l.trailer_len()));
    rec.insert("adm".into(), json!(l.has_adm()));
    rec.insert("chunks".into(), chunks_json(&l.chunks));
    rec.insert("notes".into(), json!(l.notes));
}

/// Releases a temp-space reservation when dropped.
struct Reservation<'a>(&'a AtomicU64, u64);
impl Drop for Reservation<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(self.1, Ordering::SeqCst);
    }
}

fn run_modes(ctx: &Ctx, path: &Path, f: &File, l: &Layout, modes: &[ModeSpec], rec: &mut serde_json::Map<String, Value>) -> Result<(), String> {
    if l.audio_off + l.trailer_len() > 1 << 30 {
        rec.insert("status".into(), json!("unsupported"));
        rec.insert("unsupported".into(), json!(format!("{} header + {} trailer bytes: too much non-audio data to hold as wrapper", l.audio_off, l.trailer_len())));
        return Ok(());
    }
    // (one copy of each per file: moved into each mode's configuration and back)
    let mut header = io::read_vec(f, 0, l.audio_off as usize).map_err(|e| format!("read header: {e}"))?;
    let mut trailer = io::read_vec(f, l.trailer_off(), l.trailer_len() as usize).map_err(|e| format!("read trailer: {e}"))?;

    // temp space: both streams of one mode at a time (never larger than ~ the file), plus
    // the CLI's
    let need = if ctx.cli.is_some() { 3 } else { 2 } * l.file_len + (64 << 20);
    let free = io::free_space(&ctx.tmp).map_err(|e| format!("--tmp: {e}"))?;
    let before = ctx.reserved.fetch_add(need, Ordering::SeqCst);
    let _res = Reservation(&ctx.reserved, need);
    if free.saturating_sub(before) < need {
        return Err(format!("not enough space in --tmp: {} MB needed, {} MB free ({} MB reserved by other files)", need >> 20, free >> 20, before >> 20));
    }

    let ext = path.extension().map(|e| e.to_string_lossy().into_owned()).unwrap_or_else(|| l.kind.default_ext().into());
    let mut orig: Option<(String, Vec<u64>)> = None;
    let mut full_bits = false;
    let mut results = Vec::new();
    let mut fatal = false;
    let mut limit = false;
    let passes = |all: bool| if all { 5 } else { 3 } as u64;
    let unit = l.file_len / (modes.len() as u64 * passes(ctx.all_decodes)).max(1);
    for m in modes {
        let mr = loop {
            let mut cfg = encode_config(l, m, &ext, full_bits, ctx.log2_portable);
            cfg.wrapper_header = Some(std::mem::take(&mut header));
            cfg.wrapper_trailer = (!trailer.is_empty()).then(|| std::mem::take(&mut trailer));
            let r = run_mode(ctx, path, f, l, m, &cfg, full_bits, &mut orig, unit);
            header = cfg.wrapper_header.take().unwrap_or_default();
            trailer = cfg.wrapper_trailer.take().unwrap_or_default();
            match r? {
                ModeRun::Done(v) => break v,
                ModeRun::PaddingNotZero => {
                    full_bits = true;
                    rec.insert(
                        "valid_bits_padding".into(),
                        json!(format!("{} valid bits declared but the low bits are not zero: coded as {}-bit", l.bits_per_sample, l.bytes_per_sample() * 8)),
                    );
                }
            }
        };
        fatal |= mr["fatal"].as_bool().unwrap_or(false);
        limit |= mr["limit"].as_bool().unwrap_or(false);
        results.push(mr);
    }
    if let Some((sha, _)) = orig {
        rec.insert("sha256".into(), json!(sha));
    }
    rec.insert("modes".into(), Value::Array(results));
    rec.insert("status".into(), json!(if fatal { "fatal" } else if limit { "limit" } else { "ok" }));
    Ok(())
}

enum ModeRun {
    Done(Value),
    PaddingNotZero,
}

/// The configuration of a mode, without the wrapper header and trailer (the caller moves
/// them in).
fn encode_config(l: &Layout, m: &ModeSpec, ext: &str, full_bits: bool, log2_portable: bool) -> EncodeConfig {
    let mut cfg = l.encode_config(m.mode);
    if full_bits && matches!(l.fmt, SampleFmt::Pcm { .. }) {
        cfg.bits_per_sample = cfg.bytes_per_sample * 8;
    }
    cfg.extra = m.extra;
    cfg.file_extension = Some(ext.to_string());
    cfg.log2_portable = log2_portable;
    cfg
}

fn step_frames(l: &Layout) -> u64 {
    let g = pcm::frame_granule(l.fmt) as u64;
    let fb = l.frame_bytes();
    ((STEP / fb / g).max(1)) * g
}

/// One mode of one file. `cfg` comes from [`encode_config`] (with `full_bits`) plus the
/// file's wrapper header and trailer.
#[allow(clippy::too_many_arguments)]
fn run_mode(ctx: &Ctx, path: &Path, f: &File, l: &Layout, m: &ModeSpec, cfg: &EncodeConfig, full_bits: bool, orig: &mut Option<(String, Vec<u64>)>, unit: u64) -> Result<ModeRun, String> {
    let header = cfg.wrapper_header.as_deref().unwrap_or_default();
    let trailer = cfg.wrapper_trailer.as_deref().unwrap_or_default();
    let nch = l.channels as usize;
    let mut wv_r = io::anon_temp(&ctx.tmp, "R").map_err(|e| format!("temp file in --tmp: {e}"))?;
    let mut wv_c = io::anon_temp(&ctx.tmp, "C").map_err(|e| format!("temp file in --tmp: {e}"))?;

    // ---- encode both, reading the source once
    let mut hasher = orig.is_none().then(StreamHash::default);
    if let Some(h) = hasher.as_mut() {
        h.update(header);
    }
    let pad_mask: i32 = match l.fmt {
        SampleFmt::Pcm { bytes, .. } if !full_bits && l.bits_per_sample < bytes * 8 => ((1u64 << (bytes * 8 - l.bits_per_sample)) - 1) as i32,
        _ => 0,
    };
    let mut renc = StreamEncoder::new(cfg, l.frames).map_err(|e| format!("wavpack-rs encoder: {e}"))?;
    let t = Instant::now();
    let mut cenc = CEncoder::new(cfg, l.frames).map_err(|e| format!("libwavpack encoder: {e}"))?;
    let mut c_secs = t.elapsed().as_secs_f64();
    let mut r_secs = 0.0;
    let step = step_frames(l) * l.frame_bytes();
    let mut buf = vec![0u8; step as usize];
    let mut samples = Vec::new();
    let mut rout = Vec::new();
    let (mut r_bytes, mut c_bytes) = (0u64, 0u64);
    let mut pos = 0u64;
    let mut pad_seen = 0i32;
    while pos < l.audio_len {
        interrupted(ctx)?;
        let n = step.min(l.audio_len - pos) as usize;
        let got = io::read_at_full(f, &mut buf[..n], l.audio_off + pos).map_err(|e| format!("read: {e}"))?;
        if got != n {
            return Err("source file shrank while being read".into());
        }
        if let Some(h) = hasher.as_mut() {
            h.update(&buf[..n]);
        }
        pcm::to_samples(l.fmt, nch, &buf[..n], &mut samples);
        if pad_mask != 0 {
            pad_seen |= samples.iter().fold(0, |a, &s| a | s) & pad_mask;
        }
        let t = Instant::now();
        renc.write(&samples, &mut rout).map_err(|e| format!("wavpack-rs encoder: {e}"))?;
        r_secs += t.elapsed().as_secs_f64();
        let t = Instant::now();
        cenc.pack(&mut samples, l.channels)?;
        c_secs += t.elapsed().as_secs_f64();
        let cout = cenc.take();
        wv_r.write_all(&rout).map_err(|e| format!("write temp: {e}"))?;
        wv_c.write_all(&cout).map_err(|e| format!("write temp: {e}"))?;
        r_bytes += rout.len() as u64;
        c_bytes += cout.len() as u64;
        rout.clear();
        pos += n as u64;
        ctx.work_done.fetch_add(unit * n as u64 / l.audio_len.max(1), Ordering::Relaxed);
    }
    if pad_seen != 0 {
        return Ok(ModeRun::PaddingNotZero);
    }
    if let Some(mut h) = hasher.take() {
        h.update(trailer);
        let (sha, pieces, len) = h.finish();
        if len != l.file_len {
            return Err("source length changed while being read".into());
        }
        *orig = Some((sha, pieces));
    }
    // (one encoder's final blocks, which hold the whole trailer, are written out before the
    // other's are made, so that only one copy of them is in memory at a time)
    let t = Instant::now();
    renc.finish(&mut rout).map_err(|e| format!("wavpack-rs encoder: {e}"))?;
    r_secs += t.elapsed().as_secs_f64();
    wv_r.write_all(&rout).map_err(|e| format!("write temp: {e}"))?;
    r_bytes += rout.len() as u64;
    drop(rout);
    let t = Instant::now();
    cenc.finish(trailer)?;
    c_secs += t.elapsed().as_secs_f64();
    let cout = cenc.take();
    drop(cenc);
    wv_c.write_all(&cout).map_err(|e| format!("write temp: {e}"))?;
    c_bytes += cout.len() as u64;
    drop(cout);

    // ---- compare the two streams block by block
    let cmp = compare_streams(&wv_r, r_bytes, &wv_c, c_bytes).map_err(|e| format!("compare: {e}"))?;
    let identical = cmp.first_diff.is_none();
    let mut mr = serde_json::Map::new();
    mr.insert("mode".into(), json!(m.name));
    mr.insert("wv_rust_bytes".into(), json!(r_bytes));
    mr.insert("wv_c_bytes".into(), json!(c_bytes));
    mr.insert("ratio_rust".into(), json!(r_bytes as f64 / l.file_len as f64));
    mr.insert("ratio_c".into(), json!(c_bytes as f64 / l.file_len as f64));
    mr.insert("streams_identical".into(), json!(identical));
    if let Some(d) = &cmp.first_diff {
        let sig = significant_bits(f, l, d.block_index, d.block_samples, full_bits);
        mr.insert(
            "stream_diff".into(),
            json!({
                "block": d.block,
                "byte_offset": d.offset,
                "block_index": d.block_index,
                "block_frames": d.block_samples,
                "max_significant_bits": sig,
                "class": "unexplained",
                "why": format!(
                    "wavpack-rs was set to libwavpack's log2buffer() version (log2_portable = {}), so the streams should be identical",
                    cfg.log2_portable
                ),
            }),
        );
    }
    // ---- the official CLI on the same file: same bytes, same channel mask
    let mut cli_fatal = false;
    if let Some(cli) = &ctx.cli {
        interrupted(ctx)?;
        let v = if full_bits {
            json!({"skipped": "valid bits declared but the low bits are not zero: the CLI would code fewer bits"})
        } else {
            let v = cli_compare(ctx, cli, path, l, m, &wv_r, r_bytes)?;
            cli_fatal = v["mask_match"] == json!(false);
            v
        };
        mr.insert("cli".into(), v);
    }
    let audio_mb = l.audio_len as f64 / 1e6;
    mr.insert(
        "encode".into(),
        json!({"rust_s": round3(r_secs), "c_s": round3(c_secs), "rust_mbps": round3(audio_mb / r_secs.max(1e-9)), "c_mbps": round3(audio_mb / c_secs.max(1e-9))}),
    );

    // ---- rebuild the file from each stream with each decoder
    let (orig_sha, orig_pieces) = orig.as_ref().expect("hashed in the first mode");
    let limit_rust = cmp.leading_meta > MAX_LEADING_META_BLOCKS;
    let limit_c = limit_rust || l.audio_off > C_WRAPPER_LIMIT;
    let mut decodes = Vec::new();
    // failed decodes not excused by the header limit: (index in decodes, decoder, rebuilt
    // file is the original cut short in the trailer at the length predicted for libwavpack)
    let mut failed: Vec<(usize, &str, Option<String>)> = Vec::new();
    let mut limit = false;
    for (si, (stream, slen, sname)) in [(&wv_r, r_bytes, "wv(R)"), (&wv_c, c_bytes, "wv(C)")].into_iter().enumerate() {
        for dec in ["Rust", "C"] {
            let name = format!("{sname} -> {dec}");
            if si == 1 && identical && !ctx.all_decodes {
                decodes.push(json!({"path": name, "skipped": "wv(C) is byte-identical to wv(R): same result as the wv(R) decode"}));
                continue;
            }
            interrupted(ctx)?;
            let r = if dec == "Rust" { decode_rust(stream, slen, l, f, orig_pieces) } else { decode_c(stream, slen, l, f, orig_pieces) };
            ctx.work_done.fetch_add(unit, Ordering::Relaxed);
            let mut d = serde_json::Map::new();
            d.insert("path".into(), json!(name));
            let lim = if dec == "Rust" { limit_rust } else { limit_c };
            match r {
                Ok(o) => {
                    let ok = o.sha == *orig_sha && o.first_diff.is_none();
                    d.insert("ok".into(), json!(ok));
                    d.insert("sha256".into(), json!(o.sha));
                    d.insert("rebuilt_bytes".into(), json!(o.len));
                    if !ok {
                        d.insert("first_diff_offset".into(), json!(o.first_diff));
                        d.insert("first_diff_region".into(), json!(region(l, o.first_diff)));
                    }
                    d.insert("secs".into(), json!(round3(o.secs)));
                    d.insert("mbps".into(), json!(round3(audio_mb / o.secs.max(1e-9))));
                    if !ok {
                        if lim {
                            d.insert("limit".into(), json!(limit_text(dec, cmp.leading_meta, l.audio_off)));
                            limit = true;
                        } else {
                            let cut = if dec == "C" && o.first_diff == Some(o.len) {
                                c_trailer_cut(stream, slen, l, o.len).map_err(|e| format!("read stream: {e}"))?
                            } else {
                                None
                            };
                            failed.push((decodes.len(), dec, cut));
                        }
                    }
                }
                Err(e) => {
                    d.insert("ok".into(), json!(false));
                    d.insert("error".into(), json!(e));
                    if lim {
                        d.insert("limit".into(), json!(limit_text(dec, cmp.leading_meta, l.audio_off)));
                        limit = true;
                    } else {
                        failed.push((decodes.len(), dec, None));
                    }
                }
            }
            decodes.push(Value::Object(d));
        }
    }
    // libwavpack's reader keeps only part of a large trailer: not fatal when that is the
    // only difference (the C rebuild is the original cut exactly where libwavpack's rules
    // say) and every wavpack-rs decode rebuilt the file exactly
    let rust_exact = failed.iter().all(|f| f.1 != "Rust");
    let mut fatal = false;
    for (i, _, cut) in failed {
        match cut {
            Some(text) if rust_exact => {
                decodes[i]["limit"] = json!(text);
                limit = true;
            }
            _ => fatal = true,
        }
    }
    mr.insert("decodes".into(), Value::Array(decodes));
    mr.insert("leading_metadata_blocks".into(), json!(cmp.leading_meta));
    mr.insert("fatal".into(), json!(fatal || cli_fatal));
    mr.insert("limit".into(), json!(limit));
    Ok(ModeRun::Done(Value::Object(mr)))
}

/// The `wavpack` command-line options (besides `-q -y --no-threads`) for a mode and a layout: the mode, `-xN`, and
/// `--channel-order` with the first n speakers when [`Layout::encode_channel_mask`] fills
/// in a mask the header does not give (what wavpack-container's configuration amounts to).
pub fn cli_args(l: &Layout, m: &ModeSpec) -> Vec<String> {
    const SPEAKERS: [&str; 18] = ["FL", "FR", "FC", "LFE", "BL", "BR", "FLC", "FRC", "BC", "SL", "SR", "TC", "TFL", "TFC", "TFR", "TBL", "TBC", "TBR"];
    let mut a = Vec::new();
    match m.mode {
        Mode::Fast => a.push("-f".into()),
        Mode::Default => {}
        Mode::High => a.push("-h".into()),
        Mode::VeryHigh => a.push("-hh".into()),
    }
    if m.extra > 0 {
        a.push(format!("-x{}", m.extra));
    }
    if l.encode_channel_mask() != l.channel_mask && (l.channels as usize) <= SPEAKERS.len() {
        a.push(format!("--channel-order={}", SPEAKERS[..l.channels as usize].join(",")));
    }
    a
}

/// The channel mask a decoder sees in a stream (wavpack-rs's decoder, up to the first
/// audio block).
fn stream_channel_mask(f: &File, len: u64) -> Result<u32, String> {
    let mut dec = StreamDecoder::new();
    let mut buf = vec![0u8; 1 << 20];
    let mut out = Vec::new();
    let mut pos = 0u64;
    while pos < len {
        let n = io::read_at_full(f, &mut buf[..(len - pos).min(1 << 20) as usize], pos).map_err(err)?;
        if n == 0 {
            break;
        }
        pos += n as u64;
        dec.write(&buf[..n], &mut out).map_err(|e| format!("wavpack-rs decoder: {e}"))?;
        out.clear();
        if let Some(i) = dec.info() {
            return Ok(i.channel_mask);
        }
    }
    dec.finish().map(|i| i.channel_mask).map_err(|e| format!("wavpack-rs decoder: {e}"))
}

/// Removes a file when dropped.
struct TempPath(PathBuf);
impl Drop for TempPath {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// The CLI's `.wv` (removed when dropped).
struct CliOut {
    _path: TempPath,
    file: File,
    len: u64,
    secs: f64,
}

/// Run the CLI on `path` into a temp file: Ok(Err(message)) if it refuses the file.
fn run_cli(ctx: &Ctx, cli: &Path, path: &Path, args: &[String]) -> Result<Result<CliOut, String>, String> {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let out = TempPath(ctx.tmp.join(format!("wvcrosscheck-cli-{}-{}.wv", std::process::id(), SEQ.fetch_add(1, Ordering::Relaxed))));
    let t = Instant::now();
    let o = std::process::Command::new(cli).args(["-q", "-y", "--no-threads"]).args(args).arg(path).arg("-o").arg(&out.0).stdin(std::process::Stdio::null()).output().map_err(|e| format!("{}: {e}", cli.display()))?;
    let secs = t.elapsed().as_secs_f64();
    if !o.status.success() {
        return Ok(Err(String::from_utf8_lossy(&o.stderr).split(['\r', '\n']).map(str::trim).filter(|x| !x.is_empty()).collect::<Vec<_>>().join(" / ")));
    }
    let c = File::open(&out.0).map_err(|e| format!("CLI output: {e}"))?;
    let len = c.metadata().map_err(err)?.len();
    Ok(Ok(CliOut { _path: out, file: c, len, secs }))
}

/// Encode `path` with the official CLI ([`cli_args`]) and compare its `.wv` with wv(R):
/// bytes (block by block) and the decoded channel mask. A mask that differs is FATAL; a
/// stream that differs is reported (the container's deliberate differences from the CLI,
/// such as the data chunk's pad byte or DSF block padding, make some streams differ).
/// When `--channel-order` is given, the CLI is also run without it, and its mask must be
/// [`Layout::channel_mask`] (the parser derives the header's mask as the CLI does).
fn cli_compare(ctx: &Ctx, cli: &Path, path: &Path, l: &Layout, m: &ModeSpec, wv_r: &File, r_bytes: u64) -> Result<Value, String> {
    let args = cli_args(l, m);
    let out = match run_cli(ctx, cli, path, &args)? {
        Ok(x) => x,
        Err(msg) => return Ok(json!({"args": args, "refused": msg})),
    };
    let (c, c_len, secs) = (&out.file, out.len, out.secs);
    let cmp = compare_streams(wv_r, r_bytes, c, c_len).map_err(|e| format!("compare with the CLI: {e}"))?;
    let (mr, mc) = (stream_channel_mask(wv_r, r_bytes)?, stream_channel_mask(c, c_len)?);
    let mut v = json!({
        "args": args,
        "identical": cmp.first_diff.is_none(),
        "wv_cli_bytes": c_len,
        "channel_mask_rust": format!("0x{mr:x}"),
        "channel_mask_cli": format!("0x{mc:x}"),
        "mask_match": mr == mc,
        "secs": round3(secs),
    });
    if let Some(d) = &cmp.first_diff {
        v["first_diff_block"] = json!(d.block);
        v["first_diff_offset"] = json!(d.offset);
    }
    if args.iter().any(|a| a.starts_with("--channel-order")) {
        let plain: Vec<String> = args.iter().filter(|a| !a.starts_with("--channel-order")).cloned().collect();
        if let Ok(p) = run_cli(ctx, cli, path, &plain)? {
            let mp = stream_channel_mask(&p.file, p.len)?;
            v["channel_mask_cli_plain"] = json!(format!("0x{mp:x}"));
            if mp != l.channel_mask {
                v["mask_match"] = json!(false);
            }
        }
    }
    Ok(v)
}

fn limit_text(dec: &str, leading: u32, header: u64) -> String {
    if leading > MAX_LEADING_META_BLOCKS {
        format!(
            "{header}-byte header needs {leading} metadata blocks before the first audio block; libwavpack reads at most {MAX_LEADING_META_BLOCKS} (wavpack-rs mirrors that), so a WavPack stream cannot carry it"
        )
    } else {
        format!("{dec}: {header}-byte header is above libwavpack's 16 MiB wrapper limit (MAX_WRAPPER_BYTES)")
    }
}

/// The wrapper data libwavpack's reader returns after the header has been taken: the
/// wrapper sub-blocks (`ID_RIFF_*` / `ID_ALT_*`) of the metadata-only blocks after the
/// first audio block, in order, each one added only while less than [`MAX_WRAPPER_BYTES`] are held
/// (and `WavpackUnpackSamples()` reads no further block once that much is held). Returns
/// (bytes kept, bytes stored).
fn c_trailer_kept(stream: &File, len: u64) -> std::io::Result<(u64, u64)> {
    let (mut pos, mut seen_audio, mut kept, mut stored) = (0u64, false, 0u64, 0u64);
    while let Some(h) = (pos + 32 <= len).then(|| io::read_vec(stream, pos, 32)).transpose()? {
        if &h[..4] != b"wvpk" {
            break;
        }
        let size = u32::from_le_bytes(h[4..8].try_into().unwrap()) as u64 + 8;
        if size < 32 {
            break;
        }
        let samples = u32::from_le_bytes(h[20..24].try_into().unwrap());
        if seen_audio && samples == 0 && pos + size <= len {
            let b = io::read_vec(stream, pos + 32, (size - 32) as usize)?;
            let mut p = 0usize;
            while p + 2 <= b.len() {
                let id = b[p];
                let mut bc = (b[p + 1] as usize) << 1;
                p += 2;
                if id & 0x80 != 0 {
                    if p + 2 > b.len() {
                        break;
                    }
                    bc += ((b[p] as usize) << 9) + ((b[p + 1] as usize) << 17);
                    p += 2;
                }
                let n = if id & 0x40 != 0 { bc.saturating_sub(1) } else { bc } as u64;
                // ID_RIFF_HEADER, ID_RIFF_TRAILER, ID_ALT_HEADER, ID_ALT_TRAILER
                if matches!(id & 0x3f, 0x21 | 0x22 | 0x23 | 0x24) && n > 0 {
                    stored += n;
                    if kept < MAX_WRAPPER_BYTES {
                        kept += n;
                    }
                }
                p += bc;
            }
        }
        seen_audio |= samples != 0;
        pos += size;
    }
    Ok((kept, stored))
}

/// If a C rebuild of `rebuilt_len` bytes that matched the original up to its end is exactly
/// what libwavpack's trailer limit predicts ([`c_trailer_kept`]), the text for the report.
fn c_trailer_cut(stream: &File, slen: u64, l: &Layout, rebuilt_len: u64) -> std::io::Result<Option<String>> {
    let (kept, stored) = c_trailer_kept(stream, slen)?;
    Ok((stored == l.trailer_len() && kept < stored && rebuilt_len == l.trailer_off() + kept).then(|| {
        format!(
            "libwavpack's reader keeps only {kept} of the {stored} bytes of the wrapper trailer (it stops adding wrapper data once it holds 16 MiB, MAX_WRAPPER_BYTES; the trailer is stored in pieces of at most 1,000,000 bytes); wavpack-rs rebuilds it exactly"
        )
    }))
}

/// Where an offset falls: header, audio or trailer.
fn region(l: &Layout, off: Option<u64>) -> Option<String> {
    let o = off?;
    Some(if o < l.audio_off {
        "header".into()
    } else if o < l.trailer_off() {
        format!("audio (frame {})", (o - l.audio_off) / l.frame_bytes())
    } else {
        "trailer".into()
    })
}

/// Significant bits of the largest sample magnitude in a frame range of the source.
fn significant_bits(f: &File, l: &Layout, index: u64, frames: u64, full_bits: bool) -> Option<u32> {
    if l.is_dsd() || l.is_float() || frames == 0 || index + frames > l.frames {
        return None;
    }
    let fb = l.frame_bytes();
    let b = io::read_vec(f, l.audio_off + index * fb, (frames * fb) as usize).ok()?;
    let mut s = Vec::new();
    pcm::to_samples(l.fmt, l.channels as usize, &b, &mut s);
    let shift = if full_bits { 0 } else { l.bytes_per_sample() * 8 - l.bits_per_sample };
    let max = s.iter().map(|&v| (v >> shift).unsigned_abs()).max().unwrap_or(0);
    Some(32 - max.leading_zeros())
}

struct Diff {
    block: u64,
    offset: u64,
    block_index: u64,
    block_samples: u64,
}

struct Compare {
    first_diff: Option<Diff>,
    leading_meta: u32,
}

/// Read one block (header + body) at `pos`, or None at the end / on garbage.
fn read_block(f: &File, len: u64, pos: u64) -> std::io::Result<Option<Vec<u8>>> {
    if pos + 32 > len {
        return Ok(None);
    }
    let h = io::read_vec(f, pos, 32)?;
    if &h[..4] != b"wvpk" {
        return Ok(None);
    }
    let size = u32::from_le_bytes(h[4..8].try_into().unwrap()) as u64 + 8;
    if pos + size > len {
        return Ok(None);
    }
    Ok(Some(io::read_vec(f, pos, size as usize)?))
}

/// Metadata-only blocks before the first audio block.
fn leading_metadata_blocks(f: &File, len: u64) -> std::io::Result<u32> {
    let (mut pos, mut n) = (0u64, 0u32);
    while pos + 32 <= len {
        let h = io::read_vec(f, pos, 32)?;
        if &h[..4] != b"wvpk" || u32::from_le_bytes(h[20..24].try_into().unwrap()) != 0 {
            break;
        }
        n += 1;
        pos += u32::from_le_bytes(h[4..8].try_into().unwrap()) as u64 + 8;
    }
    Ok(n)
}

fn compare_streams(a: &File, alen: u64, b: &File, blen: u64) -> std::io::Result<Compare> {
    let (mut pa, mut pb, mut blk) = (0u64, 0u64, 0u64);
    let leading = leading_metadata_blocks(a, alen)?;
    loop {
        let x = read_block(a, alen, pa)?;
        let y = read_block(b, blen, pb)?;
        let (x, y) = match (x, y) {
            (None, None) => {
                let first_diff = (alen != blen || pa != alen).then_some(Diff { block: blk, offset: pa, block_index: 0, block_samples: 0 });
                return Ok(Compare { first_diff, leading_meta: leading });
            }
            (Some(x), Some(y)) => (x, y),
            (x, _) => {
                let (bi, bs) = x.as_ref().map(|x| block_pos(x)).unwrap_or((0, 0));
                return Ok(Compare { first_diff: Some(Diff { block: blk, offset: pa, block_index: bi, block_samples: bs }), leading_meta: leading });
            }
        };
        if x != y {
            let (bi, bs) = block_pos(&x);
            return Ok(Compare { first_diff: Some(Diff { block: blk, offset: pa, block_index: bi, block_samples: bs }), leading_meta: leading });
        }
        pa += x.len() as u64;
        pb += y.len() as u64;
        blk += 1;
    }
}

/// (block index, block samples) of a block.
fn block_pos(b: &[u8]) -> (u64, u64) {
    let idx = b[16..20].iter().rev().fold(0u64, |a, &x| (a << 8) | x as u64) | (b[10] as u64) << 32;
    (idx, u32::from_le_bytes(b[20..24].try_into().unwrap()) as u64)
}

struct DecodeOut {
    sha: String,
    len: u64,
    first_diff: Option<u64>,
    secs: f64,
}

/// Turns decoded samples into file bytes and verifies them.
struct Rebuild<'a> {
    l: &'a Layout,
    v: Verifier<'a>,
    pending: Vec<i32>,
    bytes: Vec<u8>,
    frames: u64,
}

impl<'a> Rebuild<'a> {
    fn new(l: &'a Layout, src: &'a File, pieces: &'a [u64]) -> Self {
        Rebuild { l, v: Verifier::new(pieces, l.file_len, src), pending: Vec::new(), bytes: Vec::new(), frames: 0 }
    }
    fn samples(&mut self, s: &[i32]) {
        let nch = self.l.channels as usize;
        let g = pcm::frame_granule(self.l.fmt) * nch;
        self.frames += (s.len() / nch) as u64;
        let use_s: &[i32] = if self.pending.is_empty() && s.len() % g == 0 {
            s
        } else {
            self.pending.extend_from_slice(s);
            &self.pending[..self.pending.len() / g * g]
        };
        self.bytes.clear();
        pcm::from_samples(self.l.fmt, nch, use_s, &mut self.bytes);
        let used = use_s.len();
        self.v.update(&self.bytes);
        if !self.pending.is_empty() {
            self.pending.drain(..used);
        }
    }
    fn finish(self) -> Result<(String, u64, Option<u64>), String> {
        if !self.pending.is_empty() {
            return Err(format!("{} samples left over that are not a whole DSF block group", self.pending.len()));
        }
        if self.frames != self.l.frames {
            return Err(format!("decoded {} frames, expected {}", self.frames, self.l.frames));
        }
        Ok(self.v.finish())
    }
}

fn decode_rust(stream: &File, slen: u64, l: &Layout, src: &File, pieces: &[u64]) -> Result<DecodeOut, String> {
    let mut dec = StreamDecoder::new();
    let mut rb = Rebuild::new(l, src, pieces);
    let mut buf = vec![0u8; 4 << 20];
    let mut out = Vec::new();
    let mut secs = 0.0;
    let mut pos = 0u64;
    let mut header_done = false;
    while pos < slen {
        let n = io::read_at_full(stream, &mut buf, pos).map_err(err)?;
        if n == 0 {
            break;
        }
        pos += n as u64;
        out.clear();
        let t = Instant::now();
        dec.write(&buf[..n], &mut out).map_err(|e| format!("wavpack-rs decoder: {e}"))?;
        secs += t.elapsed().as_secs_f64();
        if !out.is_empty() {
            if !header_done {
                rb.v.update(dec.wrapper_header());
                header_done = true;
            }
            rb.samples(&out);
        }
    }
    let t = Instant::now();
    let info = dec.finish().map_err(|e| format!("wavpack-rs decoder: {e}"))?;
    secs += t.elapsed().as_secs_f64();
    if !header_done {
        rb.v.update(&info.wrapper_header);
    }
    rb.v.update(&info.wrapper_trailer);
    let (sha, len, first_diff) = rb.finish()?;
    Ok(DecodeOut { sha, len, first_diff, secs })
}

fn decode_c(stream: &File, slen: u64, l: &Layout, src: &File, pieces: &[u64]) -> Result<DecodeOut, String> {
    let t = Instant::now();
    let mut dec = CDecoder::open(stream.try_clone().map_err(err)?, slen).map_err(|e| format!("libwavpack: {e}"))?;
    let mut secs = t.elapsed().as_secs_f64();
    if dec.total_frames() != l.frames as i64 {
        return Err(format!("libwavpack: stream has {} frames, expected {}", dec.total_frames(), l.frames));
    }
    let mut rb = Rebuild::new(l, src, pieces);
    dec.take_wrapper(|h| rb.v.update(h));
    let mut buf = Vec::new();
    loop {
        let t = Instant::now();
        let n = dec.unpack(&mut buf, 65536);
        secs += t.elapsed().as_secs_f64();
        if n == 0 {
            break;
        }
        rb.samples(&buf);
    }
    dec.trailer(|t| rb.v.update(t));
    let errors = dec.errors();
    if errors != 0 {
        return Err(format!("libwavpack counted {errors} damaged block(s)"));
    }
    let (sha, len, first_diff) = rb.finish()?;
    Ok(DecodeOut { sha, len, first_diff, secs })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// A mono 16-bit stream with a wrapper header and trailer of the given sizes, made by
    /// wavpack-rs (byte-identical to libwavpack's), in an anonymous temp file.
    fn stream(header: usize, trailer: usize) -> (File, u64) {
        let s: Vec<i32> = (0..2000).map(|i| ((i * 37) % 200) - 100).collect();
        let mut cfg = EncodeConfig::new(1, 16, 2, false, 44_100, Mode::Default);
        cfg.wrapper_header = Some((0..header).map(|i| (i * 7 + 1) as u8).collect());
        cfg.wrapper_trailer = Some((0..trailer).map(|i| (i * 11 + 2) as u8).collect());
        let wv = wavpack_rs::encode_with(&s, &cfg).unwrap();
        let mut f = io::anon_temp(&std::env::temp_dir(), "unit").unwrap();
        f.write_all(&wv).unwrap();
        (f, wv.len() as u64)
    }

    /// What libwavpack really returns as trailer (read the way `decode_c` reads it).
    fn c_trailer_len(f: &File, len: u64) -> u64 {
        let mut dec = CDecoder::open(f.try_clone().unwrap(), len).unwrap();
        dec.take_wrapper(|_| {});
        let mut buf = Vec::new();
        while dec.unpack(&mut buf, 4096) > 0 {}
        let mut n = 0;
        dec.trailer(|t| n = t.len() as u64);
        n
    }

    /// The prediction of how much of the trailer libwavpack keeps matches libwavpack, below,
    /// at and above its 16 MiB limit, with small and multi-block headers.
    #[test]
    fn trailer_limit_prediction_matches_libwavpack() {
        for (h, t, expect) in [
            (44, 14_200_000, 14_200_000),
            (44, 16_000_001, 16_000_001),
            (44, 16_777_216, 16_777_216),
            (44, 17_000_000, 17_000_000),
            (44, 17_000_001, 17_000_000),
            (44, 20_000_008, 17_000_000),
            (2_500_000, 26_000_000, 17_000_000),
        ] {
            let (f, len) = stream(h, t);
            let (kept, stored) = c_trailer_kept(&f, len).unwrap();
            assert_eq!((kept, stored), (expect, t as u64), "header {h}, trailer {t}: prediction");
            assert_eq!(c_trailer_len(&f, len), kept, "header {h}, trailer {t}: libwavpack");
        }
    }
}
