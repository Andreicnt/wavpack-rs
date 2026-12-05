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
    /// libwavpack has the x86-64 assembly ("yes"), not ("no"), or unknown
    pub c_asm: String,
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
    rec.insert("bits".into(), json!(l.bits));
    rec.insert("bytes_per_sample".into(), json!(l.bytes_per_sample()));
    rec.insert("float".into(), json!(l.fmt == SampleFmt::Float32));
    rec.insert("dsd".into(), json!(l.is_dsd()));
    rec.insert("rate".into(), json!(l.rate));
    rec.insert("frames".into(), json!(l.frames));
    rec.insert("duration_s".into(), json!(round3(l.duration())));
    rec.insert("header_bytes".into(), json!(l.audio_off));
    rec.insert("audio_bytes".into(), json!(l.audio_len));
    rec.insert("trailer_bytes".into(), json!(l.trailer_len()));
    rec.insert("adm".into(), json!(l.adm()));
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
    let header = io::read_vec(f, 0, l.audio_off as usize).map_err(|e| format!("read header: {e}"))?;
    let trailer = io::read_vec(f, l.trailer_off(), l.trailer_len() as usize).map_err(|e| format!("read trailer: {e}"))?;

    // temp space: both streams of one mode at a time (never larger than ~ the file)
    let need = 2 * l.file_len + (64 << 20);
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
            match run_mode(ctx, f, l, m, &header, &trailer, &ext, full_bits, &mut orig, unit)? {
                ModeRun::Done(v) => break v,
                ModeRun::PaddingNotZero => {
                    full_bits = true;
                    rec.insert(
                        "valid_bits_padding".into(),
                        json!(format!("{} valid bits declared but the low bits are not zero: coded as {}-bit", l.bits, l.bytes_per_sample() * 8)),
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

fn encode_config(l: &Layout, m: &ModeSpec, header: &[u8], trailer: &[u8], ext: &str, full_bits: bool) -> EncodeConfig {
    let (bits, bytes, float) = match l.fmt {
        SampleFmt::Pcm { bytes } => (if full_bits { bytes * 8 } else { l.bits }, bytes, false),
        SampleFmt::Float32 => (32, 4, true),
        SampleFmt::Dsd { .. } => (8, 1, false),
    };
    let mut cfg = EncodeConfig::new(l.channels, bits, bytes, float, l.wv_rate, m.mode);
    cfg.extra = m.extra;
    cfg.channel_mask = Some(l.channel_mask);
    cfg.qmode = l.qmode;
    cfg.file_format = l.kind.file_format();
    cfg.file_extension = Some(ext.to_string());
    cfg.wrapper_header = Some(header.to_vec());
    cfg.wrapper_trailer = (!trailer.is_empty()).then(|| trailer.to_vec());
    cfg
}

fn step_frames(l: &Layout) -> u64 {
    let g = pcm::frame_granule(l.fmt) as u64;
    let fb = l.frame_bytes();
    ((STEP / fb / g).max(1)) * g
}

#[allow(clippy::too_many_arguments)]
fn run_mode(
    ctx: &Ctx,
    f: &File,
    l: &Layout,
    m: &ModeSpec,
    header: &[u8],
    trailer: &[u8],
    ext: &str,
    full_bits: bool,
    orig: &mut Option<(String, Vec<u64>)>,
    unit: u64,
) -> Result<ModeRun, String> {
    let cfg = encode_config(l, m, header, trailer, ext, full_bits);
    let nch = l.channels as usize;
    let mut wv_r = io::anon_temp(&ctx.tmp, "R").map_err(|e| format!("temp file in --tmp: {e}"))?;
    let mut wv_c = io::anon_temp(&ctx.tmp, "C").map_err(|e| format!("temp file in --tmp: {e}"))?;

    // ---- encode both, reading the source once
    let mut hasher = orig.is_none().then(StreamHash::default);
    if let Some(h) = hasher.as_mut() {
        h.update(header);
    }
    let pad_mask: i32 = match l.fmt {
        SampleFmt::Pcm { bytes } if !full_bits && l.bits < bytes * 8 => ((1u64 << (bytes * 8 - l.bits)) - 1) as i32,
        _ => 0,
    };
    let mut renc = StreamEncoder::new(&cfg, l.frames).map_err(|e| format!("wavpack-rs encoder: {e}"))?;
    let t = Instant::now();
    let mut cenc = CEncoder::new(&cfg, l.frames).map_err(|e| format!("libwavpack encoder: {e}"))?;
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
    let t = Instant::now();
    renc.finish(&mut rout).map_err(|e| format!("wavpack-rs encoder: {e}"))?;
    r_secs += t.elapsed().as_secs_f64();
    let t = Instant::now();
    cenc.finish(trailer)?;
    c_secs += t.elapsed().as_secs_f64();
    let cout = cenc.take();
    drop(cenc);
    wv_r.write_all(&rout).map_err(|e| format!("write temp: {e}"))?;
    wv_c.write_all(&cout).map_err(|e| format!("write temp: {e}"))?;
    r_bytes += rout.len() as u64;
    c_bytes += cout.len() as u64;
    drop(rout);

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
        let benign = !ctx.c_asm.starts_with("yes") && sig.is_some_and(|b| b <= 4);
        mr.insert(
            "stream_diff".into(),
            json!({
                "block": d.block,
                "byte_offset": d.offset,
                "block_index": d.block_index,
                "block_frames": d.block_samples,
                "max_significant_bits": sig,
                "class": if benign { "benign" } else { "unexplained" },
                "why": if benign {
                    "libwavpack without x86-64 assembly: portable log2buffer() differs for blocks with <= 4 significant bits (see wavpack-rs README)"
                } else {
                    "not explained by the known asm/portable log2buffer() difference"
                },
            }),
        );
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
    let mut fatal = false;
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
                            fatal = true;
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
                        fatal = true;
                    }
                }
            }
            decodes.push(Value::Object(d));
        }
    }
    mr.insert("decodes".into(), Value::Array(decodes));
    mr.insert("leading_metadata_blocks".into(), json!(cmp.leading_meta));
    mr.insert("fatal".into(), json!(fatal));
    mr.insert("limit".into(), json!(limit));
    Ok(ModeRun::Done(Value::Object(mr)))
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
    if l.is_dsd() || l.fmt == SampleFmt::Float32 || frames == 0 || index + frames > l.frames {
        return None;
    }
    let fb = l.frame_bytes();
    let b = io::read_vec(f, l.audio_off + index * fb, (frames * fb) as usize).ok()?;
    let mut s = Vec::new();
    pcm::to_samples(l.fmt, l.channels as usize, &b, &mut s);
    let shift = if full_bits { 0 } else { l.bytes_per_sample() * 8 - l.bits };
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
        rb.v.update(&info.riff_header);
    }
    rb.v.update(&info.riff_trailer);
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
    let header = dec.take_wrapper();
    rb.v.update(&header);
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
    let trailer = dec.trailer();
    rb.v.update(&trailer);
    let errors = dec.errors();
    if errors != 0 {
        return Err(format!("libwavpack counted {errors} damaged block(s)"));
    }
    let (sha, len, first_diff) = rb.finish()?;
    Ok(DecodeOut { sha, len, first_diff, secs })
}
