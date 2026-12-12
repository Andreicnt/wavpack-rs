// Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic)
// SPDX-License-Identifier: BSD-3-Clause

//! The JSON report (one record per file, appended as files finish, so that a run can be
//! stopped and resumed) and the Markdown summary.

use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::path::Path;

use serde_json::{json, Value};

/// The JSON report: `{"tool": .., "environment": {..}, "files": [ one record per line ]}`.
/// Records are appended in place (the closing `]}` is rewritten), so the file is valid JSON
/// after every record.
pub struct ReportFile {
    f: File,
    count: usize,
    close_at: u64,
}

const CLOSE: &[u8] = b"\n]}\n";

impl ReportFile {
    /// Write a new report with the environment and the `keep` records (from a resumed run).
    pub fn create(path: &Path, env: &Value, keep: &[Value]) -> std::io::Result<ReportFile> {
        let tmp = path.with_extension("json.tmp");
        {
            let mut w = std::io::BufWriter::new(File::create(&tmp)?);
            let head = json!({"tool": "wvcrosscheck", "version": env!("CARGO_PKG_VERSION"), "environment": env});
            let s = serde_json::to_string(&head).unwrap();
            // the object without its closing brace, then the files array
            w.write_all(s[..s.len() - 1].as_bytes())?;
            w.write_all(b",\"files\":[")?;
            for (i, r) in keep.iter().enumerate() {
                w.write_all(if i == 0 { b"\n" } else { b",\n" })?;
                w.write_all(serde_json::to_string(r).unwrap().as_bytes())?;
            }
            w.write_all(CLOSE)?;
            w.flush()?;
        }
        std::fs::rename(&tmp, path)?;
        let f = OpenOptions::new().read(true).write(true).open(path)?;
        let len = f.metadata()?.len();
        Ok(ReportFile { f, count: keep.len(), close_at: len - CLOSE.len() as u64 })
    }

    pub fn append(&mut self, rec: &Value) -> std::io::Result<()> {
        let mut s = Vec::new();
        s.extend_from_slice(if self.count == 0 { b"\n" } else { b",\n" });
        s.extend_from_slice(serde_json::to_string(rec).unwrap().as_bytes());
        let new_close = self.close_at + s.len() as u64;
        s.extend_from_slice(CLOSE);
        self.f.seek(SeekFrom::Start(self.close_at))?;
        self.f.write_all(&s)?;
        self.f.flush()?;
        self.close_at = new_close;
        self.count += 1;
        Ok(())
    }

    pub fn sync(&self) {
        let _ = self.f.sync_data();
    }
}

/// Records of an earlier report (for `--resume`). Each record is on its own line, so a
/// report cut short by a crash still yields every complete record.
pub fn load_records(path: &Path) -> Vec<Value> {
    let Ok(s) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    s.lines()
        .filter_map(|l| {
            let l = l.trim().trim_end_matches(',');
            if l.starts_with("{\"path\"") {
                serde_json::from_str::<Value>(l).ok()
            } else {
                None
            }
        })
        .collect()
}

/// Resume key: path, size, mtime.
pub fn key(r: &Value) -> Option<(String, u64, String)> {
    Some((r["path"].as_str()?.to_string(), r["size"].as_u64()?, r["mtime_ns"].as_str()?.to_string()))
}

// ---------------------------------------------------------------- summary

fn pct(v: &mut [f64], p: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let i = ((v.len() - 1) as f64 * p).round() as usize;
    v[i]
}

fn gb(b: u64) -> String {
    format!("{:.2}", b as f64 / 1e9)
}

fn fmt3(x: f64) -> String {
    if x.is_nan() {
        "-".into()
    } else if x >= 100.0 {
        format!("{x:.0}")
    } else {
        format!("{x:.3}")
    }
}

/// Escape for a Markdown table cell.
fn cell(s: &str) -> String {
    s.replace('|', "\\|").replace('\n', " ")
}

#[derive(Default)]
struct Tally {
    files: u64,
    bytes: u64,
}

fn tally(map: &mut BTreeMap<String, Tally>, k: String, bytes: u64) {
    let t = map.entry(k).or_default();
    t.files += 1;
    t.bytes += bytes;
}

fn table(out: &mut String, title: &str, map: &BTreeMap<String, Tally>) {
    out.push_str(&format!("\n| {title} | files | GB |\n|---|---:|---:|\n"));
    for (k, t) in map {
        out.push_str(&format!("| {} | {} | {} |\n", cell(k), t.files, gb(t.bytes)));
    }
}

/// The Markdown summary of all records.
pub fn summary(env: &Value, recs: &[Value], run_note: &str) -> String {
    let mut o = String::new();
    o.push_str("# wvcrosscheck summary\n\n");
    o.push_str(run_note);
    o.push_str("\n\n## Environment\n\n");
    if let Some(m) = env.as_object() {
        for (k, v) in m {
            let v = v.as_str().map(str::to_string).unwrap_or_else(|| v.to_string());
            o.push_str(&format!("- **{k}**: {}\n", cell(&v)));
        }
    }

    let mut by_status: BTreeMap<String, Tally> = BTreeMap::new();
    let (mut container, mut chans, mut depth, mut rate, mut adm, mut dsd) = Default::default();
    let mut fatal = Vec::new();
    let mut benign = Vec::new();
    let mut unexplained = Vec::new();
    let mut unsupported = Vec::new();
    let mut errors = Vec::new();
    let mut limits = Vec::new();
    let mut wv_skipped = 0u64;
    // the wavpack CLI: identical streams, differing ones, refused files
    let (mut cli_same, mut cli_diff, mut cli_refused) = (0u64, Vec::new(), Vec::new());
    let mut ratio: BTreeMap<String, (Vec<f64>, Vec<f64>)> = BTreeMap::new();
    let mut speed: BTreeMap<String, [Vec<f64>; 4]> = BTreeMap::new();
    let mut slow: Vec<(f64, String, u64)> = Vec::new();
    let mut large: Vec<(u64, String, String)> = Vec::new();

    for r in recs {
        let path = r["path"].as_str().unwrap_or("?").to_string();
        let size = r["size"].as_u64().unwrap_or(0);
        let status = r["status"].as_str().unwrap_or("?").to_string();
        tally(&mut by_status, status.clone(), size);
        match status.as_str() {
            "unsupported" => unsupported.push((path.clone(), r["unsupported"].as_str().unwrap_or("").to_string())),
            "error" => errors.push((path.clone(), r["error"].as_str().unwrap_or("").to_string())),
            "skipped-wv" => wv_skipped += 1,
            _ => {}
        }
        if r.get("modes").is_none() {
            continue;
        }
        tally(&mut container, r["container"].as_str().unwrap_or("?").to_string(), size);
        tally(&mut chans, format!("{:>4} ch", r["channels"].as_u64().unwrap_or(0)), size);
        let d = if r["dsd"].as_bool() == Some(true) {
            "DSD".to_string()
        } else if r["float"].as_bool() == Some(true) {
            "32-bit float".to_string()
        } else {
            format!("{:>2}-bit int ({} bytes)", r["bits"].as_u64().unwrap_or(0), r["bytes_per_sample"].as_u64().unwrap_or(0))
        };
        tally(&mut depth, d, size);
        tally(&mut rate, format!("{:>8} Hz", r["rate"].as_u64().unwrap_or(0)), size);
        tally(&mut adm, if r["adm"].as_bool() == Some(true) { "ADM (axml/chna)".into() } else { "no ADM".into() }, size);
        tally(&mut dsd, if r["dsd"].as_bool() == Some(true) { "DSD".into() } else { "PCM".into() }, size);
        slow.push((r["elapsed_s"].as_f64().unwrap_or(0.0), path.clone(), size));
        large.push((size, path.clone(), r["container"].as_str().unwrap_or("").to_string()));
        for m in r["modes"].as_array().into_iter().flatten() {
            let mode = m["mode"].as_str().unwrap_or("?").to_string();
            let e = ratio.entry(mode.clone()).or_default();
            e.0.push(m["ratio_rust"].as_f64().unwrap_or(f64::NAN));
            e.1.push(m["ratio_c"].as_f64().unwrap_or(f64::NAN));
            let s = speed.entry(mode.clone()).or_default();
            s[0].push(m["encode"]["rust_mbps"].as_f64().unwrap_or(f64::NAN));
            s[1].push(m["encode"]["c_mbps"].as_f64().unwrap_or(f64::NAN));
            for d in m["decodes"].as_array().into_iter().flatten() {
                if let Some(v) = d["mbps"].as_f64() {
                    match d["path"].as_str() {
                        Some("wv(R) -> Rust") => s[2].push(v),
                        Some("wv(R) -> C") => s[3].push(v),
                        _ => {}
                    }
                }
                if d["ok"].as_bool() == Some(false) {
                    let what = format!(
                        "{} | {} | {} | {} | {}",
                        cell(&path),
                        mode,
                        d["path"].as_str().unwrap_or("?"),
                        d["first_diff_offset"].as_u64().map(|x| x.to_string()).unwrap_or_else(|| "-".into()),
                        cell(d["error"].as_str().or(d["first_diff_region"].as_str()).unwrap_or(""))
                    );
                    if let Some(l) = d["limit"].as_str() {
                        limits.push(format!("{what} | {}", cell(l)));
                    } else {
                        fatal.push(what);
                    }
                }
            }
            if let Some(c) = m.get("cli") {
                let args = c["args"].as_array().map(|a| a.iter().filter_map(|x| x.as_str()).collect::<Vec<_>>().join(" ")).unwrap_or_default();
                if let Some(why) = c["refused"].as_str() {
                    cli_refused.push(format!("{} | {} | {}", cell(&path), mode, cell(why)));
                } else if c["mask_match"] == false {
                    fatal.push(format!(
                        "{} | {} | wv(R) vs wavpack {} | - | channel mask {} (CLI {})",
                        cell(&path),
                        mode,
                        cell(&args),
                        c["channel_mask_rust"].as_str().unwrap_or("?"),
                        c["channel_mask_cli"].as_str().unwrap_or("?")
                    ));
                } else if c["identical"] == true {
                    cli_same += 1;
                } else if c["identical"] == false {
                    cli_diff.push(format!("{} | {} | {} | {}", cell(&path), mode, cell(&args), c["first_diff_block"]));
                }
            }
            if let Some(sd) = m.get("stream_diff") {
                let what = format!(
                    "{} | {} | {} | {} | {}",
                    cell(&path),
                    mode,
                    sd["block"],
                    sd["block_index"],
                    sd["max_significant_bits"].as_u64().map(|x| x.to_string()).unwrap_or_else(|| "-".into())
                );
                if sd["class"] == "benign" {
                    benign.push(what);
                } else {
                    unexplained.push(what);
                }
            }
        }
    }

    o.push_str("\n## Result\n\n");
    o.push_str(&format!(
        "- **FATAL mismatches: {}**{}\n- stream differences, benign (only in records of wvcrosscheck 0.1.0): {}\n- stream differences, unexplained (not fatal: every rebuilt file matched): {}\n- libwavpack format limits (not fatal): {}\n- unsupported files: {}\n- errors: {}\n- .wv files listed, not checked: {}\n",
        fatal.len(),
        if fatal.is_empty() { " (must be 0)" } else { " -- MUST BE 0, see the list below" },
        benign.len(),
        unexplained.len(),
        limits.len(),
        unsupported.len(),
        errors.len(),
        wv_skipped
    ));
    table(&mut o, "status", &by_status);

    o.push_str(&format!(
        "\n## The wavpack program\n\nEach mode also encoded with the official `wavpack` (`--cli`; {}). A different channel mask is FATAL (listed above).\n\n- byte-identical to wv(R): {cli_same}\n- different bytes, same channel mask: {}\n- refused by the CLI: {}\n",
        env["wavpack_cli"].as_str().unwrap_or("not recorded"),
        cli_diff.len(),
        cli_refused.len()
    ));
    if !cli_diff.is_empty() {
        o.push_str("\nDifferent bytes are expected only where wavpack-container deliberately splits a file otherwise than the CLI (the data chunk's pad byte, a partial last frame, DSF block padding, chunks after the audio).\n\n| file | mode | options | first differing block |\n|---|---|---|---:|\n");
        for x in &cli_diff {
            o.push_str(&format!("| {x} |\n"));
        }
    }
    if !cli_refused.is_empty() {
        o.push_str("\n| file | mode | refused |\n|---|---|---|\n");
        for x in &cli_refused {
            o.push_str(&format!("| {x} |\n"));
        }
    }

    o.push_str("\n## FATAL mismatches\n\nA rebuilt file (header + decoded audio + trailer) whose SHA-256 differs from the original.\n\n");
    if fatal.is_empty() {
        o.push_str("None.\n");
    } else {
        o.push_str("| file | mode | path | first differing byte | error / region |\n|---|---|---|---:|---|\n");
        for f in &fatal {
            o.push_str(&format!("| {f} |\n"));
        }
    }
    let diff_table = |o: &mut String, title: &str, v: &[String]| {
        o.push_str(&format!("\n## {title}\n\n"));
        if v.is_empty() {
            o.push_str("None.\n");
        } else {
            o.push_str("| file | mode | first differing block | block index (frame) | max significant bits |\n|---|---|---:|---:|---:|\n");
            for x in v {
                o.push_str(&format!("| {x} |\n"));
            }
        }
    };
    diff_table(&mut o, "Stream differences, benign", &benign);
    diff_table(&mut o, "Stream differences, unexplained", &unexplained);
    o.push_str("\n## libwavpack format limits\n\n");
    if limits.is_empty() {
        o.push_str("None.\n");
    } else {
        o.push_str("| file | mode | path | first differing byte | error | limit |\n|---|---|---|---:|---|---|\n");
        for x in &limits {
            o.push_str(&format!("| {x} |\n"));
        }
    }
    o.push_str("\n## Unsupported\n\n");
    if unsupported.is_empty() {
        o.push_str("None.\n");
    } else {
        o.push_str("| file | reason |\n|---|---|\n");
        for (p, why) in &unsupported {
            o.push_str(&format!("| {} | {} |\n", cell(p), cell(why)));
        }
    }
    if !errors.is_empty() {
        o.push_str("\n## Errors\n\n| file | error |\n|---|---|\n");
        for (p, e) in &errors {
            o.push_str(&format!("| {} | {} |\n", cell(p), cell(e)));
        }
    }

    o.push_str("\n## Checked files by category\n");
    table(&mut o, "container", &container);
    table(&mut o, "channels", &chans);
    table(&mut o, "bit depth", &depth);
    table(&mut o, "sample rate", &rate);
    table(&mut o, "ADM", &adm);
    table(&mut o, "DSD", &dsd);

    o.push_str("\n## Compression ratio (.wv bytes / original file bytes)\n\n| mode | files | Rust median | Rust p10 | Rust p90 | C median | C p10 | C p90 |\n|---|---:|---:|---:|---:|---:|---:|---:|\n");
    for (m, (r, c)) in ratio.iter_mut() {
        o.push_str(&format!(
            "| {m} | {} | {} | {} | {} | {} | {} | {} |\n",
            r.len(),
            fmt3(pct(r, 0.5)),
            fmt3(pct(r, 0.1)),
            fmt3(pct(r, 0.9)),
            fmt3(pct(c, 0.5)),
            fmt3(pct(c, 0.1)),
            fmt3(pct(c, 0.9))
        ));
    }
    o.push_str("\n## Speed (MB/s of audio, one thread per file; median [p10 .. p90])\n\n| mode | encode Rust | encode C | decode Rust | decode C |\n|---|---:|---:|---:|---:|\n");
    for (m, s) in speed.iter_mut() {
        let f = |v: &mut Vec<f64>| format!("{} [{} .. {}]", fmt3(pct(v, 0.5)), fmt3(pct(v, 0.1)), fmt3(pct(v, 0.9)));
        let (a, b, c, d) = (f(&mut s[0]), f(&mut s[1]), f(&mut s[2]), f(&mut s[3]));
        o.push_str(&format!("| {m} | {a} | {b} | {c} | {d} |\n"));
    }
    slow.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    o.push_str("\n## Slowest files\n\n| seconds | GB | file |\n|---:|---:|---|\n");
    for (s, p, size) in slow.iter().take(10) {
        o.push_str(&format!("| {s:.1} | {} | {} |\n", gb(*size), cell(p)));
    }
    large.sort_by(|a, b| b.0.cmp(&a.0));
    o.push_str("\n## Largest files\n\n| GB | container | file |\n|---:|---|---|\n");
    for (s, p, c) in large.iter().take(10) {
        o.push_str(&format!("| {} | {} | {} |\n", gb(*s), c, cell(p)));
    }
    o.push_str(
        "\n## How to read this\n\n\
         - **FATAL**: a file rebuilt from a WavPack stream (wrapper header + decoded audio + wrapper trailer) \
         is not bit-identical to the original. Any FATAL is a bug and must be investigated.\n\
         - **Stream difference**: the .wv made by wavpack-rs and the one made by libwavpack differ, but both \
         rebuild the original exactly. wavpack-rs is set to the `log2buffer()` version of the linked libwavpack \
         (x86-64 assembly or portable C, `EncodeConfig::log2_portable`), so there should be none: report it. \
         (*Benign* appears only in records of wvcrosscheck 0.1.0, which compared a portable-C libwavpack with \
         the assembly behaviour and excused blocks of at most 4 significant bits.)\n\
         - **Limit**: a wrapper larger than libwavpack can read back. A header: at most 17 metadata blocks of \
         1 MB before the first audio block, 16 MiB of wrapper data; the wavpack CLI refuses such files. A \
         trailer: libwavpack's reader adds a trailer piece (at most 1,000,000 bytes each) only while it holds \
         less than 16 MiB, so it returns only the first 17,000,000 bytes or so; a limit when libwavpack's \
         rebuild is the original cut exactly there and wavpack-rs rebuilt the file exactly.\n",
    );
    o
}
