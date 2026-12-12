// Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic)
// SPDX-License-Identifier: BSD-3-Clause

//! wvcrosscheck: proves on real audio files that wavpack-rs and libwavpack agree.
//!
//! For every WAV/BWF/RF64/BW64/Wave64/DSF/DSDIFF file under the given paths and every
//! requested mode: encode with wavpack-rs and with libwavpack (same configuration, header
//! and trailer stored as wrapper like the wavpack CLI), compare the two `.wv` streams byte for
//! byte, and rebuild the whole file from each stream with each decoder; every rebuilt file
//! must have the original's SHA-256. See README.md.

mod check;
mod io;
mod pcm;
mod report;

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use check::{Ctx, ModeSpec, Outcome};
use wavpack_cffi as ffi;
use wavpack_container as container;

const USAGE: &str = "\
usage: wvcrosscheck [options] --tmp DIR --report FILE.json --summary FILE.md PATH...

  --modes LIST          comma-separated modes (default: default,high); each one of
                        fast, default, high, very-high, optionally with -xN (e.g. high-x4)
  --extra-sample N      also run default-x4 on N files spread evenly over the list
  --threads N           files checked in parallel (default 2); each file uses one thread
  --nice                lowest CPU priority (and idle I/O class on Linux)
  --tmp DIR             directory for the temporary .wv files (required; they are
                        unlinked at creation, so nothing is left behind, even on kill -9)
  --report FILE.json    per-file JSON report (required)
  --summary FILE.md     Markdown summary (required)
  --max-files N         stop after N files
  --max-gb N            stop after N GB of files
  --sample-per-dir N    at most N files from each directory
  --include-glob G      only paths matching G (*, ?, ** across directories; repeatable)
  --exclude-glob G      skip paths matching G (repeatable)
  --resume              keep the records already in --report (same path, size and mtime)
                        and check only the other files
  --all-decodes         also decode wv(C) when it is byte-identical to wv(R)
  --cli PATH            the official wavpack 5.8.1 program; every mode is also encoded
                        with it and its .wv compared with wv(R): bytes, and the channel
                        mask (a different mask is FATAL). Default: `wavpack` on the PATH
                        if it is version 5.8.1
  --no-cli              no comparison with the wavpack program
  --version             print versions and exit
";

struct Opts {
    modes: Vec<ModeSpec>,
    extra_sample: usize,
    threads: usize,
    nice: bool,
    tmp: PathBuf,
    report: PathBuf,
    summary: PathBuf,
    max_files: Option<usize>,
    max_bytes: Option<u64>,
    per_dir: Option<usize>,
    include: Vec<String>,
    exclude: Vec<String>,
    resume: bool,
    all_decodes: bool,
    /// None: look for `wavpack` on the PATH; Some(None): --no-cli
    cli: Option<Option<PathBuf>>,
    paths: Vec<PathBuf>,
}

fn die(msg: &str) -> ! {
    eprintln!("wvcrosscheck: {msg}");
    std::process::exit(2);
}

fn parse_args() -> Opts {
    let mut a = std::env::args().skip(1);
    let mut o = Opts {
        modes: vec![ModeSpec::parse("default").unwrap(), ModeSpec::parse("high").unwrap()],
        extra_sample: 0,
        threads: 2,
        nice: false,
        tmp: PathBuf::new(),
        report: PathBuf::new(),
        summary: PathBuf::new(),
        max_files: None,
        max_bytes: None,
        per_dir: None,
        include: Vec::new(),
        exclude: Vec::new(),
        resume: false,
        all_decodes: false,
        cli: None,
        paths: Vec::new(),
    };
    let num = |v: Option<String>, name: &str| -> u64 { v.and_then(|s| s.parse().ok()).unwrap_or_else(|| die(&format!("{name} needs a number"))) };
    while let Some(x) = a.next() {
        match x.as_str() {
            "--modes" => {
                let v = a.next().unwrap_or_else(|| die("--modes needs a list"));
                o.modes = v.split(',').filter(|s| !s.is_empty()).map(|s| ModeSpec::parse(s).unwrap_or_else(|e| die(&e))).collect();
                if o.modes.is_empty() {
                    die("--modes is empty");
                }
            }
            "--extra-sample" => o.extra_sample = num(a.next(), "--extra-sample") as usize,
            "--threads" => o.threads = num(a.next(), "--threads").max(1) as usize,
            "--nice" => o.nice = true,
            "--tmp" => o.tmp = a.next().unwrap_or_else(|| die("--tmp needs a directory")).into(),
            "--report" => o.report = a.next().unwrap_or_else(|| die("--report needs a file")).into(),
            "--summary" => o.summary = a.next().unwrap_or_else(|| die("--summary needs a file")).into(),
            "--max-files" => o.max_files = Some(num(a.next(), "--max-files") as usize),
            "--max-gb" => {
                let v: f64 = a.next().and_then(|s| s.parse().ok()).unwrap_or_else(|| die("--max-gb needs a number"));
                o.max_bytes = Some((v * 1e9) as u64);
            }
            "--sample-per-dir" => o.per_dir = Some(num(a.next(), "--sample-per-dir") as usize),
            "--include-glob" => o.include.push(a.next().unwrap_or_else(|| die("--include-glob needs a pattern"))),
            "--exclude-glob" => o.exclude.push(a.next().unwrap_or_else(|| die("--exclude-glob needs a pattern"))),
            "--resume" => o.resume = true,
            "--all-decodes" => o.all_decodes = true,
            "--cli" => o.cli = Some(Some(a.next().unwrap_or_else(|| die("--cli needs a program")).into())),
            "--no-cli" => o.cli = Some(None),
            "--version" => {
                println!("wvcrosscheck {}", env!("CARGO_PKG_VERSION"));
                for (k, v) in environment().as_object().unwrap() {
                    println!("{k}: {}", v.as_str().unwrap_or(""));
                }
                std::process::exit(0);
            }
            "-h" | "--help" => {
                print!("{USAGE}");
                std::process::exit(0);
            }
            s if s.starts_with('-') => die(&format!("unknown option {s}\n{USAGE}")),
            _ => o.paths.push(x.into()),
        }
    }
    if o.tmp.as_os_str().is_empty() || o.report.as_os_str().is_empty() || o.summary.as_os_str().is_empty() || o.paths.is_empty() {
        die(&format!("--tmp, --report, --summary and at least one PATH are required\n{USAGE}"));
    }
    if !o.tmp.is_dir() {
        die(&format!("--tmp {}: not a directory", o.tmp.display()));
    }
    o
}

// ---------------------------------------------------------------- environment

/// The `wavpack` program to compare with: `--cli PATH` (must be 5.8.1), none with
/// `--no-cli`, else `wavpack` on the PATH when it is 5.8.1.
fn find_cli(opt: &Option<Option<PathBuf>>) -> Option<PathBuf> {
    let (p, required) = match opt {
        Some(None) => return None,
        Some(Some(p)) => (p.clone(), true),
        None => (PathBuf::from("wavpack"), false),
    };
    let v = std::process::Command::new(&p).arg("--version").output().ok().map(|o| String::from_utf8_lossy(&o.stdout).to_string());
    match v {
        Some(v) if v.lines().any(|l| l.trim() == "wavpack 5.8.1") => Some(p),
        _ if required => die(&format!("--cli {}: not the wavpack 5.8.1 program", p.display())),
        _ => None,
    }
}

fn cmd_out(cmd: &str, args: &[&str]) -> Option<String> {
    let o = std::process::Command::new(cmd).args(args).output().ok()?;
    o.status.success().then(|| String::from_utf8_lossy(&o.stdout).trim().to_string()).filter(|s| !s.is_empty())
}

fn cpu_model() -> String {
    if let Ok(s) = std::fs::read_to_string("/proc/cpuinfo") {
        for key in ["model name", "Hardware", "Model"] {
            if let Some(l) = s.lines().find(|l| l.starts_with(key)) {
                return l.split(':').nth(1).unwrap_or("").trim().to_string();
            }
        }
        if let Some(m) = cmd_out("lscpu", &[]).and_then(|s| s.lines().find(|l| l.starts_with("Model name")).map(|l| l.split(':').nth(1).unwrap_or("").trim().to_string())) {
            return m;
        }
    }
    cmd_out("sysctl", &["-n", "machdep.cpu.brand_string"]).unwrap_or_else(|| std::env::consts::ARCH.to_string())
}

fn os_name() -> String {
    let mut s = String::new();
    if let Ok(r) = std::fs::read_to_string("/etc/os-release") {
        if let Some(l) = r.lines().find(|l| l.starts_with("PRETTY_NAME=")) {
            s = l[12..].trim_matches('"').to_string();
        }
    }
    if s.is_empty() {
        if let (Some(n), Some(v)) = (cmd_out("sw_vers", &["-productName"]), cmd_out("sw_vers", &["-productVersion"])) {
            s = format!("{n} {v}");
        }
    }
    let k = cmd_out("uname", &["-sr"]).unwrap_or_default();
    format!("{s} ({k}, {})", std::env::consts::ARCH).trim().to_string()
}

fn simd() -> String {
    // the kernels in use per family (level, stereo / search / mono chain choices, with the
    // mono chain calibration timings), as wavpack-rs reports them
    let kern = wavpack_rs::kernel_report();
    #[allow(unused_mut)]
    let mut cpu: Vec<&str> = Vec::new();
    #[cfg(target_arch = "x86_64")]
    {
        for (f, n) in [
            (is_x86_feature_detected!("sse4.1"), "SSE4.1"),
            (is_x86_feature_detected!("avx2"), "AVX2"),
            (is_x86_feature_detected!("sha"), "SHA-NI"),
        ] {
            if f {
                cpu.push(n);
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        cpu.push("NEON");
        cpu.push(if std::arch::is_aarch64_feature_detected!("sha2") { "SHA2 extension" } else { "no SHA2 extension" });
    }
    if cpu.is_empty() {
        format!("wavpack-rs: {kern}")
    } else {
        format!("wavpack-rs: {kern}; CPU has {}", cpu.join(", "))
    }
}

fn environment() -> Value {
    json!({
        "wvcrosscheck": env!("CARGO_PKG_VERSION"),
        "cpu": cpu_model(),
        "cores": std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).to_string(),
        "simd": simd(),
        "os": os_name(),
        "rustc": env!("WVX_RUSTC"),
        "libwavpack": format!("{} ({})", ffi::library_version(), ffi::LIB_KIND),
        "libwavpack_x86_64_asm": ffi::asm_status().unwrap_or_else(|e| die(&format!("libwavpack: {e}"))),
        "host": "",
    })
}

// ---------------------------------------------------------------- file selection

/// Glob match on a path string: `*` and `?` stay within a path component, `**` crosses them.
fn glob(p: &[u8], s: &[u8]) -> bool {
    if p.is_empty() {
        return s.is_empty();
    }
    if p.starts_with(b"**") {
        let rest = p[2..].strip_prefix(b"/").unwrap_or(&p[2..]);
        return (0..=s.len()).any(|i| glob(rest, &s[i..]) || (i > 0 && glob(&p[2..], &s[i..])));
    }
    match p[0] {
        b'*' => (0..=s.len()).take_while(|&i| i == 0 || s[i - 1] != b'/').any(|i| glob(&p[1..], &s[i..])),
        b'?' => !s.is_empty() && s[0] != b'/' && glob(&p[1..], &s[1..]),
        c => !s.is_empty() && s[0] == c && glob(&p[1..], &s[1..]),
    }
}

fn glob_any(pats: &[String], path: &str) -> bool {
    pats.iter().any(|p| {
        let pb = p.as_bytes();
        // a pattern without '/' matches the file name; otherwise the whole path (or a suffix)
        if !p.contains('/') {
            glob(pb, path.rsplit('/').next().unwrap_or(path).as_bytes())
        } else {
            glob(pb, path.as_bytes()) || (!p.starts_with('/') && (0..path.len()).any(|i| path.as_bytes()[i] == b'/' && glob(pb, &path.as_bytes()[i + 1..])))
        }
    })
}

const AUDIO_EXT: &[&str] = &["wav", "bwf", "rf64", "w64", "dsf", "dff", "wave", "aif", "aiff", "aifc"];

struct Cand {
    path: PathBuf,
    size: u64,
    mtime_ns: i128,
    listed: bool,
    wv: bool,
}

#[derive(Default)]
struct WalkStats {
    symlinks: u64,
    unreadable: u64,
}

fn walk(root: &Path, out: &mut Vec<Cand>, st: &mut WalkStats) {
    let meta = match std::fs::symlink_metadata(root) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("wvcrosscheck: {}: {e}", root.display());
            st.unreadable += 1;
            return;
        }
    };
    if meta.file_type().is_symlink() {
        st.symlinks += 1;
        return;
    }
    if meta.is_dir() {
        let mut ents: Vec<PathBuf> = match std::fs::read_dir(root) {
            Ok(r) => r.filter_map(|e| e.ok().map(|e| e.path())).collect(),
            Err(e) => {
                eprintln!("wvcrosscheck: {}: {e}", root.display());
                st.unreadable += 1;
                return;
            }
        };
        ents.sort();
        for e in ents {
            walk(&e, out, st);
        }
        return;
    }
    if !meta.is_file() {
        return;
    }
    let ext = root.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
    use std::os::unix::fs::MetadataExt;
    let mtime_ns = meta.mtime() as i128 * 1_000_000_000 + meta.mtime_nsec() as i128;
    out.push(Cand { path: root.to_path_buf(), size: meta.len(), mtime_ns, listed: AUDIO_EXT.contains(&ext.as_str()), wv: ext == "wv" || ext == "wvc" });
}

// ---------------------------------------------------------------- signals

static STOP_REQUESTS: AtomicUsize = AtomicUsize::new(0);

extern "C" fn on_signal(_: libc::c_int) {
    if STOP_REQUESTS.fetch_add(1, Ordering::SeqCst) >= 1 {
        // second Ctrl-C: leave at once (temporary files are already unlinked)
        // SAFETY: _exit is async-signal-safe.
        unsafe { libc::_exit(130) };
    }
}

fn install_signals() {
    // SAFETY: installing a handler that only touches an atomic and calls _exit.
    unsafe {
        libc::signal(libc::SIGINT, on_signal as *const () as libc::sighandler_t);
        libc::signal(libc::SIGTERM, on_signal as *const () as libc::sighandler_t);
    }
}

// ---------------------------------------------------------------- main

fn fmt_dur(s: f64) -> String {
    if !s.is_finite() {
        return "?".into();
    }
    let s = s as u64;
    format!("{}h{:02}m{:02}s", s / 3600, s / 60 % 60, s % 60)
}

/// Peak resident memory of this process, in MB.
fn peak_rss_mb() -> f64 {
    // SAFETY: getrusage fills the zeroed struct.
    let ru = unsafe {
        let mut ru: libc::rusage = std::mem::zeroed();
        libc::getrusage(libc::RUSAGE_SELF, &mut ru);
        ru
    };
    // kilobytes on Linux, bytes on macOS
    let unit = if cfg!(target_os = "macos") { 1.0 } else { 1024.0 };
    ru.ru_maxrss as f64 * unit / 1e6
}

fn main() {
    io::release_large_allocations();
    let o = parse_args();
    let nice = if o.nice { io::be_nice() } else { String::new() };
    install_signals();
    let started = Instant::now();

    let mut env = environment();
    let host = cmd_out("uname", &["-n"]).unwrap_or_default();
    env["host"] = json!(host);
    env["modes"] = json!(o.modes.iter().map(|m| m.name.clone()).collect::<Vec<_>>().join(", "));
    env["threads"] = json!(o.threads.to_string());
    if !nice.is_empty() {
        env["priority"] = json!(nice);
    }
    eprintln!("wvcrosscheck {}: libwavpack {}, x86-64 asm: {}", env!("CARGO_PKG_VERSION"), env["libwavpack"].as_str().unwrap(), env["libwavpack_x86_64_asm"].as_str().unwrap());
    eprintln!("  {}", env["simd"].as_str().unwrap());
    let cli = find_cli(&o.cli);
    env["wavpack_cli"] = json!(match &cli {
        Some(p) => p.display().to_string(),
        None => "none (no comparison with the wavpack program)".to_string(),
    });
    eprintln!("  wavpack CLI: {}", env["wavpack_cli"].as_str().unwrap());

    // ---- files
    let mut cands = Vec::new();
    let mut ws = WalkStats::default();
    for p in &o.paths {
        walk(p, &mut cands, &mut ws);
    }
    let report_abs = std::fs::canonicalize(&o.report).ok();
    cands.retain(|c| {
        let s = c.path.to_string_lossy();
        (o.include.is_empty() || glob_any(&o.include, &s)) && !glob_any(&o.exclude, &s) && std::fs::canonicalize(&c.path).ok() != report_abs
    });
    // candidates: audio extensions, .wv (listed), or anything whose header is a container
    let mut sel: Vec<Cand> = Vec::new();
    let mut per_dir: HashMap<PathBuf, usize> = HashMap::new();
    let mut bytes = 0u64;
    for c in cands {
        if !c.listed && !c.wv {
            let ok = io::open_source(&c.path).map(|f| container::sniff(&container::head(&f)).is_some()).unwrap_or(false);
            if !ok {
                continue;
            }
        }
        if let Some(n) = o.per_dir {
            let k = per_dir.entry(c.path.parent().unwrap_or(Path::new("")).to_path_buf()).or_default();
            if *k >= n {
                continue;
            }
            *k += 1;
        }
        if o.max_files.is_some_and(|m| sel.len() >= m) || o.max_bytes.is_some_and(|m| bytes + c.size > m && !sel.is_empty()) {
            break;
        }
        bytes += c.size;
        sel.push(c);
    }

    // ---- resume
    let old = if o.resume { report::load_records(&o.report) } else { Vec::new() };
    let mut keep_keys: HashSet<(String, u64, String)> = HashSet::new();
    let current: HashMap<String, (u64, String)> = sel.iter().map(|c| (c.path.to_string_lossy().into_owned(), (c.size, c.mtime_ns.to_string()))).collect();
    let mut keep = Vec::new();
    for r in old {
        if let Some(k) = report::key(&r) {
            // a record is kept unless the file is selected again and has changed
            let changed = current.get(&k.0).is_some_and(|(s, m)| *s != k.1 || *m != k.2);
            if !changed && keep_keys.insert(k) {
                keep.push(r);
            }
        }
    }
    let todo: Vec<Cand> = sel.into_iter().filter(|c| !keep_keys.contains(&(c.path.to_string_lossy().into_owned(), c.size, c.mtime_ns.to_string()))).collect();
    let resumed = keep.len();

    // extra mode on N files spread over the list
    let extra = ModeSpec::parse("default-x4").unwrap();
    let n_audio = todo.iter().filter(|c| !c.wv).count();
    let mut audio_i = 0usize;
    let mut jobs: VecDeque<(Cand, Vec<ModeSpec>)> = VecDeque::new();
    for c in todo {
        let mut modes = o.modes.clone();
        if !c.wv {
            let k = o.extra_sample.min(n_audio);
            if k > 0 && (audio_i * k) / n_audio != ((audio_i + 1) * k) / n_audio && !modes.iter().any(|m| m.name == extra.name) {
                modes.push(extra.clone());
            }
            audio_i += 1;
        }
        jobs.push_back((c, modes));
    }
    let total_files = jobs.len();
    let total_bytes: u64 = jobs.iter().map(|j| j.0.size).sum();
    eprintln!(
        "  {} files to check ({:.2} GB){}{}",
        total_files,
        total_bytes as f64 / 1e9,
        if resumed > 0 { format!(", {resumed} already in the report") } else { String::new() },
        if ws.symlinks > 0 { format!(", {} symlinks not followed", ws.symlinks) } else { String::new() }
    );

    let mut rep = report::ReportFile::create(&o.report, &env, &keep).unwrap_or_else(|e| die(&format!("{}: {e}", o.report.display())));
    let mut all = keep;

    // ---- workers
    let ctx = Arc::new(Ctx {
        tmp: o.tmp.clone(),
        all_decodes: o.all_decodes,
        cli: cli.clone(),
        log2_portable: !ffi::lib_has_asm_log2buffer().unwrap_or_else(|e| die(&format!("libwavpack: {e}"))),
        stop: AtomicBool::new(false),
        reserved: AtomicU64::new(0),
        work_done: AtomicU64::new(0),
    });
    let queue = Arc::new(Mutex::new(jobs));
    let (tx, rx) = mpsc::channel::<(Option<Value>, u64)>();
    let mut handles = Vec::new();
    for _ in 0..o.threads.min(total_files.max(1)) {
        let (ctx, queue, tx) = (ctx.clone(), queue.clone(), tx.clone());
        handles.push(std::thread::spawn(move || loop {
            let job = queue.lock().unwrap().pop_front();
            let Some((c, modes)) = job else { break };
            if ctx.stop.load(Ordering::Relaxed) {
                break;
            }
            let rec = if c.wv {
                let mut m = check::base_record(&c.path, c.size, c.mtime_ns);
                m.insert("status".into(), json!("skipped-wv"));
                ctx.work_done.fetch_add(c.size, Ordering::Relaxed);
                Some(Value::Object(m))
            } else {
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| check::check_file(&ctx, &c.path, c.size, c.mtime_ns, &modes, c.listed)));
                match r {
                    Ok(Outcome::Record(v)) => Some(v),
                    Ok(Outcome::Ignore) => None,
                    Ok(Outcome::Interrupted) => break,
                    Err(p) => {
                        let msg = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default();
                        let mut m = check::base_record(&c.path, c.size, c.mtime_ns);
                        m.insert("status".into(), json!("error"));
                        m.insert("error".into(), json!(format!("panic: {msg}")));
                        Some(Value::Object(m))
                    }
                }
            };
            if tx.send((rec, c.size)).is_err() {
                break;
            }
        }));
    }
    drop(tx);

    // ---- collect, report, progress
    let (mut done, mut done_bytes, mut fatal, mut last_sync) = (0usize, 0u64, 0usize, Instant::now());
    let mut last_progress = Instant::now();
    let note = |done: usize| {
        format!(
            "Run on {}: {} of {} files checked in this run{} in {}, peak memory (RSS) {:.0} MB.",
            host,
            done,
            total_files,
            if resumed > 0 { format!(", {resumed} records kept from earlier runs") } else { String::new() },
            fmt_dur(started.elapsed().as_secs_f64()),
            peak_rss_mb()
        )
    };
    loop {
        if STOP_REQUESTS.load(Ordering::SeqCst) > 0 && !ctx.stop.load(Ordering::Relaxed) {
            ctx.stop.store(true, Ordering::Relaxed);
            eprintln!("\nwvcrosscheck: stopping (files in progress are abandoned and not recorded; use --resume to continue; Ctrl-C again to quit at once)");
        }
        match rx.recv_timeout(Duration::from_millis(500)) {
            Ok((rec, size)) => {
                done += 1;
                done_bytes += size;
                if let Some(r) = rec {
                    if r["status"] == "fatal" {
                        fatal += 1;
                        eprintln!("\nFATAL: {}", r["path"].as_str().unwrap_or("?"));
                    }
                    if let Err(e) = rep.append(&r) {
                        die(&format!("writing the report: {e}"));
                    }
                    all.push(r);
                }
                if last_sync.elapsed() > Duration::from_secs(30) {
                    rep.sync();
                    let _ = std::fs::write(&o.summary, report::summary(&env, &all, &note(done)));
                    last_sync = Instant::now();
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
        if last_progress.elapsed() > Duration::from_secs(5) {
            last_progress = Instant::now();
            let work = ctx.work_done.load(Ordering::Relaxed).min(total_bytes);
            let el = started.elapsed().as_secs_f64();
            let eta = if work > 0 { el / work as f64 * (total_bytes - work) as f64 } else { f64::NAN };
            eprint!(
                "\r[{}] {done}/{total_files} files, {:.2}/{:.2} GB, FATAL {fatal}, ETA {}   ",
                fmt_dur(el),
                done_bytes as f64 / 1e9,
                total_bytes as f64 / 1e9,
                fmt_dur(eta)
            );
        }
    }
    for h in handles {
        let _ = h.join();
    }
    rep.sync();
    let s = report::summary(&env, &all, &note(done));
    std::fs::write(&o.summary, &s).unwrap_or_else(|e| die(&format!("{}: {e}", o.summary.display())));
    let total_fatal = all.iter().filter(|r| r["status"] == "fatal").count();
    eprintln!(
        "\nwvcrosscheck: {done} files in {}, FATAL {total_fatal}, peak RSS {:.0} MB (report {}, summary {})",
        fmt_dur(started.elapsed().as_secs_f64()),
        peak_rss_mb(),
        o.report.display(),
        o.summary.display()
    );
    std::process::exit(if total_fatal > 0 {
        1
    } else if ctx.stop.load(Ordering::Relaxed) {
        130
    } else {
        0
    });
}
