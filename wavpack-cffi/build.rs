// Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic)
// SPDX-License-Identifier: BSD-3-Clause

//! Links libwavpack (C), the reference wavpack-rs is compared against.
//!
//! * `WAVPACK_SRC=/path/to/wavpack-5.8.1` (an unpacked release tarball or git checkout):
//!   the library is compiled from that source tree with the system C compiler (`$CC`, else
//!   `cc`) and linked statically. The file list and defines are those of upstream's default
//!   CMake build (`ENABLE_DSD`, `ENABLE_THREADS`, and on x86-64 the assembly files
//!   `pack_x64.S` / `unpack_x64.S` with `OPT_ASM_X64`); on other CPUs the portable C code.
//!   `WAVPACK_NO_ASM=1` leaves the x86-64 assembly out (for testing only: byte identity is
//!   defined against the assembly build).
//! * else `WAVPACK_STATIC_LIB_DIR=/prefix/lib`: the static `libwavpack.a` in that directory
//!   (as built by `ci/build-libwavpack.sh`); whether it has the x86-64 assembly is read from
//!   its symbol table (`log2buffer_x64`);
//! * otherwise: the installed library, found with `pkg-config` (Homebrew's prefix is tried
//!   too), linked dynamically.
//!
//! The build kind and the assembly flag are passed to the crate as `WVX_LIB_KIND` and
//! `WVX_LIB_ASM` (see `LIB_KIND` / `LIB_ASM`).

use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

/// libwavpack's library sources, as in upstream's CMakeLists.txt (legacy WavPack 3 decoding
/// is off by default there, DSD is on).
const SOURCES: &[&str] = &[
    "common_utils.c",
    "decorr_utils.c",
    "entropy_utils.c",
    "extra1.c",
    "extra2.c",
    "open_filename.c",
    "open_legacy.c",
    "open_raw.c",
    "open_utils.c",
    "pack.c",
    "pack_dns.c",
    "pack_floats.c",
    "pack_utils.c",
    "read_words.c",
    "tags.c",
    "tag_utils.c",
    "unpack.c",
    "unpack_floats.c",
    "unpack_seek.c",
    "unpack_utils.c",
    "write_words.c",
    "pack_dsd.c",
    "unpack_dsd.c",
];
const ASM_X64: &[&str] = &["pack_x64.S", "unpack_x64.S"];

fn run(cmd: &mut Command) {
    let st = cmd.status().unwrap_or_else(|e| panic!("cannot run {cmd:?}: {e}"));
    assert!(st.success(), "{cmd:?} failed with {st}");
}

fn build_static(src: &Path) {
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    let os = env::var("CARGO_CFG_TARGET_OS").unwrap();
    let no_asm = env::var("WAVPACK_NO_ASM").map(|v| v == "1").unwrap_or(false);
    let asm = arch == "x86_64" && os != "windows" && !no_asm;
    let cc = env::var("CC").unwrap_or_else(|_| "cc".into());
    let srcdir = src.join("src");
    assert!(srcdir.join("pack_utils.c").exists(), "WAVPACK_SRC={} is not a libwavpack source tree (no src/pack_utils.c)", src.display());

    let mut defs = vec!["-DENABLE_DSD", "-DENABLE_THREADS", "-DHAVE___BUILTIN_CLZ", "-DHAVE_FSEEKO", "-D_FILE_OFFSET_BITS=64", "-DNDEBUG"];
    if asm {
        defs.push("-DOPT_ASM_X64");
    }
    let mut files: Vec<&str> = SOURCES.to_vec();
    if asm {
        files.extend_from_slice(ASM_X64);
    }
    let mut objs = Vec::new();
    for f in &files {
        let obj = out.join(format!("{f}.o"));
        let mut c = Command::new(&cc);
        c.args(["-c", "-O3", "-fPIC", "-fno-strict-aliasing"]).args(&defs);
        c.arg("-I").arg(src.join("include")).arg("-I").arg(&srcdir);
        c.arg(srcdir.join(f)).arg("-o").arg(&obj);
        run(&mut c);
        objs.push(obj);
        println!("cargo:rerun-if-changed={}", srcdir.join(f).display());
    }
    let lib = out.join("libwavpack_static.a");
    let _ = std::fs::remove_file(&lib);
    let mut ar = Command::new(env::var("AR").unwrap_or_else(|_| "ar".into()));
    ar.arg("crs").arg(&lib).args(&objs);
    run(&mut ar);
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=wavpack_static");
    if os == "linux" {
        println!("cargo:rustc-link-lib=pthread");
        println!("cargo:rustc-link-lib=m");
    }
    let version = std::fs::read_to_string(srcdir.join("wavpack_version.h"))
        .ok()
        .and_then(|h| h.lines().find(|l| l.contains("LIBWAVPACK_VERSION_STRING")).map(|l| l.split('"').nth(1).unwrap_or("?").to_string()))
        .unwrap_or_else(|| "?".into());
    println!("cargo:rustc-env=WVX_LIB_KIND=static, built from source ({version})");
    println!("cargo:rustc-env=WVX_LIB_ASM={}", if asm { "yes" } else { "no" });
}

fn link_static_dir(dir: &str) {
    let os = env::var("CARGO_CFG_TARGET_OS").unwrap();
    println!("cargo:rustc-link-search=native={dir}");
    println!("cargo:rustc-link-lib=static=wavpack");
    if os == "linux" {
        println!("cargo:rustc-link-lib=pthread");
        println!("cargo:rustc-link-lib=m");
    }
    let lib = Path::new(dir).join("libwavpack.a");
    println!("cargo:rerun-if-changed={}", lib.display());
    let asm = match std::fs::read(&lib) {
        Ok(bytes) if bytes.windows(14).any(|w| w == b"log2buffer_x64") => "yes",
        Ok(_) => "no",
        Err(_) => "unknown",
    };
    println!("cargo:rustc-env=WVX_LIB_KIND=static, {}", lib.display());
    println!("cargo:rustc-env=WVX_LIB_ASM={asm}");
}

fn link_system() {
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    let mut found = false;
    if let Ok(o) = Command::new("pkg-config").args(["--libs", "wavpack"]).output() {
        if o.status.success() {
            for tok in String::from_utf8_lossy(&o.stdout).split_whitespace() {
                if let Some(p) = tok.strip_prefix("-L") {
                    println!("cargo:rustc-link-search=native={p}");
                } else if let Some(l) = tok.strip_prefix("-l") {
                    println!("cargo:rustc-link-lib={l}");
                    found = found || l == "wavpack";
                }
            }
        }
    }
    if !found {
        // Homebrew (Apple Silicon and Intel prefixes) and the usual places
        for p in ["/opt/homebrew/lib", "/usr/local/lib"] {
            if Path::new(p).exists() {
                println!("cargo:rustc-link-search=native={p}");
            }
        }
        println!("cargo:rustc-link-lib=wavpack");
    }
    println!("cargo:rustc-env=WVX_LIB_KIND=system library (dynamic)");
    // An installed library does not say whether it was built with the assembly; the
    // program reports what it can find out at run time.
    println!("cargo:rustc-env=WVX_LIB_ASM={}", if arch == "x86_64" { "unknown" } else { "no" });
}

fn main() {
    println!("cargo:rerun-if-env-changed=WAVPACK_SRC");
    println!("cargo:rerun-if-env-changed=WAVPACK_STATIC_LIB_DIR");
    println!("cargo:rerun-if-env-changed=WAVPACK_NO_ASM");
    println!("cargo:rerun-if-env-changed=CC");
    println!("cargo:rerun-if-changed=build.rs");
    match (env::var("WAVPACK_SRC"), env::var("WAVPACK_STATIC_LIB_DIR")) {
        (Ok(s), _) if !s.is_empty() => build_static(Path::new(&s)),
        (_, Ok(d)) if !d.is_empty() => link_static_dir(&d),
        _ => link_system(),
    }
}
