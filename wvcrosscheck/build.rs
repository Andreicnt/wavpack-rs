// Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic)
// SPDX-License-Identifier: BSD-3-Clause

//! Passes the compiler version to the program (`WVX_RUSTC`, for the report). libwavpack is
//! linked by the wavpack-cffi crate.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".into());
    let v = std::process::Command::new(rustc).arg("-V").output().ok().map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string()).unwrap_or_default();
    println!("cargo:rustc-env=WVX_RUSTC={v}");
}
