// Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic).
// SPDX-License-Identifier: BSD-3-Clause

// Links libwavpack (C) for differential testing only.
//
// * default: the system library (`-lwavpack`);
// * `WAVPACK_STATIC_LIB_DIR=/prefix/lib`: the static `libwavpack.a` in that directory (as
//   built by upstream's CMake with -DBUILD_SHARED_LIBS=OFF), so that the test executables
//   run on machines without libwavpack (the prebuilt test bundles of the release workflow).
fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=WAVPACK_STATIC_LIB_DIR");
    match std::env::var("WAVPACK_STATIC_LIB_DIR") {
        Ok(dir) if !dir.is_empty() => {
            println!("cargo:rustc-link-search=native={dir}");
            println!("cargo:rustc-link-lib=static=wavpack");
            if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
                println!("cargo:rustc-link-lib=pthread");
                println!("cargo:rustc-link-lib=m");
            }
        }
        _ => println!("cargo:rustc-link-lib=wavpack"),
    }
}
