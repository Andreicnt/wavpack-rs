// Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic).
// SPDX-License-Identifier: BSD-3-Clause

// Links libwavpack (C) for differential testing only.
//
// * default: the system library (`-lwavpack`);
// * `WAVPACK_STATIC_LIB_DIR=/prefix/lib`: the static `libwavpack.a` in that directory (as
//   built by upstream's CMake with -DBUILD_SHARED_LIBS=OFF), so that the test executables
//   run on machines without libwavpack (the prebuilt test bundles of the release workflow).
//
// The build kind is passed to the crate as `WAVPACK_ORACLE_LIB_ASM`: "yes" if the static
// library defines libwavpack's x86-64 assembly `log2buffer_x64` (the symbol name is in the
// archive's symbol table), "no" if it does not, "unknown" for the system library. The
// oracle also determines the build kind at run time (`wavpack_oracle::lib_build()`) and
// checks that both agree.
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
            let lib = std::path::Path::new(&dir).join("libwavpack.a");
            println!("cargo:rerun-if-changed={}", lib.display());
            let asm = match std::fs::read(&lib) {
                Ok(bytes) => {
                    if bytes.windows(14).any(|w| w == b"log2buffer_x64") {
                        "yes"
                    } else {
                        "no"
                    }
                }
                Err(_) => "unknown",
            };
            println!("cargo:rustc-env=WAVPACK_ORACLE_LIB_ASM={asm}");
        }
        _ => {
            println!("cargo:rustc-link-lib=wavpack");
            println!("cargo:rustc-env=WAVPACK_ORACLE_LIB_ASM=unknown");
        }
    }
}
