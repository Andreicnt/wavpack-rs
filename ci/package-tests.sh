#!/bin/sh
# Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic)
# SPDX-License-Identifier: BSD-3-Clause
#
# Build the wavpack-rs and wavpack-oracle test executables and package them as a
# self-contained bundle for machines without a Rust toolchain or libwavpack:
#
#   ci/package-tests.sh TARGET_NAME WAVPACK_PREFIX OUT_DIR
#
# WAVPACK_PREFIX is where ci/build-libwavpack.sh installed libwavpack (static) and the
# wavpack / wvunpack programs. Produces OUT_DIR/wavpack-rs-tests-TARGET_NAME.tar.gz with
#   tests/       every test executable of `cargo test --release --no-run` (oracle tests
#                with libwavpack 5.8.1 linked statically)
#   bin/         wavpack, wvunpack (5.8.1, libwavpack linked statically)
#   run-tests.sh runs every executable with and without WAVPACK_RS_NO_SIMD=1
#   BUILD-INFO   versions, commit, how it was built
# The tests read no files at run time (all test data is generated or embedded), so
# nothing else is needed. Doctests are not included (they need rustdoc).
set -eu

TARGET=$1
PREFIX=$(cd "$2" && pwd)
OUT=$3
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
NAME="wavpack-rs-tests-$TARGET"
STAGE="$OUT/$NAME"
rm -rf "$STAGE"
mkdir -p "$STAGE/tests" "$STAGE/bin"

export WAVPACK_STATIC_LIB_DIR="$PREFIX/lib"
cargo test --release -p wavpack-rs -p wavpack-oracle --no-run --message-format=json >"$OUT/cargo-tests.json"

# executables of test targets: "<crate>-<target>" (unit tests: "<crate>-unit")
python3 -I - "$OUT/cargo-tests.json" "$STAGE/tests" <<'EOF'
import json, shutil, sys, os
seen = set()
for line in open(sys.argv[1]):
    try:
        m = json.loads(line)
    except ValueError:
        continue
    if m.get("reason") != "compiler-artifact" or not m.get("executable") or not m["profile"]["test"]:
        continue
    # package ids look like "path+file:///.../wavpack-oracle#0.1.0" or "...#name@0.1.0"
    base, _, frag = m["package_id"].partition("#")
    pkg = frag.split("@")[0] if "@" in frag else base.rstrip("/").rsplit("/", 1)[-1]
    kind = m["target"]["kind"][0]
    tname = m["target"]["name"].replace("_", "-")
    name = f"{pkg}-unit" if kind == "lib" else f"{pkg}-{kind}-{tname}" if kind == "bin" else f"{pkg}-{tname}"
    if name in seen:
        continue
    seen.add(name)
    dst = os.path.join(sys.argv[2], name)
    shutil.copy2(m["executable"], dst)
    print("  ", name)
EOF

cp "$PREFIX/bin/wavpack" "$PREFIX/bin/wvunpack" "$STAGE/bin/"
cp "$(dirname "$0")/run-tests.sh" "$STAGE/"
chmod +x "$STAGE/run-tests.sh" "$STAGE"/tests/* "$STAGE"/bin/*
{
    echo "wavpack-rs tests for $TARGET, commit ${GITHUB_SHA:-$(git rev-parse --short HEAD 2>/dev/null || echo unknown)}"
    echo "built $(date -u +%Y-%m-%dT%H:%M:%SZ) on $(uname -srm)"
    rustc -V
    echo "libwavpack $("$PREFIX/bin/wavpack" --version | sed -n 2p), static, built from the release tarball with upstream's defaults"
} >"$STAGE/BUILD-INFO"

# nothing in the bundle may need libwavpack at run time
for f in "$STAGE"/tests/* "$STAGE"/bin/*; do
    if (ldd "$f" 2>/dev/null || otool -L "$f" 2>/dev/null | tail -n +2) | grep -qi libwavpack; then
        echo "$f links a shared libwavpack" >&2
        exit 1
    fi
done

tar -C "$OUT" -czf "$OUT/$NAME.tar.gz" "$NAME"
rm -rf "$STAGE" "$OUT/cargo-tests.json"
echo "$OUT/$NAME.tar.gz"
