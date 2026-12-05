#!/bin/sh
# Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic)
# SPDX-License-Identifier: BSD-3-Clause
#
# Build libwavpack 5.8.1 from the release tarball, the way upstream builds it by default
# (autotools; on x86-64 the assembly files pack_x64.S / unpack_x64.S are included unless
# --disable-asm is given), as a static library plus the command-line programs, into PREFIX.
#
#   ci/build-libwavpack.sh PREFIX [SRC_PARENT_DIR]
#
# Afterwards PREFIX/lib/libwavpack.a, PREFIX/bin/{wavpack,wvunpack} exist and the unpacked
# source tree is SRC_PARENT_DIR/wavpack-5.8.1 (for WAVPACK_SRC). On x86-64 the script
# fails unless the library really contains the x86-64 assembly (checked with nm).
set -eu

VERSION=5.8.1
URL="https://github.com/dbry/WavPack/releases/download/${VERSION}/wavpack-${VERSION}.tar.xz"
SHA256=7322775498602c8850afcfc1ae38f99df4cbcd51386e873d6b0f8047e55c0c26

PREFIX=$1
WORK=${2:-$(pwd)/wavpack-src}
mkdir -p "$WORK" "$PREFIX"
PREFIX=$(cd "$PREFIX" && pwd)
cd "$WORK"

if [ ! -f "wavpack-${VERSION}.tar.xz" ]; then
    curl -fsSL -o "wavpack-${VERSION}.tar.xz" "$URL"
fi
if command -v sha256sum >/dev/null 2>&1; then
    got=$(sha256sum "wavpack-${VERSION}.tar.xz" | cut -d' ' -f1)
else
    got=$(shasum -a 256 "wavpack-${VERSION}.tar.xz" | cut -d' ' -f1)
fi
if [ "$got" != "$SHA256" ]; then
    echo "checksum mismatch for wavpack-${VERSION}.tar.xz: $got" >&2
    exit 1
fi
rm -rf "wavpack-${VERSION}"
tar xf "wavpack-${VERSION}.tar.xz"
cd "wavpack-${VERSION}"

# Static library only (so that programs linking it need nothing installed), CLI programs
# included. Assembly: configure's default (on for x86-64).
./configure --prefix="$PREFIX" --disable-shared --enable-static >configure.log 2>&1 || { cat configure.log; exit 1; }
make -j"$( (nproc || sysctl -n hw.ncpu) 2>/dev/null || echo 2)" >make.log 2>&1 || { tail -50 make.log; exit 1; }
make install >install.log 2>&1

echo "libwavpack $("$PREFIX/bin/wavpack" --version | sed -n 2p) installed in $PREFIX"

# Prove that the x86-64 assembly is in the library: its global functions (log2buffer_x64,
# pack_decorr_stereo_pass_cont_x64, unpack_decorr_stereo_pass_cont_x64, ...) must be
# defined in libwavpack.a.
case "$(uname -m)" in
x86_64 | amd64)
    n=$(nm "$PREFIX/lib/libwavpack.a" 2>/dev/null | grep -cE ' T _?(log2buffer|pack_decorr|unpack_decorr)[a-z_]*_x64$' || true)
    if [ "$n" -lt 5 ]; then
        echo "libwavpack.a has no x86-64 assembly functions (found $n)" >&2
        exit 1
    fi
    echo "x86-64 assembly present: $n *_x64 functions defined in libwavpack.a"
    ;;
*)
    echo "$(uname -m): portable C build (upstream has no assembly for this CPU)"
    ;;
esac
