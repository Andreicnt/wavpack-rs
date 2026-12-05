#!/bin/sh
# Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic)
# SPDX-License-Identifier: BSD-3-Clause
#
# Runs the prebuilt wavpack-rs / wavpack-oracle test executables of this bundle, each one
# twice: with the SIMD kernels and with WAVPACK_RS_NO_SIMD=1 (scalar code paths). Needs
# nothing installed: libwavpack 5.8.1 is linked statically into the oracle tests, and the
# bin/ directory holds the wavpack / wvunpack programs for the command-line interop test.
#
#   ./run-tests.sh            # all tests
#   ./run-tests.sh golden     # only executables whose name contains "golden"
#
# Logs go to ./logs/. Exit status 0 only if every run passed.
set -u

here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
PATH="$here/bin:$PATH"
export PATH
WAVPACK_TEST_TMPDIR="${TMPDIR:-/tmp}/wavpack-rs-tests-$$"
export WAVPACK_TEST_TMPDIR
mkdir -p logs "$WAVPACK_TEST_TMPDIR"

echo "wavpack-rs test bundle: $(cat BUILD-INFO 2>/dev/null | head -1)"
echo "host: $(uname -srm)"
if command -v wavpack >/dev/null 2>&1; then
    echo "wavpack CLI: $(command -v wavpack) ($(wavpack --version 2>/dev/null | head -1))"
else
    echo "wavpack CLI: not found (the CLI interop test will be skipped)"
fi
echo

pass=0
fail=0
failed=""
for t in tests/*; do
    [ -x "$t" ] || continue
    name=$(basename "$t")
    case "$name" in *"${1:-}"*) ;; *) continue ;; esac
    for simd in simd scalar; do
        log="logs/$name.$simd.log"
        start=$(date +%s)
        if [ "$simd" = scalar ]; then
            WAVPACK_RS_NO_SIMD=1 "$t" --nocapture >"$log" 2>&1
        else
            env -u WAVPACK_RS_NO_SIMD "$t" --nocapture >"$log" 2>&1
        fi
        rc=$?
        secs=$(($(date +%s) - start))
        summary=$(grep -E '^test result:' "$log" | tail -1)
        if [ $rc -eq 0 ]; then
            pass=$((pass + 1))
            printf 'PASS  %-40s %-6s %4ss  %s\n' "$name" "$simd" "$secs" "$summary"
        else
            fail=$((fail + 1))
            failed="$failed $name($simd)"
            printf 'FAIL  %-40s %-6s %4ss  %s (see %s)\n' "$name" "$simd" "$secs" "$summary" "$log"
        fi
        grep -h '^SKIPPED' "$log" | sort -u | sed 's/^/      /'
    done
done
rm -rf "$WAVPACK_TEST_TMPDIR"

echo
echo "summary: $pass passed, $fail failed"
if [ $fail -ne 0 ]; then
    echo "failed:$failed"
    exit 1
fi
