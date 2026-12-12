#!/bin/sh
# Copyright (c) 2026 Andrei Constantinescu and Claude (Anthropic)
# SPDX-License-Identifier: BSD-3-Clause
#
# The notes of a GitHub release: the version's section of wavpack-rs/CHANGELOG.md, what the
# release's files are, and their SHA-256 sums.
#
#   ci/release-notes.sh TAG [SHA256SUMS]      (TAG: v1.0.1)
set -eu
TAG=$1
SUMS=${2:-}
VERSION=${TAG#v}
CHANGELOG=$(dirname "$0")/../wavpack-rs/CHANGELOG.md

section=$(awk -v v="$VERSION" '
    /^## \[/ { if (found) exit; if (index($0, "## [" v "]") == 1) { found = 1; next } }
    found { print }
' "$CHANGELOG")
if [ -z "$section" ]; then
    echo "no section for $VERSION in $CHANGELOG" >&2
    exit 1
fi

printf '%s\n' "$section" | sed -e '/./,$!d'
cat <<'TXT'

### Downloads

* `wvcrosscheck-<tag>-<target>.tar.gz`: wvcrosscheck and wvbench, libwavpack 5.8.1 linked
  statically.
* `wavpack-rs-tests-<target>.tar.gz`: every test executable of wavpack-rs and
  wavpack-oracle with static `wavpack` / `wvunpack` and `run-tests.sh`, for a machine with
  no Rust, no libwavpack and no network.

Targets: linux-x86_64, linux-aarch64, macos-arm64.
TXT
printf '\nThe crates are used from this repository by tag:\n`git = "https://github.com/Andreicnt/wavpack-rs", tag = "%s"`.\n' "$TAG"
if [ -n "$SUMS" ] && [ -f "$SUMS" ]; then
    printf '\n### SHA-256\n\n```\n'
    cat "$SUMS"
    printf '```\n'
fi
