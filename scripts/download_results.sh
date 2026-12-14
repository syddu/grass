#!/usr/bin/env bash
# Download the raw per-run results of every experiment (a GitHub Release asset, ~350 MB) and unpack
# them into output/data-analysis/results/. Safe to run again: it skips the download if the file is there.
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TAG="${GRASS_RESULTS_TAG:-results-2026-12-13}"
URL="https://github.com/syddu/grass/releases/download/$TAG/grass-raw-results.tar.gz"
SHA256="e5cacb67ae2ec66ec13c005d518575d52e2cf598ce2b7b3bba542a78cf8fbce9"
f="$repo/.cache/grass-raw-results.tar.gz"
mkdir -p "$repo/.cache"
if [ ! -f "$f" ]; then
  echo "Downloading $URL"
  curl -fL --retry 3 -o "$f.part" "$URL" && mv "$f.part" "$f"
fi
if command -v sha256sum >/dev/null; then got=$(sha256sum "$f" | cut -d' ' -f1); else got=$(shasum -a 256 "$f" | cut -d' ' -f1); fi
[ "$got" = "$SHA256" ] || { echo "checksum mismatch for $f (got $got); delete it and try again" >&2; exit 1; }
tar -xzf "$f" -C "$repo/output/data-analysis"
echo "Raw results unpacked into output/data-analysis/results/"
