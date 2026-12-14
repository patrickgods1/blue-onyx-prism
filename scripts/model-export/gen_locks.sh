#!/bin/sh
# Regenerate the hashed package locks of the on-demand model export environment from
# scripts/requirements-model-export.txt. The service embeds the locks (src/resources/export/)
# and installs them with `uv pip install --require-hashes --no-deps --only-binary :all:`, so every
# wheel is checked against these hashes.
#
#   scripts/model-export/gen_locks.sh <path to uv> [exclude-newer timestamp]
#
# Use the pinned uv (catalog `tool:uv`, src/resources/catalog/). The timestamp freezes the
# transitive dependencies; keep it at least two weeks in the past and update the pins in
# requirements-model-export.txt in the same commit. EXCLUDE_NEWER_PACKAGES gives single packages a
# later cutoff (`uv --exclude-newer-package`): a pin bumped past the timestamp resolves while every
# other package stays where the timestamp left it. Drop an entry once the timestamp passes its date;
# EXCLUDE_NEWER_PACKAGES="" in the environment resolves with the timestamp alone.
#
# - locks/macos-arm64.txt: macOS arm64 (macOS 14+, the oldest PyTorch 2.14 supports), from PyPI.
# - locks/torch-cpu-index.txt: Linux x86_64 / aarch64 and Windows x86_64, with torch/torchvision
#   CPU builds from the PyTorch CPU index (`--torch-backend cpu`); the three resolutions must be
#   identical (checked below). macOS x86_64 has no PyTorch 2.14 wheels and is not supported.
set -eu
UV="$1"
EXCLUDE_NEWER="${2:-2026-11-02T00:00:00Z}"
# The pins bumped in #187 (released by 2026-11-21) and filelock 4.3.1 (OSV advisories fixed in 4.3.0;
# 4.3.2 is from 2026-11-27).
EXCLUDE_NEWER_PACKAGES="${EXCLUDE_NEWER_PACKAGES-ultralytics=2026-11-24T00:00:00Z onnxslim=2026-11-24T00:00:00Z
  onnxruntime=2026-11-24T00:00:00Z transformers=2026-11-24T00:00:00Z pyyaml=2026-11-24T00:00:00Z
  filelock=2026-11-24T00:00:00Z}"
DIR="$(cd "$(dirname "$0")" && pwd)"
IN="$DIR/../requirements-model-export.txt"
OUT="$DIR/locks"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$OUT"

compile() { # <python-platform> <output> [extra args]
  # Resolved into a new file, then copied: uv prefers the versions already in an existing output
  # file, so writing over the old lock would keep its versions and a new cutoff would change nothing.
  t="$1"; o="$2"; shift 2
  for p in $EXCLUDE_NEWER_PACKAGES; do set -- "$@" --exclude-newer-package "$p"; done
  f="$TMP/fresh-$(basename "$o")"
  MACOSX_DEPLOYMENT_TARGET=14.0 UV_NO_CONFIG=1 UV_CACHE_DIR="$TMP/cache" "$UV" pip compile "$IN" \
    --python-version 3.11 --python-platform "$t" --generate-hashes --only-binary :all: \
    --exclude-newer "$EXCLUDE_NEWER" --no-header --no-annotate -q -o "$f" "$@"
  cp "$f" "$o"
}

compile aarch64-apple-darwin "$OUT/macos-arm64.txt"
for t in x86_64-unknown-linux-gnu aarch64-unknown-linux-gnu x86_64-pc-windows-msvc; do
  compile "$t" "$TMP/$t.txt" --torch-backend cpu
done
cmp "$TMP/x86_64-unknown-linux-gnu.txt" "$TMP/aarch64-unknown-linux-gnu.txt"
cmp "$TMP/x86_64-unknown-linux-gnu.txt" "$TMP/x86_64-pc-windows-msvc.txt"
cp "$TMP/x86_64-unknown-linux-gnu.txt" "$OUT/torch-cpu-index.txt"
for f in "$OUT"/*.txt; do echo "$f: $(grep -c '==' "$f") packages"; done
