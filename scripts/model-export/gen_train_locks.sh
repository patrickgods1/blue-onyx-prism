#!/bin/sh
# Regenerate the hashed package locks of the on-demand training environment from
# scripts/requirements-model-train.txt. The service embeds the locks (src/resources/export/train.rs)
# and installs them with `uv pip install --require-hashes --no-deps --only-binary :all:` (plus
# `--torch-backend cu126|cu130` for the CUDA ones), so every wheel is checked against these hashes.
#
#   scripts/model-export/gen_train_locks.sh <path to uv> [exclude-newer timestamp]
#
# Use the pinned uv (catalog `tool:uv`, src/resources/catalog/). The timestamp freezes the
# transitive dependencies; keep it at least two weeks in the past and update the pins in
# requirements-model-train.txt in the same commit. EXCLUDE_NEWER_PACKAGES gives single packages a
# later cutoff (`uv --exclude-newer-package`): a pin bumped past the timestamp resolves while every
# other package stays where the timestamp left it. Drop an entry once the timestamp passes its date;
# EXCLUDE_NEWER_PACKAGES="" in the environment resolves with the timestamp alone.
#
# All five are resolved on any machine (uv cross-platform resolution, `--python-platform`); the
# CUDA ones were generated on macOS arm64 this way.
#
# - locks/train-macos-arm64.txt: macOS 14+ arm64, PyTorch from PyPI (MPS).
# - locks/train-cu126-{windows,linux}-x86_64.txt: PyTorch CUDA 12.6 builds (compute capability
#   5.0 to 9.0 kernels; the service offers 6.1+), any driver with CUDA 12.
# - locks/train-cu130-{windows,linux}-x86_64.txt: PyTorch CUDA 13.0 builds (7.5 to 12.0), for
#   Blackwell (10.0, 12.0), which the 12.6 builds have no kernels for; needs a CUDA 13 driver.
#
# Before resolving, the pins are checked against each other's declared requirements
# (`scripts/ci/check_deps.py conflicts`, reads PyPI): rfdetr's `train` extra is listed here by hand
# (without roboflow), so uv never sees its ranges (torchmetrics, hotcoco, vernier, ...).
set -eu
UV="$1"
EXCLUDE_NEWER="${2:-2026-11-02T00:00:00Z}"
# The pins bumped in #187 (released by 2026-11-21; hotcoco 1.2.1 and vernier 0.6.0 because rfdetr
# 1.12.1's `train` extra needs them) and filelock 4.3.1 (OSV advisories fixed in 4.3.0; 4.3.2 is
# from 2026-11-27).
EXCLUDE_NEWER_PACKAGES="${EXCLUDE_NEWER_PACKAGES-ultralytics=2026-11-24T00:00:00Z onnxslim=2026-11-24T00:00:00Z
  onnxruntime=2026-11-24T00:00:00Z transformers=2026-11-24T00:00:00Z pyyaml=2026-11-24T00:00:00Z
  accelerate=2026-11-24T00:00:00Z rfdetr=2026-11-24T00:00:00Z peft=2026-11-24T00:00:00Z
  hotcoco=2026-11-24T00:00:00Z faster-coco-eval=2026-11-24T00:00:00Z vernier=2026-11-24T00:00:00Z
  simplejpeg=2026-11-24T00:00:00Z av=2026-11-24T00:00:00Z filelock=2026-11-24T00:00:00Z}"
DIR="$(cd "$(dirname "$0")" && pwd)"
IN="$DIR/../requirements-model-train.txt"
OUT="$DIR/locks"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$OUT"
python3 -I "$DIR/../ci/check_deps.py" conflicts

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

compile aarch64-apple-darwin "$OUT/train-macos-arm64.txt"
for cu in cu126 cu130; do
  compile x86_64-pc-windows-msvc "$OUT/train-$cu-windows-x86_64.txt" --torch-backend "$cu"
  compile x86_64-unknown-linux-gnu "$OUT/train-$cu-linux-x86_64.txt" --torch-backend "$cu"
done
for f in "$OUT"/train-*.txt; do echo "$f: $(grep -c '==' "$f") packages"; done
