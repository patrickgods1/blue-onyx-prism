#!/usr/bin/env bash
# Put the files of the release archive for <target-triple> in the folder <stage-dir>, from binaries
# already built with `cargo build --release --locked --bins --target <target-triple>`. release.yml
# stages every archive with it and packaging.yml runs it on every change, so it does not first run at
# the tag. The .tar.gz is then packed by pack-archive.sh, the .zip by release.yml.
# Usage: packaging/release/stage-archive.sh <target-triple> <stage-dir> [--no-runtimes]
# <stage-dir> must not exist, or be empty; a relative one is below the repository. Its name becomes the
# folder in the archive.
# --no-runtimes: for tests. Leaves out openvino/ and onnxruntime/, which are downloaded otherwise;
# everything else is the same. A release is never staged with it.
# Runs on the system it stages for (it runs the CLI just built); on Windows under Git Bash.
set -euo pipefail

usage() {
  echo "Usage: $0 <target-triple> <stage-dir> [--no-runtimes]" >&2
  exit 2
}
[ $# -eq 2 ] || [ $# -eq 3 ] || usage
TARGET="$1"
STAGE="$2"
RUNTIMES=1
if [ $# -eq 3 ]; then
  [ "$3" = --no-runtimes ] || usage
  RUNTIMES=0
fi
case "$STAGE" in "" | -*) usage ;; esac
# ORT_FLAVOR: the ONNX Runtime in the archive (default features build the `ort` backend,
# load-dynamic). NVIDIA users run `setup-onnxruntime --flavor cuda` to swap it.
case "$TARGET" in
  *-windows-*) SYSTEM=windows ORT_FLAVOR=directml ;;
  *-linux-*) SYSTEM=linux ORT_FLAVOR=cpu ;;
  aarch64-apple-darwin) SYSTEM=macos ORT_FLAVOR=auto ;; # the CoreML build on Apple silicon
  *) echo "No archive for target $TARGET" >&2; exit 2 ;;
esac

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
VERSION="$(grep -m1 '^version' Cargo.toml | sed -E 's/.*"([^"]+)".*/\1/')"
OUT="target/$TARGET/release"
# What an earlier run left there would be packed too.
if [ -e "$STAGE" ] && [ -n "$(ls -A "$STAGE")" ]; then
  echo "$STAGE is not empty: stage into a new folder." >&2
  exit 1
fi

mkdir -p "$STAGE/scripts"
if [ "$SYSTEM" = windows ]; then
  for b in blue-onyx-prism blue-onyx-prism-service blue-onyx-prism-tray blue-onyx-prism-benchmark test-blue-onyx-prism; do
    cp "$OUT/$b.exe" "$STAGE/"
  done
  cp scripts/*.ps1 "$STAGE/scripts/"
  # The Visual C++ runtime next to the exes (the MSI installs the same files), from the
  # pinned tool:vc-runtime wheel fetched by the CLI just built, not the runner's Visual Studio.
  pwsh -NoProfile -File packaging/windows/stage-vcruntime.ps1 -Dest "$STAGE" -Cli "$OUT/blue-onyx-prism.exe"
else
  # The service binary is Windows-only (a stub elsewhere), so it is not shipped.
  for b in blue-onyx-prism blue-onyx-prism-benchmark test-blue-onyx-prism; do
    cp "$OUT/$b" "$STAGE/"
  done
  # The tray / menu bar app is for Windows and macOS only (a stub on Linux).
  if [ "$SYSTEM" = macos ]; then
    cp "$OUT/blue-onyx-prism-tray" "$STAGE/"
  fi
  cp scripts/*.sh "$STAGE/scripts/"
  chmod +x "$STAGE"/blue-onyx-prism* "$STAGE"/test-blue-onyx-prism "$STAGE"/scripts/*.sh
  mkdir -p "$STAGE/deploy"
  if [ "$SYSTEM" = linux ]; then
    cp deploy/blue-onyx-prism.service "$STAGE/deploy/"
  else
    cp deploy/com.blueonyx.prism.plist deploy/com.blueonyx.prism.tray.plist "$STAGE/deploy/"
  fi
fi
cp scripts/export_model.py scripts/convert_onnx_to_ir.py scripts/requirements-export.txt scripts/requirements-model-export.txt "$STAGE/scripts/"
# By-hand training where the service cannot train (capability::BY_HAND); the service
# itself runs the copies embedded in the binary.
cp scripts/train_model.py scripts/autolabel.py scripts/requirements-model-train.txt "$STAGE/scripts/"
# LICENSE (this project) and the notices of everything the archive bundles: OpenVINO,
# ONNX Runtime, DirectML, the embedded font and the Rust crates in the binaries.
cp LICENSE THIRD_PARTY_LICENSES.md "$STAGE/"
# The README's links point into docs/ and assets/: pinned to this release's tag, so a
# reader of the shipped copy lands on the files this version has (the tag is the bare
# version). The Windows runner's Python is `python`, not `python3`.
PY="$(command -v python3 || command -v python)"
"$PY" -I scripts/docs/pin_readme.py "$VERSION" "$STAGE/README.md"
mkdir -p "$STAGE/models"
if [ "$RUNTIMES" = 1 ]; then
  # Downloads retry (scripts/ci/retry.sh): the CLI fails fast on a network error by design.
  scripts/ci/retry.sh 4 20 "$OUT/blue-onyx-prism" setup-openvino --dest "$STAGE/openvino"
  scripts/ci/retry.sh 4 20 "$OUT/blue-onyx-prism" setup-onnxruntime --flavor "$ORT_FLAVOR" --dir "$STAGE/onnxruntime"
else
  echo "--no-runtimes: openvino/ and onnxruntime/ left out, so this folder is not the release's."
fi
find "$STAGE" -maxdepth 2 | sort
