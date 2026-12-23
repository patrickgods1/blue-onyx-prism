#!/usr/bin/env bash
# Install Blue Onyx Prism as a launchd daemon on macOS.
# Usage: sudo scripts/install_launchd.sh [/usr/local/blue-onyx-prism]
#
# Layout: the program dir (binary, openvino/, onnxruntime/, scripts) stays owned by root; the
# daemon runs as the role account _blueonyx, which owns only the data root
# /usr/local/var/blue-onyx-prism (config, models, cache, downloads, benchmark.json, tools/) and
# the log dir /var/log/blue-onyx-prism. Its stdout/stderr go to a file in root's own
# /var/log/blue-onyx-prism-launchd.
set -euo pipefail

INSTALL_DIR="${1:-/usr/local/blue-onyx-prism}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PLIST_SRC="$HERE/deploy/com.blueonyx.prism.plist"
# shellcheck source=scripts/launchd_common.sh
. "$HERE/scripts/launchd_common.sh"

if [ "$(id -u)" -ne 0 ]; then
  echo "Run as root (sudo)." >&2
  exit 1
fi
if [ ! -x "$INSTALL_DIR/blue-onyx-prism" ]; then
  echo "Copy the release bundle (binary, openvino/, models/) to $INSTALL_DIR first." >&2
  exit 1
fi
case "$INSTALL_DIR" in
  *'#'* | *'"'* | *'\'* | *' '*) echo "The install path must not contain '#', '\"', '\\' or spaces." >&2; exit 1 ;;
esac

# First of all: nothing of the daemon may run while its folders are worked on. An install that
# fails below loads it again.
trap bop_start_again EXIT
bop_stop_service
bop_create_account

# Program files: root-owned, not writable by the daemon.
chown -R root:wheel "$INSTALL_DIR"
chmod -R go-w "$INSTALL_DIR"

bop_prepare_dirs
# Bundled / previously installed models; files already in the data root win.
bop_copy_models "$INSTALL_DIR/models" "$DATA_DIR/models" || true

bop_install_newsyslog

# Settings that point the daemon at the data root, the log dir and the root-owned runtimes (a
# runtime named by openvino_dir / onnxruntime_dir is user-managed: never downloaded or replaced while
# its library is there); an install-dir config is carried over (bop_seed_config, bop_migrate_config).
runtimes=""
if [ -d "$INSTALL_DIR/openvino" ]; then
  runtimes="  \"openvino_dir\": \"$INSTALL_DIR/openvino\","
fi
ort=""
if [ -f "$INSTALL_DIR/onnxruntime/active.txt" ]; then
  flavor="$(tr -d '[:space:]' < "$INSTALL_DIR/onnxruntime/active.txt")"
  [ -n "$flavor" ] && [ -d "$INSTALL_DIR/onnxruntime/$flavor" ] && ort="$INSTALL_DIR/onnxruntime/$flavor"
elif ls "$INSTALL_DIR"/onnxruntime/libonnxruntime*.dylib >/dev/null 2>&1; then
  ort="$INSTALL_DIR/onnxruntime"
fi
if [ -n "$ort" ]; then
  runtimes="${runtimes:+$runtimes
}  \"onnxruntime_dir\": \"$ort\","
fi
bop_seed_config "$runtimes" "$INSTALL_DIR/blue_onyx_prism_config.json"

urls="$(bop_print_urls "$CONFIG" "$INSTALL_DIR/blue-onyx-prism")"
sed "s#/usr/local/blue-onyx-prism#$INSTALL_DIR#g" "$PLIST_SRC" > "$PLIST_DST"
bop_install_plist "$PLIST_DST"
bop_bootstrap
launchctl print system/com.blueonyx.prism | head -20 || true
echo "Config: $CONFIG (data: $DATA_DIR)"
echo "Logs:   $LOG_DIR/blue_onyx_prism.log.<date> (stdout/stderr: $STDOUT_DIR/stdout.log)"
echo "$urls"
