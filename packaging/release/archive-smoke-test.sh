#!/usr/bin/env bash
# Elevated test of the release archive's service install on Linux (systemd) and macOS (launchd), the
# twin of packaging/windows/zip-smoke-test.ps1: a user's way from the download to the service. It
# changes the machine and needs passwordless sudo: CI only, after the installer tests, which leave the
# machine clean, as this does. packaging.yml runs it on every change, release.yml on the archive it
# releases.
# The commands are the guide's own: the block of docs/guides/install.md "Linux service (systemd)" or
# "macOS service (launchd)" is read from that page and run as it is there, with this archive's version.
# 1. First install: the service runs the program of the archive, comes up ready with no restart, on
#    the runtimes of the archive (nothing downloaded in their place); HTTPS and `setup-code` answer;
#    the config names no file or folder that is not there; one detection.
# 2. The same block again, an update by archive: a config edit and a reviewed label file (seeded as
#    root's) with its frame and runs.json are kept, the program folder is replaced, the old one is
#    beside it, and the service runs from the new one. It is the same archive, so what differs between
#    two versions is not covered (packaging/upgrade-test.sh, for the installers).
# 3. The uninstall script keeps the data and the account; the block again picks them up; with --purge
#    nothing named after the service is left, but for what that script leaves to the user and this test
#    deletes: the program folders moved aside and, on Linux, the program folder.
# Usage: packaging/release/archive-smoke-test.sh <blue-onyx-prism-<version>-<system>.tar.gz>
# The .sha256 file is beside the archive, as in a release. The archive holds the runtimes.
set -euo pipefail

if [ $# -ne 1 ]; then
  echo "Usage: $0 <blue-onyx-prism-<version>-<system>.tar.gz>" >&2
  exit 2
fi
ARCHIVE="$1"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=packaging/unix-test-lib.sh
. "$ROOT/packaging/unix-test-lib.sh"

fail() { echo "ARCHIVE TEST FAILED: $*" >&2; service_logs >&2; exit 1; }

case "$(uname -s)" in
  Linux)
    LABEL=linux-x86_64
    SECTION="Linux service (systemd)"
    UNINSTALL="$PROG/scripts/uninstall_systemd.sh"
    REGISTRATION=/etc/systemd/system/blue-onyx-prism.service
    # The program file the service runs, by its name now: a folder moved aside shows.
    svc_program() { sudo readlink "/proc/$(svc_pid)/exe"; }
    registered() { systemctl is-active --quiet blue-onyx-prism || systemctl is-enabled --quiet blue-onyx-prism 2>/dev/null; }
    ;;
  Darwin)
    LABEL=macos-aarch64
    SECTION="macOS service (launchd)"
    UNINSTALL="$PROG/scripts/uninstall_launchd.sh"
    REGISTRATION="$PLIST"
    # lsof names the file by its place now; ps would go on with the one it was started from.
    svc_program() { sudo lsof -a -p "$(svc_pid)" -d txt -Fn | sed -n 's/^n\(.*\/blue-onyx-prism\)$/\1/p' | head -n 1; }
    registered() { sudo launchctl print system/com.blueonyx.prism >/dev/null 2>&1; }
    ;;
esac

# guide_block PAGE SECTION VERSION: the first ```sh block of that section, its V= line set to VERSION.
guide_block() {
  awk -v section="### $2" -v version="$3" '
    /^#+ / && !code { here = ($0 == section); next }
    here && !done && $0 == "```sh" { code = 1; next }
    code && $0 == "```" { code = 0; done = 1; next }
    code && /^V=/ { print "V=" version; v++; next }
    code { print }
    END { if (!done || v != 1) { print "no install block with one V= line under \"" section "\"" > "/dev/stderr"; exit 1 } }' "$1"
}

# config_paths: the full paths a config (stdin) names, one "key<TAB>path" per line.
config_paths() {
  python3 -I -c '
import json, sys
def walk(value, key):
    if isinstance(value, dict):
        for k, v in value.items():
            walk(v, key + "." + k if key else k)
    elif isinstance(value, list):
        for v in value:
            walk(v, key)
    elif isinstance(value, str) and value.startswith("/"):
        print(key + "\t" + value)
walk(json.load(sys.stdin), "")'
}

# check_config WHEN: every full path the config names is there, its data root is DATA and its runtimes are
# the two folders of the archive in PROG.
check_config() {
  local paths key path openvino="" onnxruntime="" download=""
  paths="$(sudo cat "$CONFIG" | config_paths)" || fail "$CONFIG cannot be read ($1)"
  [ -n "$paths" ] || fail "$CONFIG names no folder at all ($1)"
  while IFS=$'\t' read -r key path; do
    sudo test -e "$path" || fail "the config's $key names $path, which does not exist ($1)"
    case "$key" in
      openvino_dir) openvino="$path" ;;
      onnxruntime_dir) onnxruntime="$path" ;;
      download_dir) download="$path" ;;
    esac
  done <<< "$paths"
  [ "$download" = "$DATA" ] || fail "download_dir is '$download', not $DATA ($1)"
  [ "$openvino" = "$PROG/openvino" ] || fail "openvino_dir is '$openvino', not the archive's $PROG/openvino ($1)"
  case "$onnxruntime" in
    "$PROG/onnxruntime" | "$PROG/onnxruntime"/*) ;;
    *) fail "onnxruntime_dir is '$onnxruntime', not in the archive's $PROG/onnxruntime ($1)" ;;
  esac
  echo "the config's folders are there: $(printf '%s\n' "$paths" | tr '\t\n' '= ')"
}

# install_by_guide WHEN: run the guide's block, then everything a running install must show.
install_by_guide() {
  local d
  (cd "$WORK" && bash "$WORK/block.sh") || fail "the guide's commands failed ($1)"
  check_service "after the $1"
  [ "$(svc_program)" = "$PROG/blue-onyx-prism" ] || fail "the service runs '$(svc_program)', not $PROG/blue-onyx-prism ($1)"
  check_config "$1"
  for d in "$DATA/openvino" "$DATA/onnxruntime"; do
    if sudo test -e "$d"; then fail "$d: the service downloaded a runtime that the archive has ($1)"; fi
  done
}

old_folders() { find "$(dirname "$PROG")" -maxdepth 1 -name "$(basename "$PROG").old-*"; }

check_service_gone() { # check_service_gone WHEN
  local code
  if registered; then fail "the service is still there $1"; fi
  [ ! -e "$REGISTRATION" ] || fail "$REGISTRATION is still there $1"
  code="$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 "$URL/v1/status" || true)"
  [ "$code" = 000 ] || fail "something answers '$code' on $URL $1"
}

echo "== the machine is clean, and the archive is one of this version"
check_service_gone "before the test"
for d in "$PROG" "$DATA"; do [ ! -e "$d" ] || fail "$d exists before the test"; done
[ -z "$(old_folders)" ] || fail "an earlier program folder exists before the test: $(old_folders)"
if account_exists; then fail "the account $SVC_USER exists before the test"; fi
VERSION="$(grep -m1 '^version' "$ROOT/Cargo.toml" | sed -E 's/.*"([^"]+)".*/\1/')"
NAME="blue-onyx-prism-$VERSION-$LABEL"
[ "$(basename "$ARCHIVE")" = "$NAME.tar.gz" ] || fail "$ARCHIVE is not $NAME.tar.gz"
for f in "$ARCHIVE" "$ARCHIVE.sha256"; do [ -f "$f" ] || fail "no file $f"; done

WORK="$(mktemp -d "${RUNNER_TEMP:-${TMPDIR:-/tmp}}/bop-archive.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT
cp "$ARCHIVE" "$ARCHIVE.sha256" "$WORK/"
guide_block "$ROOT/docs/guides/install.md" "$SECTION" "$VERSION" > "$WORK/block.sh" || fail "no commands to run in docs/guides/install.md"
echo "the guide's commands:"
cat "$WORK/block.sh"
leftovers_before="$(leftovers "$WORK")"
orphans_before="$(orphans)"

echo "== 1. first install"
# The account of an earlier test had another id.
wait_ports_free
install_by_guide "first install"
check_leftovers_scan "$WORK"
[ -z "$(old_folders)" ] || fail "a first install moved a program folder aside: $(old_folders)"
check_detection

echo "== 2. an update by archive"
svc_stop
[ -n "$(timeout_value)" ] || fail "$CONFIG has no request_timeout_secs to edit (the service writes every key on its first start)"
seed_user_data archive-test
svc_start
wait_ready "with the seeded data"
remember_user_data
old_pid="$(svc_pid)"
[ -n "$old_pid" ] && [ "$old_pid" != 0 ] || fail "no service process before the update"
install_by_guide "update"
[ "$(svc_pid)" != "$old_pid" ] || fail "the service process is still $old_pid: the update did not start the new program"
[ "$(old_folders | grep -c .)" = 1 ] || fail "expected the old program folder beside the new one, found: $(old_folders)"
check_user_data "after the update"
check_detection

echo "== 3. uninstall, keeping the data"
sudo "$UNINSTALL" || fail "the uninstall script failed (exit $?)"
check_service_gone "after the uninstall"
id -u "$SVC_USER" >/dev/null 2>&1 || fail "the uninstall deleted the account $SVC_USER (only --purge may)"
check_user_data "after the uninstall"
[ "$(uname -s)" != Darwin ] || [ ! -e "$PROG" ] || fail "the uninstall left $PROG"

echo "== the kept data is picked up"
install_by_guide "install over the kept data"
check_user_data "after the install over the kept data"

echo "== uninstall with --purge"
sudo "$UNINSTALL" --purge || fail "the uninstall script failed with --purge (exit $?)"
check_service_gone "after the purge"
[ ! -e "$DATA" ] || fail "$DATA left behind by the purge"
if account_exists; then fail "the account $SVC_USER left behind by the purge"; fi
if [ "$(uname -s)" = Linux ]; then
  # The script says so: the program folder is the user's to delete, as the folders moved aside are.
  [ -x "$PROG/blue-onyx-prism" ] || fail "uninstall_systemd.sh deleted $PROG, which it says it leaves alone"
  sudo rm -rf "$PROG"
else
  [ ! -e "$PROG" ] || fail "$PROG left behind by the purge"
fi
old_folders | while IFS= read -r d; do sudo rm -rf "$d"; done
leftovers_after="$(leftovers "$WORK")"
new_leftovers="$(comm -13 <(echo "$leftovers_before") <(echo "$leftovers_after"))"
[ -z "$new_leftovers" ] || fail "left behind: $new_leftovers"
orphans_after="$(orphans)"
new_orphans="$(comm -13 <(echo "$orphans_before") <(echo "$orphans_after"))"
[ -z "$new_orphans" ] || fail "files owned by the deleted account left behind: $new_orphans"
echo "ARCHIVE TEST PASSED ($NAME.tar.gz)"
