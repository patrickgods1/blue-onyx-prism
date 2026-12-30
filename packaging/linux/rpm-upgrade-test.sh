#!/usr/bin/env bash
# Upgrade test of the .rpm (CI only: needs Docker), in the Fedora container of smoke-test.sh: install
# the published OLD package, seed what a user has (a config edit, a reviewed label file owned by root
# and its frame, a training runs.json), upgrade to the NEW package with the command of
# docs/guides/install.md "Upgrade with an installer" and check:
#  - the files: one version installed, every file of it as packaged (`rpm -V`), the program this
#    build's, so the old package's %preun and %postun, which rpm runs after the new files are there,
#    took nothing of the new one away;
#  - the user's data: config, frame and runs.json unchanged, the label file handed to `blueonyx`,
#    the same user id;
#  - what the scriptlets ask of systemd: the unit is stopped, systemd reads its files again, the unit is
#    started, in that order, and nothing after that stops or disables it.
# No systemd runs in the container: `systemctl` is a stand-in there, which records each call and
# remembers whether the unit is enabled and active. So this does NOT check that the service starts on
# the new program and answers, that systemd accepts the unit, a detection, HTTPS or SELinux; the .deb
# test (upgrade-test-unix.sh) covers the service, from the same unit file and scriptlet.
# rpm hides a failed step: the scriptlets end with `exit 0`, for a package must not be left half
# installed. That is why the order above counts, and why pkg_scriptlet.sh runs once more by itself.
# Called by packaging/upgrade-test.sh.
# Usage: packaging/linux/rpm-upgrade-test.sh <old .rpm> <new .rpm> <new blue-onyx-prism binary>
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=packaging/unix-test-lib.sh
. "$ROOT/packaging/unix-test-lib.sh"

if [ "${1:-}" != --in-container ]; then
  if [ $# -ne 3 ]; then
    echo "Usage: $0 <old .rpm> <new .rpm> <new blue-onyx-prism binary>" >&2
    exit 2
  fi
  fail() { echo "RPM UPGRADE TEST FAILED: $*" >&2; exit 1; }
  for f in "$1" "$2" "$3"; do [ -f "$f" ] || fail "no file $f"; done
  docker run --rm -v "$ROOT:/repo:ro" -v "$(realpath "$1"):/test/old.rpm:ro" -v "$(realpath "$2"):/test/new.rpm:ro" \
    -v "$(realpath "$3"):/test/new-program:ro" "$FEDORA" \
    bash /repo/packaging/linux/rpm-upgrade-test.sh --in-container || fail "$(basename "$1") -> $(basename "$2")"
  echo "RPM UPGRADE TEST PASSED ($(basename "$1") -> $(basename "$2"))"
  exit 0
fi

# --- In the container, as root --------------------------------------------------------------------
OLD=/test/old.rpm
NEW=/test/new.rpm
NEW_PROGRAM=/test/new-program
STATE=/run/bop-test # the stand-in's: calls, and the files `enabled` and `active` while the unit is so
LOG="$STATE/dnf.log"
sudo() { "$@"; } # for the shared helpers
fail() {
  echo "FAILED in the container: $*" >&2
  if [ -s "$STATE/calls" ]; then echo "systemctl calls since the last install:" >&2; cat "$STATE/calls" >&2; fi
  exit 1
}
version_of() { rpm "$@" --qf '%{VERSION}-%{RELEASE}\n'; }

# check_calls FILE: the calls of an upgrade, one per line: the unit is stopped, then daemon-reload,
# then the unit is started, and that is the last word: no later stop, and no disable anywhere. A call
# is about the unit when any word names it or is a pattern; its verb is the first word that is no
# option. A verb that is not known here fails: it may stop the unit.
check_calls() {
  awk '
    {
      verb = ""; ours = 0
      for (i = 1; i <= NF; i++) {
        if ($i ~ /^blue-onyx-prism(\.service)?$/ || $i ~ /[*?[]/) ours = 1
        if (verb == "" && $i !~ /^-/) verb = $i
      }
    }
    $1 == "daemon-reload" && stopped { reloaded = 1 }
    !ours { next }
    verb ~ /^(show|status|is-active|is-enabled|is-failed|enable|reenable|reset-failed)$/ { next }
    verb == "stop" { stopped = 1; up = 0; reloaded = 0; next }
    verb == "start" || verb == "restart" { if (stopped && reloaded) up = 1; next }
    verb == "disable" || verb == "mask" { off = 1; next }
    { unknown = $0 }
    END {
      if (unknown) { print "a call that this test does not know: systemctl " unknown; exit 1 }
      if (off) { print "the upgrade disabled the unit"; exit 1 }
      if (!stopped) { print "the upgrade did not stop the unit"; exit 1 }
      if (!up) { print "the upgrade did not end with the unit started after a daemon-reload"; exit 1 }
    }' "$1"
}

echo "== the packages they need, and the stand-in for systemctl"
# Only the network is retried, never a package under test.
"$RETRY" 4 20 dnf install -y -q shadow-utils util-linux systemd
SYSTEMCTL="$(command -v systemctl)" || fail "no systemctl to stand in for"
mkdir -p "$STATE" /run/systemd/system # the scriptlets take that folder for a running systemd
rm -f "$SYSTEMCTL"
cat > "$SYSTEMCTL" <<'STAND_IN'
#!/bin/sh
# Stands in for systemd (rpm-upgrade-test.sh).
S=/run/bop-test
echo "$*" >> "$S/calls"
for unit do :; done
case "${unit%.service}" in
  blue-onyx-prism) ;;
  *)
    [ "$1" != show ] || echo "ActiveState=inactive"
    exit 0 ;;
esac
case "$1" in
  show) if [ -e "$S/active" ]; then echo "ActiveState=active"; else echo "ActiveState=inactive"; fi ;;
  start | restart) : > "$S/active" ;;
  stop) rm -f "$S/active" ;;
  enable | reenable) : > "$S/enabled" ;;
  disable) rm -f "$S/enabled" ;;
  is-active) [ -e "$S/active" ] ;;
  is-enabled) if [ -e "$S/enabled" ]; then echo enabled; else echo disabled; exit 1; fi ;;
esac
STAND_IN
chmod 0755 "$SYSTEMCTL"

echo "== install the published package"
dnf install -y "$OLD"
old_version="$(version_of -q blue-onyx-prism)" || fail "the old package is not installed"
[ "$old_version" = "$(version_of -qp "$OLD")" ] || fail "installed $old_version, not the version of the old package"
uid="$(id -u "$SVC_USER")" || fail "the old package made no user $SVC_USER"
[ -f "$CONFIG" ] || fail "the old package seeded no config"
[ -e "$STATE/enabled" ] && [ -e "$STATE/active" ] || fail "the old package did not enable and start the unit"

echo "== seed a user's data"
seed_user_data upgrade-test
remember_user_data
config_sha="$(sha "$CONFIG")"

new_version="$(version_of -qp "$NEW")"
echo "== upgrade $old_version to $new_version"
: > "$STATE/calls"
how=install
if [ "$new_version" = "$old_version" ]; then
  # Same version (main between releases): dnf would leave the installed one in place.
  echo "the new package has the installed version: reinstalling"
  how=reinstall
fi
dnf "$how" -y "$NEW" 2>&1 | tee "$LOG"
if grep -Ei 'scriptlet.*(fail|error)|(error|warning).*scriptlet' "$LOG"; then fail "a scriptlet failed (the lines above)"; fi

echo "== the files"
[ "$(version_of -q blue-onyx-prism)" = "$new_version" ] || fail "installed now: $(version_of -q blue-onyx-prism), expected $new_version alone"
changed="$(rpm -V blue-onyx-prism 2>&1)" || fail "files of the new package are gone or not as packaged: $changed"
[ "$(sha "$PROG/blue-onyx-prism")" = "$(sha "$NEW_PROGRAM")" ] || fail "$PROG/blue-onyx-prism is not this build's program"

echo "== the calls of systemctl"
cat "$STATE/calls"
why="$(check_calls "$STATE/calls")" || fail "$why"

echo "== the user's data"
[ "$(id -u "$SVC_USER" 2>/dev/null)" = "$uid" ] || fail "the user $SVC_USER is gone or has another id than $uid"
check_user_data "after the upgrade"
[ "$(sha "$CONFIG")" = "$config_sha" ] || fail "the upgrade changed the config: $(cat "$CONFIG")"
[ "$(mode_owner "$CONFIG")" = "640 $SVC_USER" ] || fail "the config is $(mode_owner "$CONFIG"), not 640 $SVC_USER"

echo "== the upgrade's scriptlet by itself, for its exit status"
"$PROG/scripts/pkg_scriptlet.sh" post-upgrade || fail "pkg_scriptlet.sh post-upgrade exited with $?"
