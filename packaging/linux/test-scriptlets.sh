#!/usr/bin/env bash
# Runs the .deb and .rpm maintainer scripts against a throwaway root: no root needed, nothing on
# the machine changes (any OS with bash). The scripts' absolute paths are rewritten into the
# temp folder and every system command is a stub that records its arguments, so this checks the
# decisions (what stays, what goes, install or upgrade); smoke-test.sh checks the real packages.
# The steps inside the data root run for real, with this user as the service account: a file "of
# an earlier account" is one with another group of this user's (run as root: another owner), so
# links, hard links and owners are what the system makes of them. The macOS helpers
# (scripts/launchd_common.sh) are checked the same way.
# Usage: packaging/linux/test-scriptlets.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
WORK="$(mktemp -d)"
# The test's own processes (spawn) end when $WORK/end exists.
trap ': > "$WORK/end"; wait; rm -rf "${WORK:?}"' EXIT
ROOT="$WORK/root"
BIN="$WORK/bin"
CALLS="$WORK/calls"
OUT="$WORK/out"
OPT="$ROOT/opt/blue-onyx-prism"
DATA="$ROOT/var/lib/blue-onyx-prism"
failed=0

fail() { echo "FAILED [$scenario]: $*" >&2; failed=1; }
called() { grep -q -- "$1" "$CALLS"; }
expect_call() { called "$1" || fail "expected a call to '$1'; calls: $(tr '\n' ';' < "$CALLS")"; }
expect_no_call() { if called "$1"; then fail "unexpected call to '$1'"; fi; }
expect_file() { [ -e "$1" ] || fail "$1 is missing"; }
expect_no_file() { [ ! -e "$1" ] || fail "$1 should be gone"; }
line_of() { grep -n -- "$1" "$CALLS" | head -1 | cut -d: -f1 || true; }
# expect_order A B: the first call to A came before the first call to B, and both were made.
expect_order() {
  local a b
  a="$(line_of "$1")"
  b="$(line_of "$2")"
  if [ -z "$a" ] || [ -z "$b" ] || [ "$a" -ge "$b" ]; then fail "expected '$1' before '$2'; calls: $(tr '\n' ';' < "$CALLS")"; fi
}
expect_no_out() { if grep -q -- "$1" "$OUT"; then fail "output has '$1': $(cat "$OUT")"; fi; }
expect_out() { grep -q -- "$1" "$OUT" || fail "output lacks '$1': $(cat "$OUT")"; }

# Copy $1 to $2 with its absolute paths moved into $ROOT.
rewrite() {
  sed -e "s#/opt/blue-onyx-prism#$OPT#g" -e "s#/var/lib/blue-onyx-prism#$DATA#g" \
    -e "s#/usr/lib/sysusers.d#$ROOT/usr/lib/sysusers.d#g" -e "s#/run/systemd/system#$ROOT/run/systemd/system#g" \
    -e "s#/etc/systemd/system#$ROOT/etc/systemd/system#g" -e "s#/usr/lib/systemd/system#$ROOT/usr/lib/systemd/system#g" \
    -e "s#/proc#$ROOT/proc#g" \
    -e "s#^BOP_ACCOUNT=.*#BOP_ACCOUNT='$ME'#" -e "s#^BOP_ACCOUNT_GROUP=.*#BOP_ACCOUNT_GROUP='$MY_GROUP'#" "$1" > "$2"
  chmod +x "$2"
}

stub() { # stub NAME BODY: a command that records its arguments, then runs BODY
  printf '#!/bin/sh\necho "%s $*" >> "%s"\n%s\n' "$1" "$CALLS" "$2" > "$BIN/$1"
  chmod +x "$BIN/$1"
}

# This user stands for the service account (see the top); OTHER is the group of a file that is not
# the account's (as root: another owner).
ME="$(id -un)"
MY_GROUP="$(id -gn)"
OTHER=""
if [ "$(id -u)" -ne 0 ]; then
  for g in $(id -G); do if [ "$g" != "$(id -g)" ]; then OTHER="$g"; break; fi; done
  [ -n "$OTHER" ] || { echo "This needs a user with a second group, or root." >&2; exit 1; }
fi
chgrp "$MY_GROUP" "$WORK" # BSD: new files take the folder's group
foreign() { if [ -n "$OTHER" ]; then chgrp -h "$OTHER" "$@"; else chown -h 12345:12345 "$@"; fi; }
not_ours() { find "$1" -prune \( ! -user "$ME" -o ! -group "$MY_GROUP" \) -print; }
expect_ours() {
  [ -e "$1" ] || [ -L "$1" ] || fail "$1 is missing"
  [ -z "$(not_ours "$1")" ] || fail "$1 was not given to the account"
}
expect_foreign() { [ -n "$(not_ours "$1")" ] || fail "$1 was given to the account"; }

REAL_CHOWN="$(command -v chown)"
mkdir -p "$BIN"
for c in usermod groupdel systemd-sysusers pkill; do stub "$c" 'exit 0'; done
stub useradd "echo 990 > '$WORK/user'"
# The unit's state, as `systemctl show` prints it, is in $WORK/unit ("active running"), whether it is
# enabled in $WORK/enabled.
stub systemctl "case \"\$1\" in
  show) set -- \$(cat '$WORK/unit'); echo \"ActiveState=\$1\"; echo \"SubState=\$2\" ;;
  stop) [ -f '$WORK/will-not-stop' ] || echo 'inactive dead' > '$WORK/unit' ;;
  start) echo 'active running' > '$WORK/unit' ;;
  is-enabled) cat '$WORK/enabled'; grep -qx enabled '$WORK/enabled' ;;
esac"
# Real when it names this user as the account; a name this machine does not have is only recorded.
stub_chown() { stub chown "case \" \$* \" in *' $ME:$MY_GROUP '*) exec '$REAL_CHOWN' \"\$@\" ;; esac"; }
stub_chown
stub_runuser() { stub runuser 'shift 3; exec "$@"'; } # -u USER --
stub_runuser
stub setsid 'shift; exec "$@"' # -w
stub_sudo() { stub sudo 'shift 4; exec "$@"'; } # -n -u USER --
stub_sudo
# The processes are those of the fake /proc (proc_entry).
stub ps "for p in '$ROOT'/proc/[0-9]*; do
  [ ! -e \"\$p/status\" ] || awk -v pid=\"\${p##*/}\" '/^Uid:/ { print pid, \$2, \$3, \"S\" }' \"\$p/status\"
done"
# launchd has the jobs whose files are in $WORK/jobs.
stub launchctl "case \"\$1\" in
  print) [ -e \"$WORK/jobs/\${2#system/}\" ] ;;
  bootout) rm -f \"$WORK/jobs/\${2#system/}\" ;;
esac"
stub userdel "rm -f '$WORK/user'"
# The service user: its uid is in $WORK/user.
stub id "[ -f '$WORK/user' ] || exit 1; cat '$WORK/user'"
stub getent "[ -f '$WORK/user' ]"
# install -d -o u -g g -m 0750 DIR...: create the folders without the (root only) owner.
stub install 'while [ $# -gt 0 ]; do case "$1" in -d) ;; -o | -g | -m) shift ;; *) mkdir -p "$1" ;; esac; shift; done'

# A machine with the package installed, its data seeded and its user present (same owner).
setup() {
  scenario="$1"
  rm -rf "${WORK:?}/root"
  : > "$CALLS"
  mkdir -p "$OPT/scripts" "$OPT/openvino" "$DATA/dataset" "$ROOT/usr/lib/sysusers.d" "$ROOT/run/systemd/system"
  : > "$OPT/openvino/created-by-the-cli.so"
  : > "$DATA/dataset/frame.labels.json"
  echo '{}' > "$DATA/blue_onyx_prism_config.json"
  echo 990 > "$WORK/user"
  echo "active running" > "$WORK/unit"
  echo enabled > "$WORK/enabled"
  mkdir -p "$ROOT/etc/systemd/system" "$ROOT/usr/lib/systemd/system"
  rewrite "$REPO/deploy/blue-onyx-prism.service" "$ROOT/usr/lib/systemd/system/blue-onyx-prism.service"
  rm -f "$WORK/will-not-stop" "$WORK"/jobs/*
  mkdir -p "$WORK/jobs" "$ROOT/proc/self"
  printf 'Name:\tawk\nState:\tR (running)\nUid:\t0\t0\t0\t0\nNSpid:\t4242\n' > "$ROOT/proc/self/status"
  echo "0 0 4294967295" > "$ROOT/proc/self/uid_map"
  rewrite "$HERE/pkg-scriptlet.sh" "$OPT/scripts/pkg_scriptlet.sh"
  rewrite "$REPO/scripts/systemd_common.sh" "$OPT/scripts/systemd_common.sh"
  rewrite "$REPO/scripts/install_common.sh" "$OPT/scripts/install_common.sh"
}

# run SCRIPT ARGS...: a maintainer script as sh runs it, its output in $OUT.
run() {
  local script="$1"
  shift
  rewrite "$script" "$WORK/script"
  PATH="$BIN:$PATH" sh "$WORK/script" "$@" > "$OUT" 2>&1 || fail "$(basename "$script") $* exited with $?: $(cat "$OUT")"
}

# Real processes, only ever this test's own, each with the /proc entry it would have.
cat > "$WORK/sleeper" <<'EOS'
#!/usr/bin/env bash
# sleeper PROC END: until SIGTERM, which moves its entry in PROC away, or until the file END exists.
trap 'mv "${1:?}/$$" "$1/ended-$$"; exit 0' TERM
while [ ! -e "$2" ]; do sleep 0.1; done
EOS
chmod +x "$WORK/sleeper"
spawn() { "$WORK/sleeper" "$ROOT/proc" "$WORK/end" > /dev/null 2>&1 & }
proc_entry() { # proc_entry PID UID NSPID STATE [ROOT]
  mkdir -p "$ROOT/proc/$1"
  printf 'Name:\tx\nState:\t%s\nUid:\t%s\t%s\t%s\t%s\nNSpid:\t%s\n' "$4" "$2" "$2" "$2" "$2" "$3" > "$ROOT/proc/$1/status"
  echo "0 0 4294967295" > "$ROOT/proc/$1/uid_map"
  ln -s "${5:-/}" "$ROOT/proc/$1/root"
}

setup "rpm erase keeps the data and the user"
run "$HERE/rpm/post_uninstall.sh" 0
expect_no_file "$OPT"
expect_file "$DATA/dataset/frame.labels.json"
expect_file "$DATA/blue_onyx_prism_config.json"
expect_no_call userdel
expect_no_call groupdel
expect_call 'systemctl daemon-reload'
expect_out "$DATA"
expect_out "rm -rf $DATA"
expect_out 'userdel blueonyx'

setup "rpm upgrade touches nothing"
run "$HERE/rpm/post_uninstall.sh" 1
expect_file "$OPT/openvino/created-by-the-cli.so"
expect_file "$DATA/dataset/frame.labels.json"
expect_no_call userdel

setup "deb remove keeps the data and the user"
run "$HERE/debian/postrm" remove
expect_no_file "$OPT"
expect_file "$DATA/dataset/frame.labels.json"
expect_no_call userdel
expect_out "$DATA"
expect_out 'apt purge blue-onyx-prism'

setup "deb purge deletes the data and the user"
run "$HERE/debian/postrm" remove
run "$HERE/debian/postrm" purge
expect_no_file "$DATA"
expect_call 'userdel blueonyx'

setup "deb upgrade touches nothing"
run "$HERE/debian/postrm" upgrade 0.2.0
expect_file "$OPT/openvino/created-by-the-cli.so"
expect_file "$DATA/dataset/frame.labels.json"
expect_no_call userdel

setup "deb first install enables and starts"
run "$HERE/debian/preinst" install
run "$HERE/debian/postinst" configure ""
expect_call 'systemctl enable blue-onyx-prism'
expect_call 'systemctl start blue-onyx-prism'

# Stopped before anything is done in the data root, where `try-restart` would then find it stopped:
# it is started again, once, when it was up.
for state in "active running" "activating start" "activating auto-restart" "reloading reload"; do
  setup "deb upgrade restarts a service that was up ($state)"
  echo "$state" > "$WORK/unit"
  run "$HERE/debian/preinst" upgrade 0.2.0 0.3.0
  run "$HERE/debian/postinst" configure 0.2.0
  expect_order 'systemctl stop blue-onyx-prism' '^install -d'
  expect_order 'systemctl stop blue-onyx-openvino' '^install -d'
  expect_order '^install -d' 'systemctl start blue-onyx-prism'
  expect_order 'systemctl daemon-reload' 'systemctl start blue-onyx-prism'
  [ "$(grep -c 'systemctl start' "$CALLS")" = 1 ] || fail "not started exactly once"
  expect_no_call 'systemctl enable'
done
for state in "inactive dead" "failed failed" "deactivating stop-sigterm"; do
  setup "deb upgrade leaves a service that was not up alone ($state)"
  echo "$state" > "$WORK/unit"
  run "$HERE/debian/postinst" configure 0.2.0
  expect_no_call 'systemctl start'
  expect_no_call 'systemctl enable'
done

# A package script that fails after the stop (here at usermod) leaves the service as it found it.
stub usermod 'exit 1'
for state in "active running" "activating auto-restart" "inactive dead" "failed failed"; do
  for how in "configure 0.2.0" "configure"; do
    setup "an install that fails half-way ($how, the service was $state)"
    echo "$state" > "$WORK/unit"
    rewrite "$HERE/debian/postinst" "$WORK/script"
    # shellcheck disable=SC2086 # the arguments
    if PATH="$BIN:$PATH" sh "$WORK/script" $how > "$OUT" 2>&1; then fail "a failed usermod did not fail the script"; fi
    expect_call 'systemctl stop blue-onyx-prism'
    case "$state" in
      act*)
        expect_order 'systemctl stop blue-onyx-prism' 'systemctl start blue-onyx-prism'
        [ "$(grep -c 'systemctl start' "$CALLS")" = 1 ] || fail "not started exactly once"
        ;;
      *) expect_no_call 'systemctl start' ;;
    esac
    expect_no_call '^install -d'
  done
done
stub usermod 'exit 0'

# `apt remove` leaves the package in config-files state, so dpkg passes the old version to the
# postinst as on an upgrade, though the removal disabled the unit. Only the preinst can tell.
setup "deb reinstall after a remove enables and starts"
run "$HERE/debian/postrm" remove
mkdir -p "$OPT/scripts"
rewrite "$HERE/pkg-scriptlet.sh" "$OPT/scripts/pkg_scriptlet.sh"
rewrite "$REPO/scripts/systemd_common.sh" "$OPT/scripts/systemd_common.sh"
rewrite "$REPO/scripts/install_common.sh" "$OPT/scripts/install_common.sh"
run "$HERE/debian/preinst" install 0.2.0 0.3.0
run "$HERE/debian/postinst" configure 0.2.0
expect_call 'systemctl enable blue-onyx-prism'
expect_call 'systemctl start blue-onyx-prism'
expect_no_call 'systemctl try-restart'
expect_no_file "$OPT/.reinstall"

# The unit file the archive's install script writes hides the package's. One that is as that script
# wrote it goes out of the way, on an install and on an upgrade; any other is the user's.
HIDES="$ROOT/etc/systemd/system/blue-onyx-prism.service"
ASIDE="$HIDES.from-archive"
archive_unit() { sed "s#$OPT#$1#g" "$ROOT/usr/lib/systemd/system/blue-onyx-prism.service" > "$HIDES"; }
expect_hides() { # the file is as it was, and the warning says what to do
  expect_out "Warning: $HIDES hides"
  expect_out "sudo mv $HIDES"
  for c in daemon-reload 'reenable blue-onyx-prism' 'restart blue-onyx-prism'; do expect_out "sudo systemctl $c"; done
  expect_no_out 'uninstall_systemd'
  expect_no_call 'systemctl reenable'
  [ "$(cat "$HIDES")" = "$(cat "$WORK/before")" ] || fail "$HIDES was changed"
  expect_no_file "$ASIDE"
}
for how in "deb install:debian/postinst configure" "deb upgrade:debian/postinst configure 0.2.0" \
  "rpm install:rpm/post_install.sh 1" "rpm upgrade:rpm/post_install.sh 2"; do
  # shellcheck disable=SC2086 # the script and its arguments
  set -- ${how#*:}
  script="$HERE/$1"
  shift

  setup "no other unit file (${how%%:*})"
  run "$script" "$@"
  expect_no_out 'hides'
  expect_no_call 'systemctl reenable'

  for dir in "$OPT" "/srv/blue onyx"; do
    setup "the archive's unit file in the way (${how%%:*}, $dir)"
    archive_unit "$dir"
    mkdir "$HIDES.d"
    cp "$HIDES" "$WORK/before"
    run "$script" "$@"
    expect_no_file "$HIDES"
    [ "$(cat "$ASIDE")" = "$(cat "$WORK/before")" ] || fail "$ASIDE is not the file that was there"
    expect_file "$HIDES.d"
    expect_out "$ASIDE"
    expect_no_out 'Warning'
    expect_order 'systemctl is-enabled' 'systemctl reenable blue-onyx-prism'
    expect_order 'systemctl daemon-reload' 'systemctl reenable blue-onyx-prism'
    expect_order 'systemctl reenable blue-onyx-prism' 'systemctl start blue-onyx-prism'
  done

  setup "a unit file of the archive in the way that is not enabled (${how%%:*})"
  archive_unit "$OPT"
  echo disabled > "$WORK/enabled"
  echo kept > "$ASIDE"
  run "$script" "$@"
  expect_no_file "$HIDES"
  expect_file "$ASIDE.1"
  [ "$(cat "$ASIDE")" = kept ] || fail "$ASIDE was overwritten"
  expect_call 'systemctl daemon-reload'
  expect_no_call 'systemctl reenable'

  # The comments of the unit change between versions; they are nobody's settings.
  setup "the unit file of an earlier archive, with other comments (${how%%:*})"
  archive_unit "$OPT"
  sed 's/^# Sockets: .*/# As an earlier version said it./' "$HIDES" > "$WORK/before"
  cmp -s "$WORK/before" "$HIDES" && fail "no comment was changed"
  cp "$WORK/before" "$HIDES"
  run "$script" "$@"
  expect_no_file "$HIDES"
  [ "$(cat "$ASIDE")" = "$(cat "$WORK/before")" ] || fail "$ASIDE is not the file that was there"
  expect_no_out 'Warning'

  setup "an edited unit file in the way (${how%%:*})"
  archive_unit "$OPT"
  sed 's/^#DeviceAllow=char-nvidia-uvm/DeviceAllow=char-nvidia-uvm/' "$HIDES" > "$WORK/before"
  cmp -s "$WORK/before" "$HIDES" && fail "no setting was changed"
  cp "$WORK/before" "$HIDES"
  cp "$HIDES" "$WORK/before"
  run "$script" "$@"
  expect_hides

  setup "a link in the way (${how%%:*})"
  archive_unit "$OPT"
  mv "$HIDES" "$ROOT/mine.service"
  ln -s "$ROOT/mine.service" "$HIDES"
  cp "$HIDES" "$WORK/before"
  run "$script" "$@"
  expect_hides
  [ -L "$HIDES" ] || fail "the link is gone"

  setup "a link to nothing in the way (${how%%:*})"
  ln -s "$ROOT/nothing" "$HIDES"
  run "$script" "$@"
  expect_out "Warning: $HIDES hides"
  [ -L "$HIDES" ] || fail "the link is gone"

  setup "the unit is masked (${how%%:*})"
  ln -s /dev/null "$HIDES"
  run "$script" "$@"
  expect_no_out 'hides'
  expect_no_call 'systemctl reenable'
  [ "$(readlink "$HIDES")" = /dev/null ] || fail "the unit is not masked any more"
  expect_no_file "$ASIDE"

  # Its enable link could not be corrected.
  setup "the archive's unit file where systemd does not run (${how%%:*})"
  rm -rf "$ROOT/run/systemd/system"
  archive_unit "$OPT"
  cp "$HIDES" "$WORK/before"
  run "$script" "$@"
  expect_hides
  expect_no_call '^systemctl'
done

setup "install over data of the same user changes no owner"
run "$HERE/rpm/post_install.sh" 1
expect_no_call 'chown -h'

# Before `install -d`, which corrects the top folder and would hide the mismatch from this check
# and from systemd's own StateDirectory= one.
setup "install over data of an older uid takes the whole tree"
foreign "$DATA/dataset/frame.labels.json" "$DATA/dataset" "$DATA"
run "$HERE/rpm/post_install.sh" 1
expect_ours "$DATA/dataset"
expect_ours "$DATA/dataset/frame.labels.json"
expect_order 'chown -h' '^install -d'
expect_order 'systemctl stop blue-onyx-prism' 'chown -h'

# RR-U6: the top folder is the user's, so `install -d` and systemd's StateDirectory= see nothing
# wrong, but a file inside is not, and the service cannot read it.
setup "install over data with one file of an older uid deep inside takes it"
mkdir -p "$DATA/training/run-1"
: > "$DATA/training/run-1/history.jsonl"
foreign "$DATA/training/run-1/history.jsonl"
run "$HERE/rpm/post_install.sh" 1
expect_ours "$DATA/training/run-1/history.jsonl"
expect_out 'history.jsonl'

setup "install over data with a frame that an export also names takes both names"
mkdir -p "$DATA/training/exports/e1"
echo frame > "$DATA/dataset/frame.jpg"
ln "$DATA/dataset/frame.jpg" "$DATA/training/exports/e1/frame.jpg"
foreign "$DATA/dataset/frame.jpg"
run "$HERE/debian/postinst" configure ""
expect_ours "$DATA/dataset/frame.jpg"
expect_ours "$DATA/training/exports/e1/frame.jpg"
expect_no_out 'keep their owner'

setup "names with spaces, newlines, quotes and dashes are taken, with one name and with two"
mkdir -p "$DATA/dataset/front door
two lines" "$DATA/training/exports/e 1"
for name in "a b" " lead and trail " "two
lines" "-rf" "quote'\"\$(x)\`" "*" "back\\slash"; do
  for n in "one $name" "$name"; do : > "$DATA/dataset/front door
two lines/$n"; done
  ln "$DATA/dataset/front door
two lines/$name" "$DATA/training/exports/e 1/$name"
done
find "$DATA/dataset" "$DATA/training/exports" ! -type d -print0 > "$WORK/names"
while IFS= read -r -d '' f; do foreign "$f"; done < "$WORK/names"
foreign "$DATA/dataset/front door
two lines"
run "$HERE/rpm/post_install.sh" 1
while IFS= read -r -d '' f; do expect_ours "$f"; done < "$WORK/names"
expect_ours "$DATA/dataset/front door
two lines"
expect_no_out 'keep their owner'
expect_no_out 'Could not'

# A command that is handed the bare name takes it as an option: chown would then change a file with a
# name outside, or every file below.
setup "a file or folder whose name is an option of chown is only a name"
mkdir -p "$ROOT/outside" "$DATA/dataset/-L" "$DATA/dataset/ends in a line
" "$DATA/training/exports"
for n in -r -rf -h -P --reference=x; do
  : > "$ROOT/outside/hard$n"
  for d in "$DATA" "$DATA/dataset" "$DATA/dataset/-L"; do [ -e "$d/$n" ] || ln "$ROOT/outside/hard$n" "$d/$n"; done
  : > "$DATA/training/exports/$n"
  ln "$DATA/training/exports/$n" "$DATA/dataset/ends in a line
/$n"
done
: > "$DATA/dataset/-v"
foreign "$ROOT"/outside/hard-* "$DATA"/training/exports/-* "$DATA/dataset/./-v" "$DATA/dataset/-L"
run "$HERE/rpm/post_install.sh" 1
for n in -r -rf -h -P --reference=x; do
  expect_foreign "$ROOT/outside/hard$n"
  expect_ours "$DATA/training/exports/$n"
done
expect_ours "$DATA/dataset/-v"
expect_ours "$DATA/dataset/-L"
expect_out '^5 file(s) in .* keep their owner'
expect_no_out 'Could not'

# More names in a folder than one call of chown or stat can take: 3000 of about 220 characters (the
# limit of a `{} +` call is 128 KiB for GNU find, half a MiB for macOS'), one set with one name each
# and one with a second name under exports, plus one file with a name outside.
setup "a folder with more files than one call takes"
mkdir -p "$DATA/dataset/many" "$DATA/dataset/linked" "$DATA/training/exports/many" "$ROOT/outside"
python3 -I - "$DATA" "$ROOT/outside/hard" <<'PY'
import os, sys
data, outside = sys.argv[1:]
pad = "x" * 210
for i in range(3000):
    open(f"{data}/dataset/many/{i:04d} {pad}", "w").close()
    open(f"{data}/dataset/linked/{i:04d} {pad}", "w").close()
    os.link(f"{data}/dataset/linked/{i:04d} {pad}", f"{data}/training/exports/many/{i:04d} {pad}")
open(outside, "w").close()
os.link(outside, f"{data}/dataset/linked/1500 outside")
PY
if [ -n "$OTHER" ]; then who=":$OTHER"; else who=12345:12345; fi
find "$DATA/dataset/many" "$DATA/dataset/linked" -type f -exec chown "$who" {} +
run "$HERE/rpm/post_install.sh" 1
left="$(find "$DATA" ! -type d \( ! -user "$ME" -o ! -group "$MY_GROUP" \) -print)"
[ "$left" = "$DATA/dataset/linked/1500 outside" ] || fail "not changed: $(echo "$left" | wc -l) file(s), first: $(echo "$left" | head -n 1 | cut -c1-200)"
expect_foreign "$ROOT/outside/hard"
expect_out '^1 file(s) in .* keep their owner'
[ "$(grep -c '^chown -h' "$CALLS")" -ge 4 ] || fail "one call was enough, so this test shows nothing: use more files"

# What the service account could put in its data root, pointing at files that are not its own.
setup "a link or a second name of a file outside the data root does not give that file away"
mkdir -p "$ROOT/outside/dir" "$DATA/training/exports"
for f in linked dir/in-a-folder hard1 hard2 both; do echo "root's $f" > "$ROOT/outside/$f"; done
ln -s "$ROOT/outside/linked" "$DATA/dataset/link"
ln -s "$ROOT/outside/dir" "$DATA/dataset/folder-link"
ln "$ROOT/outside/hard1" "$DATA/dataset/hard1"
# Another file's line, as if a name could be read as one more name of hard2.
key="$(stat -c '%d:%i' "$ROOT/outside/hard2" 2>/dev/null || stat -f '%d:%i' "$ROOT/outside/hard2")"
ln "$ROOT/outside/hard2" "$DATA/dataset/hard2
$key 2"
# Two names inside and one outside.
ln "$ROOT/outside/both" "$DATA/dataset/both"
ln "$ROOT/outside/both" "$DATA/training/exports/both"
: > "$DATA/dataset/mine.txt"
foreign "$ROOT"/outside/linked "$ROOT"/outside/dir/in-a-folder "$ROOT"/outside/hard? "$ROOT/outside/both" \
  "$ROOT/outside/dir" "$DATA/dataset/mine.txt" "$DATA/dataset/link"
run "$HERE/rpm/post_install.sh" 1
for f in linked dir dir/in-a-folder hard1 hard2 both; do expect_foreign "$ROOT/outside/$f"; done
expect_ours "$DATA/dataset/mine.txt"
expect_ours "$DATA/dataset/link"
expect_out '^3 file(s) in .* keep their owner'
expect_out 'dataset/hard1'
expect_call 'systemctl enable blue-onyx-prism'

setup "only five of the files that keep their owner are named"
mkdir -p "$ROOT/outside"
for i in 1 2 3 4 5 6 7; do : > "$ROOT/outside/h$i"; ln "$ROOT/outside/h$i" "$DATA/dataset/h$i"; done
foreign "$ROOT"/outside/h?
run "$HERE/rpm/post_install.sh" 1
expect_out '^7 file(s) in '
[ "$(grep -c '^  .*/dataset/h[1-7]$' "$OUT")" = 5 ] || fail "not five names: $(cat "$OUT")"

# The files of an earlier account, deleted while something still ran as it. The test's files have this
# user's id, so here that counts as a system account's.
setup "files of an account that something still runs as are left, with a warning"
spawn; old=$!
foreign "$DATA/dataset/frame.labels.json"
proc_entry "$old" "$(stat -c %u "$DATA/dataset/frame.labels.json" 2>/dev/null || stat -f %u "$DATA/dataset/frame.labels.json")" "$old" S
sed "s/^BOP_SYSTEM_IDS=.*/BOP_SYSTEM_IDS=100000/" "$OPT/scripts/systemd_common.sh" > "$WORK/common"
cp "$WORK/common" "$OPT/scripts/systemd_common.sh"
run "$HERE/rpm/post_install.sh" 1
expect_foreign "$DATA/dataset/frame.labels.json"
expect_out "Their owner was not changed, because something still runs .*pid $old (account .*, id "
kill -0 "$old" 2>/dev/null || fail "the process of another id was ended"
expect_call 'systemctl enable blue-onyx-prism'

setup "an account made by the install with an id that is in use: what runs as it is ended"
rm "$WORK/user"
spawn; mine=$!
proc_entry "$mine" 990 "$mine" S
foreign "$DATA/dataset/frame.labels.json"
run "$HERE/rpm/post_install.sh" 1
expect_order '^useradd' '^chown -h'
expect_no_file "$ROOT/proc/$mine"
expect_ours "$DATA/dataset/frame.labels.json"

setup "removing the package ends what else runs as the account"
spawn; mine=$!
proc_entry "$mine" 990 "$mine" S
run "$HERE/debian/prerm" remove
expect_no_file "$ROOT/proc/$mine"
expect_order 'systemctl stop blue-onyx-prism' 'systemctl disable blue-onyx-prism'

setup "a chown that fails warns and the install goes on"
foreign "$DATA/dataset/frame.labels.json"
stub chown 'case "$1" in -h) exit 1 ;; esac'
run "$HERE/rpm/post_install.sh" 1
expect_out 'Could not'
expect_call 'systemctl enable blue-onyx-prism'
stub_chown

# The config through a link: the account's own chmod decides, so a file of root's stays as it is.
setup "a config that is a link to a file outside is not changed by root"
mkdir -p "$ROOT/outside"
echo '{}' > "$ROOT/outside/shadow"
chmod 0600 "$ROOT/outside/shadow"
foreign "$ROOT/outside/shadow"
mv "$DATA/blue_onyx_prism_config.json" "$ROOT/config-aside"
ln -s "$ROOT/outside/shadow" "$DATA/blue_onyx_prism_config.json"
stub runuser 'shift 3; [ "$1" != chmod ] || exit 1; exec "$@"' # as for another account's file
run "$HERE/rpm/post_install.sh" 1
expect_foreign "$ROOT/outside/shadow"
[ -n "$(find "$ROOT/outside/shadow" -perm 0600)" ] || fail "the mode of the link's target changed"
expect_no_call '^chown'
expect_out 'blue_onyx_prism_config.json is not '
expect_call 'systemctl enable blue-onyx-prism'
stub_runuser

setup "models that link to a folder on another disk stay a link and work"
mkdir -p "$ROOT/big-disk/models"
ln -s "$ROOT/big-disk/models" "$DATA/models"
run "$HERE/rpm/post_install.sh" 1
[ -L "$DATA/models" ] || fail "the link was replaced"
expect_no_out 'cannot use'

setup "models that link to a disk that is not there are a warning"
ln -s "$ROOT/no-such-disk/models" "$DATA/models"
run "$HERE/rpm/post_install.sh" 1
expect_out 'cannot use .*/models'
expect_file "$DATA/cache"
expect_call 'systemctl enable blue-onyx-prism'

setup "a pipe in the config's place does not block the install"
mv "$DATA/blue_onyx_prism_config.json" "$ROOT/config-aside"
mkfifo "$DATA/blue_onyx_prism_config.json"
run "$HERE/rpm/post_install.sh" 1
expect_out 'is not a file'

setup "without runuser nothing is done in the data root, and the package installs"
mv "$DATA/blue_onyx_prism_config.json" "$ROOT/config-aside"
# A PATH of the stubs and the tools the scriptlet uses, with no runuser.
mkdir -p "$WORK/bare"
for c in sh awk find grep sed head tr mktemp rm cat mkdir sort uniq wc xargs stat sleep cp chmod; do ln -sf "$(command -v "$c")" "$WORK/bare/$c"; done
for c in "$BIN"/*; do [ "${c##*/}" = runuser ] || ln -sf "$c" "$WORK/bare/${c##*/}"; done
rewrite "$HERE/rpm/post_install.sh" "$WORK/script"
PATH="$WORK/bare" /bin/sh "$WORK/script" 1 > "$OUT" 2>&1 || fail "exited with $?: $(cat "$OUT")"
expect_out 'runuser (package util-linux) is missing'
expect_no_file "$DATA/models"
expect_no_file "$DATA/blue_onyx_prism_config.json"
expect_call 'systemctl enable blue-onyx-prism'

setup "without systemd no unit is touched"
mv "$ROOT/run/systemd" "$ROOT/run/no-systemd"
run "$HERE/rpm/post_install.sh" 1
expect_no_call '^systemctl'
expect_file "$DATA/models"

setup "without /proc a foreign file is left, with a warning"
foreign "$DATA/dataset/frame.labels.json"
mv "$ROOT/proc" "$ROOT/no-proc"
run "$HERE/rpm/post_install.sh" 1
expect_foreign "$DATA/dataset/frame.labels.json"
expect_out 'Their owner was not changed'
expect_call 'systemctl enable blue-onyx-prism'

setup "a unit that does not stop: a foreign file is left, with a warning"
foreign "$DATA/dataset/frame.labels.json"
: > "$WORK/will-not-stop"
run "$HERE/rpm/post_install.sh" 1
expect_foreign "$DATA/dataset/frame.labels.json"
expect_out 'systemd did not stop blue-onyx-prism'

setup "the account's other processes are ended, and only those"
spawn; mine=$!
spawn; other_uid=$!
spawn; container=$!
spawn; zombie=$!
proc_entry "$mine" 990 "$mine" S
proc_entry "$other_uid" 991 "$other_uid" S
proc_entry "$container" 990 "$container	7" S # its id here and in its own namespace
proc_entry "$zombie" 990 "$zombie" Z
# In namespaces the account made itself (unshare --user --pid), with its own table of ids.
spawn; own_ns=$!
proc_entry "$own_ns" 990 "$own_ns	1" S
echo "990 990 1" > "$ROOT/proc/$own_ns/uid_map"
foreign "$DATA/dataset/frame.labels.json"
run "$HERE/rpm/post_install.sh" 1
expect_no_file "$ROOT/proc/$mine"
expect_no_file "$ROOT/proc/$own_ns"
for p in "$other_uid" "$container" "$zombie"; do
  expect_file "$ROOT/proc/$p"
  kill -0 "$p" 2>/dev/null || fail "a process that is not the account's was ended"
done
expect_out "Ending the other processes of .*$mine"
expect_ours "$DATA/dataset/frame.labels.json"

# The host's processes are in a chroot's /proc too, where the number may be another account's.
setup "a process with another root folder is never ended, the others are, and a foreign file is left"
spawn; host=$!
spawn; mine=$!
proc_entry "$mine" 990 "$mine" S
proc_entry "$host" 990 "$host" S "$ROOT/usr"
foreign "$DATA/dataset/frame.labels.json"
run "$HERE/rpm/post_install.sh" 1
kill -0 "$host" 2>/dev/null || fail "the host's process was ended"
expect_file "$ROOT/proc/$host"
expect_no_file "$ROOT/proc/$mine"
expect_foreign "$DATA/dataset/frame.labels.json"

# QA-024: a config the program wrote ("download_dir": null, "cache_dir": "cache", ...) is merged,
# not copied: download_dir ends up as the data root and no key repeats (Config::load refuses
# duplicates). The frozen fixture is only read.
no_dup_keys() { # no_dup_keys FILE DOWNLOAD_DIR
  python3 -I - "$1" "$2" <<'PY' || fail "$1 repeats a key or lacks download_dir"
import json, sys
def hook(pairs):
    keys = [k for k, _ in pairs]
    assert len(keys) == len(set(keys)), "duplicate key: %s" % sorted(k for k in keys if keys.count(k) > 1)
    return dict(pairs)
doc = json.load(open(sys.argv[1]), object_pairs_hook=hook)
assert doc["download_dir"] == sys.argv[2], doc["download_dir"]
PY
}

setup "a program-written config (download_dir null) is merged with no repeated key"
rm -f "$DATA/blue_onyx_prism_config.json"
cp "$REPO/tests/data/0.2.0/config.json" "$OPT/blue_onyx_prism_config.json"
cat > "$WORK/seed" <<EOS
. "$OPT/scripts/systemd_common.sh"
bop_seed_config "$OPT" "$DATA" "$DATA/blue_onyx_prism_config.json" 1
EOS
PATH="$BIN:$PATH" sh "$WORK/seed" > "$OUT" 2>&1 || fail "seeding exited with $?: $(cat "$OUT")"
no_dup_keys "$DATA/blue_onyx_prism_config.json" "$DATA"
grep -q '"openvino_dir": "' "$DATA/blue_onyx_prism_config.json" || fail "bundled openvino_dir was not named"

setup "a config that already sets download_dir to a path is copied unchanged"
rm -f "$DATA/blue_onyx_prism_config.json"
printf '{\n  "download_dir": "/somewhere",\n  "port": 1\n}\n' > "$OPT/blue_onyx_prism_config.json"
PATH="$BIN:$PATH" sh "$WORK/seed" > "$OUT" 2>&1 || fail "seeding exited with $?: $(cat "$OUT")"
cmp -s "$OPT/blue_onyx_prism_config.json" "$DATA/blue_onyx_prism_config.json" || fail "a path-valued download_dir config was changed"

setup "launchd merge of the program-written config has no repeated key and valid JSON"
cp "$REPO/tests/data/0.2.0/config.json" "$WORK/launchd-src.json"
bash -c '
  set -euo pipefail
  DATA_DIR="$1"; LOG_DIR="$1/log"
  . "$2/scripts/launchd_common.sh"
  keys="$(bop_config_keys)"
  bop_merge_keys "$keys" "$3"
' _ "$DATA" "$REPO" "$WORK/launchd-src.json" > "$WORK/launchd-out.json" 2> "$OUT" || fail "launchd merge failed: $(cat "$OUT")"
no_dup_keys "$WORK/launchd-out.json" "$DATA"

# QA-128: scripts/install_common.sh, shared by the systemd and launchd flows, is strict POSIX sh:
# it parses and runs under dash (Debian's /bin/sh) where dash is installed, else under sh.
SH="$(command -v dash || command -v sh)"
expect_text() { # expect_text FILE TEXT: FILE holds exactly TEXT (plus its last newline)
  [ "$(cat "$1")" = "$2" ] || fail "$1 differs; got:
$(cat "$1")
want:
$2"
}

setup "install_common.sh and systemd_common.sh parse as POSIX sh"
for f in "$REPO/scripts/install_common.sh" "$REPO/scripts/systemd_common.sh"; do
  "$SH" -n "$f" || fail "$f does not parse under $SH"
done

# migrate SRC KEYS: bop_migrate_config SRC -> $WORK/migrated.json under $SH, its output in $OUT.
migrate() {
  rm -f "$WORK/migrated.json"
  PATH="$BIN:$PATH" "$SH" -c '. "$1"; bop_as_service() { "$@"; }; bop_migrate_config "$2" "$3" "$4" "$5"' _ \
    "$REPO/scripts/install_common.sh" "$1" "$WORK/migrated.json" "$2" "$DATA" > "$OUT" 2>&1 \
    || fail "bop_migrate_config exited with $?: $(cat "$OUT")"
}
KEYS_LINUX="  \"download_dir\": \"$DATA\",
  \"cache_dir\": \"$DATA/cache\","
KEYS_MAC="$KEYS_LINUX
  \"log_path\": \"$DATA/log\","

setup "bop_migrate_config without a source writes a fresh config"
migrate "" "$KEYS_LINUX"
expect_text "$WORK/migrated.json" "{
$KEYS_LINUX
  \"models_dir\": \"models\"
}"
migrate "$WORK/no-such.json" "$KEYS_LINUX"
expect_text "$WORK/migrated.json" "{
$KEYS_LINUX
  \"models_dir\": \"models\"
}"

setup "bop_migrate_config merges a program-written config and names what it added"
migrate "$REPO/tests/data/0.2.0/config.json" "$KEYS_LINUX"
no_dup_keys "$WORK/migrated.json" "$DATA"
expect_out "Moved the config to $WORK/migrated.json (download_dir, cache_dir and runtime dirs added)."
migrate "$REPO/tests/data/0.2.0/config.json" "$KEYS_MAC"
no_dup_keys "$WORK/migrated.json" "$DATA"
expect_out "(download_dir, cache_dir, log_path and runtime dirs added)."

setup "bop_migrate_config copies a config that sets download_dir and one it cannot merge"
printf '{\n  "download_dir": "/somewhere"\n}\n' > "$WORK/src.json"
migrate "$WORK/src.json" "$KEYS_LINUX"
cmp -s "$WORK/src.json" "$WORK/migrated.json" || fail "a path-valued download_dir config was changed"
expect_out "Copied $WORK/src.json to $WORK/migrated.json; it already sets download_dir: check that it points at $DATA."
printf '{"port": 1}\n' > "$WORK/src.json"
migrate "$WORK/src.json" "$KEYS_LINUX"
cmp -s "$WORK/src.json" "$WORK/migrated.json" || fail "a one-line config was changed"
expect_out "Add these keys to it by hand:"
expect_out "\"cache_dir\": \"$DATA/cache\","

setup "bop_print_urls names the config's ports (systemd wording) under POSIX sh"
printf '{\n  "port": 1234,\n  "https_port": 4321\n}\n' > "$WORK/ports.json"
PATH="$BIN:$PATH" "$SH" -c '. "$1"; bop_print_urls "$2" /x/blue-onyx-prism' _ \
  "$OPT/scripts/systemd_common.sh" "$WORK/ports.json" > "$WORK/urls" 2>&1 || fail "bop_print_urls failed: $(cat "$WORK/urls")"
expect_text "$WORK/urls" "Web UI:    https://<this machine>:4321/ (self-signed certificate; on the first visit,
           create the first account with the code that this prints:
           sudo -u blueonyx /x/blue-onyx-prism --config $WORK/ports.json setup-code)
Blue Iris: http://<this machine's IP>:1234 (plain HTTP, no account)"
printf '{}\n' > "$WORK/ports.json"
PATH="$BIN:$PATH" "$SH" -c '. "$1"; bop_print_urls "$2" /x/blue-onyx-prism' _ \
  "$OPT/scripts/systemd_common.sh" "$WORK/ports.json" > "$WORK/urls" 2>&1 || fail "bop_print_urls failed: $(cat "$WORK/urls")"
grep -q 'https://<this machine>:32169/' "$WORK/urls" || fail "default HTTPS port missing: $(cat "$WORK/urls")"
grep -q "http://<this machine's IP>:32168 " "$WORK/urls" || fail "default HTTP port missing: $(cat "$WORK/urls")"

setup "bop_print_urls reads only the first MiB of a config"
{ head -c 1048576 /dev/zero | tr '\0' ' '; printf '\n  "port": 9999,\n  "https_port": 9998\n'; } > "$WORK/huge.json"
PATH="$BIN:$PATH" "$SH" -c '. "$1"; bop_print_urls "$2" /x/blue-onyx-prism' _ \
  "$OPT/scripts/systemd_common.sh" "$WORK/huge.json" > "$WORK/urls" 2>&1 || fail "bop_print_urls failed: $(cat "$WORK/urls")"
grep -q 'https://<this machine>:32169/' "$WORK/urls" || fail "read past the first MiB: $(cat "$WORK/urls")"
grep -q "http://<this machine's IP>:32168 " "$WORK/urls" || fail "read past the first MiB: $(cat "$WORK/urls")"

setup "bop_print_urls in launchd wording"
printf '{\n  "port": 1234,\n  "https_port": 4321\n}\n' > "$WORK/ports.json"
bash -c 'set -euo pipefail; . "$1/scripts/launchd_common.sh"; bop_print_urls "$2" /x/blue-onyx-prism' _ \
  "$REPO" "$WORK/ports.json" > "$WORK/urls" 2>&1 || fail "launchd bop_print_urls failed: $(cat "$WORK/urls")"
expect_text "$WORK/urls" "Web UI:    https://localhost:4321/ (self-signed certificate; on the first visit,
           create the first account with the code that this prints:
           sudo -u _blueonyx /x/blue-onyx-prism --config $WORK/ports.json setup-code)
Blue Iris: http://<this Mac's IP>:1234 (plain HTTP, no account)"

# The zip flow (install_launchd.sh) carries an install-dir config over through bop_seed_config;
# the .pkg (no source) writes a fresh one.
setup "launchd bop_seed_config carries over the install-dir config with the runtime dirs"
cp "$REPO/tests/data/0.2.0/config.json" "$WORK/launchd-src.json"
PATH="$BIN:$PATH" bash -c '
  set -euo pipefail
  DATA_DIR="$1"; LOG_DIR="$1/log"; CONFIG="$1/launchd.json"
  . "$2/scripts/launchd_common.sh"
  bop_seed_config "  \"openvino_dir\": \"/p/openvino\"," "$3"
' _ "$DATA" "$REPO" "$WORK/launchd-src.json" > "$OUT" 2>&1 || fail "launchd seed failed: $(cat "$OUT")"
no_dup_keys "$DATA/launchd.json" "$DATA"
grep -q "\"log_path\": \"$DATA/log\"," "$DATA/launchd.json" || fail "log_path was not added"
grep -q '"openvino_dir": "/p/openvino",' "$DATA/launchd.json" || fail "openvino_dir was not added"
expect_out "(download_dir, cache_dir, log_path and runtime dirs added)."
expect_call "sudo -n -u _blueonyx -- chmod 0640 $DATA/launchd.json"
expect_no_call '^chown'
rm -f "$DATA/launchd.json"
PATH="$BIN:$PATH" bash -c '
  set -euo pipefail
  DATA_DIR="$1"; LOG_DIR="$1/log"; CONFIG="$1/launchd.json"
  . "$2/scripts/launchd_common.sh"
  bop_seed_config
' _ "$DATA" "$REPO" > "$OUT" 2>&1 || fail "launchd fresh seed failed: $(cat "$OUT")"
expect_text "$DATA/launchd.json" "{
$KEYS_MAC
  \"models_dir\": \"models\"
}"

# launchd COMMANDS [ARG]: run COMMANDS (ARG is their $7) after sourcing launchd_common.sh with this
# test's folders. It must end with the status LAUNCHD_STATUS.
LAUNCHD_STATUS=0
launchd() {
  local status=0
  PATH="$BIN:$PATH" bash -c '
    set -euo pipefail
    DATA_DIR="$1"; LOG_DIR="$4/var/log/bop"; STDOUT_DIR="$4/var/log/bop-launchd"; CONFIG="$1/launchd.json"
    WAS_UP_MARK="$4/was-up"; PLIST_DST="$4/new.plist"; OLD_PLIST="$4/old.plist"; NEWSYSLOG_CONF="$4/newsyslog.conf"
    . "$2/scripts/launchd_common.sh"
    BOP_ACCOUNT="$5"; BOP_ACCOUNT_GROUP="$6"
    eval "$3"' _ "$DATA" "$REPO" "$1" "$ROOT" "$ME" "$MY_GROUP" "${2:-}" > "$OUT" 2>&1 || status=$?
  [ "$status" = "$LAUNCHD_STATUS" ] || fail "launchd: '$1' exited with $status: $(cat "$OUT")"
}

# The old config of the program folder, which an earlier install gave to the service account.
for link in "ln -s" ln; do
  setup "an old config made with '$link' is read as the account, never by root"
  echo '{"secret": 1}' > "$ROOT/secret.json"
  stub sudo 'shift 4; [ "$1" != cat ] || exit 1; exec "$@"' # as for a file of another account
  $link "$ROOT/secret.json" "$OPT/blue_onyx_prism_config.json"
  launchd 'bop_seed_config "" "$7"' "$OPT/blue_onyx_prism_config.json"
  expect_out 'Could not read'
  if grep -q secret "$DATA/launchd.json"; then fail "its target was copied into the data root"; fi
  grep -q '"download_dir"' "$DATA/launchd.json" || fail "no fresh config"
done
stub_sudo

setup "models of the program folder are copied by the account, and no link is followed"
mkdir -p "$OPT/models/sub dir" "$DATA/models"
echo new > "$OPT/models/a.onnx"
echo mine > "$DATA/models/a.onnx"
echo b > "$OPT/models/sub dir/b.onnx"
echo n > "$OPT/models/two
lines.onnx"
echo secret > "$ROOT/secret.onnx"
ln -s "$ROOT/secret.onnx" "$OPT/models/link.onnx"
ln "$ROOT/secret.onnx" "$OPT/models/hard.onnx"
# What the user moved to another disk and linked, one of them not there now.
echo big > "$ROOT/big.onnx"
ln -s "$ROOT/big.onnx" "$DATA/models/own.onnx"
ln -s "$ROOT/no-such-disk.onnx" "$DATA/models/gone.onnx"
echo new > "$OPT/models/own.onnx"
echo new > "$OPT/models/gone.onnx"
launchd 'bop_copy_models "$7" "$DATA_DIR/models"' "$OPT/models"
expect_text "$DATA/models/a.onnx" mine
for l in own.onnx gone.onnx; do [ -L "$DATA/models/$l" ] || fail "the link $l of the data root was replaced"; done
expect_text "$ROOT/big.onnx" big
expect_text "$DATA/models/sub dir/b.onnx" b
expect_text "$DATA/models/two
lines.onnx" n
[ -L "$DATA/models/link.onnx" ] || fail "the link was not copied as a link"
expect_text "$DATA/models/hard.onnx" secret # the account can read it, and read it itself
[ "$(grep -c '^sudo' "$CALLS")" = 2 ] || fail "expected the account to write, and to read the file with two names"
mv "$DATA/models/hard.onnx" "$ROOT/copied.onnx"
stub sudo 'shift 4; case "$3" in *"find . "*) exit 1 ;; esac; exec "$@"' # the account cannot read it
launchd 'bop_copy_models "$7" "$DATA_DIR/models" || echo left' "$OPT/models"
expect_out '^left$'
expect_no_file "$DATA/models/hard.onnx"
stub_sudo

setup "launchd: the daemon is stopped first, and stdout.log is made in root's folder"
touch "$WORK/jobs/com.blueonyx.prism" "$WORK/jobs/com.blueonyx.openvino" "$ROOT/old.plist"
mkdir -p "$ROOT/var/log/bop" "$ROOT/outside"
echo "root's" > "$ROOT/outside/target"
chmod 0600 "$ROOT/outside/target"
foreign "$ROOT/outside/target" "$DATA/dataset/frame.labels.json"
ln -s "$ROOT/outside/target" "$ROOT/var/log/bop/stdout.log"
spawn; mine=$!
spawn; other_uid=$!
proc_entry "$mine" 990 "$mine" S
proc_entry "$other_uid" 991 "$other_uid" S
launchd 'bop_stop_service; bop_prepare_dirs; bop_install_newsyslog; bop_seed_config; bop_bootstrap'
expect_no_file "$ROOT/proc/$mine"
expect_file "$ROOT/proc/$other_uid"
expect_order 'launchctl bootout system/com.blueonyx.prism' 'chown -h'
expect_order 'launchctl bootout system/com.blueonyx.openvino' 'chown -h'
expect_order 'chown -h' '^install -d'
expect_order 'chown -h' 'launchctl bootstrap'
expect_ours "$DATA/dataset/frame.labels.json"
expect_foreign "$ROOT/outside/target"
[ -n "$(find "$ROOT/outside/target" -perm 0600)" ] || fail "the mode of the old stdout.log's target changed"
expect_text "$ROOT/outside/target" "root's"
expect_file "$ROOT/var/log/bop-launchd/stdout.log"
expect_call "install -d -o root -g wheel -m 0755 $ROOT/var/log/bop-launchd"
expect_call "chown _blueonyx:_blueonyx $ROOT/var/log/bop-launchd/stdout.log"
if called "^chown.*$ROOT/var/log/bop/"; then fail "root changed a file in the daemon's log folder by its path"; fi
grep -q "^$ROOT/var/log/bop-launchd/stdout.log " "$ROOT/newsyslog.conf" || fail "newsyslog rotates another file: $(cat "$ROOT/newsyslog.conf")"
expect_no_file "$ROOT/old.plist"

setup "launchd: an existing stdout.log keeps its content"
mkdir -p "$ROOT/var/log/bop-launchd"
echo kept > "$ROOT/var/log/bop-launchd/stdout.log"
launchd 'bop_stop_service; bop_prepare_dirs'
expect_text "$ROOT/var/log/bop-launchd/stdout.log" kept

for up in 1 0; do
  setup "launchd: an install that fails half-way (the daemon was loaded: $up)"
  [ "$up" = 0 ] || touch "$WORK/jobs/com.blueonyx.prism"
  LAUNCHD_STATUS=7
  launchd 'trap bop_start_again EXIT; bop_stop_service; (exit 7); bop_prepare_dirs'
  LAUNCHD_STATUS=0
  expect_no_call '^install -d'
  if [ "$up" = 1 ]; then
    expect_order 'launchctl bootout system/com.blueonyx.prism' 'launchctl bootstrap system'
  else
    expect_no_call 'launchctl bootstrap'
  fi
done

# The .pkg's preinstall stops the daemon before the postinstall looks.
for up in 1 0; do
  setup "macOS package: an install that fails half-way (the daemon was loaded: $up)"
  if [ "$up" = 1 ]; then touch "$WORK/jobs/com.blueonyx.prism"; else mkdir "$ROOT/was-up"; fi
  sed "s#^MARK=.*#MARK='$ROOT/was-up'#" "$REPO/packaging/macos/scripts/preinstall" > "$WORK/script"
  PATH="$BIN:$PATH" bash "$WORK/script" > "$OUT" 2>&1 || fail "preinstall exited with $?"
  expect_no_file "$WORK/jobs/com.blueonyx.prism"
  LAUNCHD_STATUS=7
  launchd 'trap bop_start_again EXIT; bop_stop_service; (exit 7); bop_prepare_dirs'
  LAUNCHD_STATUS=0
  if [ "$up" = 1 ]; then expect_call 'launchctl bootstrap system'; else expect_no_call 'launchctl bootstrap'; fi
  expect_no_file "$ROOT/was-up"
done

# An archive must not unpack files that others may change, whatever the build machine's umask was.
setup "pack-archive.sh checks owners and modes"
mkdir -p "$WORK/pack/good/d" "$WORK/pack/bad"
: > "$WORK/pack/good/d/f"
ln -s f "$WORK/pack/good/d/link"
: > "$WORK/pack/bad/f"
chmod 0755 "$WORK/pack/good" "$WORK/pack/good/d" "$WORK/pack/bad"
bash "$REPO/packaging/release/pack-archive.sh" "$WORK/pack/good" > "$OUT" 2>&1 || fail "a good folder was refused: $(cat "$OUT")"
chmod 0666 "$WORK/pack/bad/f"
tar -czf "$WORK/pack/bad.tar.gz" -C "$WORK/pack" bad
if bash "$REPO/packaging/release/pack-archive.sh" --check "$WORK/pack/bad.tar.gz" > "$OUT" 2>&1; then fail "a wrong owner and mode passed"; fi
bash "$REPO/packaging/release/pack-archive.sh" "$WORK/pack/bad" > "$OUT" 2>&1 || fail "a file others may write was not corrected: $(cat "$OUT")"
for mode in 4755 2755; do
  chmod "$mode" "$WORK/pack/bad/f"
  if bash "$REPO/packaging/release/pack-archive.sh" "$WORK/pack/bad" > "$OUT" 2>&1; then fail "a file with mode $mode was packed"; fi
done

[ "$failed" -eq 0 ] || exit 1
echo "scriptlet checks passed"
