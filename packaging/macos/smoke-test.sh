#!/usr/bin/env bash
# Install the pkg, check the daemon answers (plain HTTP and the web UI's HTTPS, the setup code), the uninstaller app and the tray app are in place, uninstall keeping
# the data (program and app gone, data kept, a seeded dataset file included), reinstall over it with
# the account's id changed (the data follows and survives; no file of root's that a link in the data
# or log folder names does), then purge. For a macOS CI runner
# (passwordless sudo). Usage: packaging/macos/smoke-test.sh <pkg>
set -euo pipefail

PKG="${1:?Usage: $0 <pkg>}"
DATA=/usr/local/var/blue-onyx-prism
CONFIG="$DATA/blue_onyx_prism_config.json"
# Stands for what no download brings back (dataset frames, reviewed labels, training runs). In a
# folder of its own: nothing the service prunes walks it.
SEED="$DATA/dataset/smoke-test/frame.labels.json"
# A frame, and its second name (a hard link) as the training area makes one in an export.
FRAME="$DATA/dataset/smoke-test/frame.jpg"
EXPORTED="$DATA/training/exports/smoke-test/frame.jpg"
# Files of root's, outside the data root but on its volume, that links planted in the data and log
# folders name: no install may change their owner or mode.
TARGETS=/usr/local/bop-smoke-targets
LOGS=/var/log/blue-onyx-prism
# stdout.log, in a folder of root's (newsyslog rotates it as root).
STDOUT_DIR=/var/log/blue-onyx-prism-launchd
PROG=/usr/local/blue-onyx-prism
APP="/Applications/Uninstall Blue Onyx Prism.app"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
fail() {
  echo "SMOKE TEST FAILED: $*" >&2
  # Why the daemon stopped: a restart count alone says nothing.
  sudo launchctl print system/com.blueonyx.prism 2>&1 \
    | grep -E '^\s*(state|runs|pid|last exit|immediate reason|job state)' >&2 || true
  id _blueonyx >&2 || true
  sudo ls -ldn "$DATA" "$CONFIG" >&2 || true
  for dir in "$LOGS" "$STDOUT_DIR"; do
    sudo sh -c 'cd "$1" && ls -la && for f in $(ls -t | head -3); do echo "== $1/$f"; tail -n 40 "$f"; done' _ "$dir" >&2 || true
  done
  exit 1
}

# The daemon is loaded, owns its config and comes up ready, started once.
check_daemon() {
  sudo launchctl print system/com.blueonyx.prism >/dev/null || fail "daemon not loaded"
  sudo test -f "$CONFIG" || fail "config $CONFIG missing"
  local owner
  owner="$(sudo stat -f %Su "$CONFIG")"
  [ "$owner" = "_blueonyx" ] || fail "config owned by $owner, expected _blueonyx"

  local code=000
  for _ in $(seq 1 60); do
    code="$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:32168/v1/status || true)"
    case "$code" in 200 | 503) break ;; esac
    sleep 2
  done
  case "$code" in 200 | 503) echo "/v1/status answered $code" ;; *) fail "/v1/status answered $code within 120 s" ;; esac

  # Ready means the downloaded runtime loads and the model serves; launchd must not have had to
  # restart the daemon (KeepAlive would hide a crash loop behind an answering port).
  for _ in $(seq 1 180); do
    code="$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:32168/v1/status || true)"
    [ "$code" = 200 ] && break
    sleep 2
  done
  [ "$code" = 200 ] || fail "/v1/status not ready (200) within 6 min, last answer $code"
  local runs
  runs="$(sudo launchctl print system/com.blueonyx.prism | awk '/^\truns = / { print $3 }')"
  [ "$runs" = 1 ] || fail "the daemon was started $runs times (expected 1)"
  echo "daemon ready, started once"
  [ "$(sudo stat -f '%Su:%Sg %Lp' "$STDOUT_DIR")" = "root:wheel 755" ] || fail "$STDOUT_DIR is not root's, 755"
  [ "$(sudo stat -f '%Su:%Sg %Lp' "$STDOUT_DIR/stdout.log")" = "_blueonyx:_blueonyx 640" ] || fail "$STDOUT_DIR/stdout.log is not _blueonyx's, 640"
  grep -q "^$STDOUT_DIR/stdout.log " /etc/newsyslog.d/blue-onyx-prism.conf || fail "newsyslog does not rotate $STDOUT_DIR/stdout.log"

  # The web UI: HTTPS on 32169 behind a sign-in, the plain port sends browsers there.
  "$REPO/scripts/ci/check_https.sh" 32168 32169 || fail "the HTTPS port"
  # No account yet: the daemon made the one-time setup code in its private auth folder, and
  # `setup-code` (as the daemon's account, with its config) prints it.
  [ "$(sudo stat -f '%Lp %Su' "$DATA/auth")" = "700 _blueonyx" ] || fail "$DATA/auth is not 0700 _blueonyx"
  [ "$(sudo stat -f '%Lp %Su' "$DATA/auth/setup-code")" = "600 _blueonyx" ] || fail "no 0600 setup-code file in $DATA/auth"
  local out
  out="$(cd / && sudo -u _blueonyx "$PROG/blue-onyx-prism" --config "$CONFIG" setup-code)" || fail "setup-code failed"
  echo "$out" | grep -Eq '^Setup code: [A-Z2-7-]{20,}' || fail "setup-code printed no code"
  echo "setup-code prints a code"
}

sudo installer -pkg "$PKG" -target / -verbose
check_daemon

[ -d "$APP" ] || fail "$APP missing"
codesign --verify --strict "$APP" || fail "$APP has an invalid signature"
[ "$(/usr/libexec/PlistBuddy -c 'Print :CFBundleIdentifier' "$APP/Contents/Info.plist")" = com.blueonyx.prism.uninstaller ] \
  || fail "$APP has the wrong bundle id"

TRAY_APP="/Applications/Blue Onyx Prism.app"
TRAY_PLIST=/Library/LaunchAgents/com.blueonyx.prism.tray.plist
[ -d "$TRAY_APP" ] || fail "$TRAY_APP missing"
[ -x "$TRAY_APP/Contents/MacOS/blue-onyx-prism-tray" ] || fail "tray executable missing in $TRAY_APP"
codesign --verify --strict "$TRAY_APP" || fail "$TRAY_APP has an invalid signature"
[ "$(/usr/libexec/PlistBuddy -c 'Print :CFBundleIdentifier' "$TRAY_APP/Contents/Info.plist")" = com.blueonyx.prism.tray ] \
  || fail "$TRAY_APP has the wrong bundle id"
[ "$(/usr/libexec/PlistBuddy -c 'Print :LSUIElement' "$TRAY_APP/Contents/Info.plist")" = true ] \
  || fail "$TRAY_APP is not LSUIElement"
[ -f "$TRAY_PLIST" ] || fail "$TRAY_PLIST missing"
plutil -lint "$TRAY_PLIST" >/dev/null || fail "$TRAY_PLIST is not a valid plist"

sudo install -d -o _blueonyx -g _blueonyx "$DATA/dataset" "$(dirname "$SEED")"
sudo sh -c "echo 'reviewed labels' > '$SEED'"
sudo install -d -o _blueonyx -g _blueonyx "$DATA/training" "$DATA/training/exports" "$(dirname "$EXPORTED")"
echo frame | sudo tee "$FRAME" >/dev/null
sudo chown _blueonyx:_blueonyx "$SEED" "$FRAME"
sudo ln "$FRAME" "$EXPORTED"

# What the app runs for "Keep My Data".
sudo "$PROG/scripts/uninstall_launchd.sh"
[ ! -e "$PROG" ] || fail "$PROG left behind"
[ ! -e "$APP" ] || fail "$APP left behind"
[ ! -e "$TRAY_APP" ] || fail "$TRAY_APP left behind"
[ ! -e "$TRAY_PLIST" ] || fail "$TRAY_PLIST left behind"
sudo test -f "$CONFIG" || fail "config deleted without --purge"
sudo test -f "$SEED" || fail "$SEED deleted without --purge"
dscl . -read /Users/_blueonyx >/dev/null 2>&1 || fail "account _blueonyx deleted without --purge"

# A reinstall picks the data up, at once.
sudo installer -pkg "$PKG" -target / -verbose
check_daemon
sudo test -f "$SEED" || fail "$SEED lost over the reinstall"
sudo "$PROG/scripts/uninstall_launchd.sh"
sudo test -f "$SEED" || fail "$SEED deleted by the second uninstall"

# Then with the account's id changed meanwhile (deleted by hand and made again): the daemon must
# own and read what the old id wrote. The kernel refuses a bind while a socket of the port belongs
# to another uid, and the old daemon's closed connections stay in TIME_WAIT (2 MSL, nominally 30 s,
# longer on a busy VM: a fixed 35 s sleep once lost by a second), so wait until the ports have no
# sockets left: launchd would otherwise restart the daemon until they are gone (the HTTPS port
# would only be retried in the background, and the check above waits a minute at most).
port_sockets() { netstat -an -p tcp | awk '$4 ~ /[.:]3216[89]$/' | wc -l | tr -d ' '; }
echo "sockets on ports 32168 and 32169 after the uninstall: $(port_sockets)"
waited=0
until [ "$(port_sockets)" = 0 ]; do
  [ "$waited" -lt 120 ] || { netstat -an -p tcp | awk '$4 ~ /[.:]3216[89]$/' >&2; fail "ports 32168/32169 still have sockets after ${waited} s"; }
  sleep 1
  waited=$((waited + 1))
done
echo "ports 32168 and 32169 free after ${waited} s"
new_uid=""
for i in $(seq 499 -1 300); do
  if ! dscl . -list /Users UniqueID | awk -v id="$i" '$2 == id { f = 1 } END { exit !f }'; then new_uid="$i"; break; fi
done
[ -n "$new_uid" ] || fail "no free id below 500"
sudo dscl . -create /Users/_blueonyx UniqueID "$new_uid"
sudo dscacheutil -flushcache
# Links to files of root's, as the service account could have left them.
sudo install -d -m 0755 "$TARGETS"
for t in linked hard log config; do
  echo "root: $t" | sudo tee "$TARGETS/$t" >/dev/null
  sudo chmod 0600 "$TARGETS/$t"
done
sudo ln -s "$TARGETS/linked" "$DATA/dataset/smoke-test/link"
sudo ln "$TARGETS/hard" "$DATA/dataset/smoke-test/hard"
# At the place where versions up to 0.2.0 had stdout.log.
sudo rm -f "$LOGS/stdout.log"
sudo ln -s "$TARGETS/log" "$LOGS/stdout.log"
check_targets() { # check_targets WHAT
  local t
  for t in linked hard log config; do
    [ "$(sudo stat -f '%u:%g %Lp' "$TARGETS/$t")" = "0:0 600" ] || fail "$1 changed $TARGETS/$t: $(sudo ls -ln "$TARGETS/$t")"
    [ "$(sudo cat "$TARGETS/$t")" = "root: $t" ] || fail "$1 wrote to $TARGETS/$t"
  done
}
sudo chown root:wheel "$TARGETS"/*
sudo installer -pkg "$PKG" -target / -verbose
check_daemon
[ "$(sudo stat -f %u "$SEED")" = "$new_uid" ] || fail "$SEED was not given to the new id $new_uid"
[ "$(sudo cat "$SEED")" = "reviewed labels" ] || fail "$SEED changed over the reinstall"
for f in "$FRAME" "$EXPORTED"; do
  [ "$(sudo stat -f '%u %l' "$f")" = "$new_uid 2" ] || fail "$f (two names, both in the data) was not given to the new id $new_uid"
done
check_targets "the reinstall"

# The postinstall's steps over a config that links to a file of root's, with the daemon stopped (it
# could not start with that config) and loaded again after the config is back.
sudo bash -c '
  set -euo pipefail
  . "$1/scripts/launchd_common.sh"
  bop_stop_service
  mv "$CONFIG" "$CONFIG.aside"
  ln -s "$2/config" "$CONFIG"
  bop_prepare_dirs
  bop_seed_config
  rm "$CONFIG"
  mv "$CONFIG.aside" "$CONFIG"
  bop_bootstrap' _ "$PROG" "$TARGETS" || fail "the install steps failed for a config they cannot use"
check_targets "an install over a config that is a link"

# What the app runs for "Delete Everything".
sudo "$PROG/scripts/uninstall_launchd.sh" --purge
[ ! -e "$PROG" ] || fail "$PROG left behind"
[ ! -e "$DATA" ] || fail "data root left behind"
check_targets "the purge"
sudo rm -rf /usr/local/bop-smoke-targets

if sudo launchctl print system/com.blueonyx.prism >/dev/null 2>&1; then fail "daemon still loaded"; fi
[ ! -e /Library/LaunchDaemons/com.blueonyx.prism.plist ] || fail "plist still present"
if dscl . -read /Users/_blueonyx >/dev/null 2>&1; then fail "account _blueonyx still present"; fi
if pkgutil --pkg-info com.blueonyx.prism >/dev/null 2>&1; then fail "receipt still present"; fi
left="$(sudo find /Applications /Library /usr/local /private/etc /private/var/db/receipts /private/var/log \
  \( -iname '*blue-onyx-prism*' -o -iname '*blueonyx*' -o -iname 'Blue Onyx Prism*' -o -iname 'Uninstall Blue Onyx Prism*' \) \
  -not -path '/private/var/log/install.log*' 2>/dev/null || true)"
[ -z "$left" ] || fail "left behind after the purge: $left"
echo "Smoke test passed."
