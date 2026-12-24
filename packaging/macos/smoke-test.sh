#!/usr/bin/env bash
# Install the pkg, check the daemon answers (plain HTTP and the web UI's HTTPS, the setup code), the uninstaller app and the tray app are in place, uninstall keeping
# the data (program and app gone, data kept, a seeded dataset file included), reinstall over it with
# the account's id changed (the data follows and survives; no file of root's that a link in the data
# or log folder names does), then purge. For a macOS CI runner
# (passwordless sudo). Usage: packaging/macos/smoke-test.sh <pkg>
set -euo pipefail

PKG="${1:?Usage: $0 <pkg>}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=packaging/unix-test-lib.sh
. "$REPO/packaging/unix-test-lib.sh"
# Stands for what no download brings back (dataset frames, reviewed labels, training runs). In a
# folder of its own: nothing the service prunes walks it.
SEED="$DATA/dataset/smoke-test/frame.labels.json"
# A frame, and its second name (a hard link) as the training area makes one in an export.
FRAME="$DATA/dataset/smoke-test/frame.jpg"
EXPORTED="$DATA/training/exports/smoke-test/frame.jpg"
# Files of root's, outside the data root but on its volume, that links planted in the data and log
# folders name: no install may change their owner or mode.
TARGETS=/usr/local/bop-smoke-targets
APP="/Applications/Uninstall Blue Onyx Prism.app"
fail() { echo "SMOKE TEST FAILED: $*" >&2; service_logs >&2; exit 1; }

sudo installer -pkg "$PKG" -target / -verbose
check_service "after the install"
check_leftovers_scan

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
check_service "after the reinstall"
sudo test -f "$SEED" || fail "$SEED lost over the reinstall"
sudo "$PROG/scripts/uninstall_launchd.sh"
sudo test -f "$SEED" || fail "$SEED deleted by the second uninstall"

# Then with the account's id changed meanwhile (deleted by hand and made again): the daemon must
# own and read what the old id wrote. Not before the old id's connections are gone.
wait_ports_free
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
check_service "after the reinstall with another account id"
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
if account_exists; then fail "account or group _blueonyx still present"; fi
if pkgutil --pkg-info com.blueonyx.prism >/dev/null 2>&1; then fail "receipt still present"; fi
left="$(leftovers)"
[ -z "$left" ] || fail "left behind after the purge: $left"
echo "Smoke test passed."
