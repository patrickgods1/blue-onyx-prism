#!/usr/bin/env bash
# Upgrade test (CI only: it changes the machine, needs passwordless sudo): install the published
# OLD package, seed what a user has (a config edit, `allow_remote_admin: true`, a reviewed label
# file and its frame, a training runs.json), upgrade to the NEW package and check the service is
# up on the new binary (the retired `allow_remote_admin` is no reason to refuse the config), the
# API token was rotated once for it, the web UI answers over HTTPS in setup mode, it answers a
# detection, and every seeded file and the config edit are still there, unchanged. The label
# file is seeded root-owned, as `sudo cp` leaves it: the upgrade must hand it to the service user
# (RR-U6), its content unchanged. Ends with a purge.
# Linux (.deb, systemd) and macOS (.pkg, launchd). Called by packaging/upgrade-test.sh.
# Usage: packaging/upgrade-test-unix.sh <old installer> <new installer> <new blue-onyx-prism binary>
set -euo pipefail

if [ $# -ne 3 ]; then
  echo "Usage: $0 <old installer> <new installer> <new blue-onyx-prism binary>" >&2
  exit 2
fi
OLD="$1"
NEW="$2"
NEW_BIN="$3"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=packaging/unix-test-lib.sh
. "$ROOT/packaging/unix-test-lib.sh"

fail() { echo "UPGRADE TEST FAILED: $*" >&2; service_logs >&2; exit 1; }

case "$(uname -s)" in
  Linux)
    install_pkg() { # install_pkg FILE [--reinstall]
      sudo DEBIAN_FRONTEND=noninteractive apt-get install -y ${2:-} "$1"
    }
    purge() { sudo DEBIAN_FRONTEND=noninteractive apt-get purge -y blue-onyx-prism; }
    pkg_version() { dpkg-query -W -f='${Version}' blue-onyx-prism 2>/dev/null || echo none; }
    ;;
  Darwin)
    install_pkg() { sudo installer -pkg "$1" -target /; }
    purge() { sudo "$PROG/scripts/uninstall_launchd.sh" --purge; }
    pkg_version() { pkgutil --pkg-info com.blueonyx.prism 2>/dev/null | awk '/^version:/ { print $2 }' || echo none; }
    ;;
esac

echo "== install the published package: $OLD"
if [ "$(uname -s)" = Linux ]; then "$RETRY" 4 20 sudo apt-get update -qq; fi
install_pkg "$OLD"
echo "installed version $(pkg_version)"
wait_ready "on the old version"

echo "== seed a user's data (the service stopped)"
svc_stop
[ -n "$(timeout_value)" ] || fail "$CONFIG has no request_timeout_secs to edit (the old service writes every key on its first start)"
# Remote admin on, as many 0.2 installs have it: the new version retires the key (read, warned,
# never written) and must still start.
config_set allow_remote_admin true
seed_user_data upgrade-test
svc_start
wait_ready "on the old version, with the seeded data"
remember_user_data
old_pid="$(svc_pid)"
[ -n "$old_pid" ] && [ "$old_pid" != 0 ] || fail "no service process before the upgrade"

echo "== upgrade to $NEW"
reinstall=""
if [ "$(uname -s)" = Linux ] && [ "$(dpkg-deb -f "$NEW" Version)" = "$(pkg_version)" ]; then
  # Same version (main between releases): apt would skip the file without --reinstall. dpkg runs
  # the same maintainer scripts as on an upgrade (prerm upgrade, postinst configure <old>).
  echo "the new package has the installed version $(pkg_version): reinstalling"
  reinstall=--reinstall
fi
install_pkg "$NEW" $reinstall
echo "installed version $(pkg_version)"
[ "$(sha "$PROG/blue-onyx-prism")" = "$(sha "$NEW_BIN")" ] || fail "$PROG/blue-onyx-prism is not the new binary $NEW_BIN"
wait_ready "after the upgrade"
new_pid="$(svc_pid)"
[ -n "$new_pid" ] && [ "$new_pid" != 0 ] || fail "no service process after the upgrade"
[ "$new_pid" != "$old_pid" ] || fail "the service process is still $old_pid: the upgrade did not restart it on the new binary"
[ "$(svc_restarts)" = 0 ] || fail "the service restarted $(svc_restarts) times after the upgrade"
echo "service up on the new binary (pid $old_pid -> $new_pid), no restarts"

echo "== the retired allow_remote_admin, the API token and the web UI"
# The token the old version may have sent over plain HTTP was rotated once (marker), into the
# protected auth folder; no account exists, so the service is in setup mode (setup code made).
sudo test -f "$DATA/auth/.token-rotated-v1" || fail "no $DATA/auth/.token-rotated-v1: the API token was not rotated for allow_remote_admin"
sudo test -f "$DATA/auth/admin-token" || fail "no API token in $DATA/auth"
sudo test -f "$DATA/auth/setup-code" || fail "no setup code in $DATA/auth: the service is not in setup mode"
"$ROOT/scripts/ci/check_https.sh" 32168 32169 || fail "the web UI over HTTPS after the upgrade"

echo "== a detection"
check_detection

echo "== the user's data"
check_user_data "after the upgrade"

echo "== purge"
purge
echo "UPGRADE TEST PASSED ($(basename "$OLD") -> $(basename "$NEW"))"
