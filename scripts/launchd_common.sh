#!/usr/bin/env bash
# Shared helpers for the Blue Onyx Prism macOS launchd install: sourced by scripts/install_launchd.sh
# (zip flow) and by the .pkg postinstall (packaging/macos). Source it, do not run it. It sets no
# shell options; the caller is expected to run with `set -euo pipefail`. Functions print errors to
# stderr and `exit 1` (they are meant for install scripts).

DATA_DIR="${DATA_DIR:-/usr/local/var/blue-onyx-prism}"
LOG_DIR="${LOG_DIR:-/var/log/blue-onyx-prism}"
# The folder of stdout.log, which newsyslog rotates as root: root's own and outside LOG_DIR, the
# daemon's, where the daemon could put a link in the file's place. The daemon only writes the file.
# Keep equal to deploy/com.blueonyx.prism.plist and STDOUT_LOG in src/service_ctl/macos.rs.
STDOUT_DIR="${STDOUT_DIR:-/var/log/blue-onyx-prism-launchd}"
CONFIG="${CONFIG:-$DATA_DIR/blue_onyx_prism_config.json}"
SVC="${SVC:-_blueonyx}"
PLIST_DST="${PLIST_DST:-/Library/LaunchDaemons/com.blueonyx.prism.plist}"
NEWSYSLOG_CONF="${NEWSYSLOG_CONF:-/etc/newsyslog.d/blue-onyx-prism.conf}"
# Made by packaging/macos/scripts/preinstall.
WAS_UP_MARK="${WAS_UP_MARK:-/var/run/com.blueonyx.prism.was-up}"
OLD_LABEL=com.blueonyx.openvino
OLD_PLIST="${OLD_PLIST:-/Library/LaunchDaemons/$OLD_LABEL.plist}"
TRAY_LABEL="${TRAY_LABEL:-com.blueonyx.prism.tray}"
TRAY_PLIST="${TRAY_PLIST:-/Library/LaunchAgents/$TRAY_LABEL.plist}"

# The steps inside the data root, the config migration and the printed addresses: shared with the
# Linux flows.
# shellcheck source=scripts/install_common.sh
. "$(dirname "${BASH_SOURCE[0]}")/install_common.sh"
# What bop_print_urls prints: the account of the `setup-code` line and the host placeholders.
BOP_URL_USER="$SVC"
BOP_URL_WEB_HOST="localhost"
BOP_URL_IRIS_HOST="<this Mac's IP>"

BOP_ACCOUNT="$SVC"
BOP_ACCOUNT_GROUP="$SVC"
BOP_SYSTEM_IDS=500

# bop_as_service CMD...: see install_common.sh. sudo needs neither a login shell nor, from root, a
# password (-n: never ask).
bop_as_service() { (cd / && sudo -n -u "$BOP_ACCOUNT" -- "$@"); }

# bop_account_pids UID: see install_common.sh (by effective or real id; a zombie is gone).
bop_account_pids() {
  ps -axo pid=,uid=,ruid=,stat= | awk -v uid="$1" '($2 == uid || $3 == uid) && $4 !~ /^Z/ { print $1 }'
}

# bop_daemon_down LABEL: unload a daemon and wait until it has exited. bootout returns before
# that: the plist's ExitTimeOut is 75 s, so up to 80 s here. Fails when launchd still has the job.
bop_daemon_down() {
  local i
  launchctl print "system/$1" >/dev/null 2>&1 || return 0
  launchctl bootout "system/$1" 2>/dev/null || true
  for i in $(seq 1 80); do
    launchctl print "system/$1" >/dev/null 2>&1 || return 0
    sleep 1
  done
  echo "$1 is still loaded $i s after bootout; check 'launchctl print system/$1'." >&2
  return 1
}

# Before anything is done in the data root: stop the daemon and the pre-rename one (Blue Onyx
# OpenVINO, removed later by bop_bootstrap), then end what else runs as the account. Sets
# BOP_WAS_UP=1 when launchd had the daemon, or when the .pkg's preinstall, which stops it first,
# left its mark (a folder in /var/run, so the next boot forgets an install that was given up), and
# BOP_ACCOUNT_IDLE as bop_end_processes does. Never fails.
bop_stop_service() {
  local down=1
  BOP_WAS_UP=0
  if launchctl print system/com.blueonyx.prism >/dev/null 2>&1; then BOP_WAS_UP=1; fi
  if rmdir "$WAS_UP_MARK" 2>/dev/null; then BOP_WAS_UP=1; fi
  bop_daemon_down com.blueonyx.prism || down=0
  bop_daemon_down "$OLD_LABEL" || down=0
  bop_end_processes
  if [ "$down" -eq 0 ]; then BOP_ACCOUNT_IDLE=0; fi
}

# Load the daemon that bop_stop_service stopped, when there was one. For the EXIT trap: an install
# that fails half-way leaves the old daemon running, as it found it.
bop_start_again() {
  [ "${BOP_WAS_UP:-0}" = 1 ] || return 0
  BOP_WAS_UP=0
  launchctl bootstrap system "$PLIST_DST" || echo "Could not load $PLIST_DST again." >&2
}

# Role account _blueonyx (hidden, no shell, no password) with a group of the same name; one free
# id below 500 serves as both UID and GID.
# (awk reads its whole input: `grep -q` would exit early and fail the pipe under pipefail.)
bop_uid_taken() { dscl . -list /Users UniqueID | awk -v id="$1" '$2 == id { f = 1 } END { exit !f }'; }
bop_gid_taken() { dscl . -list /Groups PrimaryGroupID | awk -v id="$1" '$2 == id { f = 1 } END { exit !f }'; }

bop_create_account() {
  local gid uid i
  if dscl . -read "/Groups/$SVC" PrimaryGroupID >/dev/null 2>&1; then
    gid="$(dscl . -read "/Groups/$SVC" PrimaryGroupID | awk '{print $2}')"
  else
    gid=""
  fi
  if ! dscl . -read "/Users/$SVC" >/dev/null 2>&1; then
    uid=""
    if [ -n "$gid" ] && ! bop_uid_taken "$gid"; then
      uid="$gid"
    else
      for i in $(seq 499 -1 300); do
        if ! bop_uid_taken "$i" && ! bop_gid_taken "$i"; then uid="$i"; break; fi
      done
    fi
    if [ -z "$uid" ]; then
      echo "No free UID/GID below 500 for $SVC." >&2
      exit 1
    fi
    if [ -z "$gid" ]; then
      gid="$uid"
      dscl . -create "/Groups/$SVC"
      dscl . -create "/Groups/$SVC" PrimaryGroupID "$gid"
      dscl . -create "/Groups/$SVC" RealName "Blue Onyx Prism"
      dscl . -create "/Groups/$SVC" Password '*'
    fi
    dscl . -create "/Users/$SVC"
    dscl . -create "/Users/$SVC" UniqueID "$uid"
    dscl . -create "/Users/$SVC" PrimaryGroupID "$gid"
    dscl . -create "/Users/$SVC" UserShell /usr/bin/false
    dscl . -create "/Users/$SVC" NFSHomeDirectory "$DATA_DIR"
    dscl . -create "/Users/$SVC" RealName "Blue Onyx Prism"
    dscl . -create "/Users/$SVC" Password '*'
    dscl . -create "/Users/$SVC" IsHidden 1
    echo "Created role account $SVC (uid $uid, gid $gid)."
  elif [ -z "$gid" ]; then
    echo "User $SVC exists but group $SVC does not; create the group or remove the user." >&2
    exit 1
  fi
}

# Data root and log dir, the only places the daemon writes, after bop_stop_service and
# bop_create_account, and root's folder with the daemon's stdout.log. The files of an earlier
# account first (bop_own_tree): correcting the top folders hides a mismatch from that check. Root
# makes and corrects only the top folders, whose parents are root's; the rest is the account's
# work, and a folder it cannot use is a warning.
bop_prepare_dirs() {
  local out="$STDOUT_DIR/stdout.log"
  bop_own_tree "$DATA_DIR"
  bop_own_tree "$LOG_DIR"
  install -d -o "$SVC" -g "$SVC" -m 0750 "$DATA_DIR" "$LOG_DIR"
  bop_make_folders "$DATA_DIR/models" "$DATA_DIR/cache" || true
  # The daemon's account may not make a file here, so make it now. An existing one keeps its content.
  install -d -o root -g wheel -m 0755 "$STDOUT_DIR"
  if [ ! -e "$out" ]; then : > "$out"; fi
  chown "$SVC:$SVC" "$out"
  chmod 0640 "$out"
}

# stdout/stderr rotation: keep 3 old copies, rotate at 1 MB, no signal (launchd holds the file).
bop_install_newsyslog() {
  mkdir -p "$(dirname "$NEWSYSLOG_CONF")"
  cat > "$NEWSYSLOG_CONF" <<CONF
# logfilename                      [owner:group]       mode count size(KB) when  flags
$STDOUT_DIR/stdout.log    $SVC:$SVC   640  3     1024     *     N
CONF
  chmod 644 "$NEWSYSLOG_CONF"
}

# Settings that point the daemon at the data root and the log dir. Prints the JSON members (each
# line ending in a comma). An optional extra block (already formatted, comma-terminated) can be
# passed as $1, e.g. the runtime dirs of the zip flow.
bop_config_keys() {
  printf '  "download_dir": "%s",\n  "cache_dir": "%s/cache",\n  "log_path": "%s",' "$DATA_DIR" "$DATA_DIR" "$LOG_DIR"
  if [ -n "${1:-}" ]; then printf '\n%s' "$1"; fi
  printf '\n'
}

# bop_seed_config [EXTRA_KEYS [SRC]]: write $CONFIG with the keys above (EXTRA_KEYS as for
# bop_config_keys) unless it exists (never overwrites) and make it 0640, as the account
# (bop_ensure_config). SRC is a config to carry over (the zip flow names the install dir's own
# config; bop_migrate_config); without one (the .pkg) the config is a fresh one. Only warns when it
# cannot.
bop_seed_config() {
  bop_ensure_config "$CONFIG" "${2:-}" "$(bop_config_keys "${1:-}")" "$DATA_DIR" || true
}

# Install the plist ($1) at $PLIST_DST (unless it already is there), root:wheel 644.
bop_install_plist() {
  local src="$1"
  if [ "$src" != "$PLIST_DST" ]; then
    cp "$src" "$PLIST_DST"
  fi
  chown root:wheel "$PLIST_DST"
  chmod 644 "$PLIST_DST"
}

# Load the daemon from $PLIST_DST (bop_stop_service unloaded a running one: while launchd still has
# the job, the bootstrap fails with "Input/output error"). The pre-rename daemon's plist goes, so
# the two don't fight over the port at the next boot.
bop_bootstrap() {
  rm -f "$OLD_PLIST"
  launchctl enable system/com.blueonyx.prism 2>/dev/null || true
  BOP_WAS_UP=0
  if ! launchctl bootstrap system "$PLIST_DST"; then
    echo "launchctl bootstrap failed for $PLIST_DST; see 'launchctl print system/com.blueonyx.prism' and /var/log/system.log." >&2
    exit 1
  fi
}

# uid of the user logged in at the console; empty when nobody is (login window, CI, ssh only).
bop_console_uid() {
  local uid
  uid="$(stat -f %u /dev/console 2>/dev/null || true)"
  if [ -n "$uid" ] && [ "$uid" != 0 ]; then printf '%s' "$uid"; fi
}

# Stop the menu bar app of the console user and any other running copy. Never fails.
bop_tray_stop() {
  local uid
  uid="$(bop_console_uid)"
  if [ -n "$uid" ]; then
    launchctl bootout "gui/$uid/$TRAY_LABEL" >/dev/null 2>&1 || true
  fi
  pkill -x blue-onyx-prism-tray >/dev/null 2>&1 || true
}

# (Re)start the menu bar app for the console user right away; other users get it at their next
# login from the LaunchAgent. Never fails: a machine without a GUI session simply skips it.
bop_tray_start() {
  local uid
  uid="$(bop_console_uid)"
  [ -n "$uid" ] || return 0
  [ -f "$TRAY_PLIST" ] || return 0
  launchctl print "gui/$uid" >/dev/null 2>&1 || return 0
  launchctl bootout "gui/$uid/$TRAY_LABEL" >/dev/null 2>&1 || true
  launchctl bootstrap "gui/$uid" "$TRAY_PLIST" >/dev/null 2>&1 || true
  return 0
}
