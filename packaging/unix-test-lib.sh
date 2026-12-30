# shellcheck shell=bash disable=SC2034,SC2120
# What the Unix install tests share: linux/smoke-test.sh, macos/smoke-test.sh, upgrade-test-unix.sh,
# linux/rpm-upgrade-test.sh and release/archive-smoke-test.sh. Sourced, never executed; bash 3.2 (macOS).
#
# The sourcing script
#  - runs with `set -euo pipefail`;
#  - defines `fail MESSAGE` before it calls anything here: print the message, and service_logs where there
#    is a service, then exit 1. In `x="$(leftovers)"` fail ends the subshell and `set -e` the test, so
#    never call leftovers or orphans in `<(...)`, which hides it;
#  - has passwordless sudo, or, as root where there is no sudo, defines a function `sudo` that runs its
#    arguments;
#  - seeds a user's data in this order: seed_user_data (the service stopped), the service started where
#    there is one, remember_user_data, what is tested, check_user_data.
#
# Set when sourced: LIB_REPO, RETRY, URL, IMG, RUNS_FIXTURE, TIMEOUT_EDIT; per system DATA (data root), PROG
# (program folder of the packages and of the guide's archive install), SVC_USER, CONFIG; Linux: FEDORA;
# macOS: PLIST, LOGS, STDOUT_DIR. Set by the seeding: SEEDED_* (the files and their sums).
# (shellcheck: SC2034 and SC2120 are variables and arguments that only a sourcing script uses.)

LIB_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RETRY="$LIB_REPO/scripts/ci/retry.sh"
URL=http://127.0.0.1:32168
IMG="$LIB_REPO/tests/data/dog_bike_car.jpg"
RUNS_FIXTURE="$LIB_REPO/tests/data/runs-v0-with-history.json"
TIMEOUT_EDIT=23 # request_timeout_secs: not the default (15), so a reset to defaults shows

case "$(uname -s)" in
  Linux)
    DATA=/var/lib/blue-onyx-prism
    PROG=/opt/blue-onyx-prism
    SVC_USER=blueonyx
    # The system the .rpm is tried on (a container: the runner is Ubuntu).
    FEDORA=fedora:42@sha256:99e203b80b1c3d8f7e161ec10a68fd02b081ef83a3963553e513c82846b97814
    owner_of() { sudo stat -c %U "$1"; }
    mode_owner() { sudo stat -c '%a %U' "$1"; }
    service_logs() { sudo journalctl -u blue-onyx-prism --no-pager -n 80 || true; }
    svc_stop() { sudo systemctl stop blue-onyx-prism; }
    svc_start() { sudo systemctl start blue-onyx-prism; }
    svc_pid() { systemctl show -p MainPID --value blue-onyx-prism; }
    svc_restarts() { systemctl show -p NRestarts --value blue-onyx-prism; }
    # check_registered WHEN: the unit is enabled and comes up.
    check_registered() {
      systemctl is-enabled blue-onyx-prism >/dev/null || fail "unit not enabled $1"
      local state=""
      for _ in $(seq 1 60); do
        state="$(systemctl is-active blue-onyx-prism || true)"
        [ "$state" = activating ] || break
        sleep 1
      done
      [ "$state" = active ] || fail "unit state is '$state' $1, expected active"
    }
    check_daemon_log() { :; } # stdout and stderr go to the journal
    # Linux lets another account bind a port with closed connections.
    wait_ports_free() { :; }
    account_exists() { id -u blueonyx >/dev/null 2>&1 || getent group blueonyx >/dev/null 2>&1; }
    leftovers() {
      local d skip=()
      for d in "$@"; do skip+=(-not -path "$d" -not -path "$d/*"); done
      scan / / -xdev -depth \( \( -iname '*blue-onyx-prism*' -o -iname '*blueonyx*' \) \
        -not -path '/proc/*' -not -path '/home/runner/*' ${skip[@]+"${skip[@]}"} -o -path / \)
    }
    orphans() { scan / / -xdev -depth \( \( -nouser -o -nogroup \) -not -path '/proc/*' -o -path / \); }
    ;;
  Darwin)
    DATA=/usr/local/var/blue-onyx-prism
    PROG=/usr/local/blue-onyx-prism
    SVC_USER=_blueonyx
    PLIST=/Library/LaunchDaemons/com.blueonyx.prism.plist
    LOGS=/var/log/blue-onyx-prism
    # stdout.log, in a folder of root's (newsyslog rotates it as root).
    STDOUT_DIR=/var/log/blue-onyx-prism-launchd
    owner_of() { sudo stat -f %Su "$1"; }
    mode_owner() { sudo stat -f '%Lp %Su' "$1"; }
    service_logs() {
      # Why the daemon stopped: a restart count alone says nothing.
      sudo launchctl print system/com.blueonyx.prism 2>&1 \
        | grep -E '^\s*(state|runs|pid|last exit|immediate reason|job state)' || true
      id "$SVC_USER" 2>&1 || true
      sudo ls -ldn "$DATA" "$CONFIG" 2>&1 || true
      # The second folder is there once a version after 0.2.0 is installed.
      sudo sh -c 'for d do
        cd "$d" 2>/dev/null || continue
        ls -la
        for f in $(ls -t | head -3); do echo "== $d/$f"; tail -n 60 "$f"; done
      done' _ "$LOGS" "$STDOUT_DIR" || true
    }
    svc_stop() {
      sudo launchctl bootout system/com.blueonyx.prism 2>/dev/null || true
      # The plist's ExitTimeOut is 75 s.
      for _ in $(seq 1 80); do sudo launchctl print system/com.blueonyx.prism >/dev/null 2>&1 || return 0; sleep 1; done
      fail "the daemon did not stop within 80 s"
    }
    svc_start() { sudo launchctl bootstrap system "$PLIST"; }
    svc_pid() { sudo launchctl print system/com.blueonyx.prism 2>/dev/null | awk '/^\tpid = / { print $3 }'; }
    # launchd counts starts, not restarts: one start = no restart.
    svc_restarts() { echo $(($(sudo launchctl print system/com.blueonyx.prism | awk '/^\truns = / { print $3 }') - 1)); }
    check_registered() { sudo launchctl print system/com.blueonyx.prism >/dev/null || fail "daemon not loaded $1"; }
    check_daemon_log() {
      [ "$(sudo stat -f '%Su:%Sg %Lp' "$STDOUT_DIR")" = "root:wheel 755" ] || fail "$STDOUT_DIR is not root's, 755, $1"
      [ "$(sudo stat -f '%Su:%Sg %Lp' "$STDOUT_DIR/stdout.log")" = "_blueonyx:_blueonyx 640" ] || fail "$STDOUT_DIR/stdout.log is not _blueonyx's, 640, $1"
      grep -q "^$STDOUT_DIR/stdout.log " /etc/newsyslog.d/blue-onyx-prism.conf || fail "newsyslog does not rotate $STDOUT_DIR/stdout.log $1"
    }
    # Before an install whose account gets another id: the kernel refuses a bind while a socket of the
    # port belongs to another uid, and the old daemon's closed connections stay in TIME_WAIT (2 MSL,
    # nominally 30 s, longer on a busy VM: a fixed 35 s sleep once lost by a second), so wait until the
    # ports have no sockets left: launchd would otherwise restart the daemon until they are gone (the
    # HTTPS port would only be retried in the background, and check_https.sh waits a minute at most).
    port_sockets() { netstat -an -p tcp | awk '$4 ~ /[.:]3216[89]$/' | wc -l | tr -d ' '; }
    wait_ports_free() {
      local waited=0
      echo "sockets on ports 32168 and 32169: $(port_sockets)"
      until [ "$(port_sockets)" = 0 ]; do
        [ "$waited" -lt 120 ] || { netstat -an -p tcp | awk '$4 ~ /[.:]3216[89]$/' >&2; fail "ports 32168/32169 still have sockets after ${waited} s"; }
        sleep 1
        waited=$((waited + 1))
      done
      echo "ports 32168 and 32169 free after ${waited} s"
    }
    account_exists() {
      dscl . -read /Users/_blueonyx >/dev/null 2>&1 || dscl . -read /Groups/_blueonyx >/dev/null 2>&1
    }
    leftovers() {
      scan /private/var/log /Applications /Library /usr/local /private/etc /private/var/db/receipts /private/var/log -depth \
        \( \( -iname '*blue-onyx-prism*' -o -iname '*blueonyx*' -o -iname 'Blue Onyx Prism*' -o -iname 'Uninstall Blue Onyx Prism*' \) \
        -not -path '/private/var/log/install.log*' -o -path /private/var/log \)
    }
    orphans() { :; } # the account's files are all in the folders `leftovers` looks at
    ;;
  *) echo "unsupported OS $(uname -s)" >&2; exit 2 ;;
esac
CONFIG="$DATA/blue_onyx_prism_config.json"

sha() { if command -v sha256sum >/dev/null; then sudo sha256sum "$1" | cut -d' ' -f1; else sudo shasum -a 256 "$1" | cut -d' ' -f1; fi; }

# --- What an install left on the machine ------------------------------------------------------------

# leftovers [DIR...]: what is named after the service, on Linux anywhere but in the DIRs (the test's own), on
# macOS in the folders an install writes to. orphans: the files of no user or group; after a purge there
# must be no new ones (files the deleted account still owned somewhere). Both sorted.
#
# scan LAST FIND-ARGUMENT...: what `find` prints, sorted, without LAST. LAST is the folder find looks at
# last (-depth) and always prints: without it the scan did not run or broke off, and its silence would
# read as a clean machine. find's own status says nothing: it fails for a single folder that vanishes.
scan() {
  local last="$1" found
  shift
  found="$(sudo find "$@" 2>/dev/null || true)"
  [ "${found##*$'\n'}" = "$last" ] || fail "the scan of the machine did not get to its end, $last"
  printf '%s' "${found%"$last"}" | sort
}
# check_leftovers_scan [DIR...]: while the service is installed, the scan must find its program folder.
check_leftovers_scan() {
  local found
  found="$(leftovers "$@")"
  printf '%s\n' "$found" | grep -xF "$PROG" >/dev/null || fail "the scan for leftovers does not find $PROG, which is there"
}

# --- The running service --------------------------------------------------------------------------

# wait_ready WHEN: ready (200) means that the runtime loads and the default model serves.
wait_ready() {
  local code="" end=$((SECONDS + 480)) # by the clock: a try takes up to 5 s when nothing answers
  while [ "$SECONDS" -lt "$end" ]; do
    code="$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 "$URL/v1/status" || true)"
    [ "$code" = 200 ] && { echo "/v1/status 200 ($1)"; return 0; }
    sleep 2
  done
  fail "/v1/status not ready (200) within 8 min $1, last answer '$code'"
}

# check_service WHEN: the service is registered, owns its config, comes up ready with no restart, and its
# web UI answers in setup mode.
check_service() {
  check_registered "$1"
  sudo test -f "$CONFIG" || fail "config $CONFIG missing $1"
  [ "$(owner_of "$CONFIG")" = "$SVC_USER" ] || fail "config owned by $(owner_of "$CONFIG") $1, expected $SVC_USER"

  local code="" end=$((SECONDS + 120))
  while [ "$SECONDS" -lt "$end" ]; do
    code="$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 "$URL/v1/status" || true)"
    case "$code" in 200 | 503) break ;; esac
    sleep 2
  done
  case "$code" in 200 | 503) echo "/v1/status answered $code ($1)" ;; *) fail "/v1/status answered '$code' within 120 s $1" ;; esac

  # Answering is not enough: the service must load its runtime and serve. A runtime that cannot
  # load (e.g. one built for a newer glibc) makes it exit and be started again each time, while
  # HTTP still answers in between.
  echo "== waiting until the service is ready ($1)"
  wait_ready "$1"
  local restarts
  restarts="$(svc_restarts)"
  [ "$restarts" = 0 ] || fail "the service restarted $restarts times $1"
  echo "service ready, no restarts"
  check_daemon_log "$1"
  check_web_ui "$1"
}

# check_web_ui WHEN: HTTPS on 32169 behind a sign-in, the plain port sends browsers there. No account yet:
# the service made the one-time setup code in its private auth folder, and `setup-code` (as the
# service's account, with its config) prints it.
check_web_ui() {
  "$LIB_REPO/scripts/ci/check_https.sh" 32168 32169 || fail "the HTTPS port $1"
  [ "$(mode_owner "$DATA/auth")" = "700 $SVC_USER" ] || fail "$DATA/auth is not 0700 $SVC_USER $1"
  [ "$(mode_owner "$DATA/auth/setup-code")" = "600 $SVC_USER" ] || fail "no 0600 setup-code file in $DATA/auth $1"
  local out
  out="$(cd / && sudo -u "$SVC_USER" "$PROG/blue-onyx-prism" --config "$CONFIG" setup-code)" || fail "setup-code failed $1"
  echo "$out" | grep -Eq '^Setup code: [A-Z2-7-]{20,}' || fail "setup-code printed no code $1"
  echo "setup-code prints a code"
}

check_detection() {
  local out
  out="$(curl -s --max-time 60 -F image=@"$IMG" -F min_confidence=0.2 "$URL/v1/vision/detection" || true)"
  echo "detection: $out"
  echo "$out" | grep -q '"success":true' || fail "the detection did not succeed"
  echo "$out" | grep -q '"label":"vehicle"' || fail "the detection found no vehicle on the test image"
}

# --- What a user has: a config edit, a reviewed label file with its frame, a training runs.json ----

timeout_value() { sudo grep -Eo '"request_timeout_secs": *[0-9]+' "$CONFIG" | grep -Eo '[0-9]+$' || true; }

# config_set KEY VALUE: a number or a boolean at the config's top level, set where it is, else added.
config_set() {
  if sudo grep -Eq "\"$1\": *(true|false|[0-9]+)" "$CONFIG"; then
    sudo sed -i.bak -E "s/\"$1\": *(true|false|[0-9]+)/\"$1\": $2/" "$CONFIG"
  else
    sudo sed -i.bak -E "1 s/^\\{/{ \"$1\": $2,/" "$CONFIG"
  fi
  sudo rm -f "$CONFIG.bak"
  sudo grep -Eq "\"$1\": *$2" "$CONFIG" || fail "could not set $1 in $CONFIG"
}

# seed_user_data NAME: the service stopped. The files go into the dataset folder NAME: nothing the
# service prunes walks it.
seed_user_data() {
  SEEDED_LABELS="$DATA/dataset/$1/frame.labels.json"
  SEEDED_FRAME="$DATA/dataset/$1/frame.jpg"
  SEEDED_RUNS="$DATA/training/runs.json"
  config_set request_timeout_secs "$TIMEOUT_EDIT"
  sudo install -d -o "$SVC_USER" -g "$SVC_USER" "$DATA/dataset" "$DATA/dataset/$1" "$DATA/training"
  sudo install -o "$SVC_USER" -g "$SVC_USER" -m 0640 "$IMG" "$SEEDED_FRAME"
  sudo install -o "$SVC_USER" -g "$SVC_USER" -m 0640 "$RUNS_FIXTURE" "$SEEDED_RUNS"
  # Root-owned, as `sudo cp` leaves it: deep inside, the top folder is the service user's.
  printf '{"version":1,"status":"reviewed","boxes":[{"label":"vehicle","bbox":[10,20,110,220],"state":"accepted"}],"note":"%s"}\n' "$1" \
    | sudo tee "$SEEDED_LABELS" >/dev/null
  [ "$(owner_of "$SEEDED_LABELS")" = root ] || fail "$SEEDED_LABELS is not root's for the test"
}

# remember_user_data / check_user_data WHEN: every seeded file and the config edit as they were, and
# the label file handed to the service's account.
remember_user_data() {
  local f
  for f in "$SEEDED_LABELS" "$SEEDED_FRAME" "$SEEDED_RUNS"; do sudo test -f "$f" || fail "the seeded $f is gone before the test"; done
  [ "$(timeout_value)" = "$TIMEOUT_EDIT" ] || fail "the config edit is gone before the test (request_timeout_secs is '$(timeout_value)')"
  SEEDED_LABELS_SHA="$(sha "$SEEDED_LABELS")"
  SEEDED_FRAME_SHA="$(sha "$SEEDED_FRAME")"
  SEEDED_RUNS_SHA="$(sha "$SEEDED_RUNS")"
}
check_user_data() {
  local f training
  [ "$(timeout_value)" = "$TIMEOUT_EDIT" ] || fail "the config edit is gone $1: request_timeout_secs is '$(timeout_value)', was $TIMEOUT_EDIT"
  for f in "$SEEDED_LABELS" "$SEEDED_FRAME" "$SEEDED_RUNS"; do sudo test -f "$f" || fail "$f is gone $1"; done
  [ "$(sha "$SEEDED_LABELS")" = "$SEEDED_LABELS_SHA" ] || fail "$SEEDED_LABELS changed $1"
  [ "$(sha "$SEEDED_FRAME")" = "$SEEDED_FRAME_SHA" ] || fail "$SEEDED_FRAME changed $1"
  [ "$(sha "$SEEDED_RUNS")" = "$SEEDED_RUNS_SHA" ] || fail "$SEEDED_RUNS changed $1"
  training="$(sudo ls "$DATA/training")"
  case "$training" in *corrupt*) fail "runs.json was set aside as damaged $1: $training" ;; esac
  [ "$(owner_of "$SEEDED_LABELS")" = "$SVC_USER" ] || fail "$SEEDED_LABELS (seeded root-owned) belongs to $(owner_of "$SEEDED_LABELS"), not $SVC_USER, $1"
  echo "config edit kept; label file, frame and runs.json unchanged; the label file is $SVC_USER's ($1)"
}
