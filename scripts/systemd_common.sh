# shellcheck shell=sh
# Shared helpers for the systemd install flows: scripts/install_systemd.sh (release archive) and
# the .deb / .rpm maintainer scripts (packaging/linux/). Sourced, never executed. POSIX sh only
# (Debian's /bin/sh is dash); the caller sets its own `set -eu` and must be root.
#
# It sources scripts/install_common.sh (the steps inside the data root, the config migration, the
# printed addresses) from BOP_SCRIPTS, the folder both files are in: POSIX sh cannot tell a sourced
# file where it is, so a caller outside the installed program dir sets BOP_SCRIPTS first (the
# archive install, the package build); the default is the packages' /opt/blue-onyx-prism/scripts.

# Service user (member of render/video for /dev/dri access when those groups exist).
BOP_USER=blueonyx
BOP_ACCOUNT="$BOP_USER"
BOP_ACCOUNT_GROUP="$BOP_USER"
BOP_SYSTEM_IDS=1000

# shellcheck source=scripts/install_common.sh
. "${BOP_SCRIPTS:-/opt/blue-onyx-prism/scripts}/install_common.sh"
# What bop_print_urls prints: the account of the `setup-code` line and the host placeholders.
BOP_URL_USER="$BOP_USER"
BOP_URL_WEB_HOST="<this machine>"
BOP_URL_IRIS_HOST="<this machine's IP>"

# bop_as_service CMD...: see install_common.sh. runuser (util-linux, a dependency of the packages)
# needs no login shell and no password; setsid (the same package) takes it off the administrator's
# terminal, which a process of the account could otherwise type into. Without them nothing is done
# in the data root: root must not do it instead.
bop_as_service() {
  for _bop_tool in runuser setsid; do
    command -v "$_bop_tool" >/dev/null 2>&1 || { echo "$_bop_tool (package util-linux) is missing." >&2; return 127; }
  done
  (cd / && setsid -w runuser -u "$BOP_ACCOUNT" -- "$@")
}

# bop_account_pids UID: see install_common.sh. From /proc: pkill may not be installed. Only the
# processes of this PID namespace: a container's are listed here too and may use the same number
# for another account. They have one id per namespace on their NSpid line (world-readable, unlike
# the ns/pid link, which root in a container may not read). One that has its own table of user ids as
# well (uid_map) made its namespaces itself, which needs no rights, so it is the account's. Fails when it cannot tell: no /proc
# (a package build), one of another namespace, a kernel before 4.1 without that line. Fails too,
# with the others named, when a process of UID has another root folder than the installer: that is
# the host's when the package is installed in a chroot, so it must not be ended, and it may be the
# account's.
bop_account_pids() {
  [ "$(bop_proc_mine /proc/self/status "")" = 1 ] || return 1
  # grep names the candidates in one go; -s: processes end meanwhile.
  _bop_found=""
  _bop_all=0
  _bop_map="$(cat /proc/self/uid_map 2>/dev/null || true)"
  for _bop_f in $(grep -lsE "^Uid:.*[[:space:]]$1([[:space:]]|\$)" /proc/[0-9]*/status || true); do
    _bop_dir="${_bop_f%/status}"
    case "$(bop_proc_mine "$_bop_f" "$1")" in
      "") continue ;;
      1) ;;
      *) if [ -n "$_bop_map" ] && [ "$(cat "$_bop_dir/uid_map" 2>/dev/null || true)" = "$_bop_map" ]; then continue; fi ;;
    esac
    # The account may look at its own process where root of a container may not.
    # shellcheck disable=SC3013 # -ef: dash, busybox and bash have it
    if [ "$_bop_dir/root" -ef / ] || bop_as_service test "$_bop_dir/root" -ef / 2>/dev/null; then
      _bop_found="$_bop_found ${_bop_dir##*/}"
    elif [ -e "$_bop_dir/status" ]; then
      _bop_all=1
    fi
  done
  # shellcheck disable=SC2086 # one per line
  [ -z "$_bop_found" ] || printf '%s\n' $_bop_found
  return "$_bop_all"
}

# bop_proc_mine STATUS UID: when the process of the /proc STATUS file is alive and has UID as one of
# its user ids (UID empty: any), print in how many PID namespaces it has an id, seen from that /proc:
# 1 is the namespace of that /proc alone.
bop_proc_mine() {
  awk -v uid="$2" '
    $1 == "State:" && $2 ~ /^[ZX]/ { dead = 1 }
    $1 == "Uid:" { for (i = 2; i <= 5; i++) if (uid == "" || $i == uid) mine = 1 }
    $1 == "NSpid:" { ids = NF - 1 }
    END { if (mine && !dead && ids > 0) print ids }' "$1" 2>/dev/null || true
}

# systemd running as PID 1 (not a chroot / container build); otherwise there is no unit to stop.
bop_have_systemd() { [ -d /run/systemd/system ] && command -v systemctl >/dev/null 2>&1; }

# bop_unit_is_up UNIT: running, starting, or waiting to be started again after a crash.
bop_unit_is_up() {
  case "$(systemctl show -p ActiveState -p SubState "$1" 2>/dev/null || true)" in
    *ActiveState=active* | *ActiveState=activating* | *ActiveState=reloading* | *ActiveState=refreshing* | *auto-restart*) return 0 ;;
  esac
  return 1
}

# bop_stop_service: before anything is done in the data root, stop the service and the pre-rename
# one (Blue Onyx OpenVINO, removed later by bop_remove_legacy_unit), which systemd could start
# again at any moment, then end what else runs as the account. `systemctl stop` returns when the
# unit's processes are gone (TimeoutStopSec, 75 s at most). Sets BOP_WAS_UP=1 when the service was
# up (bop_unit_is_up) and BOP_ACCOUNT_IDLE as bop_end_processes does. Never fails.
bop_stop_service() {
  BOP_WAS_UP=0
  _bop_down=1
  if bop_have_systemd; then
    if bop_unit_is_up blue-onyx-prism; then BOP_WAS_UP=1; fi
    for _bop_unit in blue-onyx-prism blue-onyx-openvino; do
      systemctl stop "$_bop_unit" 2>/dev/null || true
      if bop_unit_is_up "$_bop_unit"; then
        echo "systemd did not stop $_bop_unit." >&2
        _bop_down=0
      fi
    done
  fi
  bop_end_processes
  if [ "$_bop_down" -eq 0 ]; then BOP_ACCOUNT_IDLE=0; fi
}

# bop_start_again: start the service that bop_stop_service stopped, when it was up. For the EXIT
# trap too: an install that fails half-way leaves the old service running, as it found it.
bop_start_again() {
  [ "${BOP_WAS_UP:-0}" = 1 ] || return 0
  BOP_WAS_UP=0
  systemctl start blue-onyx-prism || echo "Could not start blue-onyx-prism again: see journalctl -u blue-onyx-prism" >&2
}

# bop_check_paths PATH...: the paths end up in a sed expression and in JSON.
bop_check_paths() {
  case "$*" in
    *'#'* | *'"'* | *'\'*) echo "Paths must not contain '#', '\"' or '\\'." >&2; return 1 ;;
  esac
}

# bop_ensure_user DATA_DIR: create the system user if missing (home = data root), then add it to
# render/video when those groups exist.
bop_ensure_user() {
  if ! id -u "$BOP_USER" >/dev/null 2>&1; then
    useradd --system --home-dir "$1" --no-create-home --shell /usr/sbin/nologin "$BOP_USER"
  else
    usermod --home "$1" "$BOP_USER"
  fi
  for g in render video; do
    if getent group "$g" >/dev/null; then usermod -aG "$g" "$BOP_USER"; fi
  done
}

# bop_prepare_data DATA_DIR: the data root and the folders in it, after bop_stop_service and
# bop_ensure_user. The files of an earlier account first (bop_own_tree): correcting the top folder
# hides a mismatch from that check and from systemd's own one (StateDirectory=). Root makes and
# corrects only the data root itself, whose parent is root's; the rest is the account's work.
# Fails only when there is no data root; for a folder in it, a warning says which one the service
# cannot use.
bop_prepare_data() {
  bop_own_tree "$1"
  install -d -o "$BOP_ACCOUNT" -g "$BOP_ACCOUNT_GROUP" -m 0750 "$1" || { echo "Could not make the data root $1." >&2; return 1; }
  bop_make_folders "$1/models" "$1/cache" || true
}

# bop_seed_config INSTALL_DIR DATA_DIR CONFIG WITH_RUNTIMES: write CONFIG unless it exists (never
# overwrites; from INSTALL_DIR's own config when it has one, bop_migrate_config) and make it 0640,
# as the account (bop_ensure_config). Only warns when it cannot. download_dir and cache_dir always
# point at the data root.
# WITH_RUNTIMES=1 (archive flow) also names the bundled, root-owned openvino/ and onnxruntime/
# dirs (a runtime named by openvino_dir / onnxruntime_dir is user-managed: never downloaded or
# replaced while its library is there); 0 (packages) leaves them out so the service downloads
# runtimes into download_dir.
bop_seed_config() {
  _inst="$1"; _data="$2"; _cfg="$3"; _rt="$4"
  keys="  \"download_dir\": \"$_data\",
  \"cache_dir\": \"$_data/cache\","
  if [ "$_rt" = 1 ]; then
    if [ -d "$_inst/openvino" ]; then
      keys="$keys
  \"openvino_dir\": \"$_inst/openvino\","
    fi
    ort=""
    if [ -f "$_inst/onnxruntime/active.txt" ]; then
      flavor="$(tr -d '[:space:]' < "$_inst/onnxruntime/active.txt")"
      [ -n "$flavor" ] && [ -d "$_inst/onnxruntime/$flavor" ] && ort="$_inst/onnxruntime/$flavor"
    elif ls "$_inst"/onnxruntime/libonnxruntime.so* >/dev/null 2>&1; then
      ort="$_inst/onnxruntime"
    fi
    if [ -n "$ort" ]; then
      keys="$keys
  \"onnxruntime_dir\": \"$ort\","
    fi
  fi

  bop_ensure_config "$_cfg" "$_inst/blue_onyx_prism_config.json" "$keys" "$_data" || true
}

# bop_remove_legacy_unit: the pre-rename unit (Blue Onyx OpenVINO) fights over the port.
bop_remove_legacy_unit() {
  if [ -f /etc/systemd/system/blue-onyx-openvino.service ]; then
    systemctl disable --now blue-onyx-openvino 2>/dev/null || true
    rm -f /etc/systemd/system/blue-onyx-openvino.service
  fi
}

# bop_unhide_unit PACKAGE_UNIT: for the packages. A unit file in /etc/systemd/system, where the
# archive's install script puts its own, hides PACKAGE_UNIT, so the service would go on with the
# archive's program. One that is as that script wrote it goes out of the way, under a name systemd
# does not read; any other (edited, a link, of a release with another template) is the user's: a
# warning says what to do. The link that enables the service names the file, so it is made again,
# only when it was there. Where systemd does not run that cannot be done, so nothing is moved. A
# masked unit stays as it is, without a warning. Never fails.
bop_unhide_unit() {
  _bop_etc=/etc/systemd/system/blue-onyx-prism.service
  [ -e "$_bop_etc" ] || [ -L "$_bop_etc" ] || return 0
  # Masked by the admin (systemctl mask), so that nothing starts it.
  [ "$(readlink "$_bop_etc" 2>/dev/null)" != /dev/null ] || return 0
  if bop_have_systemd && bop_is_archive_unit "$1" "$_bop_etc"; then
    _bop_aside="$_bop_etc.from-archive"
    _bop_n=0
    while [ -e "$_bop_aside" ] || [ -L "$_bop_aside" ]; do
      _bop_n=$((_bop_n + 1))
      _bop_aside="$_bop_etc.from-archive.$_bop_n"
    done
    _bop_enabled="$(systemctl is-enabled blue-onyx-prism 2>/dev/null || true)"
    if mv "$_bop_etc" "$_bop_aside"; then
      echo "Moved $_bop_etc of an earlier archive install to $_bop_aside: it hid the unit of this package."
      systemctl daemon-reload || true
      if [ "$_bop_enabled" = enabled ]; then
        systemctl reenable blue-onyx-prism || echo "Could not enable the service again: sudo systemctl reenable blue-onyx-prism" >&2
      fi
      return 0
    fi
  fi
  cat >&2 <<EOF
Warning: $_bop_etc hides the unit of this package, so the service may run another program than the package's. Unless you want that, put the file aside:
  sudo mv $_bop_etc $_bop_etc.old
  sudo systemctl daemon-reload
  sudo systemctl reenable blue-onyx-prism
  sudo systemctl restart blue-onyx-prism
Settings of your own belong in a drop-in: sudo systemctl edit blue-onyx-prism
EOF
}

# bop_is_archive_unit PACKAGE_UNIT FILE: FILE is a plain file and what bop_install_unit writes from
# the same template for the program folder it names. Comments do not count: they change between
# versions and set nothing.
bop_is_archive_unit() {
  [ -f "$2" ] && [ ! -L "$2" ] && [ -f "$1" ] || return 1
  _bop_dir="$(sed -n 's#^ExecStart=\(/.*\)/blue-onyx-prism --config .*#\1#p' "$2")" || return 1
  [ -n "$_bop_dir" ] && bop_check_paths "$_bop_dir" 2>/dev/null || return 1
  _bop_made="$(sed -e '/^#/d' -e "s#/opt/blue-onyx-prism#$_bop_dir#g" "$1" 2>/dev/null)" || return 1
  [ "$_bop_made" = "$(sed '/^#/d' "$2")" ]
}

# bop_install_unit UNIT_SRC UNIT_DEST INSTALL_DIR: the unit template names /opt/blue-onyx-prism.
bop_install_unit() {
  sed "s#/opt/blue-onyx-prism#$3#g" "$1" > "$2"
}
