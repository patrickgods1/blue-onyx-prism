#!/bin/sh
# Package scriptlet logic shared by the .deb and .rpm maintainer scripts. Installed as
# /opt/blue-onyx-prism/scripts/pkg_scriptlet.sh; called by packaging/linux/{debian,rpm}/*.
# Usage: pkg_scriptlet.sh post-install | post-upgrade | pre-remove
# (purge / daemon-reload after removal run from the wrappers: the program dir is gone by then.)
set -eu

INSTALL_DIR=/opt/blue-onyx-prism
DATA_DIR=/var/lib/blue-onyx-prism
CONFIG="$DATA_DIR/blue_onyx_prism_config.json"
UNIT=blue-onyx-prism

# shellcheck source=../../scripts/systemd_common.sh
. "$INSTALL_DIR/scripts/systemd_common.sh"

case "${1:-}" in
  post-install | post-upgrade)
    # First of all: nothing of the service may run while its folders are worked on. An install that
    # fails below starts it again.
    trap bop_start_again EXIT
    bop_stop_service
    if command -v systemd-sysusers >/dev/null 2>&1 \
      && [ -f /usr/lib/sysusers.d/blue-onyx-prism.conf ]; then
      systemd-sysusers /usr/lib/sysusers.d/blue-onyx-prism.conf || true
    fi
    # Fallback (and idempotent top-up): useradd when sysusers is unavailable or failed.
    bop_ensure_user "$DATA_DIR"
    # Neither fails the package for a folder or file it cannot use: a warning says which.
    bop_prepare_data "$DATA_DIR" || true
    bop_seed_config "$INSTALL_DIR" "$DATA_DIR" "$CONFIG" 0
    bop_remove_legacy_unit
    bop_unhide_unit /usr/lib/systemd/system/blue-onyx-prism.service
    urls="$(bop_print_urls "$CONFIG" "$INSTALL_DIR/blue-onyx-prism")"

    if bop_have_systemd; then
      systemctl daemon-reload || true
      if [ "$1" = post-install ]; then
        # shellcheck disable=SC2034 # read by bop_start_again: the start below is the one
        BOP_WAS_UP=0
        systemctl enable "$UNIT" || true
        systemctl start "$UNIT" || echo "Could not start $UNIT: see journalctl -u $UNIT" >&2
      else
        # An upgrade: only when it was up, so a unit the admin stopped or disabled stays so.
        bop_start_again
      fi
    fi
    echo "Config: $CONFIG (data: $DATA_DIR)"
    echo "Logs:   journalctl -u $UNIT -f"
    echo "$urls"
    ;;
  pre-remove)
    # Everything of the account, not the unit alone: a purge deletes the data root and the account
    # later, without these helpers.
    bop_stop_service
    if bop_have_systemd; then
      systemctl disable "$UNIT" || true
    fi
    ;;
  *)
    echo "Usage: $0 post-install | post-upgrade | pre-remove" >&2
    exit 2
    ;;
esac
