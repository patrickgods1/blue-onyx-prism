# shellcheck shell=sh
# Helpers shared by every Unix install flow: sourced by scripts/systemd_common.sh (Linux archive
# install and the .deb / .rpm scriptlets) and scripts/launchd_common.sh (macOS zip install and the
# .pkg postinstall), never executed. Strictly POSIX sh (Debian's /bin/sh is dash): no `local`, so
# every variable is prefixed `_bop_`. It sets no shell options; the caller runs `set -eu`.
#
# bop_print_urls reads three settings the sourcing file sets: BOP_URL_USER (the service account
# in the `sudo -u` line), BOP_URL_WEB_HOST (the web UI's host) and BOP_URL_IRIS_HOST (the
# placeholder for Blue Iris's address).
#
# The data root belongs to the service account, which can put any link in it, so root never makes,
# writes or changes the mode of anything inside it: that runs as the account (bop_as_service),
# which can only reach what is its own. The one exception is bop_own_tree, which hands the account
# the files of an earlier one; it runs only when nothing of the account is left running. The
# sourcing file defines what differs per system:
#   BOP_ACCOUNT, BOP_ACCOUNT_GROUP   the service account and its group
#   bop_as_service CMD...            run CMD as the account, stdin passed on (no login shell)
#   bop_account_pids UID             the running processes of UID, one per line; fails when it
#                                    cannot tell whether these are all
#   BOP_SYSTEM_IDS                   the first id of a person's account; those below are the system's

# bop_end_processes: end every process of the service account, once the service is stopped (a
# command run by hand, a job it left behind): SIGTERM, after 10 s SIGKILL. Sets BOP_ACCOUNT_IDLE
# to 1 when none is left, else to 0 (also when bop_account_pids cannot tell: those it does name
# are ended all the same), with a warning when one stays. Never fails.
bop_end_processes() {
  BOP_ACCOUNT_IDLE=0
  _bop_uid="$(id -u "$BOP_ACCOUNT" 2>/dev/null || true)"
  case "$_bop_uid" in
    "") BOP_ACCOUNT_IDLE=1; return 0 ;; # no such account yet
    *[!0-9]* | 0) return 0 ;;
  esac
  _bop_n=0
  while :; do
    _bop_sure=1
    _bop_pids="$(bop_account_pids "$_bop_uid")" || _bop_sure=0
    if [ -z "$_bop_pids" ]; then BOP_ACCOUNT_IDLE="$_bop_sure"; return 0; fi
    [ "$_bop_n" -lt 15 ] || break
    [ "$_bop_n" -ne 0 ] \
      || echo "Ending the other processes of $BOP_ACCOUNT (pid $(echo $_bop_pids)); they are not started again." >&2
    _bop_sig=""
    [ "$_bop_n" -ne 0 ] || _bop_sig=TERM
    [ "$_bop_n" -lt 10 ] || _bop_sig=KILL
    if [ -n "$_bop_sig" ]; then
      for _bop_pid in $_bop_pids; do
        # Never the init of a container, which would end the container under the installer.
        [ "$_bop_pid" -le 1 ] || kill -s "$_bop_sig" "$_bop_pid" 2>/dev/null || true
      done
    fi
    sleep 1
    _bop_n=$((_bop_n + 1))
  done
  echo "Still running as $BOP_ACCOUNT: pid $(echo $_bop_pids)." >&2
}

# bop_owner_runs DIR: print what runs as the system account an entry of DIR belongs to, when that
# is neither root nor the service account: "pid N (account NAME, id U)", or "pid unknown" when it
# cannot tell.
# That is an earlier service account, deleted while something still ran as it, which could change
# the folders while root works in them. Never ended: the id may be another service's by now. The
# files of a person (a backup) say nothing about who runs: the one who installs is logged in.
bop_owner_runs() {
  # shellcheck disable=SC2044 # the words are numbers, not names
  for _bop_id in $(find "$1/." \( ! -user "$BOP_ACCOUNT" -o ! -group "$BOP_ACCOUNT_GROUP" \) \
    -exec stat "$_bop_opt" %u {} + 2>/dev/null | sort -u); do
    case "$_bop_id" in "" | *[!0-9]* | 0) continue ;; esac
    if [ "$_bop_id" = "${_bop_uid:-}" ] || [ "$_bop_id" -ge "$BOP_SYSTEM_IDS" ]; then continue; fi
    _bop_pids="$(bop_account_pids "$_bop_id")" || _bop_pids="${_bop_pids:-unknown}"
    # shellcheck disable=SC2086 # on one line
    [ -z "$_bop_pids" ] || echo "pid $(echo $_bop_pids) (account $(id -un "$_bop_id" 2>/dev/null || echo deleted), id $_bop_id)"
  done
}

# Run by find for folders, each by its full path without links: change the owner of what is in it,
# from inside it, and only when it is still the folder of that path. $1 $2 = owner and group, $3 =
# the list of "device:inode" keys of the files with several names that may be changed, $4 $5 = stat's
# option and format. One folder at a time, because macOS' find runs `-execdir` once per file and
# hands it the bare name, which a command could take as an option (a file named `-r`): here every
# name begins with `./`. Keys come from stat as numbers, in the order of the names; a name itself is
# never read back from text, and unless there is one answer per name nothing is changed. 200 names at a
# time: the loop below takes time with the square of their number.
# shellcheck disable=SC2016 # expanded by the inner sh
BOP_OWN_FOLDERS='
  user="$1"; group="$2"; list="$3"; opt="$4"; fmt="$5"; shift 5
  bad=0
  for d do
    if cd "$d" 2>/dev/null && [ "$(pwd -P; echo .)" = "$d
." ]; then
      find . -mindepth 1 -maxdepth 1 \( ! -user "$user" -o ! -group "$group" \) \( -type d -o -links 1 \) \
        -exec chown -h "$user:$group" {} + || bad=1
      [ ! -s "$list" ] \
        || find . -mindepth 1 -maxdepth 1 \( ! -user "$user" -o ! -group "$group" \) ! -type d -links +1 -print0 \
        | xargs -0 -n 200 sh -c "$BOP_OWN_NAMES" sh "$list" "$user:$group" "$opt" "$fmt" || bad=1
    else
      bad=1
    fi
  done
  exit "$bad"
'
# shellcheck disable=SC2016 # expanded by the inner sh
BOP_OWN_NAMES='
  list="$1"; who="$2"; opt="$3"; fmt="$4"; shift 4
  [ "$#" -gt 0 ] || exit 0
  marks="$(stat "$opt" "$fmt" "$@" | awk -v list="$list" "BEGIN { while ((getline k < list) > 0) ok[k] = 1 }
    { print ((\$1 in ok) ? 1 : 0) }")"
  [ "$(printf "%s\n" "$marks" | grep -c "^[01]\$")" -eq "$#" ] || exit 1
  for m in $marks; do
    f="$1"; shift
    case "$f" in ./*) ;; *) exit 1 ;; esac
    [ "$m" = 0 ] || set -- "$@" "$f"
  done
  [ "$#" -eq 0 ] || exec chown -h "$who" "$@"
'

# bop_shown: stdin, names that each end in NUL, as one line each without control characters.
bop_shown() { LC_ALL=C tr '\n\0' '?\n' | LC_ALL=C tr -d '\001-\011\013-\037\177'; }

# bop_own_tree DIR: an uninstall keeps the data, so an install can meet files of an earlier
# service account with another id (the account was deleted by hand and made again, or the folder
# came from a backup) or root's (copied in with `sudo cp`). Making the folders corrects DIR
# itself only, so look at everything: one entry of another owner or group, and everything in DIR
# that differs is given to the account. Run it before the top folder is corrected.
#
# Links are never followed (-P, chown -h, and each folder is worked on from inside it), but
# DIR itself may be a link to a larger disk (the `/.`). A file can also have a second name
# (a hard link): the training area links the user's frames into its exports, all inside DIR, and
# those are changed. A file with a name outside DIR is someone else's file as well, so it keeps
# its owner and is named. Never fails: the data is intact, and the warning says what is left.
bop_own_tree() {
  _own="$1"
  [ -d "$_own" ] || return 0
  _bop_first="$(find "$_own/." \( ! -user "$BOP_ACCOUNT" -o ! -group "$BOP_ACCOUNT_GROUP" \) -print0 -quit 2>/dev/null | bop_shown || true)"
  [ -n "$_bop_first" ] || return 0
  if stat -c %d / >/dev/null 2>&1; then _bop_opt=-c; _bop_fmt='%d:%i %h'; else _bop_opt=-f; _bop_fmt='%d:%i %l'; fi
  # Once more: the account may have been made after the service was stopped, with an id that is in
  # use already.
  if [ "${BOP_ACCOUNT_IDLE:-0}" = 1 ]; then bop_end_processes; fi
  _bop_runs="$(bop_owner_runs "$_own")"
  if [ -n "$_bop_runs" ]; then
    echo "$_own holds files not owned by $BOP_ACCOUNT (first: $_bop_first). Their owner was not changed, because something still runs as the account they belong to, so the service may fail to read them: $(echo $_bop_runs). End it, then run the installer again. Is it another service, which has that id on this machine now? Then stop that one for as long as the install takes, and start it again after." >&2
    return 0
  fi
  if [ "${BOP_ACCOUNT_IDLE:-0}" != 1 ]; then
    echo "$_own holds files not owned by $BOP_ACCOUNT (first: $_bop_first). Their owner was not changed: the installer could not make sure that nothing runs as $BOP_ACCOUNT, so the service may fail to read them. Stop the service and everything else that runs as $BOP_ACCOUNT, then run the installer again." >&2
    return 0
  fi
  echo "$_own holds files not owned by $BOP_ACCOUNT (first: $_bop_first): changing the owner of everything in it, which can take a while." >&2
  _bop_list="$(mktemp)" || { echo "No temporary file: the owner of the files in $_own was not changed." >&2; return 0; }
  # The files all of whose names are in DIR: as many names found as the file has.
  find "$_own/." -mindepth 1 ! -type d -links +1 \( ! -user "$BOP_ACCOUNT" -o ! -group "$BOP_ACCOUNT_GROUP" \) \
    -exec stat "$_bop_opt" "$_bop_fmt" {} + 2>/dev/null | sort | uniq -c | awk '$1 >= $3 { print $2 }' > "$_bop_list" || true
  _bop_bad=0
  _bop_real="$(cd "$_own" && pwd -P)" || _bop_real=""
  if [ "${_bop_real#/?}" != "$_bop_real" ]; then # a full path, and not `/`
    # By name, not as text: GNU find allows `{}` once in a command, and the script has its own.
    # shellcheck disable=SC2016 # expanded by the inner sh
    BOP_OWN_NAMES="$BOP_OWN_NAMES" BOP_OWN_FOLDERS="$BOP_OWN_FOLDERS" \
      find "$_bop_real" -type d -exec sh -c 'eval "$BOP_OWN_FOLDERS"' sh \
      "$BOP_ACCOUNT" "$BOP_ACCOUNT_GROUP" "$_bop_list" "$_bop_opt" "$_bop_fmt" {} + || _bop_bad=1
  else
    _bop_bad=1
  fi
  rm -f "$_bop_list"
  _bop_n="$(find "$_own/." -mindepth 1 ! -type d -links +1 \( ! -user "$BOP_ACCOUNT" -o ! -group "$BOP_ACCOUNT_GROUP" \) \
    -exec stat "$_bop_opt" "$_bop_fmt" {} + 2>/dev/null | sort -u | wc -l | tr -d ' ' || true)"
  if [ "${_bop_n:-0}" -gt 0 ]; then
    echo "$_bop_n file(s) in $_own keep their owner, because each also has a name outside $_own (a hard link), so the service may fail to read them. To hand one over, replace it by a copy of itself. The first:" >&2
    find "$_own/." -mindepth 1 ! -type d -links +1 \( ! -user "$BOP_ACCOUNT" -o ! -group "$BOP_ACCOUNT_GROUP" \) \
      -print0 2>/dev/null | bop_shown | head -n 5 | sed 's/^/  /' >&2 || true
  fi
  [ "$_bop_bad" -eq 0 ] \
    || echo "Could not change the owner of everything in $_own, so the service may fail to read it (is it a network share, or read-only?)." >&2
}

# bop_make_folders DIR...: make the service's folders inside the data root, as the account. One
# may be a link to a folder on another disk, which must be the account's (it is used, never
# changed by root). Fails, with a warning, when the account cannot use one.
bop_make_folders() {
  # shellcheck disable=SC2016 # expanded by the inner sh
  bop_as_service sh -c '
    umask 027
    bad=0
    for d do
      if mkdir -p "$d" && [ -w "$d" ] && [ -x "$d" ]; then
        chmod 0750 "$d" 2>/dev/null || :
      else
        echo "The service account cannot use $d (another owner, or a link to a disk that is not there?)." >&2
        bad=1
      fi
    done
    exit "$bad"' sh "$@" \
    || { echo "The service may fail until $BOP_ACCOUNT can use: $*" >&2; return 1; }
}

# bop_read_old FILE: the content of FILE, a file of the program folder, on stdout. Root opens it
# only when it is a plain file with one name: the folder may have been the service account's once
# (an old install), and a link in it could name a file only root may read. Any other file is read
# as the account.
bop_read_old() {
  if [ -n "$(find "$1" -prune -type f -links 1 2>/dev/null)" ]; then cat "$1"; else bop_as_service cat "$1"; fi
}

# bop_copy_models SRC DEST: copy the models of the program folder into the data root, where the
# account writes them; a file already there wins. Root reads only plain files with one name and
# never follows a link (see bop_read_old): the account reads the rest itself, and all of it when
# SRC is itself a link. Links are copied as links. Fails, with a warning, when something was left.
bop_copy_models() {
  [ -d "$1" ] || return 0
  # An existing file: GNU tar's -k calls it an error, bsdtar's -k passes over it, and over a link
  # only with -P (else it replaces the link). The names are `./...`, made by find here.
  case "$(tar --version 2>/dev/null)" in *GNU*) _bop_keep=--skip-old-files ;; *) _bop_keep=-kP ;; esac
  _bop_links="-links +1"
  _bop_bad=0
  if [ -L "$1" ]; then
    _bop_links=""
  else
    # shellcheck disable=SC2016 # expanded by the inner sh
    (cd "$1" && find . \( -type l -o -type f -links 1 \) -print0 | tar -cf - --null -T -) \
      | bop_as_service sh -c 'umask 027; exec tar -xf - "$1" -C "$2"' sh "$_bop_keep" "$2" || _bop_bad=1
  fi
  # shellcheck disable=SC2086 # two words, or none
  if [ -n "$(find "$1/." -type f $_bop_links -print -quit 2>/dev/null)" ]; then
    # shellcheck disable=SC2016 # expanded by the inner sh
    bop_as_service sh -c '
      umask 027
      cd "$1" || exit 1
      find . \( -type l -o -type f \) $4 -print0 | tar -cf - --null -T - | tar -xf - "$3" -C "$2"' \
      sh "$1" "$2" "$_bop_keep" "$_bop_links" || _bop_bad=1
  fi
  [ "$_bop_bad" -eq 0 ] || { echo "Not every model of $1 could be copied to $2: copy the missing ones by hand." >&2; return 1; }
}

# bop_merge_keys KEYS FILE: FILE (pretty JSON as the service writes it) with the member lines KEYS
# after the opening brace. The file's own top-level lines (2-space indent) of those keys are
# dropped first, so no key repeats (Config::load refuses duplicates), and a comma left before the
# closing brace is removed.
bop_merge_keys() {
  KEYS="$1" awk '
    BEGIN {
      n = split(ENVIRON["KEYS"], L, "\n")
      for (i = 1; i <= n; i++) {
        if (L[i] ~ /^  "[^"]*"[ \t]*:/) { k = L[i]; sub(/^  "/, "", k); sub(/".*/, "", k); drop[k] = 1 }
      }
      m = 0
    }
    NR == 1 { out[++m] = $0; out[++m] = ENVIRON["KEYS"]; next }
    {
      if ($0 ~ /^  "[^"]*"[ \t]*:/) { k = $0; sub(/^  "/, "", k); sub(/".*/, "", k); if (k in drop) next }
      out[++m] = $0
    }
    END {
      for (i = 2; i <= m; i++) if (out[i] ~ /^}/ && out[i - 1] ~ /,[ \t]*$/) sub(/,[ \t]*$/, "", out[i - 1])
      for (i = 1; i <= m; i++) print out[i]
    }' "$2"
}

# bop_migrate_config SRC DEST KEYS DATA_DIR: write the service config DEST from SRC, the config of
# an install-dir (by hand) run, with the member lines KEYS (each ending in a comma: download_dir,
# cache_dir, ...) that point the service at its data root DATA_DIR. The caller checks that DEST
# does not exist yet (this never looks). SRC empty or missing: a fresh config of KEYS plus
# models_dir. SRC that sets download_dir to a path (a string, not the null a program-written
# config holds): copied as is, with a note to check it. Pretty JSON (first line `{`): KEYS merged
# in by bop_merge_keys. Anything else: copied, and KEYS printed to stderr for the user to add.
# SRC is read once (bop_read_old; one that cannot be read counts as missing, with a warning), and
# the account writes DEST. Fails when DEST could not be written.
bop_migrate_config() {
  _bop_src="$1"; _bop_dest="$2"; _bop_keys="$3"; _bop_data="$4"
  _bop_tmp="$(mktemp -d)" || return 1
  if [ -z "$_bop_src" ] || [ ! -f "$_bop_src" ]; then
    _bop_src=""
  elif ! bop_read_old "$_bop_src" > "$_bop_tmp/old"; then
    echo "Could not read $_bop_src (a link to a file of another account?), so its settings were not taken over." >&2
    _bop_src=""
  fi
  case "$_bop_keys" in
    *'"log_path"'*) _bop_added="download_dir, cache_dir, log_path" ;;
    *) _bop_added="download_dir, cache_dir" ;;
  esac
  _bop_how=fresh
  if [ -n "$_bop_src" ] && grep -Eq '"download_dir"[[:space:]]*:[[:space:]]*"' "$_bop_tmp/old"; then
    _bop_how=copied
    cp "$_bop_tmp/old" "$_bop_tmp/new"
  elif [ -n "$_bop_src" ] && [ "$(head -n 1 "$_bop_tmp/old")" = "{" ]; then
    # Pretty JSON as the service writes it: insert the keys after the opening brace.
    _bop_how=merged
    bop_merge_keys "$_bop_keys" "$_bop_tmp/old" > "$_bop_tmp/new"
  elif [ -n "$_bop_src" ]; then
    _bop_how=by-hand
    cp "$_bop_tmp/old" "$_bop_tmp/new"
  else
    printf '{\n%s\n  "models_dir": "models"\n}\n' "$_bop_keys" > "$_bop_tmp/new"
  fi
  # shellcheck disable=SC2016 # expanded by the inner sh
  if ! bop_as_service sh -c 'umask 027; cat > "$1" || { rm -f "$1"; exit 1; }' sh "$_bop_dest" < "$_bop_tmp/new"; then
    rm -rf "$_bop_tmp"
    echo "Could not write the config $_bop_dest as the service account." >&2
    return 1
  fi
  rm -rf "$_bop_tmp"
  case "$_bop_how" in
    copied) echo "Copied $_bop_src to $_bop_dest; it already sets download_dir: check that it points at $_bop_data." ;;
    merged) echo "Moved the config to $_bop_dest ($_bop_added and runtime dirs added)." ;;
    by-hand)
      echo "Copied $_bop_src to $_bop_dest. Add these keys to it by hand:" >&2
      echo "$_bop_keys" >&2
      ;;
  esac
}

# bop_ensure_config CONFIG SRC KEYS DATA_DIR: write CONFIG (bop_migrate_config) unless it exists
# (never overwrites), then make it 0640, all as the account. Fails, with a warning, when there is
# no config the service can use.
bop_ensure_config() {
  if [ ! -f "$1" ]; then
    if [ -e "$1" ]; then
      echo "$1 is not a file, so the service has no config: move it away, then run the installer again." >&2
      return 1
    fi
    bop_migrate_config "$2" "$1" "$3" "$4" || return 1
  fi
  bop_as_service chmod 0640 "$1" 2>/dev/null \
    || { echo "$1 is not $BOP_ACCOUNT's (a link, or another owner?): its owner and mode are left as they are, and the service may fail to read or save it." >&2; return 1; }
}

# bop_print_urls CONFIG EXE: the addresses an install prints. The web UI is HTTPS (self-signed
# certificate, a sign-in; the first visit creates the first account with the one-time code that
# `setup-code` prints); Blue Iris uses the plain HTTP port with no account. The ports are the
# config's when it names them (a pretty config, one key per line), else the defaults. The account
# and the host words come from BOP_URL_USER, BOP_URL_WEB_HOST and BOP_URL_IRIS_HOST. It reads a
# file of the account's as root: call it before the service is started, and print the text after.
bop_print_urls() {
  _bop_port=""; _bop_https=""
  # Only a file, and only its first MiB: what the account put at this place could otherwise block a
  # read for ever, or fill the memory.
  if [ -f "$1" ]; then
    _bop_port=$(head -c 1048576 "$1" 2>/dev/null | sed -n 's/^[[:space:]]*"port":[[:space:]]*\([0-9][0-9]*\).*/\1/p' | head -n 1 || true)
    _bop_https=$(head -c 1048576 "$1" 2>/dev/null | sed -n 's/^[[:space:]]*"https_port":[[:space:]]*\([0-9][0-9]*\).*/\1/p' | head -n 1 || true)
  fi
  echo "Web UI:    https://${BOP_URL_WEB_HOST}:${_bop_https:-32169}/ (self-signed certificate; on the first visit,"
  echo "           create the first account with the code that this prints:"
  echo "           sudo -u ${BOP_URL_USER} $2 --config $1 setup-code)"
  echo "Blue Iris: http://${BOP_URL_IRIS_HOST}:${_bop_port:-32168} (plain HTTP, no account)"
}
