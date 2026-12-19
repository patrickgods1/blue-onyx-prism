#!/usr/bin/env bash
# Pack a release folder as a .tar.gz whose files belong to root and that only root can change, and
# check that it is so: unpacked by root (`sudo tar`, into /opt, say), files with the build machine's
# owner would belong to whoever has that id there, who could then change programs that root runs. Used by release.yml ("Archive") and
# by packaging.yml, so it does not first run at the tag.
# Usage: packaging/release/pack-archive.sh <folder>            -> <folder>.tar.gz beside it
#        packaging/release/pack-archive.sh --check <file.tar.gz>
set -euo pipefail

# Every entry is owned by 0:0, none but a link is writable by group or others, none is setuid, setgid
# or sticky, and there is one. GNU tar lists "mode uid/gid size ...", bsdtar
# (macOS) "mode links uid gid size ...".
check() {
  local listing
  listing="$(tar --numeric-owner -tvzf "$1")"
  printf '%s\n' "$listing" | awk -v file="$1" '
    NF == 0 { next }
    { n++ }
    !($2 == "0/0" || ($2 ~ /^[0-9]+$/ && $3 == "0" && $4 == "0")) {
      if (++bad <= 5) print "not owned by 0:0 in " file ": " $0
      next
    }
    $1 !~ /^l/ && (substr($1, 6, 1) == "w" || substr($1, 9, 1) == "w" || $1 ~ /[sStT]/) {
      if (++bad <= 5) print "mode not safe in " file ": " $0
    }
    END {
      if (n == 0) { print file " is empty"; exit 1 }
      if (bad > 0) { print bad " of " n " entries of " file " have a wrong owner or mode"; exit 1 }
      print n " entries of " file " all owned by 0:0, none writable by others"
    }'
}

if [ $# -eq 2 ] && [ "$1" = --check ]; then
  check "$2"
  exit
fi
if [ $# -ne 1 ] || [ ! -d "$1" ]; then
  echo "Usage: $0 <folder> | --check <file.tar.gz>" >&2
  exit 2
fi
DIR="$(cd "$(dirname "$1")" && pwd)"
NAME="$(basename "$1")"
case "$(tar --version)" in
  *GNU*) owner=(--owner=0 --group=0 --numeric-owner) ;;
  *) owner=(--uid 0 --gid 0) ;;
esac
# What came out of other archives (runtime libraries) may be writable by a group.
chmod -R go-w "$DIR/$NAME"
tar "${owner[@]}" -czf "$DIR/$NAME.tar.gz" -C "$DIR" "$NAME"
check "$DIR/$NAME.tar.gz"
