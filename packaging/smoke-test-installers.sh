#!/usr/bin/env bash
# Install, check and uninstall this runner's installer(s) in <dir> (CI only: it changes the
# machine and needs admin / passwordless sudo). Usage: packaging/smoke-test-installers.sh <dir>
#
# Windows: the smoke test bounds each program it starts (msiexec, icacls, the CLI). As a last line
# this script runs it with its output in <dir>/smoke-<rounds>.log (copied here as it grows, every
# 2 s) and a deadline (SMOKE_TEST_TIMEOUT, default 10m for one round and 20m for more, under the
# workflow step's 25 min): past it, pwsh is killed, and its kill-on-close job (Enter-BopJob in
# bounded.ps1) ends every process it started, which could otherwise hold the step's output open
# and keep the step from ending; then packaging/windows/diagnose.ps1 reports the machine's state
# (also in <dir>/smoke-diagnostics-<rounds>.log; the workflow uploads both with the msiexec logs).
# SMOKE_ROUNDS (Windows only, default 1,2,3,4,5,6,7,8): the rounds of smoke-test.ps1 to run; CI runs
# each round as a step of its own, so the step list shows which round a lost runner was in.
# SMOKE_REBUILT_DIR (Windows only, needed by round 9): a folder, as a Windows path (cygpath -w), with
# exactly one .msi, a second build of the same version as the one in <dir>, and the four exes it was
# built from; passed to smoke-test.ps1 as -RebuiltDir.
set -euo pipefail

DIR="${1:?Usage: $0 <dir>}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
one() { # exactly one file matching the glob
  # shellcheck disable=SC2086 # the glob must expand
  set -- $1
  [ $# -eq 1 ] && [ -f "$1" ] || { echo "expected one installer, found: $*" >&2; exit 1; }
  echo "$1"
}

windows() {
  local msi limit rounds tag log pid winpid seconds waited=0 rc=0 shown=0 rebuilt=()
  msi="$(one "$DIR/*.msi")"
  rounds="${SMOKE_ROUNDS:-1,2,3,4,5,6,7,8}"
  if [[ "$rounds" == *,* ]]; then limit="${SMOKE_TEST_TIMEOUT:-20m}"; else limit="${SMOKE_TEST_TIMEOUT:-10m}"; fi
  case "$limit" in
    *m) seconds=$(( ${limit%m} * 60 )) ;;
    *s) seconds="${limit%s}" ;;
    *) seconds="$limit" ;;
  esac
  if [ -n "${SMOKE_REBUILT_DIR:-}" ]; then rebuilt=(-RebuiltDir "$SMOKE_REBUILT_DIR"); fi
  tag="${rounds//,/-}"
  log="$DIR/smoke-$tag.log"
  # -NonInteractive: a prompt fails instead of waiting; stdin from /dev/null: nothing reads the
  # runner's. Into a file, not the step's pipe: a process left behind cannot hold the step open.
  pwsh -NoProfile -NonInteractive -File "$ROOT/packaging/windows/smoke-test.ps1" -Msi "$msi" -Rounds "$rounds" \
    ${rebuilt[@]+"${rebuilt[@]}"} </dev/null >"$log" 2>&1 &
  pid=$!
  winpid="$(cat "/proc/$pid/winpid" 2>/dev/null || true)"
  # What the log gained since the last call, as it is (a line cut in two goes on at the next
  # call): read here, so no reader of the file is left holding the step's output.
  show() {
    local size
    size="$(stat -c %s "$log" 2>/dev/null || echo 0)"
    if [ "$size" -gt "$shown" ]; then
      tail -c +"$((shown + 1))" "$log" | head -c "$((size - shown))"
      shown="$size"
    fi
  }
  while kill -0 "$pid" 2>/dev/null && [ "$waited" -lt "$seconds" ]; do
    sleep 2
    waited=$((waited + 2))
    show
  done
  if kill -0 "$pid" 2>/dev/null; then
    # pwsh alone, by its Windows id: this shell has not reaped it, so the id is still its own.
    # Its kill-on-close job then ends every process it started. When Enter-BopJob could not make
    # that job (its warning is in the log), taskkill /T is the fallback: by parent ids, so it
    # misses orphans, but better than leaving the whole tree.
    if [ -n "$winpid" ]; then
      if grep -q "could not put this test in a kill-on-close job" "$log" 2>/dev/null; then
        taskkill //F //T //PID "$winpid" >/dev/null 2>&1 || true
      else
        taskkill //F //PID "$winpid" >/dev/null 2>&1 || true
      fi
    fi
    kill -9 "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
    show
    echo "SMOKE TEST FAILED: rounds $rounds still running after $limit (stopped with every process it started; msiexec's service-side work may still run). The machine's state follows." >&2
    timeout 180s pwsh -NoProfile -NonInteractive -File "$ROOT/packaging/windows/diagnose.ps1" -LogDir "$DIR" \
      </dev/null >"$DIR/smoke-diagnostics-$tag.log" 2>&1 || true
    cat "$DIR/smoke-diagnostics-$tag.log"
    return 124
  fi
  wait "$pid" || rc=$?
  show
  return "$rc"
}

case "$(uname -s)" in
  MINGW* | MSYS* | CYGWIN*)
    windows ;;
  Linux)
    "$ROOT/packaging/linux/smoke-test.sh" "$(one "$DIR/*.deb")" "$(one "$DIR/*.rpm")" ;;
  Darwin)
    "$ROOT/packaging/macos/smoke-test.sh" "$(one "$DIR/*.pkg")" ;;
  *) echo "unsupported OS $(uname -s)" >&2; exit 2 ;;
esac
