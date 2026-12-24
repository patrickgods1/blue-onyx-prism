#!/usr/bin/env python3
"""Check that a pull request that only moves code loses nothing: no test, no served file, no file of a package.

Usage:
  check_move.py snapshot tests OUT [cargo options]     # after `cargo test` with the same options
  check_move.py snapshot files OUT --archive STAGE DIST # STAGE: the staged archive folder; DIST: the installers
  check_move.py fetch ci|packaging OLD NEW              # in a pull request's run: its base's and its own snapshots
  check_move.py compare ci|packaging OLD NEW [--allow FILE]
  check_move.py --self-test

ci.yml and packaging.yml take the snapshots on every run and compare them in their job `move-check`, for
branches named `move/...` (docs/DEVELOPMENT.md "Move pull requests").

A snapshot is `<system>/<part>.txt` (PARTS), sorted lines of `<name><TAB><what it is>`:
- tests.txt, tests-openvino-only.txt: the last part of every test's name (a move changes the modules before
  it) and whether it is ignored. Two tests with one name are two lines.
- served.txt: each file served under /static/ and the root icons, with its type and SHA-256, asked through the
  router by the unit test `served_files_snapshot` (src/server/pages.rs), which writes it.
- archive.txt, deb.txt, rpm.txt, pkg.txt, msi.txt: paths, modes and owners where the format has them, and the
  install scripts. No sizes or dates: they differ between two builds of one commit.

`compare` prints every difference and fails on each, except those FILE (the pull request's text) names in one
block fenced as ```move-allow, a line for each script: `added|removed|changed /static/<name>.js`. Every named
difference must be there, in every system's served.txt. Nothing else can be allowed.

Exit codes: 0 nothing lost, 1 differences, 2 the check could not do its work (a missing or empty part too).
"""
import argparse
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# What each workflow's snapshots must hold. Never read from the files found: a part missing on both sides
# would count as equal.
PARTS = {
    "ci": {
        "Linux": ["served", "tests", "tests-openvino-only"],
        "macOS": ["served", "tests"],
        "Windows": ["served", "tests"],
    },
    "packaging": {
        "Linux": ["archive", "deb", "rpm"],
        "macOS": ["archive", "pkg"],
        "Windows": ["archive", "msi"],
    },
}
# How long `fetch` waits for the base's snapshots: its run on main may have started minutes ago, and its macOS
# job may wait for a machine.
BASE_WAIT = 60 * 60
# The pull request's own ones are uploaded before `fetch` starts; only GitHub's list may lag.
OWN_WAIT = 2 * 60
POLL = 60
# How far back `base_run` looks for a commit packaging.yml ran on.
MAX_ANCESTORS = 100


class Fail(Exception):
    """The check could not do its work."""


def write_part(out, part, rows):
    """`rows`: (name, what) pairs."""
    if not rows:
        raise Fail(f"{part}: nothing found")
    for row in rows:
        if any(c in field for field in row for c in "\t\r\n"):
            raise Fail(f"{part}: a tab or line break in {row!r}")
    Path(out).mkdir(parents=True, exist_ok=True)
    text = "".join(f"{name}\t{what}\n" for name, what in sorted(rows))
    (Path(out) / f"{part}.txt").write_bytes(text.encode("utf-8"))
    print(f"{part}.txt: {len(rows)} lines")


def read_part(path):
    """Counter of (name, what)."""
    try:
        text = path.read_bytes().decode("utf-8")
    except FileNotFoundError:
        raise Fail(f"{path} is missing") from None
    if not text:
        raise Fail(f"{path} is empty")
    rows = [tuple(line.split("\t")) for line in text.split("\n")[:-1]]
    if not text.endswith("\n") or any(len(r) != 2 or not r[0] for r in rows):
        raise Fail(f"{path} is damaged")
    return Counter(rows)


# --- snapshot: tests ---------------------------------------------------------------------------------------


def listed_tests(text):
    """Counter of the full names in what `cargo test -- --list` printed."""
    names, counted = [], 0
    for line in text.splitlines():
        if m := re.fullmatch(r"(\d+) tests?, (\d+) benchmarks?", line):
            counted += int(m[1]) + int(m[2])
        elif m := re.fullmatch(r"(.+): (?:test|benchmark)", line):
            names.append(m[1])
    if not names or len(names) != counted:
        raise Fail(f"read {len(names)} tests where the test programs count {counted}")
    return Counter(names)


def leaf(name):
    """The name without its modules; a doc example's without its file and line too."""
    if m := re.fullmatch(r"\S+ - (.*?) ?\(line \d+\).*", name):
        return f"{m[1].rsplit('::', 1)[-1]} (doc example)".strip()
    return name.rsplit("::", 1)[-1]


def test_rows(every, ignored):
    every, ignored = listed_tests(every), listed_tests(ignored)
    if ignored - every:
        raise Fail(f"listed as ignored only: {sorted(ignored - every)[:5]}")
    return [(leaf(n), "runs") for n in (every - ignored).elements()] + [(leaf(n), "ignored") for n in ignored.elements()]


def snapshot_tests(out, options):
    if unknown := set(options) - {"--no-default-features"}:
        raise Fail(f"unknown options {sorted(unknown)}")
    part = "tests-openvino-only" if options else "tests"
    cargo = ["cargo", "test", "--locked", *options, "--", "--list"]
    write_part(out, part, test_rows(run_text(cargo), run_text([*cargo, "--ignored"])))


# --- snapshot: archive and installers ----------------------------------------------------------------------


def run_bytes(cmd):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, cwd=ROOT)
    if p.returncode:
        raise Fail(f"`{' '.join(map(str, cmd[:6]))}` failed ({p.returncode})")
    return p.stdout


def run_text(cmd):
    return run_bytes(cmd).decode("utf-8").replace("\r\n", "\n")


def tar_rows(tar, prefix=""):
    rows = []
    for m in tar:
        kind = "dir" if m.isdir() else "file" if m.isfile() else f"link to {m.linkname}" if m.issym() or m.islnk() else "other"
        rows.append((prefix + m.name, f"{kind} {m.mode:o} {m.uid}:{m.gid}"))
    return rows


def deb_rows(data):
    """The files, and the control files (install scripts, conffiles) as `control: <name>`."""
    if data[:8] != b"!<arch>\n":
        raise Fail("not a .deb")
    rows, at, seen = [], 8, set()
    while at < len(data):
        name, size = data[at : at + 16].decode("ascii").strip().rstrip("/"), int(data[at + 48 : at + 58])
        body, at = data[at + 60 : at + 60 + size], at + 60 + size + size % 2
        kind = name.split(".tar")[0]
        if kind in ("control", "data"):
            seen.add(kind)
            with tarfile.open(fileobj=io.BytesIO(body)) as tar:
                rows += tar_rows(tar, "control: " if kind == "control" else "")
    if seen != {"control", "data"}:
        raise Fail(f"the .deb has only {sorted(seen)}")
    return rows


def rpm_rows(path):
    files = run_text(["rpm", "-qp", "--qf", r"[%{FILENAMES}\t%{FILEMODES:perms} %{FILEUSERNAME}:%{FILEGROUPNAME}\n]", path])
    scripts = re.findall(r"^(\w+) (?:scriptlet|program)\b", run_text(["rpm", "-qp", "--scripts", path]), re.M)
    return [tuple(line.split("\t")) for line in files.splitlines()] + [(f"script: {s}", "there") for s in scripts]


def pkg_rows(path):
    with tempfile.TemporaryDirectory() as tmp:
        top = Path(tmp) / "pkg"
        run_bytes(["pkgutil", "--expand", path, top])
        rows = []
        for f in top.rglob("*"):
            if f.is_file():
                mode = "executable" if f.stat().st_mode & 0o111 else "file"
                rows.append((f"package: {f.relative_to(top).as_posix()}", mode))
        for bom in top.rglob("Bom"):
            for line in run_text(["lsbom", "-p", "MUGf", bom]).splitlines():
                mode, user, group, name = line.split("\t")
                rows.append((name, f"{mode.strip()} {user}:{group}"))
    return rows


def msi_rows(tables):
    """From the lines of packaging/windows/msi-files.ps1: `<table><TAB><column>...`."""
    rows = {"File": [], "Component": [], "Directory": []}
    for line in tables.splitlines():
        table, *columns = line.split("\t")
        if table not in rows:
            raise Fail(f"unexpected line from msi-files.ps1: {line!r}")
        rows[table].append(columns)
    folder_of = dict(rows["Component"])
    folders = {d: (parent, name) for d, parent, name in rows["Directory"]}

    def folder(d):
        parent, name = folders[d]
        # `target:source`, each `short|long`; "." is the parent itself, which Windows Installer sets.
        name = name.split(":")[0].split("|")[-1]
        name = d if name == "." or not parent or parent == d else name
        return name if not parent or parent == d else f"{folder(parent)}/{name}"

    return [(f"{folder(folder_of[c])}/{name.split('|')[-1]}", "file") for _, c, name in rows["File"]]


def folder_rows(top):
    return [(f.relative_to(top.parent).as_posix(), "dir" if f.is_dir() else "file") for f in top.rglob("*")]


def one(dist, pattern):
    found = sorted(Path(dist).glob(pattern))
    if len(found) != 1:
        raise Fail(f"{len(found)} files {pattern} in {dist}, expected one")
    return found[0].resolve()


def snapshot_files(out, stage, dist):
    stage = Path(stage)
    if sys.platform == "win32":
        # The .zip is made by release.yml alone, from this folder.
        write_part(out, "archive", folder_rows(stage))
        script = ROOT / "packaging/windows/msi-files.ps1"
        write_part(out, "msi", msi_rows(run_text(["pwsh", "-NoProfile", "-File", script, "-Path", one(dist, "*.msi")])))
        return
    with tarfile.open(one(stage.parent, f"{stage.name}.tar.gz")) as tar:
        write_part(out, "archive", tar_rows(tar))
    if sys.platform == "darwin":
        write_part(out, "pkg", pkg_rows(one(dist, "*.pkg")))
    else:
        write_part(out, "deb", deb_rows(one(dist, "*.deb").read_bytes()))
        write_part(out, "rpm", rpm_rows(one(dist, "*.rpm")))


# --- fetch -------------------------------------------------------------------------------------------------


def git(*args):
    return run_text(["git", *args]).splitlines()


def gh(path):
    """The answer to a GET, as bytes. Tries again: one dropped connection must not cost the wait."""
    for left in (3, 2, 1, 0):
        try:
            return run_bytes(["gh", "api", path])
        except Fail:
            if not left:
                raise
            time.sleep(20)


def filter_paths(workflow_text):
    """The `paths:` list of packaging.yml (`paths: &paths`), as git pathspecs with GitHub's `*`."""
    block = re.search(r"^ +paths: &paths\n((?: +- .*\n)+)", workflow_text, re.M)
    paths = re.findall(r'^ +- "(.*)"$', block[1], re.M) if block else []
    if not paths or len(paths) != block[1].count("\n") or any(p.startswith("!") for p in paths):
        raise Fail("cannot read the `paths:` list of packaging.yml")
    return [f":(glob){p}" for p in paths]


def base_run(workflow, commits, run_on, changed):
    """The run on main to compare with: (commit, run). `commits`: the base and its first parents, newest
    first; `run_on(commit)`: the push run or None; `changed(commit, base)`: files packaging.yml's filter names
    that differ between the two."""
    base = commits[0]
    if workflow != "packaging":
        commits = commits[:1]
    for commit in commits:
        if commit != base and (files := changed(commit, base)):
            raise Fail(
                f"packaging.yml did not run on {base}, although these of its files changed since {commit}: "
                f"{', '.join(files[:5])}. Merge main into this branch once a later commit of main has a run."
            )
        if run := run_on(commit):
            return commit, run
    raise Fail(f"{workflow}.yml has no push run on {base}" + (f" or the {len(commits) - 1} commits before it" if commits[1:] else ""))


def wait_for(run_id, workflow, whose, limit, api, sleep=time.sleep, now=time.monotonic):
    """The newest artifact of every system, once all are there: {system: artifact}."""
    end = now() + limit
    while True:
        # The run first: once it has ended, the list read after it is complete.
        run = json.loads(api(f"actions/runs/{run_id}"))
        listed = json.loads(api(f"actions/runs/{run_id}/artifacts?per_page=100"))["artifacts"]
        newest = {a["name"]: a for a in sorted(listed, key=lambda a: a["id"])}
        found = {s: newest.get(f"move-{workflow}-{s}") for s in PARTS[workflow]}
        missing = [s for s, a in found.items() if a is None]
        url = run.get("html_url")
        if any(a and a["expired"] for a in found.values()):
            raise Fail(f"{whose} snapshots have expired ({url}). Merge main into this branch: the base is then a newer commit.")
        if not missing:
            return found
        if run["status"] == "completed":
            raise Fail(
                f"{whose} run has ended without a snapshot of {', '.join(missing)} ({url}): the job failed before it, "
                f"or found no machine. Run its failed jobs again (`gh run rerun {run_id} --failed`), then this job."
            )
        if now() >= end:
            raise Fail(
                f"{whose} run has no snapshot of {', '.join(missing)} yet ({url}) after {limit // 60} minutes. "
                "Run this job again once it has."
            )
        print(f"waiting for {whose} snapshot of {', '.join(missing)} ({url})", flush=True)
        sleep(POLL)


def save_snapshot(data, wanted, folder):
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        if sorted(z.namelist()) != sorted(f"{p}.txt" for p in wanted):
            raise Fail(f"{folder.name}: the snapshot holds {sorted(z.namelist())}, expected {wanted}")
        folder.mkdir(parents=True)
        for name in z.namelist():
            (folder / name).write_bytes(z.read(name))


def fetch(workflow, old, new):
    repo = f"repos/{os.environ['GITHUB_REPOSITORY']}"
    if (target := os.environ["GITHUB_BASE_REF"]) != "main":
        raise Fail(f"this pull request goes into {target}: only commits of main have a snapshot to compare with")
    # A pull request's run tests the merge of the branch into main. Its first parent is the main it was tested
    # with; the merge base would be older, and what others merged since would count as this branch's change.
    commit, *parents = git("rev-list", "--parents", "-n1", "HEAD")[0].split()
    if len(parents) != 2 or commit != os.environ["GITHUB_SHA"]:
        raise Fail(f"HEAD ({commit}) is not the merge commit of this run")
    commits = git("rev-list", "--first-parent", f"--max-count={MAX_ANCESTORS}", parents[0])

    def run_on(sha):
        query = f"actions/workflows/{workflow}.yml/runs?head_sha={sha}&event=push&branch=main&per_page=1"
        return next(iter(json.loads(gh(f"{repo}/{query}"))["workflow_runs"]), None)

    # The list holds packaging.yml itself, so it is the same at every commit without a run since.
    specs = filter_paths(run_text(["git", "show", f"{parents[0]}:.github/workflows/packaging.yml"]))
    base, run = base_run(workflow, commits, run_on, lambda a, b: git("diff", "--no-renames", "--name-only", a, b, "--", *specs))
    # Flushed, so that the log keeps the order with the error texts.
    print(f"base: {base} ({run['html_url']})" + ("" if base == parents[0] else f", the same packages as {parents[0]}"), flush=True)
    for run_id, whose, limit, folder in (
        (run["id"], "the base's", BASE_WAIT, old),
        (os.environ["GITHUB_RUN_ID"], "this pull request's", OWN_WAIT, new),
    ):
        for system, a in wait_for(run_id, workflow, whose, limit, lambda path: gh(f"{repo}/{path}")).items():
            save_snapshot(gh(f"{repo}/actions/artifacts/{a['id']}/zip"), PARTS[workflow][system], Path(folder) / system)


# --- compare -----------------------------------------------------------------------------------------------


def allowed_changes(text):
    """The lines of the pull request's `move-allow` block, {} without one."""
    blocks, inside = [], None
    for line in text.splitlines():
        if inside is None:
            if re.fullmatch(r"\s*```+\s*move-allow\s*", line):
                inside = []
        elif re.fullmatch(r"\s*```+\s*", line):
            blocks.append(inside)
            inside = None
        else:
            inside.append(" ".join(line.split()))
    if inside is not None or len(blocks) > 1:
        raise Fail("the pull request's text must have one closed `move-allow` block, or none")
    lines = [line for block in blocks for line in block if line]
    for line in lines:
        if not re.fullmatch(r"(added|removed|changed) /static/[\w.-]+\.js", line):
            raise Fail(f"move-allow: {line!r} is not `added|removed|changed /static/<name>.js`; nothing else can be allowed")
    return set(lines)


def differences(old, new):
    """(line, detail) for each: the line as `move-allow` has it."""
    sides = {}  # name -> (what it was, what it is)
    for side, rows in enumerate((old, new)):
        for (name, what), count in rows.items():
            sides.setdefault(name, (Counter(), Counter()))[side][what] = count
    out = []
    for name, (was, now) in sorted(sides.items()):
        gone, come = sorted((was - now).elements()), sorted((now - was).elements())
        both = min(len(gone), len(come))
        out += [(f"changed {name}", f"{a} -> {b}") for a, b in zip(gone, come)]
        for word, rest, before in (("removed", gone[both:], was), ("added", come[both:], now)):
            total = sum(before.values())
            of = f", {len(rest)} of {total} with this name" if total > 1 else ""
            out += [(f"{word} {name}", what + of) for what in rest]
    return out


def compare(workflow, old, new, allow_text=""):
    """(lines to print, number of differences that are not allowed)."""
    allowed, lines, bad = allowed_changes(allow_text), [], 0
    for system, parts in PARTS[workflow].items():
        for side in (old, new):
            if extra := {p.name for p in (Path(side) / system).glob("*")} - {f"{p}.txt" for p in parts}:
                raise Fail(f"{side}/{system}: unknown parts {sorted(extra)}")
        for part in parts:
            was, now = (read_part(Path(side) / system / f"{part}.txt") for side in (old, new))
            found = differences(was, now)
            may = allowed if part == "served" else set()
            lines.append(f"{system} {part}: {sum(was.values())} before, {sum(now.values())} now, {len(found)} differences")
            for line, detail in found:
                bad += line not in may
                lines.append(f"  {'(allowed) ' if line in may else ''}{line} ({detail})")
            for line in sorted(may - {line for line, _ in found}):
                bad += 1
                lines.append(f"  allowed in the pull request's text, but it did not happen: {line}")
    if allowed and not any("served" in parts for parts in PARTS[workflow].values()):
        raise Fail(f"{workflow} compares no served files, so nothing can be allowed")
    return lines, bad


# --- self-test ---------------------------------------------------------------------------------------------


def self_test():
    failed = []

    def check(what, ok):
        if not ok:
            failed.append(what)
            print(f"FAIL {what}", file=sys.stderr)

    def fails(what, want, f, *args, **kw):
        try:
            got = f(*args, **kw)
        except Fail as e:
            check(f"{what}: {e}", want in str(e))
        else:
            check(f"{what}: no error, {got!r}", False)

    # Tests: what cargo prints, two programs and the doc examples.
    listing = (
        "a::tests::off: test\na::tests::same: test\nb::tests::same: test\n\n3 tests, 0 benchmarks\n"
        "\n0 tests, 0 benchmarks\nsrc/lib.rs - (line 2): test\nsrc/a.rs - a::Z::show (line 7): test\n\n2 tests, 0 benchmarks\n"
        "all doctests ran in 0.38s\n"
    )
    ignored = "a::tests::off: test\n\n1 test, 0 benchmarks\n"
    rows = test_rows(listing, ignored)
    check("test names", sorted(rows) == [("(doc example)", "runs"), ("off", "ignored"), ("same", "runs"), ("same", "runs"), ("show (doc example)", "runs")])
    fails("a line it cannot read", "where the test programs count", listed_tests, listing.replace("off: test", "off - test"))
    fails("no tests", "read 0 tests", listed_tests, "")
    fails("ignored but not listed", "ignored only", test_rows, listing, "x::y: test\n\n1 test, 0 benchmarks\n")

    sha = {n: hashlib.sha256(n.encode()).hexdigest() for n in ("live", "old", "new")}
    served = [("/static/review.js", f"text/javascript {sha['old']}"), ("/static/live.js", f"text/javascript {sha['live']}")]
    deb = [("opt/p/prism", "file 755 0:0"), ("control: postinst", "file 755 0:0")]

    def case(workflow, change=None, allow=""):
        """`change(NEW, OLD)` edits a snapshot that starts out the same on both sides."""
        with tempfile.TemporaryDirectory() as tmp:
            sides = [Path(tmp) / "old", Path(tmp) / "new"]
            for side in sides:
                for system, parts in PARTS[workflow].items():
                    for part in parts:
                        part_rows = rows if part.startswith("tests") else served if part == "served" else deb
                        text = "".join(f"{n}\t{w}\n" for n, w in sorted(part_rows))
                        (side / system).mkdir(parents=True, exist_ok=True)
                        (side / system / f"{part}.txt").write_bytes(text.encode())
            if change:
                change(sides[1], sides[0])
            lines, bad = compare(workflow, *sides, allow)
            return "\n".join(lines), bad

    def sub(name, a, b, systems=("Linux", "macOS", "Windows")):
        def change(new, _old):
            for system in systems:
                f = new / system / f"{name}.txt"
                text = f.read_bytes().decode()
                assert a in text, (name, a)
                f.write_bytes(text.replace(a, b, 1).encode())

        return change

    check("equal", case("ci")[1] == 0 and case("packaging")[1] == 0)
    moved = test_rows(listing.replace("a::", "c::d::").replace("src/a.rs", "src/c/d.rs").replace("line 7", "line 70"), ignored.replace("a::", "c::d::"))
    check("a renamed module", sorted(moved) == sorted(rows))
    for what, workflow, change, says, count in [
        ("a dropped test", "ci", sub("tests", "off\tignored\n", ""), "removed off (ignored)", 3),
        ("one of two tests with one name", "ci", sub("tests", "same\truns\n", ""), "removed same (runs, 1 of 2 with this name)", 3),
        ("a test that is now ignored", "ci", sub("tests", "same\truns", "same\tignored"), "changed same (runs -> ignored)", 3),
        ("a test lost on one system", "ci", sub("tests", "same\truns\n", "", ["Windows"]), "removed same", 1),
        ("a test lost without ONNX Runtime", "ci", sub("tests-openvino-only", "same\truns\n", "", ["Linux"]), "removed same", 1),
        ("a new test", "ci", sub("tests", "same\t", "more\truns\nsame\t"), "added more (runs)", 3),
        ("a dropped route", "ci", sub("served", f"{served[0][0]}\t{served[0][1]}\n", ""), "removed /static/review.js", 3),
        ("a changed byte", "ci", sub("served", sha["old"], sha["new"]), "changed /static/review.js", 3),
        ("a file missing from the .deb", "packaging", sub("deb", "opt/p/prism\tfile 755 0:0\n", "", ["Linux"]), "removed opt/p/prism", 1),
        ("a missing install script", "packaging", sub("deb", "control: postinst\tfile 755 0:0\n", "", ["Linux"]), "removed control: postinst", 1),
        ("a changed mode", "packaging", sub("deb", "prism\tfile 755", "prism\tfile 644", ["Linux"]), "changed opt/p/prism (file 755 0:0 -> file 644 0:0)", 1),
    ]:
        text, bad = case(workflow, change)
        check(f"{what}: {bad}\n{text}", bad == count and says in text)

    def drop(*sides):
        for side in sides:
            (side / "macOS/tests.txt").unlink()

    fails("a missing part", "is missing", case, "ci", lambda new, old: drop(new))
    fails("a part missing on both sides", "is missing", case, "ci", drop)
    fails("an empty part", "is empty", case, "ci", lambda new, old: (new / "Linux/served.txt").write_bytes(b""))
    fails("a part cut short", "is damaged", case, "ci", lambda new, old: (new / "Linux/tests.txt").write_bytes(b"same\tru"))
    fails("an unknown part", "unknown parts", case, "ci", lambda new, old: (new / "Linux/more.txt").write_bytes(b"a\tb\n"))

    # Allowed changes: a script split, as GitHub's editor sends it.
    block = "Splits review.\r\n\r\n```move-allow\r\nchanged /static/review.js\r\nadded /static/review-save.js\r\n```\r\nMore.\r\n"

    def split(new, old):
        sub("served", served[0][1], f"text/javascript {sha['new']}\n/static/review-save.js\ttext/javascript {sha['new']}")(new, old)

    def split_and(more):
        return lambda new, old: (split(new, old), more(new, old))

    check("an allowed split", case("ci", split, block)[1] == 0)
    check("a split nobody allowed", case("ci", split)[1] == 6)
    check("one more changed script", case("ci", split_and(sub("served", sha["live"], sha["new"])), block)[1] == 3)
    check("a split on one system", case("ci", split_and(lambda new, old: (new / "macOS/served.txt").write_bytes((old / "macOS/served.txt").read_bytes())), block)[1] == 2)
    text, bad = case("ci", None, block)
    check("allowed, but did not happen", bad == 6 and "did not happen: added /static/review-save.js" in text)
    check("a lost test beside an allowed split", case("ci", split_and(sub("tests", "same\truns\n", "")), block)[1] == 3)
    for line in ("removed same", "removed opt/p/prism", "changed /static/style.css", "changed /static/a.js twice", "lost /static/a.js"):
        fails(f"allowing {line!r}", "nothing else can be allowed", allowed_changes, f"```move-allow\n{line}\n```\n")
    fails("two blocks", "one closed", allowed_changes, block + block)
    fails("an open block", "one closed", allowed_changes, "```move-allow\nadded /static/a.js\n")
    fails("allowing in packaging", "nothing can be allowed", case, "packaging", None, block)

    # Packages.
    def tar(names, mode="w:xz"):
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode=mode) as t:
            for n in names:
                info = tarfile.TarInfo(n)
                info.mode = 0o755
                t.addfile(info)
        return buf.getvalue()

    def ar(members):
        out = b"!<arch>\n"
        for name, body in members:
            out += f"{name:<16}{0:<12}{0:<6}{0:<6}{100644:<8}{len(body):<10}`\n".encode() + body + b"\n" * (len(body) % 2)
        return out

    parts = [("debian-binary", b"2.0\n"), ("control.tar.xz", tar(["postinst"])), ("data.tar.xz", tar(["opt/p/prism"]))]
    check("a .deb", sorted(deb_rows(ar(parts))) == sorted(deb))
    fails("a .deb without its files", "only ['control']", deb_rows, ar(parts[:2]))
    msi = (
        "File\tCli\tCliC\tBLUEON~1.EXE|blue onyx.exe\nFile\tPy\tPyC\tt.py\nComponent\tCliC\tINSTALLFOLDER\nComponent\tPyC\tdScripts\n"
        "Directory\tTARGETDIR\t\tSourceDir\nDirectory\tProgramFiles64Folder\tTARGETDIR\t.\n"
        "Directory\tINSTALLFOLDER\tProgramFiles64Folder\tBLUEON~1|Blue Onyx Prism\nDirectory\tdScripts\tINSTALLFOLDER\tscripts\n"
    )
    top = "TARGETDIR/ProgramFiles64Folder/Blue Onyx Prism"
    check("an .msi", msi_rows(msi) == [(f"{top}/blue onyx.exe", "file"), (f"{top}/scripts/t.py", "file")])

    # The base.
    def look(workflow, runs, changed=()):
        return base_run(workflow, ["c3", "c2", "c1"], runs.get, lambda a, b: list(changed))

    check("the base itself", look("ci", {"c3": 3, "c2": 2}) == ("c3", 3))
    check("an older run with the same packages", look("packaging", {"c1": 1}) == ("c1", 1))
    fails("tests never compare with an older commit", "no push run on c3", look, "ci", {"c2": 2})
    fails("an older run with other packages", "src/a.rs", look, "packaging", {"c2": 2}, ["src/a.rs"])
    fails("no run at all", "or the 2 commits before it", look, "packaging", {})
    specs = filter_paths((ROOT / ".github/workflows/packaging.yml").read_text(encoding="utf-8"))
    needed = {"src/**", "assets/**", "packaging/**", "scripts/*.sh", "scripts/*.ps1", "scripts/ci/check_move.py", ".github/workflows/packaging.yml"}
    check("packaging.yml's paths", needed <= {s[len(":(glob)") :] for s in specs})
    fails("no paths", "cannot read", filter_paths, "on:\n  push:\n    branches: [main]\n")

    # Waiting: each poll gets the next (status, systems that have an artifact).
    def wait(polls, limit=180):
        clock, polls = [0], iter(polls)

        def api(path):
            if path.endswith("/7"):
                api.status, api.systems = next(polls)
                return json.dumps({"status": api.status, "html_url": "URL"})
            named = [{"name": f"move-ci-{s}", "id": i, "expired": s == "gone"} for i, s in enumerate(api.systems)]
            return json.dumps({"artifacts": named})

        found = wait_for(7, "ci", "the base's", limit, api, lambda s: clock.__setitem__(0, clock[0] + s), lambda: clock[0])
        return {s: a["id"] for s, a in found.items()}

    every = ["Linux", "macOS", "Windows"]
    quiet, sys.stdout = sys.stdout, io.StringIO()
    try:
        check("ready while the run goes on, the newest of two", wait([("in_progress", [*every, "Linux"])]) == {"Linux": 3, "macOS": 1, "Windows": 2})
        check("macOS late", len(wait([("queued", ["Linux"]), ("queued", every)])) == 3)
        fails("macOS never", "without a snapshot of macOS", wait, [("completed", ["Linux", "Windows"])])
        fails("macOS too late", "Run this job again", wait, [("queued", ["Linux", "Windows"])] * 9)
    finally:
        sys.stdout = quiet

    print("check_move self-test " + (f"FAILED: {len(failed)}" if failed else "ok"))
    return 1 if failed else 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--self-test", action="store_true")
    commands = p.add_subparsers(dest="command")
    kinds = commands.add_parser("snapshot").add_subparsers(dest="kind", required=True)
    tests = kinds.add_parser("tests")
    tests.add_argument("out")
    tests.add_argument("--no-default-features", action="store_const", const=["--no-default-features"], default=[])
    files = kinds.add_parser("files")
    files.add_argument("out")
    files.add_argument("dist")
    files.add_argument("--archive", required=True)
    for name in ("fetch", "compare"):
        c = commands.add_parser(name)
        c.add_argument("workflow", choices=sorted(PARTS))
        c.add_argument("old")
        c.add_argument("new")
    c.add_argument("--allow", type=Path)
    a = p.parse_args()
    if a.self_test:
        return self_test()
    try:
        if a.command == "fetch":
            fetch(a.workflow, a.old, a.new)
        elif a.command == "compare":
            lines, bad = compare(a.workflow, a.old, a.new, a.allow.read_text(encoding="utf-8") if a.allow else "")
            print("\n".join(lines), flush=True)
            if bad:
                print(f"{bad} differences that a move must not have (docs/DEVELOPMENT.md \"Move pull requests\").", file=sys.stderr)
                return 1
            print("Nothing lost.")
        elif a.command == "snapshot" and a.kind == "tests":
            snapshot_tests(a.out, a.no_default_features)
        elif a.command == "snapshot":
            snapshot_files(a.out, a.archive, a.dist)
        else:
            p.error("a command or --self-test is needed")
    except (Fail, OSError, KeyError, ValueError, tarfile.TarError, zipfile.BadZipFile) as e:
        print(f"check_move: {e if isinstance(e, Fail) else repr(e)}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
