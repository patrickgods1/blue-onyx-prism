#!/usr/bin/env python3
"""Check that a pull request that only moves code loses nothing: no test, no served file, no file of a package.

Usage (at the root of a checkout):
  check_move.py snapshot ci OUT               # lists what the checked-out commit has, into OUT/<system>/
  check_move.py snapshot packaging OUT DIST   # the same for the installers in DIST and the archive in DIST/archive
  check_move.py compare ci|packaging OLD NEW [--allow FILE]
  check_move.py --self-test

For a branch named `move/...` ci.yml and packaging.yml make both lists in one job, the pull request's and then,
with the parent on main checked out in the same place, the base's; their job `move-check` compares them
(docs/DEVELOPMENT.md "Move pull requests"). The steps run a copy of this script, msi-files.ps1 and
msi-edit.ps1 in one folder, so that both commits are listed by the same code.

A list is `<system>/<part>.txt` (PARTS), sorted lines `<name><TAB><what it is>`, and `<system>/commit.txt`, the
commit it was made from:
- tests.txt, tests-openvino-only.txt: the last part of every test's name (a move changes the modules before
  it), whether it is ignored, and the full name, which is only printed. Two tests with one name are two lines.
- served.txt: each file served under /static/ and the root icons, with its type and SHA-256, written by the unit
  test `served_files_snapshot` (src/server/pages/static_files/tests.rs). Linux only: the tables have no
  entry for one system.
- archive.txt, deb.txt, rpm.txt, pkg.txt, msi.txt: paths, modes and owners where the format has them, and the
  install scripts of deb, rpm and pkg; of the MSI the files only. No sizes or dates: they differ between two
  builds of one commit.

`compare` runs in a checkout of the tested merge commit, and fails unless NEW was made from it and OLD from its
first parent. It prints every difference and fails on each, except those the pull request's text (FILE) names in
one block fenced as ```move-allow: `changed /static/<name>.js|css`, `added|removed /static/<name>.js`. Every
named difference must be there. Nothing else can be allowed.

Exit codes: 0 nothing lost, 1 differences, 2 the check could not do its work (a missing or empty part too).
"""
import argparse
import io
import os
import re
import subprocess
import sys
import tarfile
import tempfile
from collections import Counter
from pathlib import Path

# What the lists must hold. Never read from the files found: a part missing on both sides would count as equal.
PARTS = {
    "ci": {"Linux": ["served", "tests", "tests-openvino-only"], "macOS": ["tests"], "Windows": ["tests"]},
    "packaging": {"Linux": ["archive", "deb", "rpm"], "macOS": ["archive", "pkg"], "Windows": ["archive", "msi"]},
}


class Fail(Exception):
    """The check could not do its work."""


def run_bytes(cmd, env=None):
    p = subprocess.run(cmd, stdout=subprocess.PIPE, env=env)
    if p.returncode:
        sys.stderr.write(p.stdout.decode("utf-8", "replace"))
        raise Fail(f"`{' '.join(map(str, cmd[:6]))}` failed ({p.returncode})")
    return p.stdout


def run_text(cmd):
    return run_bytes(cmd).decode("utf-8").replace("\r\n", "\n")


def write_part(out, part, rows):
    """`rows`: (name, what) or, for tests, (name, what, full name)."""
    if not rows:
        raise Fail(f"{part}: nothing found")
    if bad := [row for row in rows if any(c in field for field in row for c in "\t\r\n")]:
        raise Fail(f"{part}: a tab or line break in {bad[0]!r}")
    (out / f"{part}.txt").write_bytes("".join("\t".join(row) + "\n" for row in sorted(rows)).encode("utf-8"))
    print(f"{part}.txt: {len(rows)} lines")


def read_file(path):
    try:
        text = path.read_bytes().decode("utf-8")
    except FileNotFoundError:
        raise Fail(f"{path} is missing") from None
    if not text.strip():
        raise Fail(f"{path} is empty")
    if not text.endswith("\n"):
        raise Fail(f"{path} is cut short")
    return text


def read_part(path):
    rows = [line.split("\t") for line in read_file(path).split("\n")[:-1]]
    if any(len(row) not in (2, 3) or not row[0] for row in rows):
        raise Fail(f"{path} is damaged")
    return rows


# --- snapshot ci -------------------------------------------------------------------------------------------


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
    """The name without its modules. A doc example's is `<file> - <item> (line N)`; that of a module's own text
    has the module as its item, which a move renames."""
    if m := re.fullmatch(r"(\S+)\.rs - (.*?) ?\(line \d+\).*", name):
        module = "::".join(p for p in re.split(r"[/\\]", m[1])[1:] if p not in ("mod", "lib"))
        return "(doc example of a module)" if m[2] == module else f"{m[2].rsplit('::', 1)[-1]} (doc example)"
    return name.rsplit("::", 1)[-1]


def test_rows(every, ignored):
    every, ignored = listed_tests(every), listed_tests(ignored)
    if ignored - every:
        raise Fail(f"listed as ignored only: {sorted(ignored - every)[:5]}")
    # ci.yml runs the ignored tests with `--skip measure_`, which looks at the full name, modules too.
    # Counted per copy: two test programs can hold one full name, ignored in one of them only.
    off = [(leaf(n), "ignored, CI skips it (measure_)" if "measure_" in n else "ignored", n) for n in ignored.elements()]
    return off + [(leaf(n), "runs", n) for n in (every - ignored).elements()]


def snapshot_ci(out):
    for part, options in (("tests", []), ("tests-openvino-only", ["--no-default-features"])):
        if part in PARTS["ci"][out.name]:
            cargo = ["cargo", "test", "--locked", *options, "--", "--list"]
            write_part(out, part, test_rows(run_text(cargo), run_text([*cargo, "--ignored"])))
    if "served" in PARTS["ci"][out.name]:
        served = out.resolve() / "served.txt"
        run_bytes(["cargo", "test", "--locked", "--lib", "served_files_snapshot"], {**os.environ, "BOP_SERVED_SNAPSHOT": str(served)})
        print(f"served.txt: {len(read_part(served))} lines")


# --- snapshot packaging ------------------------------------------------------------------------------------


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
    found = sorted(dist.glob(pattern))
    if len(found) != 1:
        raise Fail(f"{len(found)} files {pattern} in {dist}, expected one")
    return found[0].resolve()


def snapshot_packaging(out, dist):
    if out.name == "Windows":
        # The .zip is made by release.yml alone, from this folder.
        write_part(out, "archive", folder_rows(one(dist / "archive", "*")))
        script = Path(__file__).with_name("msi-files.ps1")
        write_part(out, "msi", msi_rows(run_text(["pwsh", "-NoProfile", "-File", script, "-Path", one(dist, "*.msi")])))
        return
    with tarfile.open(one(dist / "archive", "*.tar.gz")) as tar:
        write_part(out, "archive", tar_rows(tar))
    if out.name == "macOS":
        write_part(out, "pkg", pkg_rows(one(dist, "*.pkg")))
    else:
        write_part(out, "deb", deb_rows(one(dist, "*.deb").read_bytes()))
        write_part(out, "rpm", rpm_rows(one(dist, "*.rpm")))


def snapshot(workflow, out, dist):
    if changed := run_text(["git", "status", "--porcelain"]).splitlines():
        raise Fail(
            f"the checkout is not the commit it names: {changed[:5]}. An earlier step of this job left or changed these "
            "files. If your pull request makes a test or script do so, let it write to a temp folder; else it is a fault "
            "on main, which needs a pull request of its own first. Running the job again does not help."
        )
    out = Path(out) / {"linux": "Linux", "darwin": "macOS", "win32": "Windows"}[sys.platform]
    # A folder of its own: what an earlier run left would count as this commit's.
    out.mkdir(parents=True)
    (out / "commit.txt").write_bytes(run_bytes(["git", "rev-parse", "HEAD"]))
    if workflow == "ci":
        snapshot_ci(out)
    else:
        snapshot_packaging(out, Path(dist))


# --- compare -----------------------------------------------------------------------------------------------


def allow_block(text):
    """The lines of the `move-allow` block in the pull request's text, None without one. A block that the page
    does not show as one (in an HTML comment, in another fence) does not count."""
    blocks, fence, inside, comment = [], None, None, False
    for line in text.splitlines():
        if fence:
            if re.fullmatch(rf" {{0,3}}{re.escape(fence[0])}{{{len(fence)},}}\s*", line):
                fence = inside = None
            elif inside is not None:
                inside.append(" ".join(line.split()))
        elif not comment and (m := re.match(r" {0,3}(`{3,}|~{3,})(.*)", line)):
            fence = m[1]
            if m[2].strip() == "move-allow":
                blocks.append(inside := [])
        elif "<!--" in line or comment:
            comment = line.rfind("-->") <= line.rfind("<!--")
    if inside is not None or len(blocks) > 1:
        raise Fail("the pull request's text must have one closed `move-allow` block, or none")
    return [line for line in blocks[0] if line] if blocks else None


def allowed_changes(text):
    lines = set(allow_block(text) or [])
    for line in lines:
        if not re.fullmatch(r"changed /static/[\w.-]+\.(js|css)|(added|removed) /static/[\w.-]+\.js", line):
            raise Fail(
                f"move-allow: {line!r} is not `changed /static/<name>.js|css` or `added|removed /static/<name>.js`; "
                "nothing else can be allowed"
            )
    return lines


def differences(old, new):
    """(line, detail) for each: the line as `move-allow` has it."""
    names = {}
    for side, rows in enumerate((old, new)):
        for name, *rest in rows:
            names.setdefault(name, ([], []))[side].append(rest)
    out = []
    for name, sides in sorted(names.items()):
        was, now = (Counter(rest[0] for rest in side) for side in sides)
        gone, come = sorted((was - now).elements()), sorted((now - was).elements())
        both = min(len(gone), len(come))
        # Which of several tests with one name it is, only the reader can tell.
        full = ""
        if max(map(len, sides)) > 1:
            before, after = (", ".join(sorted(rest[-1] for rest in side)) or "none" for side in sides)
            full = f"; before: {before}; now: {after}"
        out += [(f"changed {name}", f"{a} -> {b}{full}") for a, b in zip(gone, come)]
        out += [(f"removed {name}", what + full) for what in gone[both:]]
        out += [(f"added {name}", what + full) for what in come[both:]]
    return out


def compare(workflow, old, new, commits, allow_text=""):
    """(lines to print, number of differences that are not allowed). `commits`: what OLD and NEW must be."""
    allowed, lines, found = allowed_changes(allow_text), [], {}
    if allowed and workflow != "ci":
        raise Fail(f"{workflow} compares no served files, so nothing can be allowed")
    for system, parts in PARTS[workflow].items():
        for side, commit in zip((old, new), commits):
            folder = Path(side) / system
            if (made_from := read_file(folder / "commit.txt").strip()) != commit:
                raise Fail(f"{folder} was made from {made_from}, not from {commit}")
            if extra := {p.stem for p in folder.iterdir()} - {"commit", *parts}:
                raise Fail(f"{folder}: unknown parts {sorted(extra)}")
        for part in parts:
            was, now = (read_part(Path(side) / system / f"{part}.txt") for side in (old, new))
            lines.append(f"{system} {part}: {len(was)} before, {len(now)} now")
            for difference in differences(was, now):
                found.setdefault(difference, []).append(f"{system} {part}")
    bad = 0
    for (line, detail), where in found.items():
        # Only a served file can have such a name.
        bad += line not in allowed
        detail = re.sub(r"\b([0-9a-f]{12})[0-9a-f]{52}\b", r"\1", detail)
        lines.append(f"{'allowed: ' if line in allowed else ''}{line} ({detail}) [{', '.join(dict.fromkeys(where))}]")
    for line in sorted(allowed - {line for line, _ in found}):
        bad += 1
        lines.append(f"allowed in the pull request's text, but it did not happen: {line}")
    return lines, bad


def advice(workflow, bad, allow_text):
    """What the author can do about `bad` differences."""
    text = f"{bad} difference{'s' * (bad > 1)} that a move must not have. Put back what is gone, and take other changes out of this pull request."
    if workflow == "ci" and "move-allow" in allow_text and allow_block(allow_text) is None:
        text += (
            " No move-allow block found: the pull request's text names it, but not as a code block of its own that starts "
            "with the line ```move-allow, outside comments and other code blocks."
        )
    elif workflow == "ci":
        text += (
            " If a script was split, or only a path in a comment changed, name the served file in the pull request's "
            "`move-allow` block and run this job again."
        )
    return text + ' See docs/DEVELOPMENT.md "Move pull requests".'


def compare_checkout(workflow, old, new, allow_text):
    """`compare` in a checkout of the merge commit GitHub tested: its first parent is the main it was tested with."""
    head, *parents = run_text(["git", "rev-list", "--parents", "-n1", "HEAD"]).split()
    if len(parents) != 2:
        raise Fail(f"{head} is not a merge commit")
    lines, bad = compare(workflow, old, new, (parents[0], head), allow_text)
    print("\n".join(lines))
    for name in sorted(line.split("/")[-1] for line in allowed_changes(allow_text) if line.startswith("changed ")):
        print(f"\n--- {name}, allowed to change:")
        print(run_text(["git", "diff", parents[0], head, "--", f":(glob)assets/**/{name}"]) or "(no file of this name in assets/ changed)")
    sys.stdout.flush()
    if not bad:
        print("Nothing lost.")
        return 0
    print(advice(workflow, bad, allow_text), file=sys.stderr)
    return 1


# --- self-test ---------------------------------------------------------------------------------------------


def self_test():
    failed = []

    def check(what, ok):
        if not ok:
            failed.append(what)
            print(f"FAIL {what}", file=sys.stderr)

    def fails(what, want, f, *args):
        try:
            got = f(*args)
        except Fail as e:
            check(f"{what}: {e}", want in str(e))
        else:
            check(f"{what}: no error, {got!r}", False)

    # Tests: what cargo prints, two programs and the doc examples.
    def names(*tests):
        return "".join(f"{t}: test\n" for t in tests) + f"\n{len(tests)} test{'s' * (len(tests) != 1)}, 0 benchmarks\n"

    docs = ("code/lib.rs - (line 2)", "code/a/mod.rs - a (line 1)", "code/a/z.rs - a::z::Z::show (line 7)")
    listing = names("a::tests::off", "a::tests::same", "b::tests::same") + names() + names(*docs) + "all doctests ran in 0.38s\n"
    rows = test_rows(listing, names("a::tests::off"))
    module = "(doc example of a module)"
    want = [(module, "runs"), (module, "runs"), ("off", "ignored"), ("same", "runs"), ("same", "runs"), ("show (doc example)", "runs")]
    check(f"test names {rows}", sorted(r[:2] for r in rows) == want)
    fails("a line it cannot read", "where the test programs count", listed_tests, listing.replace("off: test", "off - test"))
    fails("no tests", "read 0 tests", listed_tests, "")
    fails("ignored but not listed", "ignored only", test_rows, listing, names("x::y"))
    twice = names("a::t") * 2  # one full name in two test programs
    one, both = test_rows(twice, names("a::t")), test_rows(twice, twice)
    check(f"one of two copies ignored {one}", sorted(r[1] for r in one) == ["ignored", "runs"])
    check("the second copy ignored too", [d[0] for d in differences(one, both)] == ["changed t"])

    def moved(old, new, ignored="a::tests::off"):
        """What the tests differ in after a move that renames `old` to `new` everywhere."""
        return [d[0] for d in differences(rows, test_rows(listing.replace(old, new), names(ignored.replace(old, new))))]

    check("a renamed module", moved("a::", "c::d::") == [])
    check("a renamed module with an example of its own", moved("code/a/mod.rs - a (line 1)", "code/c.rs - c (line 9)") == [])
    check("the same on Windows", moved("code/a/mod.rs - a (line 1)", "code\\c\\mod.rs - c (line 9)") == [])
    check("a renamed item with an example", moved("Z::show", "Z::display") == ["added display (doc example)", "removed show (doc example)"])
    check("an ignored test under measure_", moved("a::tests::off", "measure_walk::off") == ["changed off"])
    check("a test that runs, under measure_", moved("b::tests::same", "measure_walk::same") == [])

    sha = {n: c * 64 for n, c in (("live", "1"), ("old", "2"), ("new", "3"))}
    served = [("/static/live.css", f"text/css {sha['live']}"), ("/static/review.js", f"text/javascript {sha['old']}")]
    deb = [("opt/p/prism", "file 755 0:0"), ("control: postinst", "file 755 0:0")]
    commits = ("base", "merge")

    def case(workflow, change=None, allow=""):
        """`change(NEW, OLD)` edits lists that start out the same on both sides."""
        with tempfile.TemporaryDirectory() as tmp:
            sides = [Path(tmp) / "old", Path(tmp) / "new"]
            quiet, sys.stdout = sys.stdout, io.StringIO()
            try:
                for side, commit in zip(sides, commits):
                    for system, parts in PARTS[workflow].items():
                        (side / system).mkdir(parents=True)
                        (side / system / "commit.txt").write_text(commit + "\n")
                        for part in parts:
                            write_part(side / system, part, rows if part.startswith("tests") else served if part == "served" else deb)
            finally:
                sys.stdout = quiet
            if change:
                change(sides[1], sides[0])
            lines, bad = compare(workflow, *sides, commits, allow)
            return "\n".join(lines), bad

    def sub(part, a, b, systems=("Linux", "macOS", "Windows")):
        def change(new, _old):
            for system in systems:
                f = new / system / f"{part}.txt"
                text = f.read_bytes().decode()
                assert a in text, (part, a)
                f.write_bytes(text.replace(a, b, 1).encode())

        return change

    linux, same = ["Linux"], "same\truns\ta::tests::same\n"
    check("equal", case("ci")[1] == 0 and case("packaging")[1] == 0)
    for what, workflow, change, says in [
        ("a dropped test", "ci", sub("tests", "off\tignored\ta::tests::off\n", ""), "removed off (ignored) [Linux tests, macOS tests, Windows tests]"),
        ("one of two tests with one name", "ci", sub("tests", same, ""), "removed same (runs; before: a::tests::same, b::tests::same; now: b::tests::same)"),
        ("a test that is now ignored", "ci", sub("tests", "same\truns", "same\tignored"), "changed same (runs -> ignored; before: a::"),
        ("a test lost on one system", "ci", sub("tests", same, "", ["Windows"]), "[Windows tests]"),
        ("a test lost without ONNX Runtime", "ci", sub("tests-openvino-only", same, "", linux), "[Linux tests-openvino-only]"),
        ("a new test", "ci", sub("tests", "same\t", "more\truns\tx::more\nsame\t"), "added more (runs)"),
        ("a dropped route", "ci", sub("served", "/static/review.js\t" + served[1][1] + "\n", "", linux), "removed /static/review.js"),
        ("a changed byte", "ci", sub("served", sha["old"], sha["new"], linux), "(text/javascript 222222222222 -> text/javascript 333333333333)"),
        ("a file missing from the .deb", "packaging", sub("deb", "opt/p/prism\tfile 755 0:0\n", "", linux), "removed opt/p/prism"),
        ("a missing install script", "packaging", sub("deb", "control: postinst\tfile 755 0:0\n", "", linux), "removed control: postinst"),
        ("a changed mode", "packaging", sub("deb", "prism\tfile 755", "prism\tfile 644", linux), "changed opt/p/prism (file 755 0:0 -> file 644 0:0)"),
    ]:
        text, bad = case(workflow, change)
        check(f"{what}: {bad}\n{text}", bad == 1 and says in text)

    def put(name, text, *systems):
        return lambda new, old: [(new / s / name).write_bytes(text) for s in systems]

    def drop(*sides):
        for side in sides:
            (side / "macOS/tests.txt").unlink()

    fails("a missing part", "is missing", case, "ci", lambda new, old: drop(new))
    fails("a part missing on both sides", "is missing", case, "ci", drop)
    fails("an empty part", "is empty", case, "ci", put("served.txt", b"", "Linux"))
    fails("a part cut short", "is cut short", case, "ci", put("tests.txt", b"same\tru", "Linux"))
    fails("an unknown part", "unknown parts", case, "ci", put("more.txt", b"a\tb\n", "Linux"))
    fails("lists of another commit", "not from merge", case, "ci", put("commit.txt", b"base\n", "Windows"))
    fails("the base's lists made from the pull request", "not from base", case, "packaging", lambda new, old: put("commit.txt", b"merge\n", "Linux")(old, new))
    fails("lists without their commit", "is missing", case, "ci", lambda new, old: (new / "Linux/commit.txt").unlink())

    # Allowed changes: a script split and a path in a comment, as GitHub's editor sends the text.
    body = "changed /static/review.js\r\nadded /static/review-save.js\r\nchanged /static/live.css\r\n"
    block = f"Splits review.\r\n\r\n```move-allow\r\n{body}```\r\nMore.\r\n"

    def split(new, old):
        sub("served", served[1][1], f"text/javascript {sha['new']}\n/static/review-save.js\ttext/javascript {sha['new']}", linux)(new, old)
        sub("served", sha["live"], sha["new"], linux)(new, old)

    check("an allowed split", case("ci", split, block)[1] == 0)
    check("a split nobody allowed", case("ci", split)[1] == 3)
    check("one more changed file", case("ci", split, block.replace("changed /static/live.css\r\n", ""))[1] == 1)
    text, bad = case("ci", None, block)
    check("allowed, but did not happen", bad == 3 and "did not happen: added /static/review-save.js" in text)
    check("a lost test beside an allowed split", case("ci", lambda *sides: (split(*sides), sub("tests", same, "")(*sides)), block)[1] == 1)
    for what, hidden in [
        ("a comment", f"<!--\r\n{block}-->\r\n"),
        ("a comment after text", f"Text <!-- more\r\n{block}--> text\r\n"),
        ("a comment after another", f"<!-- a --> <!-- b\r\n{block}-->\r\n"),
        ("another fence", f"~~~text\r\n{block}~~~\r\n"),
        ("a longer fence", f"````text\r\n{block}````\r\n"),
    ]:
        check(f"a block in {what}", allowed_changes(hidden) == set() and case("ci", split, hidden)[1] == 3)
        check(f"a block after {what}", len(allowed_changes(hidden + block)) == 3)
    check("a block after a closed comment", len(allowed_changes("<!-- a -->\n" + block)) == 3)
    for line in ("removed same", "removed opt/p/prism", "removed /static/style.css", "changed /static/a.png", "changed /static/a.js twice", "lost /static/a.js"):
        fails(f"allowing {line!r}", "nothing else can be allowed", allowed_changes, f"```move-allow\n{line}\n```\n")
    fails("two blocks", "one closed", allowed_changes, block + block)
    fails("an open block", "one closed", allowed_changes, "```move-allow\nadded /static/a.js\n")
    fails("allowing in packaging", "nothing can be allowed", case, "packaging", None, block)

    hint, lost = "`move-allow` block and run this job again", "No move-allow block found"
    for what, workflow, body, says, not_says in [
        ("no block", "ci", "Moves a.", hint, lost),
        ("a block that lacks a line", "ci", block, hint, lost),
        ("an empty block", "ci", "```move-allow\n```\n", hint, lost),
        ("a block in a comment", "ci", f"<!--\n{block}-->\n", lost, hint),
        ("a block without its fence", "ci", "move-allow\nchanged /static/a.js\n", lost, hint),
        ("a block that starts in a line", "ci", "Text ```move-allow\nchanged /static/a.js\n", lost, hint),
        ("packaging", "packaging", "", "take other changes out", "move-allow"),
    ]:
        text = advice(workflow, 1, body)
        check(f"advice, {what}: {text}", says in text and not_says not in text)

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

    print("check_move self-test " + (f"FAILED: {len(failed)}" if failed else "ok"))
    return 1 if failed else 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--self-test", action="store_true")
    commands = p.add_subparsers(dest="command")
    lists = commands.add_parser("snapshot")
    lists.add_argument("workflow", choices=sorted(PARTS))
    lists.add_argument("out")
    lists.add_argument("dist", nargs="?")
    both = commands.add_parser("compare")
    both.add_argument("workflow", choices=sorted(PARTS))
    both.add_argument("old")
    both.add_argument("new")
    both.add_argument("--allow", type=Path)
    a = p.parse_args()
    if a.self_test:
        return self_test()
    if not a.command or a.command == "snapshot" and (a.workflow == "packaging") != bool(a.dist):
        p.error("a command, or --self-test, is needed; DIST goes with `snapshot packaging` only")
    try:
        if a.command == "compare":
            return compare_checkout(a.workflow, a.old, a.new, a.allow.read_text(encoding="utf-8") if a.allow else "")
        snapshot(a.workflow, a.out, a.dist)
    except (Fail, OSError, KeyError, ValueError, tarfile.TarError) as e:
        print(f"check_move: {e if isinstance(e, Fail) else repr(e)}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
