#!/usr/bin/env python3
"""Every `#[ignore]`d test is either run by CI and checks something, or is named `measure_...`.

ci.yml runs the ignored tests with `--ignored --skip measure_`. A test that needs a variable, a GPU or a
dataset copy returns early without it, and cargo counts that as passed: such a test is a measurement,
run by hand, and its name starts with `measure_`, so CI does not report it. For src/ and tests/:

- an ignored test has a reason: `#[ignore = "..."]`;
- unless its name starts with `measure_`, the reason starts with one of REASONS (what CI has, so a missing
  one can fail the test) and the test never returns early (`return` without a value, or `Ok(())`);
- `measure_` stands nowhere else in the path of a test, because `--skip` matches any part of it;
- each `--ignored` run in ci.yml has `--skip measure_`.

It reads the text as rustfmt lays it out, and trusts the reason: a test that says it needs models/ but has
its whole body inside an `if` that does not hold in CI is not found.

Usage: check_ignored_tests.py [REPO]     (its own cases run first; exit 0 ok, 1 with one line per finding)
"""
import re
import sys
from pathlib import Path

REASONS = (
    "needs models/",
    "needs openvino/",
    "needs an ONNX Runtime library",
    "needs a machine on a local network",
    "slow: ",
)
IGNORE = re.compile(r"\s*#\[ignore\b")
REASON = re.compile(r'\s*#\[ignore = "(.+)"\]$')
RETURN = re.compile(r"\breturn\s*(?:[;,}]|$|Ok\(\(\)\))")
TEST = re.compile(r"\s*#\[(tokio::)?test\b")
FN = re.compile(r"(\s*)(?:pub(?:\([a-z]+\))? )?(?:async )?fn (\w+)")
MOD = re.compile(r"\s*(?:pub(?:\([a-z]+\))? )?mod (\w*measure_\w*)")


def check_source(path, text):
    """(ignored tests found, findings) of one file."""
    found, bad = 0, []
    lines = text.splitlines()
    ignored = reason = None  # the line of the attribute, and its reason
    is_test = False
    for i, line in enumerate(lines):
        at = f"{path}:{i + 1}"
        if MOD.match(line):
            bad.append(f"{at}: `measure_` in a module's name: CI would skip all its tests")
        if re.match(r"\s*#\[cfg_attr\(.*\bignore\b", line):
            bad.append(f"{at}: write a plain `#[ignore = \"...\"]`, not one inside cfg_attr")
        if TEST.match(line):
            is_test = True
        if IGNORE.match(line):
            found += 1
            ignored = at
            m = REASON.match(line)
            reason = m[1] if m else None
            if not m:
                bad.append(f"{at}: `#[ignore = \"<reason>\"]` on one line is needed")
        m = FN.match(line)
        if not m:
            continue
        indent, name = m.groups()
        if ignored and not name.startswith("measure_"):
            if reason and not reason.startswith(REASONS):
                bad.append(f"{ignored}: {name}: CI runs it, but \"{reason}\" is nothing CI has; "
                           "name it measure_... if it does nothing without that")
            end = next((j for j in range(i, len(lines)) if lines[j] == indent + "}"), None)
            if end is None:
                bad.append(f"{at}: {name}: no end found")
            else:
                bad += [f"{path}:{j + 1}: {name} returns early, which CI counts as passed: fail instead, "
                        "or name it measure_..." for j in range(i, end) if RETURN.search(lines[j].split("//")[0])]
        if is_test and "measure_" in name and not (ignored and name.startswith("measure_")):
            bad.append(f"{at}: {name}: `measure_` starts the names of ignored measurements only")
        ignored = reason = None
        is_test = False
    if ignored:
        bad.append(f"{ignored}: no function follows")
    return found, bad


def check_ci(text):
    runs = [x for x in text.splitlines() if re.search(r"cargo test\b.* --ignored\b", x)]
    if not runs:
        return ["ci.yml: no `cargo test ... --ignored` run found"]
    return [f"ci.yml: without --skip measure_: {x.strip()}" for x in runs if "--skip measure_" not in x]


def check_repo(repo):
    found, bad = 0, check_ci((repo / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    for top in ("src", "tests"):
        for f in sorted((repo / top).rglob("*.rs")):
            path = f.relative_to(repo).as_posix()
            if "measure_" in path:
                bad.append(f"{path}: `measure_` in a file's path: CI would skip all its tests")
            n, b = check_source(path, f.read_text(encoding="utf-8"))
            found += n
            bad += b
    if not found:
        bad.append("no ignored test found in src/ and tests/: this check no longer reads them")
    return found, bad


def own_cases():
    """Texts with the finding each must give (None: no finding)."""
    def t(ignore, name, body="    work();"):
        return f"#[test]\n{ignore}\nfn {name}() {{\n{body}\n}}\n"

    early = "    let Ok(d) = std::env::var(\"X\") else {\n        return;\n    };"
    needs = '#[ignore = "needs models/ and more"]'
    cases = [
        (t(needs, "a"), None),
        (t(needs.replace("models/", "a GPU"), "measure_a", early), None),
        (t(needs, "a") + "fn helper() {\n    return;\n}\n", None),
        (t(needs, "a", early), "returns early"),
        (t(needs, "a", "    let Ok(d) = std::env::var(\"X\") else { return };"), "returns early"),
        (t(needs, "a", "    match x {\n        None => return,\n    }"), "returns early"),
        (t(needs, "a", "    return Ok(());"), "returns early"),
        (t(needs, "a", "    work(|| return 3); // or return;"), None),
        (t('#[ignore = "a measurement: set X"]', "a"), "nothing CI has"),
        (t("#[ignore]", "a"), "is needed"),
        (t('#[cfg_attr(windows, ignore = "x")]', "a"), "cfg_attr"),
        (t(needs, "a_measure_b"), "measurements only"),
        ("#[tokio::test(flavor = \"x\")]\nasync fn measure_a() {\n}\n", "measurements only"),
        ("mod measure_tests {\n}\n", "module's name"),
    ]
    bad = []
    for text, want in cases:
        got = check_source("case.rs", text)[1]
        if (len(got) != 1 or want not in got[0]) if want else got:
            bad.append(f"own case {text!r}: expected {want!r}, got {got}")
    if check_ci("run: cargo test -- --ignored --skip measure_") or not check_ci("run: cargo test -- --ignored") or not check_ci(""):
        bad.append("own case of the ci.yml line")
    return bad


def main():
    repo = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]
    bad = own_cases()
    if not bad:
        found, bad = check_repo(repo)
    if bad:
        print("\n".join(bad), file=sys.stderr)
        return 1
    print(f"{found} ignored tests ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
