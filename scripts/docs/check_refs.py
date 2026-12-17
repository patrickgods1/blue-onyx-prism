#!/usr/bin/env python3
"""Check that every pointer into the documentation still lands somewhere.

The docs are linked from many places: Markdown links between pages, and plain-text pointers in
code, scripts, templates and messages such as ``docs/guides/install.md "Running as a service"`` or
``README, *Signing in*``. A moved or renamed section silently breaks them. This script finds them
all and checks each one against the current tree. The rules it enforces are written down in
docs/WRITING_DOCS.md, "Section pointers".

What counts as a reference
  - A Markdown link ``[text](path#anchor)`` in a ``.md`` file: the file must exist and the anchor
    must be the GitHub slug of one of its headings.
  - A pointer: a doc file name (``README``, ``README.md``, ``docs/....md`` or a bare ``NAME.md``)
    followed by ``#anchor`` or by a section name in quotes (``"X"``, ``\\"X\\"``, ``""X""``) or
    italics (``*X*``), optionally after a comma. The section must match a heading or a bold lead
    (``**X.**`` at the start of a line or list item) of that file: exactly, or the heading cut
    before its first parenthesis, ignoring case.

Usage (stdlib only; run with ``python3 -I``):
  check_refs.py --check              exit 1 when any reference does not resolve
  check_refs.py --list-unnamed       mentions of a doc with no section (for review by hand)
  check_refs.py --apply MAP.json     rewrite pointers per MAP (see ``apply`` below)
  check_refs.py --json               every reference found, as JSON (for inventories)

Released CHANGELOG entries (everything below the first ``## [<version>]`` heading) are history:
they are skipped, and the forwarding pages left at old paths keep them meaningful.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import unicodedata
from dataclasses import asdict, dataclass

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# Files whose "README" mentions are about other READMEs (a downloaded package's, the diagnostics
# zip's own README.txt) or are test data (pin_readme.py's self-test links to made-up pages);
# they are never pointers into this repo's docs.
SKIP_FILES = {
    "src/resources/extract/onnxruntime.rs",
    "src/resources/catalog/autolabel.rs",
    "src/diagnostics.rs",
    "scripts/docs/check_refs.py",
    "scripts/docs/pin_readme.py",
}
SKIP_PREFIXES = ("tests/data/", "node_modules/", "target/", "THIRD_PARTY_LICENSES.md")
# History docs are records of their time: their pointers are not maintained (they are not sources
# of references here), but pointers *into* them must still resolve.
HISTORY = (
    "docs/history/", "docs/PLAN.md", "docs/REVIEW_PLAN.md", "docs/PRODUCTION_REVIEW.md",
    "docs/PRODUCTION_REVIEW_PROMPT.md",
)
TEXT_EXTS = {
    ".md", ".rs", ".py", ".sh", ".ps1", ".psm1", ".yml", ".yaml", ".toml", ".html", ".js", ".mjs",
    ".json", ".txt", ".wxs", ".wxl", ".service", ".plist", ".css", ".in", "",
}

FILE_RE = r"(?P<file>docs/[\w./-]+?\.md|README(?:\.md)?|[A-Z][A-Z0-9_]+\.md)"
QUOTE_OPEN = r'(?:\\"|""|"|\*)'
POINTER_RE = re.compile(
    r"(?<![\w/.-])" + FILE_RE
    + r"(?:(?P<anchor>#[\w-]+)"
    + r"|(?P<sep>(?:'s)?,?\s+(?:section\s+)?)" + QUOTE_OPEN
    + r"(?P<section>[A-Za-z][^\"*\\\n]{1,119}?)" + r'(?:\\"|""|"|\*)'
    + r")?"
)
MD_LINK_RE = re.compile(r"\[(?:[^\]\[]|\[[^\]]*\])*\]\((?P<target>[^)\s]+)(?:\s+\"[^\"]*\")?\)")
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
BOLD_LEAD_RE = re.compile(
    r"^\s*(?:[-*]\s+|\d+\.\s+)?(?:<a\s[^>]*></a>)?\*\*(?P<lead>[^*]{2,160}?)\*\*"
)
# A plain list item's lead ("- Protection: a failed run ..."), as CLAUDE.md writes its rules.
LIST_LEAD_RE = re.compile(r"^\s*[-*]\s+(?P<lead>[A-Z][^:*`\n]{1,60}):\s")
FENCE_RE = re.compile(r"^\s*(```|~~~)")


@dataclass
class Ref:
    src: str  # repo-relative file holding the reference
    line: int
    kind: str  # "link" | "pointer" | "mention"
    target: str  # repo-relative doc file the reference names ("" when unresolvable)
    anchor: str | None
    section: str | None
    text: str  # the matched text


def tracked_files() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True
    ).stdout.decode("utf-8", "replace")
    files = []
    for f in out.split("\0"):
        if not f or f in SKIP_FILES or f.startswith(SKIP_PREFIXES) or f.startswith(HISTORY):
            continue
        if os.path.splitext(f)[1].lower() not in TEXT_EXTS:
            continue
        files.append(f)
    return files


def read(rel: str) -> str:
    with open(os.path.join(ROOT, rel), encoding="utf-8", errors="replace") as fh:
        return fh.read()


def slug(text: str) -> str:
    """GitHub's heading anchor: markup dropped, lower case, punctuation removed, spaces to '-'."""
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)  # links keep their text
    text = re.sub(r"<[^>]+>", "", text)  # inline HTML
    text = text.replace("`", "").replace("*", "").replace("~", "")
    text = text.strip().lower()
    kept = []
    for ch in text:
        cat = unicodedata.category(ch)
        if ch in "-_ " or cat[0] in "LN" or cat == "Mn":
            kept.append(ch)
    return "".join(kept).replace(" ", "-")


class Doc:
    """The headings, anchors and bold leads of one Markdown file."""

    def __init__(self, rel: str):
        self.rel = rel
        self.headings: list[str] = []
        self.leads: list[str] = []
        self.anchors: set[str] = set()
        counts: dict[str, int] = {}
        fenced = False
        for line in read(rel).splitlines():
            if FENCE_RE.match(line):
                fenced = not fenced
                continue
            if fenced:
                continue
            m = HEADING_RE.match(line)
            if m:
                title = m.group(2)
                self.headings.append(plain(title))
                base = slug(title)
                n = counts.get(base, 0)
                counts[base] = n + 1
                self.anchors.add(base if n == 0 else f"{base}-{n}")
                continue
            b = BOLD_LEAD_RE.match(line) or LIST_LEAD_RE.match(line)
            if b:
                self.leads.append(plain(b.group("lead")).rstrip(".:;,"))
            for a in re.findall(r'<a\s+(?:id|name)="([^"]+)"', line):
                self.anchors.add(a)

    def has_section(self, section: str) -> bool:
        want = norm(section)
        for name in self.headings + self.leads:
            n = norm(name)
            if n == want or n.split("(")[0].strip() == want:
                return True
        return False


def plain(text: str) -> str:
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)
    return text.replace("`", "").replace("*", "").strip()


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", plain(text)).strip().strip(".:;,").lower()


def resolve(src: str, name: str) -> str:
    """Repo-relative path of the doc file a reference names, or '' when there is none."""
    if name == "README":
        name = "README.md"
    if name.startswith("docs/") or name == "README.md":
        candidates = [name]
    else:
        here = os.path.dirname(src)
        candidates = [os.path.normpath(os.path.join(here, name)), name, "docs/" + name]
    if name == "README.md" and os.path.dirname(src) not in ("", "docs"):
        # A README.md beside the referencing file (packaging/windows/README.md) wins for links;
        # plain-text "README" always means the repository's.
        pass
    for c in candidates:
        if os.path.isfile(os.path.join(ROOT, c)):
            return c.replace(os.sep, "/")
    return ""


def released_changelog_start(text: str) -> int:
    for i, line in enumerate(text.splitlines(), 1):
        if re.match(r"^## \[\d", line):
            return i
    return 10**9


def find_refs(files: list[str]) -> list[Ref]:
    refs: list[Ref] = []
    for rel in files:
        text = read(rel)
        stop = released_changelog_start(text) if rel == "CHANGELOG.md" else 10**9
        is_md = rel.endswith(".md")
        fenced = False
        example = False  # inside a ```text block: examples, not pointers
        carry = ""  # an unclosed `[` at the end of the previous line
        for no, line in enumerate(text.splitlines(), 1):
            if no >= stop:
                break
            if is_md and FENCE_RE.match(line):
                carry = ""
                fenced = not fenced
                example = fenced and line.strip() in ("```text", "~~~text")
                continue
            link_spans = []
            if is_md and not fenced:
                found = [(m.group("target"), m.span()) for m in MD_LINK_RE.finditer(line)]
                # A link whose text began on the line before (wrapped prose): `[text\ntext](target)`.
                if carry:
                    joined = carry + " " + line
                    for m in MD_LINK_RE.finditer(joined):
                        if m.start() < len(carry) < m.end():
                            end = m.end() - len(carry) - 1
                            found.insert(0, (m.group("target"), (0, end)))
                tail = line[line.rfind("[") :] if "[" in line else ""
                carry = tail if tail and "]" not in tail else ""
                for tgt, span in found:
                    link_spans.append(span)
                    if re.match(r"^[a-z]+:", tgt) or tgt.startswith("//"):
                        continue
                    path, _, anchor = tgt.partition("#")
                    if path:
                        full = os.path.normpath(os.path.join(os.path.dirname(rel), path))
                        full = full.replace(os.sep, "/")
                    else:
                        full = rel
                    if not path.endswith(".md") and path:
                        # A link to a non-Markdown file: it only has to exist.
                        if not os.path.exists(os.path.join(ROOT, full)):
                            refs.append(Ref(rel, no, "link", "", None, None, tgt))
                        continue
                    exists = os.path.isfile(os.path.join(ROOT, full))
                    refs.append(
                        Ref(rel, no, "link", full if exists else "", anchor or None, None, tgt)
                    )
            if is_md and example:
                continue  # a ```text block shows examples, not pointers
            for m in POINTER_RE.finditer(line):
                if any(a <= m.start() < b for a, b in link_spans):
                    continue
                name = m.group("file")
                if name.upper() in ("README.TXT",):
                    continue
                target = resolve(rel, name)
                if not target and not name.startswith("docs/") and name not in ("README",):
                    continue  # some other NAME.md that is not a doc of this repo
                section = m.group("section")
                anchor = m.group("anchor")
                kind = "pointer" if (section or anchor) else "mention"
                refs.append(
                    Ref(rel, no, kind, target, anchor[1:] if anchor else None,
                        section.strip() if section else None, m.group(0))
                )
    return refs


def check(refs: list[Ref]) -> list[str]:
    docs: dict[str, Doc] = {}

    def doc(rel: str) -> Doc:
        if rel not in docs:
            docs[rel] = Doc(rel)
        return docs[rel]

    problems = []
    for r in refs:
        where = f"{r.src}:{r.line}: {r.text}"
        if r.kind == "mention":
            if not r.target:
                problems.append(f"{where}: no such file")
            continue
        if not r.target:
            problems.append(f"{where}: no such file")
            continue
        if not r.target.endswith(".md"):
            continue
        d = doc(r.target)
        if r.anchor and r.anchor not in d.anchors:
            problems.append(f"{where}: {r.target} has no anchor #{r.anchor}")
        if r.section and not d.has_section(r.section):
            problems.append(f"{where}: {r.target} has no heading or bold lead {r.section!r}")
    return problems


def apply(refs: list[Ref], mapping_path: str) -> int:
    """Rewrite pointers per a map.

    MAP is a JSON list of entries ``{"from": "README.md", "section": "Detection clients",
    "to": "docs/guides/network-and-accounts.md", "to_section": "Detection clients"}``.
    ``section`` absent = every pointer into ``from`` (a whole-file move). ``to_section`` absent =
    the section keeps its name; ``null`` = the section became a whole page, so the pointer names
    the page alone. Anchors follow the section (GitHub slugs). Plain-text pointers get the new
    repo-relative path; Markdown links get a path relative to the linking file.
    """
    with open(mapping_path, encoding="utf-8") as fh:
        entries = json.load(fh)

    def lookup(target: str, section: str | None, anchor: str | None):
        for e in entries:
            if e["from"] != target:
                continue
            if "section" not in e:
                return e
            if section is not None and norm(section) in (
                norm(e["section"]), norm(e["section"]).split("(")[0].strip()
            ):
                return e
            if anchor is not None and anchor == slug(e["section"]):
                return e
        return None

    edits: dict[str, list[tuple[int, str, str]]] = {}
    for r in refs:
        if r.kind == "mention" or not r.target:
            continue
        e = lookup(r.target, r.section, r.anchor)
        if not e:
            continue
        to = e["to"]
        renamed = "section" in e and "to_section" in e
        whole_page = renamed and e["to_section"] is None
        if r.kind == "link":
            rel_to = os.path.relpath(
                os.path.join(ROOT, to), os.path.join(ROOT, os.path.dirname(r.src))
            ).replace(os.sep, "/")
            anchor = r.anchor
            if anchor and whole_page:
                anchor = None
            elif anchor and renamed:
                anchor = slug(e["to_section"])
            new = rel_to + (f"#{anchor}" if anchor else "")
            edits.setdefault(r.src, []).append((r.line, r.text, new))
        else:
            old_name = re.match(FILE_RE, r.text).group("file")
            if whole_page:
                new_text = to  # the section (or anchor) is the whole new page
            else:
                new_text = r.text.replace(old_name, to, 1)
                if r.section and renamed and e["to_section"] != r.section:
                    new_text = new_text.replace(r.section, e["to_section"], 1)
                if r.anchor and renamed:
                    new_text = new_text.replace("#" + r.anchor, "#" + slug(e["to_section"]), 1)
            edits.setdefault(r.src, []).append((r.line, r.text, new_text))
    changed = 0
    for rel, items in edits.items():
        path = os.path.join(ROOT, rel)
        with open(path, encoding="utf-8") as fh:
            lines = fh.read().split("\n")
        for line_no, old, new in items:
            i = line_no - 1
            if old in lines[i] and old != new:
                lines[i] = lines[i].replace(old, new, 1)
                changed += 1
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines))
    return changed


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--list-unnamed", action="store_true")
    g.add_argument("--apply", metavar="MAP.json")
    g.add_argument("--json", action="store_true")
    args = ap.parse_args()
    refs = find_refs(tracked_files())
    if args.json:
        json.dump([asdict(r) for r in refs], sys.stdout, indent=1)
        print()
        return 0
    if args.list_unnamed:
        for r in refs:
            if r.kind == "mention":
                print(f"{r.src}:{r.line}: {r.text}")
        return 0
    if args.apply:
        n = apply(refs, args.apply)
        print(f"rewrote {n} references")
        return 0
    problems = check(refs)
    for p in problems:
        print(p)
    linked = sum(1 for r in refs if r.kind != "mention")
    print(f"{linked} links and pointers checked, {len(problems)} do not resolve", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
