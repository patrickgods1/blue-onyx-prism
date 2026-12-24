#!/usr/bin/env python3
"""Check that every pointer into the documentation, and every source path named, still lands somewhere.

The docs are linked from many places: Markdown links between pages, and plain-text pointers in
code, scripts, templates and messages such as ``docs/guides/install.md "Running as a service"`` or
``README, *Signing in*``. A moved or renamed section silently breaks them. This script finds them
all and checks each one against the current tree. It does the same for the source files that docs
and comments name. The rules it enforces are written down in docs/WRITING_DOCS.md, "Section pointers"
and "Source paths".

What counts as a reference
  - A Markdown link ``[text](path#anchor)`` in a ``.md`` file: the file must exist and the anchor
    must be the GitHub slug of one of its headings. A link to another kind of file: it must exist.
  - A pointer: a doc file name (``README``, ``README.md``, ``docs/....md`` or a bare ``NAME.md``)
    followed by ``#anchor`` or by a section name in quotes (``"X"``, ``\\"X\\"``, ``""X""``) or
    italics (``*X*``), optionally after a comma. The section must match a heading or a bold lead
    (``**X.**`` at the start of a line or list item) of that file: exactly, or the heading cut
    before its first parenthesis, ignoring case.

What counts as a source path
  - A full path, from a folder of ``SOURCE_ROOTS`` (``src/server/network.rs``, ``src/server/``,
    ``scripts\\install_service.ps1``), on any line of a scanned file.
  - A short name: a file name with a source extension, with or without folders before it
    (``network.rs``, ``server/network.rs``). It must be the end, at a ``/``, of a tracked path.
    In Markdown any mention counts, in other files only one in a comment; which extensions count
    is in ``MD_EXTS``, ``MD_TICKED_EXTS``, ``CODE_EXTS`` and ``CODE_TICKED_EXTS``.
  - ``../name.sh`` in backticks in Markdown: relative to that document.
  - ``*``, ``**`` and ``<name>`` stand for any text, ``{a,b}`` for each part: every part must
    match a tracked file. ``{name}`` alone is a placeholder, like ``<name>``.
  A comment is what follows a comment mark on its own line; a later line of a block comment without
  one is read for full paths only.
  What exists is what ``git ls-files`` lists, by exact case: not the disk, which also holds ignored
  files and may ignore case. Not checked: a short folder name (``cache/`` may be a folder of the data
  root), a path after a variable or another folder (``$ROOT/scripts/x.sh``), and in comments the
  short names of Python, shell and YAML files, which are mostly other projects' files.
  ``PATH_EXCEPTIONS`` lists the names that are right although no such file is tracked.

Usage (stdlib only; run with ``python3 -I``):
  check_refs.py --check              exit 1 when any reference or source path does not resolve
  check_refs.py --list-unnamed       mentions of a doc with no section (for review by hand)
  check_refs.py --apply MAP.json     rewrite pointers per MAP (see ``apply`` below)
  check_refs.py --json               every reference found, as JSON (for inventories)
  check_refs.py --self-test          the source path rules on made-up documents (no git, no tree)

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
from typing import Callable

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
# Files whose source paths are not checked: made-up examples, and lists of files to leave out.
SKIP_PATHS_IN = {
    "scripts/docs/check_refs.py", "scripts/docs/pin_readme.py", ".gitignore", ".dockerignore",
}
# Names that are right although no such file is tracked: made at run time or by a build, a user's
# own file, another project's file, a made-up name in a test. Exact text, with `*` where the
# document has a placeholder. An entry nothing needs any more is reported, so the list stays short.
PATH_EXCEPTIONS: dict[str, str] = {
    "build.rs": "Cargo's build script, which this crate does not have (a design decision)",
    "node_modules/eslint/bin/eslint.js": "installed by `npm ci`",
    "packaging/linux/build": "staging folder packaging/linux/build.sh makes",
    "packaging/linux/build/README.md": "written by packaging/linux/build.sh",
    "packaging/linux/build/blue-onyx-prism.service": "written by packaging/linux/build.sh",
    "deploy/config/blue_onyx_prism_config.json": "written by the container on its first start",
    "docker-compose.override.yml": "the user's own Compose settings",
    "benchmark-report-*.html": "name of a downloaded benchmark report",
    "cuda.html": "benchmark report the release checklist writes",
    "igpu.html": "benchmark report the release checklist writes",
    "engine/**/*.py": "in DEIMv2's source archive",
    "configs/**/*.yml": "in DEIMv2's source archive",
    "src/core/shape_inference": "in OpenVINO's source",
    "proto/h1/conn.rs": "in hyper's source",
    "src/connect.rs": "made-up log field in a test of src/logbuf.rs",
    "src/proto.rs": "made-up log field in a test of src/logbuf.rs",
    "src/x.rs": "made-up panic location in a test of src/panic.rs",
}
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

SOURCE_ROOTS = ("src", "tests", "scripts", "assets", "templates", "packaging", "deploy", ".github")
MD_EXTS = {"rs", "py", "sh", "ps1", "psm1", "js", "mjs", "css"}
MD_TICKED_EXTS = MD_EXTS | {"html", "yml", "toml", "wxs"}
CODE_EXTS = {"rs", "js", "mjs", "css", "ps1", "psm1"}
CODE_TICKED_EXTS = CODE_EXTS | {"html"}
# One piece of a path: plain characters, ``*``, a ``<placeholder>`` or a ``{brace,list}``.
PIECE = r"(?:[\w.*-]|<[\w -]+>|\{[\w.*/, -]*\})+"
NOT_AFTER = r"(?<![\w/.*<>{}$~@%-])"
FULL_PATH_RE = re.compile(
    NOT_AFTER + r"(?:\./)?(?P<path>(?:" + "|".join(map(re.escape, SOURCE_ROOTS))
    + r")/(?:" + PIECE + r"/?)*)"
)
SHORT_NAME_RE = re.compile(
    NOT_AFTER + r"(?P<path>(?:\.\./)*(?:" + PIECE + r"/)*" + PIECE
    + r"\.(?P<ext>" + "|".join(sorted(MD_TICKED_EXTS)) + r"))(?![\w-]|\.\w)"
)
# The target of a Markdown link that is a file of this repository, without its anchor.
FILE_LINK_RE = re.compile(r"\]\((?P<target>[^)\s#:]+)(?:#[^)\s]*)?(?:\s+\"[^\"]*\")?\)")
PLACEHOLDER_RE = re.compile(r"<[^<>]*>|\{[^{},]*\}")
COMMENT_RE = re.compile(r"^\s*\*\s|(?:^|\s)(?://|/\*|#|\{#|<!--|<#)")
# Files that write Windows paths: a backslash is a folder separator there, elsewhere an escape.
BACKSLASH_EXTS = {".md", ".ps1", ".psm1", ".wxs", ".wxl", ".yml", ".html"}


@dataclass
class PathRef:
    src: str  # repo-relative file that names the path
    line: int
    col: int  # where `text` starts in the line
    text: str  # as written, with `/` between folders
    path: str  # `text`, or for a relative path the full path it names
    full: bool  # `path` starts at the repository's root; else it is a short name

    @property
    def relative(self) -> bool:
        return self.full and self.text != self.path


@dataclass
class Ref:
    src: str  # repo-relative file holding the reference
    line: int
    kind: str  # "link" | "pointer" | "mention"
    target: str  # repo-relative doc file the reference names ("" when unresolvable)
    anchor: str | None
    section: str | None
    text: str  # the matched text


class Tree:
    """What exists: the files git tracks and their folders."""

    def __init__(self, files: list[str]):
        self.files = set(files)
        self.folders: set[str] = set()
        self.ends: set[str] = set()  # every file's path, cut at each `/` from the left
        for f in files:
            parts = f.split("/")
            for i in range(len(parts)):
                self.ends.add("/".join(parts[i:]))
                self.folders.add("/".join(parts[:i]))
        self.folders.discard("")
        self.globs: dict[tuple[str, bool], bool] = {}

    def exists(self, path: str) -> bool:
        return path in self.files or path in self.folders

    def has(self, path: str, full: bool) -> bool:
        """Whether a path as a document writes it (globs and braces included) names something."""
        return all(self._has_one(p, full) for p in expand_braces(path))

    def _has_one(self, path: str, full: bool) -> bool:
        if "*" in path:
            if (path, full) not in self.globs:
                rx = glob_re(path, full)
                pool = {d + "/" for d in self.folders} if path.endswith("/") else self.files
                self.globs[path, full] = any(rx.fullmatch(f) for f in pool)
            return self.globs[path, full]
        if not full:
            return path in self.ends
        if path.endswith("/"):
            return path[:-1] in self.folders
        return self.exists(path)


def expand_braces(path: str) -> list[str]:
    path = PLACEHOLDER_RE.sub("*", path)
    m = re.search(r"\{([^{}]*)\}", path)
    if not m:
        return [path]
    parts = [path[: m.start()] + part.strip() + path[m.end() :] for part in m.group(1).split(",")]
    return [p for part in parts for p in expand_braces(part)]


def glob_re(path: str, full: bool) -> re.Pattern[str]:
    out = "" if full else r"(?:.*/)?"
    for piece in re.split(r"(\*\*/|\*+)", path):
        if piece == "**/":
            out += r"(?:.*/)?"
        elif piece.startswith("**"):
            out += r".*"
        elif piece == "*":
            out += r"[^/]*"
        else:
            out += re.escape(piece)
    return re.compile(out)


def git_files() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True
    ).stdout.decode("utf-8", "replace")
    return [f for f in out.split("\0") if f]


def scanned_files(tracked: list[str]) -> list[str]:
    files = []
    for f in tracked:
        if f.startswith(SKIP_PREFIXES) or f.startswith(HISTORY):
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


def resolve(src: str, name: str, tree: Tree) -> str:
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
        c = c.replace(os.sep, "/")
        if c in tree.files:
            return c
    return ""


def released_changelog_start(text: str) -> int:
    for i, line in enumerate(text.splitlines(), 1):
        if re.match(r"^## \[\d", line):
            return i
    return 10**9


def beside(src: str, path: str) -> str:
    """The repo-relative path of ``path`` as written in the file ``src``."""
    full = os.path.normpath(os.path.join(os.path.dirname(src), path)).replace(os.sep, "/")
    return full + "/" * path.endswith("/")


def find_paths(rel: str, text: str) -> list[PathRef]:
    """The source paths one file names (the module doc says which count)."""
    out: list[PathRef] = []
    ext = os.path.splitext(rel)[1].lower()
    is_md = ext == ".md"
    stop = released_changelog_start(text) if rel == "CHANGELOG.md" else 10**9
    fenced = example = False
    for no, line in enumerate(text.splitlines(), 1):
        if no >= stop:
            break
        if is_md and FENCE_RE.match(line):
            fenced = not fenced
            example = fenced and line.strip() in ("```text", "~~~text")
            continue
        if example:
            continue
        if ext in BACKSLASH_EXTS:
            line = line.replace("\\", "/")
        for m in FILE_LINK_RE.finditer(line) if is_md and not fenced else ():
            text = m.group("target")
            if not text.endswith(".md"):
                out.append(PathRef(rel, no, m.start("target"), text, beside(rel, text), True))
        for m in FULL_PATH_RE.finditer(line):
            if line[: m.start()].endswith("]("):
                continue  # a link, found above
            path = m.group("path").rstrip(".")
            if path.endswith("**") and not path.endswith("/**"):
                path = path[:-2]  # the end of bold text
            out.append(PathRef(rel, no, m.start("path"), path, path, True))
        comment = COMMENT_RE.search(line)
        start = 0 if is_md else comment.start() if comment else len(line)
        for m in SHORT_NAME_RE.finditer(line, start):
            col, path = m.start("path"), m.group("path")
            # `./x.sh`, `<dir>/x.sh`: some folder, so the rest is the name.
            lead = re.match(r"\./|<[^<>]*>/", path)
            if lead:
                col, path = col + lead.end(), path[lead.end() :]
            if path.startswith(tuple(r + "/" for r in SOURCE_ROOTS)):
                continue  # a full path, found above
            ticked = line[: m.start()].endswith("`") and line[m.end() :].startswith(("`", ":"))
            if is_md:
                exts = MD_TICKED_EXTS if ticked else MD_EXTS
            else:
                exts = CODE_TICKED_EXTS if ticked else CODE_EXTS
            if m.group("ext") not in exts:
                continue
            if not path.startswith("../"):
                out.append(PathRef(rel, no, col, path, path, False))
            elif is_md and ticked:  # links are found above, the compiler checks code's includes
                out.append(PathRef(rel, no, col, path, beside(rel, path), True))
    return out


def check_paths(paths: list[PathRef], tree: Tree, exceptions: dict[str, str]) -> list[str]:
    problems = []
    used = set()
    for p in paths:
        if tree.has(p.path, p.full):
            continue
        key = PLACEHOLDER_RE.sub("*", p.path).rstrip("/")
        if key in exceptions:
            used.add(key)
            continue
        what = "no such path" if p.full else "no path that ends with this name"
        problems.append(f"{p.src}:{p.line}: {p.text}: git tracks {what}")
    for key in exceptions:
        if key not in used:
            problems.append(f"PATH_EXCEPTIONS lists {key}, which nothing needs: remove the entry")
    return problems


def find_refs(files: list[str], tree: Tree, read: Callable[[str], str] = read) -> list[Ref]:
    refs: list[Ref] = []
    for rel in files:
        if rel in SKIP_FILES:
            continue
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
                        continue  # a link to another kind of file: `find_paths` has it
                    exists = full in tree.files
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
                target = resolve(rel, name, tree)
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


def move_paths(paths: list[PathRef], tree: Tree, moves: list[dict]) -> list[tuple[PathRef, str]]:
    """The source paths a move makes stale, each with its new text. Works before and after the files
    move. Globs, braces and names that several moved files share stay for ``--check`` to report."""
    new_of: dict[str, str] = {}
    for e in moves:
        old, new = e["from"].rstrip("/"), e["to"].rstrip("/")
        new_of[old] = new
        for f in tree.files:
            if f.startswith(new + "/"):
                new_of.setdefault(old + f[len(new) :], f)
        for f in tree.files:
            if f.startswith(old + "/"):
                new_of[f] = new + f[len(old) :]
    files = [f for f in tree.files if f not in new_of]
    files += [new_of[f] for f in tree.files if f in new_of]
    after = Tree(files)
    out = []
    for p in paths:
        if after.has(p.path, p.full):
            continue
        if p.full:
            new = new_of.get(p.path.rstrip("/"))
            if new:
                if p.relative:
                    new = os.path.relpath(new, os.path.dirname(p.src) or ".").replace(os.sep, "/")
                out.append((p, new + "/" * p.path.endswith("/")))
            continue
        found = {new for old, new in new_of.items() if old.endswith("/" + p.path)}
        if len(found) != 1:
            continue
        parts = found.pop().split("/")
        for n in range(p.path.count("/") + 1, len(parts) + 1):
            tail = "/".join(parts[-n:])  # the shortest end that names this file alone
            if sum(f == tail or f.endswith("/" + tail) for f in after.files) == 1:
                out.append((p, tail))
                break
    return out


def apply_paths(edits: list[tuple[PathRef, str]]) -> int:
    for rel in {p.src for p, _ in edits}:
        path = os.path.join(ROOT, rel)
        with open(path, encoding="utf-8", newline="") as fh:
            lines = fh.read().split("\n")
        # From the end of a line to its start, so earlier columns stay right.
        for p, new in sorted(edits, key=lambda e: -e[0].col):
            if p.src != rel:
                continue
            line = lines[p.line - 1]
            end = p.col + len(p.text)
            if "\\" in line[p.col : end]:
                new = new.replace("/", "\\")
            lines[p.line - 1] = line[: p.col] + new + line[end:]
        with open(path, "w", encoding="utf-8", newline="") as fh:
            fh.write("\n".join(lines))
    return len(edits)


def apply(refs: list[Ref], entries: list[dict]) -> int:
    """Rewrite pointers per a map.

    MAP is a JSON list of entries ``{"from": "README.md", "section": "Detection clients",
    "to": "docs/guides/network-and-accounts.md", "to_section": "Detection clients"}``.
    ``section`` absent = every pointer into ``from`` (a whole-file move). ``to_section`` absent =
    the section keeps its name; ``null`` = the section became a whole page, so the pointer names
    the page alone. Anchors follow the section (GitHub slugs). Plain-text pointers get the new
    repo-relative path; Markdown links get a path relative to the linking file.

    An entry whose ``from`` is not a ``.md`` file moves a source file or folder
    (``{"from": "src/a.rs", "to": "src/a/mod.rs"}``): see ``move_paths``.
    """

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


def self_test() -> int:
    """The source path rules, on made-up files and documents."""
    tree = Tree([
        "src/lib.rs", "src/server/network.rs", "src/server/review/bulk.rs", "assets/page.js",
        "assets/js_a.js", "assets/js_b.js", "templates/train/run.html", "scripts/a.py",
        "scripts/win.ps1", "packaging/linux/CLAUDE.md", "packaging/up.sh", "tests/data/x.json",
        "deploy/postinst",
    ])
    exceptions = {"build.rs": "test", "deploy/made": "test", "report-*.html": "test"}
    good = {  # one text per line
        "docs/a.md": """
            src/server/network.rs and `src/server/network.rs:123`, **src/lib.rs**, src/lib.rs.
            The folder `src/server/`, or src/server; the file `deploy/postinst`; tests/data/x.json
            `server/network.rs`, `network.rs`, `bulk.rs:7`, `run.html`, network.rs, (page.js)
            `assets/js_*.js`, `src/**/*.rs`, `src/**/lib.rs`, `src/server/net*`, `js_*.js`, `src/*/`
            `assets/js_{a,b}.js`, `js_{a, b}.js`, `src/{lib,server/network}.rs`, `assets/{name}`
            `templates/train/<step>.html`, `<dir>/network.rs`, ./scripts/a.py
            .\\scripts\\win.ps1 and `scripts\\win.ps1 -Now`
            [lib](../src/lib.rs), [folder](../src/), [web](https://example.com/src/gone.rs)
            `build.rs`, `deploy/made/`, deploy/made, `report-<UTC time>.html`
            $ROOT/scripts/gone.sh, /opt/x/scripts/gone.sh, `cache/`, gone.html
            """,
        "packaging/linux/CLAUDE.md": "`../up.sh`",
        "src/lib.rs": """
            //! `network.rs`, network.rs and page.js; `gone.py` is another project's
            let code = "gone.rs"; // code itself names no short path
            """,
        "CHANGELOG.md": "src/lib.rs\n## [0.1.0]\nsrc/gone.rs",
        "docs/b.md": "```text\nsrc/gone.rs\n```\n```sh\npython3 scripts/a.py\n```",
    }
    stale = {  # every name here must be reported, one per line
        "docs/a.md": [
            "src/gone.rs", "`src/gone.rs:12`", "**src/gone.rs**", "`src/gone/`", "src/gone",
            "`src/lib.rs/`", "`src/server/Network.rs`", "src/Lib.rs", "`Network.rs`",
            "`gone.rs`", "gone.rs", "`review/network.rs`", "`etwork.rs`", "`gone.html`",
            "`gone.yml`", "`assets/gone_*.js`", "`gone_*.js`", "`src/*/gone.rs`", "`src/gone/**`",
            "`src/*.js`", "`assets/js_{a,c}.js`", "`js_{a,c}.js`", "`assets/{a,js_a}.js`", "`js_{a, c}.js`",
            "other/src/gone.rs",
            "`templates/<step>.html`", "scripts\\gone.ps1", ".\\scripts\\gone.ps1",
            "[lib](../src/gone.rs)", "[line](../src/gone.rs#L3)", "[case](../src/Lib.rs)",
            "[lib](src/lib.rs)", "`../up.sh`",
            "`src/build.rs`", "`deploy/made/x`", "`.github/workflows/gone.yml`",
        ],
        "CLAUDE.md": ["`gone.rs`"],
        "src/server/CLAUDE.md": ["`gone.rs`"],
        "src/lib.rs": [
            "// `gone.rs`", "/// see gone.rs", "let x = 1; // gone.js", '"src/gone.rs"',
            "//! `gone.html`", " * gone.css",
        ],
        "assets/page.css": ["/* templates/run.html */"],
        "templates/x.html": ["{# gone.js #}", "<!-- gone.js -->"],
        ".github/workflows/ci.yml": ["# gone.rs", "run: bash scripts/gone.sh"],
        "scripts/a.py": ["# gone.rs", '"""scripts/gone.py"""'],
    }
    failures = []

    def check_that(ok: bool, what: str) -> None:
        if not ok:
            failures.append(what)

    paths = [p for rel, text in good.items() for p in find_paths(rel, text)]
    check_that(len(paths) > 40, f"only {len(paths)} paths found in the good documents")
    for problem in check_paths(paths, tree, exceptions):
        check_that(False, f"good, but reported: {problem}")
    for rel, lines in stale.items():
        for line in lines:
            found = check_paths(find_paths(rel, line), tree, exceptions)
            n = sum(not f.startswith("PATH_EXCEPTIONS") for f in found)
            check_that(n == 1, f"stale in {rel}, {n} reports instead of 1: {line}")
    unused = check_paths([], tree, {"build.rs": "test"})
    check_that(len(unused) == 1, "an exception nothing needs is not reported")

    # --apply: the same rewrites before the files move and after.
    moves = [{"from": "src/server/network.rs", "to": "src/net/lan.rs"},
             {"from": "src/server/review/", "to": "src/review"}]
    text = ("src/server/network.rs `server/network.rs:3` `network.rs` [n](../src/server/network.rs) "
            "`src/server/review/` `review/bulk.rs` src/server/review/bulk.rs `server/review/bulk.rs` "
            "src\\server\\network.rs src/lib.rs")
    want = ["src/net/lan.rs", "net/lan.rs", "lan.rs", "../src/net/lan.rs", "src/review/",
            "src/review/bulk.rs", "src/review/bulk.rs", "src/net/lan.rs"]
    moved = Tree([f.replace("src/server/network.rs", "src/net/lan.rs")
                  .replace("src/server/review/", "src/review/") for f in tree.files])
    for name, state in (("before", tree), ("after", moved)):
        edits = move_paths(find_paths("docs/a.md", text), state, moves)
        got = [new for _, new in sorted(edits, key=lambda e: e[0].col)]
        check_that(got == want, f"--apply {name} the move: {got}")
    for f in failures:
        print(f"FAIL {f}")
    print(f"check_refs self-test: {len(failures)} failures")
    return 1 if failures else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--list-unnamed", action="store_true")
    g.add_argument("--apply", metavar="MAP.json")
    g.add_argument("--json", action="store_true")
    g.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    tracked = git_files()
    tree = Tree(tracked)
    files = scanned_files(tracked)
    refs = find_refs(files, tree)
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
        with open(args.apply, encoding="utf-8") as fh:
            entries = json.load(fh)
        n = apply(refs, [e for e in entries if e["from"].endswith(".md")])
        moves = [e for e in entries if not e["from"].endswith(".md")]
        paths = [p for f in files if f not in SKIP_PATHS_IN for p in find_paths(f, read(f))]
        n += apply_paths(move_paths(paths, tree, moves))
        print(f"rewrote {n} references")
        return 0
    paths = [p for f in files if f not in SKIP_PATHS_IN for p in find_paths(f, read(f))]
    problems = check(refs) + check_paths(paths, tree, PATH_EXCEPTIONS)
    for p in problems:
        print(p)
    linked = sum(1 for r in refs if r.kind != "mention")
    print(
        f"{linked} links and pointers and {len(paths)} source paths checked, "
        f"{len(problems)} problems",
        file=sys.stderr,
    )
    if not linked or not paths:
        print("nothing to check: the search itself is broken", file=sys.stderr)
        return 1
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
