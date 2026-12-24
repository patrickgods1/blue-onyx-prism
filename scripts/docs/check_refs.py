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

What counts as a source path, what is not checked and why: docs/WRITING_DOCS.md, "Source paths".

Usage (stdlib only; run with ``python3 -I``):
  check_refs.py --check              exit 1 when any reference or source path does not resolve
  check_refs.py --list-unnamed       mentions of a doc with no section (for review by hand)
  check_refs.py --apply MAP.json     rewrite pointers per MAP (see ``apply`` below)
  check_refs.py --json               every reference found, as JSON (for inventories)
  check_refs.py --self-test          the source path rules on made-up documents (no git needed)

Released CHANGELOG entries (everything below the first ``## [<version>]`` heading) are history:
they are skipped, and the forwarding pages left at old paths keep them meaningful.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import io
import json
import os
import re
import subprocess
import sys
import tempfile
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
SKIP_PREFIXES = ("tests/data/", "node_modules/", "target/")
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
# Products and sites whose names end like a source file.
NOT_FILES = {
    "Node.js", "node.js", "Next.js", "Vue.js", "docs.rs", "rustup.rs", "sh.rustup.rs", "astral.sh",
}
TEXT_EXTS = {
    ".md", ".rs", ".py", ".sh", ".ps1", ".psm1", ".yml", ".yaml", ".toml", ".html", ".js", ".mjs",
    ".json", ".txt", ".wxs", ".wxl", ".service", ".plist", ".css", ".in", "",
    ".applescript", ".sysusers", ".webmanifest", ".xml",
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
NOT_AFTER = r"(?<![\w/.*<{}$~@%-])"
# What may stand before a full path: `./`, `../` (as often as it takes to reach the repository's root)
# or a variable that holds the root.
TO_ROOT = (
    r"(?:(?:\.\./)+|\$[{(]?(?:var\.)?(?:ROOT|REPO|RepoRoot|GITHUB_WORKSPACE)[)}]?\"?/|"
    + NOT_AFTER + r"(?:\./)?)"
)
FULL_PATH_RE = re.compile(
    TO_ROOT + r"(?P<path>(?:" + "|".join(map(re.escape, SOURCE_ROOTS))
    + r")/(?:" + PIECE + r"/?)*)"
)
SHORT_NAME_RE = re.compile(
    NOT_AFTER + r"(?P<path>(?:" + PIECE + r"/)*" + PIECE
    + r"\.(?P<ext>" + "|".join(sorted(MD_TICKED_EXTS)) + r"))(?![\w-]|\.\w)"
)
# What every line with a source path holds: a line without it is not searched further.
MAY_NAME_RE = re.compile(
    "(?:" + "|".join(map(re.escape, SOURCE_ROOTS)) + r")/|\]\("
    + r"|\.(?:" + "|".join(sorted(MD_TICKED_EXTS)) + r")\b"
)
# The target of a Markdown link that is a file of this repository, without its anchor.
FILE_LINK_RE = re.compile(r"\]\((?P<target>[^)\s#:]+)(?:#[^)\s]*)?(?:\s+\"[^\"]*\")?\)")
# Marks around a name, not a part of it: bold (`**/` and `/**` are patterns) and plain HTML tags.
MARKUP_RE = re.compile(r"(?<!/)\*\*(?!/)|</?(?:b|br|code|em|i|kbd|pre|strong) ?/?>")
PLACEHOLDER_RE = re.compile(r"<[^<>]*>|\{[^{},]*\}")
# Files whose block comments are read to their end, with the marks (elsewhere a line needs a mark).
BLOCK_COMMENTS = {".css": ("/*", "*/"), ".wxs": ("<!--", "-->"), ".wxl": ("<!--", "-->")}
COMMENT_RE = re.compile(r"^\s*\*\s|(?:^|\s)(?://|/\*|#|\{#|<!--|<#)")
# Files that write Windows paths: a backslash is a folder separator there, elsewhere an escape.
BACKSLASH_EXTS = {".md", ".ps1", ".psm1", ".wxs", ".wxl", ".yml", ".html"}


@dataclass
class PathRef:
    src: str  # repo-relative file that names the path
    line: int
    col: int  # where `text` starts in the line
    text: str  # as written, with `/` between folders
    path: str  # `text`, or for a relative link the path from the repository's root
    exact: bool = False  # `path` starts at the root; else it may be the end of a tracked path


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

    def exists(self, path: str) -> bool:
        return path in self.files or path in self.folders

    def has(self, path: str, exact: bool = False) -> bool:
        """Whether a path as a document writes it (globs and braces included) names something: a
        folder from the root, or a file by its path or, unless ``exact``, by the end of its path."""
        return all(self._has_one(p, exact) for p in expand_braces(path))

    def _has_one(self, path: str, exact: bool) -> bool:
        if "*" in path:
            rx = glob_re(path.rstrip("/"), exact)
            pool = self.folders if path.endswith("/") else self.files | self.folders
            return any(rx.fullmatch(f) for f in pool)
        if path.endswith("/"):
            return path[:-1] in self.folders
        return self.exists(path) or (not exact and path in self.ends)


def expand_braces(path: str) -> list[str]:
    path = PLACEHOLDER_RE.sub("*", path)
    m = re.search(r"\{([^{}]*)\}", path)
    if not m:
        return [path]
    parts = [path[: m.start()] + part.strip() + path[m.end() :] for part in m.group(1).split(",")]
    return [p for part in parts for p in expand_braces(part)]


@functools.cache
def glob_re(path: str, exact: bool) -> re.Pattern[str]:
    out = "" if exact else r"(?:.*/)?"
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


def git_knew(path: str) -> list[str]:
    """What the last commit that touched ``path`` names there: the file itself, or a folder's files."""
    cmd = ["git", "log", "-1", "--full-history", "--no-merges", "--format=", "--name-only", "-z", "--"]
    out = subprocess.run([*cmd, f":(literal){path}"], cwd=ROOT, capture_output=True, encoding="utf-8").stdout
    return [f.strip("\n") for f in out.split("\0") if f and path]


def map_problem(entries: list[dict], tree: Tree) -> str:
    """Why a map for ``--apply`` cannot be right, or ''."""
    seen = set()
    for e in entries:
        old, new = e["from"].rstrip("/"), e["to"].rstrip("/")
        if not tree.exists(new):
            return f"git lists no {new}: move the files and stage them first"
        names = [old] if old in tree.files else git_knew(old)
        if not names and old not in tree.folders:
            return f"git log shows no {old!r} here (shallow clone, or never committed?)"
        if (old in names) != (new in tree.files):
            return f"{old} and {new} are not both files or both folders"
        if "section" not in e:
            if old in seen:
                return f"{old} is in the map twice: name the file that keeps the main part"
            seen.add(old)
    return ""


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
    for i, line in enumerate(text.split("\n"), 1):
        if re.match(r"^## \[\d", line):
            return i
    return 10**9


def beside(src: str, path: str) -> str:
    """The repo-relative path of ``path`` as written in the file ``src``."""
    full = os.path.normpath(os.path.join(os.path.dirname(src), path)).replace(os.sep, "/")
    return full + "/" * path.endswith("/")


def blank(m: re.Match[str]) -> str:
    """Spaces in place of a match: what was read is not read again, and the columns stay right."""
    return " " * len(m[0])


def find_paths(rel: str, text: str) -> list[PathRef]:
    """The source paths one file names (docs/WRITING_DOCS.md, "Source paths")."""
    out: list[PathRef] = []
    ext = os.path.splitext(rel)[1].lower()
    is_md = ext == ".md"
    stop = released_changelog_start(text) if rel == "CHANGELOG.md" else 10**9
    fenced = example = in_block = False
    block = BLOCK_COMMENTS.get(ext)
    for no, line in enumerate(text.split("\n"), 1):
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
        start = 0  # where short names count from
        if not is_md:
            comment = COMMENT_RE.search(line)
            start = 0 if in_block else comment.start() if comment else len(line)
        if block:
            opened, closed = (line.rfind(mark) for mark in block)
            in_block = opened > closed or (in_block and closed < 0)
        if not MAY_NAME_RE.search(line):
            continue
        line = MARKUP_RE.sub(blank, line)
        if is_md and not fenced:
            for m in FILE_LINK_RE.finditer(line):
                text = m.group("target")
                if not text.endswith(".md"):
                    out.append(PathRef(rel, no, m.start("target"), text, beside(rel, text), True))
            line = FILE_LINK_RE.sub(blank, line)
        for m in FULL_PATH_RE.finditer(line):
            path = m.group("path").rstrip(".")
            exact = line[m.start() : m.start("path")] not in ("", "./")
            out.append(PathRef(rel, no, m.start("path"), path, path, exact))
        rooted = ("../", *(r + "/" for r in SOURCE_ROOTS))  # found above, or not read
        for m in SHORT_NAME_RE.finditer(line, start):
            col, path = m.start("path"), m.group("path")
            # `./x.sh`, `<dir>/x.sh`: some folder, so the rest is the name.
            lead = re.match(r"\./|<[^<>]*>/", path)
            if lead:
                col, path = col + lead.end(), path[lead.end() :]
            if path.startswith(rooted) or path in NOT_FILES:
                continue
            ticked = line[: m.start()].endswith("`") and line[m.end() :].startswith(("`", ":"))
            if is_md:
                exts = MD_TICKED_EXTS if ticked else MD_EXTS
            else:
                exts = CODE_TICKED_EXTS if ticked else CODE_EXTS
            if m.group("ext") in exts:
                out.append(PathRef(rel, no, col, path, path))
    return out


def check_paths(paths: list[PathRef], tree: Tree, exceptions: dict[str, str]) -> list[str]:
    problems = []
    used = set()
    for p in paths:
        if tree.has(p.path, p.exact):
            continue
        key = PLACEHOLDER_RE.sub("*", p.path).rstrip("/")
        if key in exceptions:
            used.add(key)
            continue
        problems.append(f"{p.src}:{p.line}: {p.text}: git tracks no such file or folder")
    for key in exceptions:
        if key not in used:
            problems.append(f"PATH_EXCEPTIONS lists {key}, which nothing needs: remove the entry")
    return problems


def find_refs(files: list[str], tree: Tree) -> list[Ref]:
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
        for no, line in enumerate(text.split("\n"), 1):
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
        d = doc(r.target)
        if r.anchor and r.anchor not in d.anchors:
            problems.append(f"{where}: {r.target} has no anchor #{r.anchor}")
        if r.section and not d.has_section(r.section):
            problems.append(f"{where}: {r.target} has no heading or bold lead {r.section!r}")
    return problems


def what_moved(tree: Tree, moves: list[dict]) -> dict[str, str]:
    """Old path -> new path of every file and folder, once git lists them at the new place. The old
    path may exist still or again: a file was split, a name reused, a part of a folder stayed."""
    moved: dict[str, str] = {}
    for e in sorted(moves, key=lambda e: len(e["from"])):  # an entry inside another one wins
        old, new = e["from"].rstrip("/"), e["to"].rstrip("/")
        for path in tree.files | tree.folders:
            was = old + path[len(new) :]
            if path == new or (path.startswith(new + "/") and was not in tree.files):
                moved[was] = path
    return moved


def move_paths(
    paths: list[PathRef], tree: Tree, moved: dict[str, str]
) -> list[tuple[PathRef, str]]:
    """The paths that name nothing any more because of a move, each with its new text."""
    edits = []
    for p in paths:
        if tree.has(p.path, p.exact):
            continue
        path = p.path.rstrip("/")
        new = moved.get(path)
        if new and p.text != p.path:
            new = os.path.relpath(new, os.path.dirname(p.src) or ".").replace(os.sep, "/")
        ends = {n for o, n in moved.items() if o.endswith("/" + path)}
        if not new and not p.exact and len(ends) == 1:
            parts = ends.pop().split("/")
            tails = ["/".join(parts[-n:]) for n in range(path.count("/") + 1, len(parts) + 1)]
            fits = {t: sum(("/" + f).endswith("/" + t) for f in tree.files) for t in tails}
            new = next((t for t in tails if fits[t] == 1), None)  # the shortest that is unique
        if new:
            edits.append((p, new + "/" * p.path.endswith("/")))
    return edits


def left_over(
    texts: dict[str, str], paths: list[PathRef], edits: list[tuple[PathRef, str]],
    tree: Tree, moved: dict[str, str],
) -> list[str]:
    """The lines a person has to look at: they hold the name of a moved file, or of a moved folder
    with a ``/``, that was not rewritten, whatever stands around it, or a pattern that fits one."""
    if not moved:
        return []
    names = []
    for old, new in moved.items():
        above, _, name = old.rpartition("/")
        if new in tree.files:
            names.append(re.escape(name) + r"(?![\w-]|\.\w)")
            continue
        names.append(re.escape(name) + "/")
        if above:
            names.append(re.escape(os.path.basename(above) + "/" + name) + r"(?![\w/-]|\.\w)")
    name_re = re.compile(r"(?<![\w.-])(?:" + "|".join(names) + ")")
    done = {(p.src, p.line, col) for p, _ in edits for col in range(p.col, p.col + len(p.text))}
    lines = {(p.src, p.line): p.text for p in paths if re.search(r"[*{<]", p.path) and any(
        glob_re(q.rstrip("/"), p.exact).fullmatch(old) for q in expand_braces(p.path) for old in moved)}
    for rel, text in texts.items():
        for no, line in enumerate(text.replace("\\", "/").split("\n"), 1):
            for m in name_re.finditer(line):
                word = re.search(r"[\w./-]*$", line[: m.end()])[0] + re.match(r"[\w./-]*", line[m.end() :])[0]
                full = {word.strip("./"), beside(rel, word).rstrip("/")}
                other = "/" in word and any(tree.exists(f) and f not in moved for f in full)
                if (rel, no, m.start()) not in done and not other:
                    lines[rel, no] = m[0]
    return [f"{rel}:{no}: {name}: {texts[rel].split(chr(10))[no - 1].strip()[:120]}"
            for (rel, no), name in sorted(lines.items())]


def lines_of(rel: str, texts: dict[str, list[str]]) -> list[str]:
    """A file as line, its end, line, ... (counted as ``read`` does), to be changed in ``texts``:
    the caller writes it once every change is made, so an error leaves nothing half written."""
    if rel not in texts:
        try:
            with open(os.path.join(ROOT, rel), encoding="utf-8", newline="") as fh:
                texts[rel] = re.split(r"(\r\n|\r|\n)", fh.read())
        except UnicodeDecodeError:
            sys.exit(f"{rel} is not UTF-8: nothing was written")
    return texts[rel]


def apply_paths(edits: list[tuple[PathRef, str]], texts: dict[str, list[str]]) -> int:
    ordered = sorted((p for p, _ in edits), key=lambda p: (p.src, p.line, p.col))
    for a, b in zip(ordered, ordered[1:]):
        if (a.src, a.line) == (b.src, b.line) and b.col < a.col + len(a.text):
            sys.exit(f"{a.src}:{a.line}: {a.text} and {b.text} overlap: nothing was written")
    # From the end of a line to its start, so earlier columns stay right.
    for p, new in sorted(edits, key=lambda e: -e[0].col):
        lines = lines_of(p.src, texts)
        i = 2 * (p.line - 1)
        end = p.col + len(p.text)
        if "\\" in lines[i][p.col : end]:
            new = new.replace("/", "\\")
        lines[i] = lines[i][: p.col] + new + lines[i][end:]
    return len(edits)


def apply(refs: list[Ref], entries: list[dict], texts: dict[str, list[str]]) -> int:
    """Rewrite pointers per a map.

    MAP is a JSON list of entries ``{"from": "README.md", "section": "Detection clients",
    "to": "docs/guides/network-and-accounts.md", "to_section": "Detection clients"}``.
    ``section`` absent = every pointer into ``from`` (a whole-file move). ``to_section`` absent =
    the section keeps its name; ``null`` = the section became a whole page, so the pointer names
    the page alone. Anchors follow the section (GitHub slugs). Plain-text pointers get the new
    repo-relative path; Markdown links get a path relative to the linking file.

    An entry whose ``from`` is not a ``.md`` file moves a source file or folder
    (``{"from": "src/a.rs", "to": "src/a/mod.rs"}``), after git has the move: see ``move_paths``.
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

    edits: dict[str, list[tuple[int, str, str, str]]] = {}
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
            edits.setdefault(r.src, []).append((r.line, r.kind, r.text, new))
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
            edits.setdefault(r.src, []).append((r.line, r.kind, r.text, new_text))
    changed = 0
    for rel, items in edits.items():
        lines = lines_of(rel, texts)
        for line_no, kind, old, new in items:
            i = 2 * (line_no - 1)
            # A link's target, not the same text in front of it. A line's links come before its pointers.
            at = r"(?<=\]\()%s(?=[)\s])" if kind == "link" else "%s"
            line = re.sub(at % re.escape(old), lambda _: new, lines[i], count=1)
            changed += line != lines[i]
            lines[i] = line
    return changed


def self_test() -> int:
    """The source path rules, on made-up files and documents."""
    tree = Tree([
        "src/lib.rs", "src/server/network.rs", "src/server/review/bulk.rs", "assets/page.js",
        "assets/js_a.js", "assets/js_b.js", "templates/train/run.html", "scripts/a.py",
        "scripts/win.ps1", "assets/js/page.js", "tests/data/x.json",
        "deploy/postinst", "src/job/tests/log.rs",
    ])
    exceptions = {"build.rs": "test", "deploy/made": "test", "report-*.html": "test"}
    good = {  # one text per line
        "docs/a.md": """
            src/server/network.rs and `src/server/network.rs:123`, **src/lib.rs**, src/lib.rs.
            The folder `src/server/`, or src/server; the file `deploy/postinst`; tests/data/x.json
            `server/network.rs`, `network.rs`, `bulk.rs:7`, `run.html`, network.rs, (page.js)
            `assets/js_*.js`, `src/**/*.rs`, `src/**/lib.rs`, `src/server/net*`, `js_*.js`, `src/*/`
            `src/ser*`, `assets/js_{a,b}.js`, `js_{a, b}.js`, `src/{lib,server/network}.rs`, `assets/{name}`
            `templates/train/<step>.html`, `<dir>/network.rs`, ./scripts/a.py
            .\\scripts\\win.ps1 and `scripts\\win.ps1 -Now`
            [lib](../src/lib.rs), [folder](../src/), [web](https://example.com/src/gone.rs)
            `build.rs`, `deploy/made/`, deploy/made, `report-<UTC time>.html`
            $OPT/scripts/gone.sh, /opt/x/scripts/gone.sh, `cache/`, gone.html, Node.js, docs.rs
            **page.js.** and **`page.js`**, `**/page.js`, ../../src/lib.rs, "$REPO"/src/lib.rs
            tests/log.rs, <code>src/lib.rs</code>, <td class="a">src/lib.rs</td>
            """,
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
            "[lib](src/lib.rs)", "[f](gone/)", "**s_a.js.**", "**s_a.js**", "<br>s_a.js", "`../src/gone.rs`",
            "<code>src/gone.rs</code>", "<code>s_a.js</code>", "../tests/log.rs", "[a](../tests/log.rs)",
            "`src/build.rs`", "`deploy/made/x`", "`.github/workflows/gone.yml`",
        ],
        "CLAUDE.md": ["`gone.rs`"],
        "src/server/CLAUDE.md": ["`gone.rs`"],
        "src/lib.rs": [
            "// `gone.rs`", "/// see gone.rs", "let x = 1; // gone.js", '"src/gone.rs"',
            "//! `gone.html`", " * gone.css", "/// [a](../src/gone.rs)",
        ],
        "assets/page.css": ["/* templates/run.html */", "/* a\n b gone.js\n c */ .d { }"],
        "packaging/main.wxs": ["<!-- a\n gone.ps1 -->"],
        "templates/x.html": ["<td>src/gone.rs</td>", "{# gone.js #}", "<!-- gone.js -->"],
        ".github/workflows/ci.yml": ["# gone.rs", "run: bash scripts/gone.sh",
            "run: ../../scripts/gone.sh", 'run: "$GITHUB_WORKSPACE"/scripts/gone.sh'],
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

    # --apply: only what names nothing any more is rewritten; every other mention is shown.
    def moving(files: list[str], moves: dict[str, str], text: str, want: list[str], shown: str):
        """``shown``: the numbers of the lines of ``text`` that are shown."""
        state = Tree(files)
        moved = what_moved(state, [{"from": a, "to": b} for a, b in moves.items()])
        paths = find_paths("src/a.md", text)
        edits = move_paths(paths, state, moved)
        got = [new for _, new in sorted(edits, key=lambda e: (e[0].line, e[0].col))]
        check_that(got == want, f"--apply {moves}: rewrote {got}")
        left = left_over({"src/a.md": text}, paths, edits, state, moved)
        got = " ".join(line.split(":")[1] for line in left)
        check_that(got == shown, f"--apply {moves}: showed {got}")

    moving(["src/net/lan.rs", "src/lib.rs"], {"src/server/network.rs": "src/net/lan.rs"},
           "src/server/network.rs `server/network.rs:3` `network.rs` [n](../src/server/network.rs)\n"
           "src\\server\\network.rs src/lib.rs [n](server/network.rs)\n`src/server/*.rs`\n"
           "/opt/network.rs\nnetwork.rst\nx-network.rs\n$HERE/src/server/network.rs",
           ["src/net/lan.rs", "net/lan.rs", "lan.rs", "net/lan.rs", "src/net/lan.rs", "net/lan.rs"], "3 4 7")
    moving(["src/train/a.rs", "src/train/sub/b.rs", "src/train/mod.rs", "src/server/train/mod.rs"],
           {"src/server/train/": "src/train/"},  # `mod.rs` stayed behind
           "`src/server/train/`\nsrc/server/train/mod.rs\nsrc/server/train/sub/ src/server/train/a.rs\n"
           "server/train/mod.rs server/train/a.rs\n`sub/b.rs`\n`a.rs`\n`server/train/`\nsrc/server/train",
           ["src/train/sub/", "src/train/a.rs", "src/train/a.rs"], "1 5 6 7 8")
    moving(["src/backend/a.rs", "src/web/a.rs", "src/web/b.rs", "src/server/b.rs", "src/c.rs"],
           {"src/server/a.rs": "src/web/a.rs", "src/backend/b.rs": "src/web/b.rs"},
           "server/a.rs\na.rs\nb.rs\nc.rs\nsrc/backend/a.rs", ["web/a.rs"], "2 3")
    # A file that was split, and a name that another file has taken.
    moving(["src/a.rs", "src/a/part.rs"], {"src/a.rs": "src/a/part.rs"}, "src/a.rs\n`a.rs`\n", [], "1 2")
    moving(["src/a.rs", "src/b.rs"], {"src/a.rs": "src/b.rs", "src/c.rs": "src/a.rs"},
           "src/a.rs\nc.rs\n`b.rs`", ["a.rs"], "1")
    moving(["src/b/x/a.rs", "src/b/x.rs"], {"src/a/x/": "src/b/x/"},  # what a build puts there, too
           "src/a/x/out/\n/opt/a/x/y.bin\nsrc/b/x/a.rs\nsrc/a/x-y", [], "1 2")
    check_that(scanned_files(["THIRD_PARTY_LICENSES.md"]) != [], "THIRD_PARTY_LICENSES.md is not read")
    # To and from the repository's root.
    moving(["src/x.toml", "src/a.rs"], {"x.toml": "src/x.toml"},
           "`x.toml`\n[x](../x.toml)\nsrc/a.rs", ["x.toml"], "1")
    moving(["x.toml", "src/a.rs"], {"src/x.toml": "x.toml"}, "src/x.toml\n`x.toml`", ["x.toml"], "2")
    moving(["deploy/scripts/a.sh"], {"scripts/": "deploy/scripts/"},
           "scripts/\nscripts/a.sh\n[a](../scripts/a.sh)", ["deploy/scripts/", "../deploy/scripts/a.sh"], "2")
    twice = PathRef("docs/a.md", 1, 0, "src/a.rs", "src/a.rs")
    try:
        apply_paths([(twice, "src/b.rs"), (PathRef("docs/a.md", 1, 4, "a.rs", "a.rs"), "b.rs")], {})
        failures.append("two edits of one place are written")
    except SystemExit:
        pass
    failures += self_test_files()
    for f in failures:
        print(f"FAIL {f}")
    print(f"check_refs self-test: {len(failures)} failures")
    return 1 if failures else 0


def self_test_files() -> list[str]:
    """``main`` on a made-up tree on the disk, with a made-up answer of git."""
    global ROOT, git_files, git_knew, PATH_EXCEPTIONS
    kept = ROOT, git_files, git_knew, PATH_EXCEPTIONS
    failures = []
    doc = ("# A\n[a](#a)\fform feed\u2028\r\n[l](../src/a.rs) [s](b/longer.rs) [t](b/s.rs) end\r\n"
           "[old.md#b](old.md#b) src/a.rs\r\n"
           "src/a.rs, `a.rs`, scripts\\a.ps1 and src/a.rs\r\nthe end")
    want = doc
    for old, new in (("(old.md", "(n/new.md"), ("b/longer.rs", "c.rs"), ("b/s.rs", "b/much_longer.rs"),
                     ("src/a.rs", "src/n/b.rs"), ("`a.rs`", "`b.rs`"),
                     ("scripts\\a.ps1", "scripts\\n\\a.ps1")):
        want = want.replace(old, new)
    with tempfile.TemporaryDirectory() as tmp:
        def put(rel: str, text: str) -> str:
            path = os.path.join(tmp, rel)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8", newline="") as fh:
                fh.write(text)
            return path

        def run(*args: str) -> tuple[int, str]:
            out = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                return main(list(args)), out.getvalue()

        try:
            ROOT, PATH_EXCEPTIONS = tmp, {}
            before = ["docs/a.md", "R.md", "docs/old.md", "src/a.rs", "scripts/a.ps1", "docs/b/longer.rs",
                      "docs/b/s.rs"]
            after = ["docs/a.md", "R.md", "docs/n/new.md", "src/n/b.rs", "scripts/n/a.ps1", "docs/c.rs",
                     "docs/b/much_longer.rs"]
            for f in {*before, *after} - {"docs/a.md"}:
                put(f, "# B\n")
            # A pointer beside a link with the same text, and the old name as a link's label.
            root_page = put("R.md", "[`docs/old.md`](docs/old.md#b) docs/old.md#b")
            page = put("docs/a.md", doc)
            moves = put("map.json", json.dumps(
                [{"from": a, "to": b} for a, b in zip(before[2:], after[2:])]))
            git_files = lambda: before  # noqa: E731
            if run("--apply", moves)[0] != 1:
                failures.append("--apply runs before the move")
            if run("--check")[0] != 0:
                failures.append(f"--check fails on a good tree: {run('--check')}")
            git_files = lambda: after  # noqa: E731
            if run("--check")[0] != 1:
                failures.append("--check passes with stale paths")
            git_knew = lambda path: [path] if path in before else []  # noqa: E731
            for why, *bad in (("twice", ("src/a.rs", "src/n/b.rs"), ("src/a.rs", "docs/c.rs")),
                              ("not both", ("src/a.rs", "src/n")), ("not both", ("src", "src/n/b.rs")),
                              ("twice", ("docs/old.md", "docs/n/new.md"), ("docs/old.md", "docs/a.md")),
                              ("shows no", ("src/aa.rs", "src/n/b.rs"))):
                code, out = run("--apply", put("bad.json", json.dumps(
                    [{"from": a, "to": b} for a, b in bad])))
                if code != 1 or why not in out:
                    failures.append(f"a map with {bad}: {code} {out}")
            # A page that cannot be rewritten stops everything, whichever kind of path it holds.
            git_files = lambda: [*after, "docs/bad.md"]  # noqa: E731
            for text in (b"[b](old.md#b) \xff", b"src/a.rs \xff"):
                with open(os.path.join(tmp, "docs", "bad.md"), "wb") as fh:
                    fh.write(text)
                try:
                    run("--apply", moves)
                    failures.append("a page that is not UTF-8 is rewritten")
                except SystemExit:
                    pass
                with open(page, encoding="utf-8", newline="") as fh:
                    if fh.read() != doc:
                        failures.append("half written when --apply stops")
            git_files = lambda: after  # noqa: E731
            out = run("--apply", moves)[1]
            with open(page, encoding="utf-8", newline="") as fh:
                got = fh.read()
            if got != want:
                failures.append(f"--apply wrote {got!r}")
            with open(root_page, encoding="utf-8") as fh:
                got = fh.read()
            if got != "[`docs/old.md`](docs/n/new.md#b) docs/n/new.md#b" or "R.md:1: old.md" not in out:
                failures.append(f"--apply wrote {got!r} and printed {out}")
            if run("--check")[0] != 0:
                failures.append(f"--check fails after --apply: {run('--check')}")
            os.remove(os.path.join(tmp, "src", "n", "b.rs"))
            code, out = run("--check")
            if code != 1 or "stage the move" not in out:
                failures.append(f"a listed file that is gone: {code} {out}")
        finally:
            ROOT, git_files, git_knew, PATH_EXCEPTIONS = kept
    return failures


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--list-unnamed", action="store_true")
    g.add_argument("--apply", metavar="MAP.json")
    g.add_argument("--json", action="store_true")
    g.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    tracked = git_files()
    gone = [f for f in tracked if not os.path.lexists(os.path.join(ROOT, f))]
    if gone:
        print(
            f"git lists {len(gone)} files that are not on the disk (first: {gone[0]}): "
            "stage the move or the removal first (git add -A)",
            file=sys.stderr,
        )
        return 1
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
        problem = map_problem(entries, tree)
        if problem:
            print(f"{problem}. Nothing was written", file=sys.stderr)
            return 1
        docs = [e for e in entries if e["from"].endswith(".md")]
        moves = [e for e in entries if e not in docs]
        refs = find_refs(files, Tree(tracked + [e["from"] for e in docs]))  # a moved page's too
        texts = {f: read(f) for f in files}
        paths = [p for f in files if f not in SKIP_PATHS_IN for p in find_paths(f, texts[f])]
        moved = what_moved(tree, moves)
        edits = move_paths(paths, tree, moved)
        left = left_over(texts, paths, edits, tree, moved)
        changed: dict[str, list[str]] = {}
        n = apply_paths(edits, changed) + apply(refs, docs, changed)
        texts.update((f, "\n".join(lines[::2])) for f, lines in changed.items())
        left += left_over(texts, [], [], tree, {e["from"]: e["to"] for e in docs if "section" not in e})
        for f, lines in changed.items():
            with open(os.path.join(ROOT, f), "w", encoding="utf-8", newline="") as fh:
                fh.write("".join(lines))
        print(f"rewrote {n} references: read the diff. {len(left)} other lines name what moved:")
        for line in left:
            print(line)
        return 0
    paths = [p for f in files if f not in SKIP_PATHS_IN for p in find_paths(f, read(f))]
    problems = check(refs) + check_paths(paths, tree, PATH_EXCEPTIONS)
    for p in problems:
        print(p)
    if problems:
        print('Correct each name, or see docs/WRITING_DOCS.md "Source paths" for exceptions.')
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
