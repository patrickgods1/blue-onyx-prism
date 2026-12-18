#!/usr/bin/env python3
"""Write a copy of README.md whose relative links and images are absolute and pinned to a tag.

The README ships inside the release archives, the macOS pkg, the MSI, the deb and the rpm. In the
repository its links point into docs/ and assets by relative path; read from an install folder,
those lead nowhere. This script rewrites them to the files at the release's tag on GitHub.

Rules (the tag is the bare version, ``0.3.0``, no ``v``):
  - ``[text](path#a)``            -> ``https://github.com/<repo>/blob/<version>/path#a``
  - ``[text](#a)``                -> ``https://github.com/<repo>/blob/<version>/README.md#a``
  - ``![alt](p)``, ``src="p"``, ``srcset="p 2x, q"``
                                   -> ``https://raw.githubusercontent.com/<repo>/<version>/p``
  - HTML ``href="p"`` is treated like a Markdown link.
  - Absolute targets (``https:``, ``mailto:``, ``//host``) stay as they are, and so does anything
    inside a fenced code block or an inline code span.

Usage (stdlib only; run with ``python3 -I``):
  pin_readme.py <version> <out-file>
  pin_readme.py --version-from-cargo <out-file>   # version of Cargo.toml's [package]
  pin_readme.py --self-test
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

REPO = "patrickgods1/blue-onyx-prism"
ROOT = Path(__file__).resolve().parent.parent.parent
VERSION_RE = re.compile(r"^\d+\.\d+\.\d+(?:[-+.][0-9A-Za-z.-]+)?$")

# `![alt](target "title")` or `[text](target "title")`; the text may hold one level of brackets
# (an image inside a link).
INLINE = re.compile(
    r"(!?)\[((?:[^\[\]]|\[[^\]]*\])*)\]\(\s*(<[^>]*>|[^)\s]+)((?:\s+(?:\"[^\"]*\"|'[^']*'))?)\s*\)"
)
DEFINITION = re.compile(r"^(\s{0,3}\[[^\]]+\]:\s*)(<[^>]*>|\S+)", re.MULTILINE)
HTML_ATTR = re.compile(r"""\b(src|srcset|href)\s*=\s*("[^"]*"|'[^']*')""", re.IGNORECASE)
ABSOLUTE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9+.-]*:|//)")
CODE_SPAN = re.compile(r"(`+)(?:(?!\1).)+?\1", re.DOTALL)
HIDDEN = "\x00"  # brackets a code span's placeholder while links are pinned


def blob(version: str, path: str) -> str:
    return f"https://github.com/{REPO}/blob/{version}/{path}"


def raw(version: str, path: str) -> str:
    return f"https://raw.githubusercontent.com/{REPO}/{version}/{path}"


def pin(target: str, version: str, image: bool) -> str:
    """One link or image target, pinned; an absolute target comes back unchanged."""
    if not target or ABSOLUTE.match(target) or HIDDEN in target:
        return target
    if target.startswith("#"):
        return blob(version, "README.md") + target if not image else target
    path = target
    while path.startswith("./"):
        path = path[2:]
    path = path.lstrip("/")
    return raw(version, path) if image else blob(version, path)


def pin_angle(target: str, version: str, image: bool) -> str:
    if target.startswith("<") and target.endswith(">"):
        return "<" + pin(target[1:-1], version, image) + ">"
    return pin(target, version, image)


def pin_srcset(value: str, version: str) -> str:
    candidates = []
    for candidate in value.split(","):
        parts = candidate.strip().split(None, 1)
        if parts:
            parts[0] = pin(parts[0], version, True)
        candidates.append(" ".join(parts))
    return ", ".join(candidates)


def pin_text(text: str, version: str) -> str:
    """A run of Markdown with no fenced code and no code spans."""

    def inline(m: re.Match) -> str:
        bang, label, target, title = m.groups()
        label = pin_text(label, version)
        return f"{bang}[{label}]({pin_angle(target, version, bool(bang))}{title})"

    def definition(m: re.Match) -> str:
        return m.group(1) + pin_angle(m.group(2), version, False)

    def attribute(m: re.Match) -> str:
        name, quoted = m.group(1), m.group(2)
        quote, value = quoted[0], quoted[1:-1]
        lower = name.lower()
        if lower == "srcset":
            value = pin_srcset(value, version)
        else:
            value = pin(value, version, lower == "src")
        return f"{name}={quote}{value}{quote}"

    text = INLINE.sub(inline, text)
    text = DEFINITION.sub(definition, text)
    return HTML_ATTR.sub(attribute, text)


def pin_markdown(markdown: str, version: str) -> str:
    """Pin every relative link and image of ``markdown`` to ``version``."""
    out: list[str] = []
    prose: list[str] = []
    fence: str | None = None

    def flush() -> None:
        text = "".join(prose)
        prose.clear()
        # Code spans are kept as they are, but a link's text may be one (`[`CLAUDE.md`](CLAUDE.md)`):
        # each span stands in as a placeholder while the links are pinned, then comes back.
        spans: list[str] = []

        def hide(span: re.Match[str]) -> str:
            spans.append(span.group(0))
            return f"{HIDDEN}{len(spans) - 1}{HIDDEN}"

        pinned = pin_text(CODE_SPAN.sub(hide, text), version)
        out.append(re.sub(f"{HIDDEN}(\\d+){HIDDEN}", lambda m: spans[int(m.group(1))], pinned))

    for line in markdown.splitlines(keepends=True):
        marker = re.match(r"^\s{0,3}(`{3,}|~{3,})", line)
        if fence is None and marker:
            flush()
            fence = marker.group(1)
            out.append(line)
        elif fence is not None:
            out.append(line)
            if marker and marker.group(1)[0] == fence[0] and len(marker.group(1)) >= len(fence):
                fence = None
        else:
            prose.append(line)
    flush()
    return "".join(out)


def cargo_version() -> str:
    in_package = False
    for line in (ROOT / "Cargo.toml").read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("["):
            in_package = stripped == "[package]"
        elif in_package:
            m = re.match(r'version\s*=\s*"([^"]+)"', stripped)
            if m:
                return m.group(1)
    raise SystemExit("pin_readme.py: no version in Cargo.toml's [package]")


def self_test() -> None:
    v = "1.2.3"
    b = f"https://github.com/{REPO}/blob/{v}/"
    r = f"https://raw.githubusercontent.com/{REPO}/{v}/"

    def check(source: str, expected: str) -> None:
        got = pin_markdown(source, v)
        assert got == expected, f"{source!r}\n  got      {got!r}\n  expected {expected!r}"

    check("[t](docs/a.md)", f"[t]({b}docs/a.md)")
    check("[t](docs/a.md#sec)", f"[t]({b}docs/a.md#sec)")
    check("[t](./docs/a.md \"Title\")", f"[t]({b}docs/a.md \"Title\")")
    check("[t](#anchor)", f"[t]({b}README.md#anchor)")
    check("[t](https://example.com/x)", "[t](https://example.com/x)")
    check("[t](mailto:a@b.c)", "[t](mailto:a@b.c)")
    check("[t](//cdn.example/x)", "[t](//cdn.example/x)")
    check("![a](docs/images/x.png)", f"![a]({r}docs/images/x.png)")
    check("![a](https://example.com/x.png)", "![a](https://example.com/x.png)")
    check('<img src="docs/images/x.png" width="10">', f'<img src="{r}docs/images/x.png" width="10">')
    check(
        '<img srcset="a.png 1x, docs/b.png 2x" src="a.png">',
        f'<img srcset="{r}a.png 1x, {r}docs/b.png 2x" src="{r}a.png">',
    )
    check('<a href="docs/a.md#x">t</a>', f'<a href="{b}docs/a.md#x">t</a>')
    check("[![a](p.png)](docs/a.md)", f"[![a]({r}p.png)]({b}docs/a.md)")
    check("[x]: docs/a.md", f"[x]: {b}docs/a.md")
    check("a `[t](docs/a.md)` b [u](docs/b.md)", f"a `[t](docs/a.md)` b [u]({b}docs/b.md)")
    check("[`CLAUDE.md`](CLAUDE.md) `x`", f"[`CLAUDE.md`]({b}CLAUDE.md) `x`")
    check("[t](`a.md`)", "[t](`a.md`)")
    check("```md\n[t](docs/a.md)\n```\n[u](x.md)\n", f"```md\n[t](docs/a.md)\n```\n[u]({b}x.md)\n")
    check("line one\r\n[t](a.md)\r\n", f"line one\r\n[t]({b}a.md)\r\n")
    assert VERSION_RE.match("0.3.0") and not VERSION_RE.match("v0.3.0")
    assert re.match(r"\d+\.\d+\.\d+", cargo_version()), cargo_version()
    print("pin_readme.py self-test ok")


def main(argv: list[str]) -> int:
    if argv == ["--self-test"]:
        self_test()
        return 0
    if len(argv) == 2 and argv[0] == "--version-from-cargo":
        version, out = cargo_version(), argv[1]
    elif len(argv) == 2 and not argv[0].startswith("-"):
        version, out = argv
    else:
        print(__doc__, file=sys.stderr)
        return 2
    if not VERSION_RE.match(version):
        print(f"pin_readme.py: '{version}' is not a bare version like 0.3.0 (no 'v')", file=sys.stderr)
        return 2
    with open(ROOT / "README.md", encoding="utf-8", newline="") as f:
        source = f.read()
    pinned = pin_markdown(source, version)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as f:
        f.write(pinned)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
