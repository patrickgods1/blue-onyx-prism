#!/usr/bin/env python3
"""Draw the README's performance charts from docs/images/charts/data.json.

Each chart is written twice, as ``<id>-light.svg`` and ``<id>-dark.svg`` beside the data, for the
README's ``<picture>`` elements (GitHub picks one by the reader's colour scheme). The SVGs are
static: GitHub shows them as images, so the numbers are printed on the marks and every chart's
full table is in the research page its ``source.page`` names.

Rules the data must keep (checked here; docs/WRITING_DOCS.md "Layout rules"):
  - every chart names where its numbers come from: ``source`` with ``page`` (a docs/ path),
    ``device``, ``set``, ``version`` and ``date``; a series may name its own ``device``;
  - a chart compares models or devices on one machine, never machines with each other.

Two kinds of chart:
  - ``bars``: horizontal grouped bars, one group per category, one bar per series;
  - ``scatter``: one point per entry (``x``, ``y``, ``label``), named beside the point.

The colours are the dataviz reference palette's first three categorical slots (validated
all-pairs for colour-vision deficiency in both modes; light-mode orange and aqua sit below 3:1
on white, so values are always printed on the marks). Dark mode uses GitHub's dark background.

Usage (stdlib only; run with ``python3 -I``):
  gen_readme_charts.py           write the SVGs
  gen_readme_charts.py --check   exit 1 when a written SVG differs from what the data gives
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[2]
CHART_DIR = ROOT / "docs" / "images" / "charts"
DATA = CHART_DIR / "data.json"

THEMES = {
    "light": {
        "surface": "#ffffff",
        "border": "#d0d7de",
        "ink": "#191919",
        "ink2": "#666666",
        "grid": "#e7e7e7",
        "axis": "#c2c2c2",
        "series": ["#257de0", "#f47230", "#00b894"],
    },
    "dark": {
        "surface": "#0d1117",
        "border": "#30363d",
        "ink": "#efefef",
        "ink2": "#9c9c9c",
        "grid": "#272c33",
        "axis": "#474747",
        "series": ["#338ced", "#e76624", "#00a888"],
    },
}

FONT = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
WIDTH = 760
PAD = 24
SOURCE_KEYS = ("page", "device", "set", "version", "date")


def fmt(value: float, decimals: int) -> str:
    return f"{value:,.{decimals}f}"


def tick_decimals(step: float) -> int:
    return max(0, -math.floor(math.log10(step) + 1e-9)) if step < 1 else 0


def nice_step(span: float, ticks: int = 5) -> float:
    raw = span / ticks
    mag = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        if raw <= m * mag:
            return m * mag
    return 10 * mag


def text_width(text: str, size: float) -> float:
    """A rough width for layout (the font is the reader's system sans)."""
    return len(text) * size * 0.56


class Svg:
    def __init__(self, height: int, theme: dict, title: str, desc: str):
        self.theme = theme
        self.parts: list[str] = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{height}" '
            f'viewBox="0 0 {WIDTH} {height}" role="img" aria-labelledby="t d" '
            f"font-family=\"{FONT}\">",
            f'<title id="t">{escape(title)}</title>',
            f'<desc id="d">{escape(desc)}</desc>',
            f'<rect x="0.5" y="0.5" width="{WIDTH - 1}" height="{height - 1}" rx="8" '
            f'fill="{theme["surface"]}" stroke="{theme["border"]}"/>',
        ]

    def text(self, x, y, s, size=12, fill="ink", anchor="start", weight=None):
        w = f' font-weight="{weight}"' if weight else ""
        self.parts.append(
            f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{self.theme[fill]}" '
            f'text-anchor="{anchor}"{w}>{escape(s)}</text>'
        )

    def line(self, x1, y1, x2, y2, stroke="grid", width=1):
        self.parts.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{self.theme[stroke]}" stroke-width="{width}"/>'
        )

    def bar(self, x0, y, length, thick, color):
        """A bar from the baseline at x0: square there, 4 px rounded at its data end."""
        r = min(4.0, length / 2, thick / 2)
        x1 = x0 + length
        self.parts.append(
            f'<path d="M{x0:.1f},{y:.1f} H{x1 - r:.1f} Q{x1:.1f},{y:.1f} {x1:.1f},{y + r:.1f} '
            f"V{y + thick - r:.1f} Q{x1:.1f},{y + thick:.1f} {x1 - r:.1f},{y + thick:.1f} "
            f'H{x0:.1f} Z" fill="{color}"/>'
        )

    def dot(self, cx, cy, color):
        self.parts.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5" fill="{color}" '
            f'stroke="{self.theme["surface"]}" stroke-width="2"/>'
        )

    def done(self) -> str:
        return "\n".join(self.parts + ["</svg>"]) + "\n"


def header(svg: Svg, chart: dict) -> float:
    svg.text(PAD, PAD + 14, chart["title"], size=16, weight="600")
    svg.text(PAD, PAD + 34, chart["subtitle"], size=12, fill="ink2")
    return PAD + 50


def footer(svg: Svg, chart: dict, y: float):
    src = chart["source"]
    version = src["version"].split(",")[0]
    svg.text(PAD, y, f"Source: {src['page']} · {version} · {src['date']}", size=11, fill="ink2")


def legend(svg: Svg, series: list[dict], y: float) -> float:
    x = PAD
    for i, s in enumerate(series):
        svg.parts.append(
            f'<rect x="{x:.1f}" y="{y - 9:.1f}" width="12" height="12" rx="3" '
            f'fill="{svg.theme["series"][i]}"/>'
        )
        svg.text(x + 18, y + 1, s["name"], size=12)
        x += 18 + text_width(s["name"], 12) + 22
    return y + 20


def draw_bars(chart: dict, theme: dict) -> str:
    cats, series = chart["categories"], chart["series"]
    thick, gap, group_gap = 14, 2, 16
    group_h = len(series) * thick + (len(series) - 1) * gap
    plot_h = len(cats) * group_h + (len(cats) - 1) * group_gap
    top_extra = 20 if len(series) > 1 else 0
    height = int(PAD + 50 + top_extra + 10 + plot_h + 24 + 28)
    svg = Svg(height, theme, chart["title"], chart["alt"])
    y = header(svg, chart)
    if len(series) > 1:
        y = legend(svg, series, y + 6)
    y += 10
    label_w = max(text_width(c, 12) for c in cats) + 12
    x0 = PAD + label_w
    vmax = max(v for s in series for v in s["values"])
    step = nice_step(vmax)
    top = step * math.ceil(vmax / step)
    plot_w = WIDTH - x0 - PAD - 48
    scale = plot_w / top
    # gridlines and ticks
    ticks = int(round(top / step))
    for t in range(ticks + 1):
        xv = x0 + t * step * scale
        svg.line(xv, y - 4, xv, y + plot_h + 4, "grid")
        svg.text(xv, y + plot_h + 18, fmt(t * step, tick_decimals(step)), size=11, fill="ink2", anchor="middle")
    svg.text(x0 + plot_w + 16, y + plot_h + 18, chart["unit"], size=11, fill="ink2")
    dec = chart.get("decimals", 0)
    for ci, cat in enumerate(cats):
        gy = y + ci * (group_h + group_gap)
        svg.text(x0 - 10, gy + group_h / 2 + 4, cat, size=12, anchor="end")
        for si, s in enumerate(series):
            v = s["values"][ci]
            by = gy + si * (thick + gap)
            svg.bar(x0, by, max(v * scale, 1.0), thick, theme["series"][si])
            svg.text(x0 + v * scale + 6, by + thick - 3, fmt(v, dec), size=11)
    svg.line(x0, y - 4, x0, y + plot_h + 4, "axis")
    footer(svg, chart, height - 12)
    return svg.done()


def draw_scatter(chart: dict, theme: dict) -> str:
    pts = chart["points"]
    plot_h = 260
    height = PAD + 50 + 20 + plot_h + 44 + 28
    svg = Svg(height, theme, chart["title"], chart["alt"])
    y = header(svg, chart) + 20
    x0 = PAD + 44
    plot_w = WIDTH - x0 - PAD - 120
    xs, ys = [p["x"] for p in pts], [p["y"] for p in pts]
    xstep = nice_step(max(xs))
    xtop = xstep * math.ceil(max(xs) * 1.05 / xstep)
    ystep = nice_step(max(ys) - min(ys), 4)
    ylo = ystep * math.floor(min(ys) / ystep - 0.5)
    yhi = ystep * math.ceil(max(ys) / ystep + 0.25)
    ylo = max(ylo, 0.0)

    def px(v):
        return x0 + v / xtop * plot_w

    def py(v):
        return y + plot_h - (v - ylo) / (yhi - ylo) * plot_h

    t = 0.0
    while t <= xtop + 1e-9:
        svg.line(px(t), y, px(t), y + plot_h, "grid")
        svg.text(px(t), y + plot_h + 16, fmt(t, tick_decimals(xstep)), size=11, fill="ink2", anchor="middle")
        t += xstep
    t = ylo
    ydec = chart.get("y_decimals", 2)
    while t <= yhi + 1e-9:
        svg.line(x0, py(t), x0 + plot_w, py(t), "grid")
        svg.text(x0 - 8, py(t) + 4, fmt(t, ydec), size=11, fill="ink2", anchor="end")
        t += ystep
    svg.line(x0, y + plot_h, x0 + plot_w, y + plot_h, "axis")
    svg.line(x0, y, x0, y + plot_h, "axis")
    svg.text(x0 + plot_w, y + plot_h + 34, chart["x_label"], size=11, fill="ink2", anchor="end")
    svg.text(x0 - 8, y - 10, chart["y_label"], size=11, fill="ink2", anchor="start")
    for p in pts:
        cx, cy = px(p["x"]), py(p["y"])
        svg.dot(cx, cy, theme["series"][0])
        dx, dy = p.get("label_dx", 10), p.get("label_dy", 4)
        anchor = "end" if dx < 0 else "start"
        svg.text(cx + dx, cy + dy, p["label"], size=12, anchor=anchor)
    footer(svg, chart, height - 12)
    return svg.done()


def validate(data: dict) -> list[str]:
    errors = []
    for chart in data["charts"]:
        cid = chart.get("id", "?")
        src = chart.get("source", {})
        for key in SOURCE_KEYS:
            if not src.get(key):
                errors.append(f"{cid}: source.{key} is missing")
        page = src.get("page", "")
        if page and not (ROOT / page.split("#")[0]).is_file():
            errors.append(f"{cid}: source.page {page} does not exist")
        if not chart.get("alt"):
            errors.append(f"{cid}: alt is missing")
        if chart["kind"] == "bars":
            for s in chart["series"]:
                if len(s["values"]) != len(chart["categories"]):
                    errors.append(f"{cid}: series {s['name']} has the wrong number of values")
            if len(chart["series"]) > len(THEMES["light"]["series"]):
                errors.append(f"{cid}: more series than validated colours")
        elif chart["kind"] != "scatter":
            errors.append(f"{cid}: unknown kind {chart['kind']}")
    return errors


def render_all(data: dict) -> dict[Path, str]:
    out = {}
    for chart in data["charts"]:
        draw = draw_bars if chart["kind"] == "bars" else draw_scatter
        for mode, theme in THEMES.items():
            out[CHART_DIR / f"{chart['id']}-{mode}.svg"] = draw(chart, theme)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="fail when an SVG is out of date")
    args = parser.parse_args()
    data = json.loads(DATA.read_text(encoding="utf-8"))
    errors = validate(data)
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    stale = []
    for path, svg in render_all(data).items():
        if args.check:
            if not path.is_file() or path.read_text(encoding="utf-8") != svg:
                stale.append(path.relative_to(ROOT).as_posix())
        else:
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                f.write(svg)
    if stale:
        print("out of date (run scripts/docs/gen_readme_charts.py):", *stale, sep="\n  ", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
