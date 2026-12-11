#!/usr/bin/env python3
"""figkit: README figures in one house style, as light and dark SVG.

Diagrams are built from a few primitives (box, group, link, arrow, cells, text) and
charts from data (hbars, grouped, lines). Every figure is linted for text that
overlaps, leaves the canvas, crosses a box edge or sits under an arrow, and is
written twice: ``<stem>-light.svg`` and ``<stem>-dark.svg``.

Standard library only. ``render`` and ``sheet`` shell out to ``rsvg-convert``;
``sheet`` also needs Pillow.

    python3 figkit.py render  OUTDIR  a-light.svg [b-dark.svg ...]
    python3 figkit.py sheet   OUT.png a-light.svg [b-dark.svg ...]
    python3 figkit.py check   README.md
"""

from __future__ import annotations

import html
import math
import re
import subprocess
import sys
from pathlib import Path

SCHEMES = {
    "light": {
        "raised": "#ffffff",
        "surface": "#f2f0ea",
        "border": "#d9d8d4",
        "border2": "#b9b9b8",
        "text": "#171a1f",
        "text2": "#434b57",
        "text3": "#606a78",
        "accent": "#c2410c",
        "accent_ink": "#ffffff",
        "soft": "#fbe9e0",
        "blue": "#2a6fb8",
        "control": "#8a919c",
    },
    "dark": {
        "raised": "#20242b",
        "surface": "#1b1e24",
        "border": "#373b42",
        "border2": "#585c63",
        "text": "#e9eaec",
        "text2": "#b4b9c2",
        "text3": "#8d94a0",
        "accent": "#e8773a",
        "accent_ink": "#14161a",
        "soft": "#3a271d",
        "blue": "#5b9ce6",
        "control": "#7c8491",
    },
}
SANS = "-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"

# class -> (font size, is mono, is bold-ish)
TEXT = {
    "title": (16, False, True),
    "name": (14, False, True),
    "say": (13, False, True),
    "note": (12, False, False),
    "q": (12, False, False),
    "code": (12, True, False),
    "ref": (11.5, True, False),
    "tag": (10, True, False),
    "tick": (11, True, False),
    "value": (12.5, False, True),
    "label": (12.5, False, False),
    "ink": (14, False, True),
    "inksub": (12, False, False),
}

STYLE = """
svg{{font-family:{sans}}}
.t-title{{font-size:16px;font-weight:600;fill:{text}}}
.t-name{{font-size:14px;font-weight:500;fill:{text}}}
.t-say{{font-size:13px;font-weight:500;fill:{text}}}
.t-note{{font-size:12px;fill:{text2}}}
.t-q{{font-size:12px;font-style:italic;fill:{text3}}}
.t-code{{font-family:{mono};font-size:12px;font-weight:500;fill:{text}}}
.t-ref{{font-family:{mono};font-size:11.5px;fill:{text3}}}
.t-tag{{font-family:{mono};font-size:10px;letter-spacing:.08em;fill:{text3}}}
.t-tick{{font-family:{mono};font-size:11px;fill:{text3}}}
.t-value{{font-size:12.5px;font-weight:600;fill:{text}}}
.t-label{{font-size:12.5px;fill:{text2}}}
.t-ink{{font-size:14px;font-weight:500;fill:{accent_ink}}}
.t-inksub{{font-size:12px;fill:{accent_ink}}}
.b-plain{{fill:{raised};stroke:{text2};stroke-width:1.1}}
.b-surface{{fill:{surface};stroke:{border2};stroke-width:1}}
.b-accent{{fill:{accent};stroke:{accent};stroke-width:1.1}}
.b-soft{{fill:{soft};stroke:{accent};stroke-width:1.4}}
.b-ghost{{fill:none;stroke:{border2};stroke-width:1;stroke-dasharray:4 3}}
.b-frame{{fill:none;stroke:{text};stroke-width:1.4}}
.b-group{{fill:{surface};stroke:{border};stroke-width:1}}
.c-plain{{fill:{raised};stroke:{text2};stroke-width:1}}
.c-accent{{fill:{accent};stroke:{accent};stroke-width:1}}
.c-control{{fill:{control};stroke:{control};stroke-width:1}}
.c-soft{{fill:{soft};stroke:{accent};stroke-width:1.4}}
.c-ghost{{fill:none;stroke:{border2};stroke-width:1;stroke-dasharray:3 2}}
.l-arrow{{fill:none;stroke:{text};stroke-width:1.4}}
.l-arrow-accent{{fill:none;stroke:{accent};stroke-width:2}}
.l-dash{{stroke-dasharray:5 4}}
.l-head{{fill:{text}}}.l-head-accent{{fill:{accent}}}
.l-rule{{stroke:{border2};stroke-width:1}}
.l-leader{{fill:none;stroke:{text3};stroke-width:1}}
.l-check{{fill:none;stroke:{accent};stroke-width:2}}
.l-cross{{fill:none;stroke:{text3};stroke-width:2}}
.n-ring{{fill:{raised};stroke:{text};stroke-width:1.2}}
.n-text{{font-family:{mono};font-size:11px;font-weight:500;fill:{text}}}
.m-accent{{fill:{accent}}}.m-blue{{fill:{blue}}}.m-control{{fill:{control}}}
.m-reference{{fill:{raised};stroke:{text};stroke-width:1.6}}
.s-accent{{fill:none;stroke:{accent};stroke-width:2}}
.s-blue{{fill:none;stroke:{blue};stroke-width:2}}
.s-control{{fill:none;stroke:{control};stroke-width:2}}
.s-reference{{fill:none;stroke:{text};stroke-width:2;stroke-dasharray:6 4}}
.d-ring{{stroke:{raised};stroke-width:2;paint-order:stroke}}
.g-axis{{stroke:{border2};stroke-width:1}}.g-grid{{stroke:{border};stroke-width:1}}
"""

ROLES = ("accent", "blue", "control", "reference")

_CH = {
    " ": 0.278, "i": 0.222, "j": 0.222, "l": 0.222, "t": 0.278, "f": 0.278, "r": 0.333,
    "I": 0.278, ".": 0.278, ",": 0.278, ":": 0.278, ";": 0.278, "!": 0.278, "|": 0.26,
    "'": 0.191, "(": 0.333, ")": 0.333, "-": 0.333, "/": 0.278, "c": 0.5, "k": 0.5,
    "s": 0.5, "v": 0.5, "x": 0.5, "y": 0.5, "z": 0.5, "m": 0.833, "w": 0.722,
    "A": 0.667, "B": 0.667, "C": 0.722, "D": 0.722, "E": 0.667, "F": 0.611, "G": 0.778,
    "H": 0.722, "J": 0.5, "K": 0.667, "L": 0.556, "M": 0.833, "N": 0.722, "O": 0.778,
    "P": 0.667, "Q": 0.778, "R": 0.722, "S": 0.667, "T": 0.611, "U": 0.722, "V": 0.667,
    "W": 0.944, "X": 0.667, "Y": 0.667, "Z": 0.611, "%": 0.889, "+": 0.584, "=": 0.584,
    "<": 0.584, ">": 0.584, "→": 1.0, "×": 0.584, "·": 0.278, '"': 0.355, "&": 0.667,
    "@": 1.015, "*": 0.389, "[": 0.278, "]": 0.278, "{": 0.334, "}": 0.334, "~": 0.584,
    "−": 0.584, "—": 1.0, "≈": 0.584, "≤": 0.584, "≥": 0.584,
}


def esc(s: object) -> str:
    return html.escape(str(s), quote=True)


def text_width(s: str, cls: str = "note") -> float:
    """Estimated rendered width in px, with a safety margin for other system fonts."""
    size, mono, bold = TEXT[cls]
    if mono:
        w = len(s) * size * 0.602
        if cls == "tag":
            w += len(s) * size * 0.08
        return w
    w = sum(_CH.get(c, 0.556) for c in s) * size
    return w * (1.05 if bold else 1.0) * 1.05


def wrap(s: str, cls: str, width: float) -> list[str]:
    lines: list[str] = []
    for para in str(s).split("\n"):
        cur = ""
        for word in para.split():
            trial = f"{cur} {word}".strip()
            if cur and text_width(trial, cls) > width:
                lines.append(cur)
                cur = word
            else:
                cur = trial
        lines.append(cur)
    return lines


def _hit(a, b, pad: float = 0.0) -> bool:
    return (
        a[0] < b[2] - pad and a[2] > b[0] + pad and a[1] < b[3] - pad and a[3] > b[1] + pad
    )


def _inside(a, b, tol: float = 1.5) -> bool:
    return (
        a[0] >= b[0] - tol and a[1] >= b[1] - tol and a[2] <= b[2] + tol and a[3] <= b[3] + tol
    )


def _seg_hits(p, q, r) -> bool:
    """Does segment p-q pass through rectangle r (x0, y0, x1, y1)?"""
    x0, y0, x1, y1 = r
    dx, dy = q[0] - p[0], q[1] - p[1]
    t0, t1 = 0.0, 1.0
    for d, lo, hi, o in ((dx, x0, x1, p[0]), (dy, y0, y1, p[1])):
        if abs(d) < 1e-9:
            if o <= lo or o >= hi:
                return False
            continue
        a, b = (lo - o) / d, (hi - o) / d
        if a > b:
            a, b = b, a
        t0, t1 = max(t0, a), min(t1, b)
        if t0 >= t1:
            return False
    return True


class Fig:
    """One figure. Coordinates are px in a ``w`` by ``h`` canvas, origin top left."""

    def __init__(self, w: float, h: float, label: str) -> None:
        if len(label) < 40:
            raise ValueError("label is the alt text: describe the figure in a full sentence")
        self.w, self.h, self.label = w, h, label
        self.p: list[str] = []
        self.texts: list[tuple] = []  # (bbox, string, owner)
        self.boxes: dict[str, tuple] = {}  # id -> (x, y, w, h)
        self.rects: list[tuple] = []  # (bbox, kind, id)
        self.segs: list[tuple] = []  # (p, q, owner, endpoints)
        self._n = 0

    # ------------------------------------------------------------------ text
    def text(self, x, y, s, cls="note", anchor="start", width=None, lh=None, owner=None):
        """Draw text with its baseline at ``y``. With ``width`` it wraps.

        Returns the baseline of the last line, so the next block can follow it.
        """
        size = TEXT[cls][0]
        lh = lh or round(size * 1.38, 1)
        lines = wrap(s, cls, width) if width else str(s).split("\n")
        for i, line in enumerate(lines):
            yy = y + i * lh
            tw = text_width(line, cls)
            x0 = x if anchor == "start" else x - tw / 2 if anchor == "middle" else x - tw
            self.texts.append(((x0, yy - size * 0.8, x0 + tw, yy + size * 0.24), line, owner))
            a = f' text-anchor="{anchor}"' if anchor != "start" else ""
            self.p.append(f'<text class="t-{cls}" x="{x:.1f}" y="{yy:.1f}"{a}>{esc(line)}</text>')
        return y + (len(lines) - 1) * lh

    def tag(self, x, y, s, anchor="start"):
        """A small upper-case mono label for a region or a column."""
        return self.text(x, y, str(s).upper(), "tag", anchor)

    # ----------------------------------------------------------------- boxes
    def box(self, x, y, w, h, title=None, sub=None, kind="plain", id=None, mono=False):
        """A rounded box with a centred title and an optional smaller second line.

        kind: plain, surface, accent (filled, for the one thing the figure is about),
        soft (tinted, accent outline), ghost (dashed, absent or optional), frame.
        Raises if the text does not fit: widen the box or shorten the text.
        """
        self._n += 1
        id = id or f"_b{self._n}"
        self.boxes[id] = (x, y, w, h)
        self.rects.append(((x, y, x + w, y + h), "box", id))
        self.p.append(
            f'<rect class="b-{kind}" x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" '
            f'height="{h:.1f}" rx="6"/>'
        )
        tcls = "code" if mono else ("ink" if kind == "accent" else "name")
        scls = "inksub" if kind == "accent" else "note"
        tl = wrap(title, tcls, w - 16) if title else []
        sl = wrap(sub, scls, w - 16) if sub else []
        for line, c in [(ln, tcls) for ln in tl] + [(ln, scls) for ln in sl]:
            if text_width(line, c) > w - 8:
                raise ValueError(f"box {id!r}: {line!r} is wider than the box ({w:g}px)")
        tlh, slh = 18, 16
        total = len(tl) * tlh + len(sl) * slh + (3 if tl and sl else 0)
        if total > h - 8:
            raise ValueError(f"box {id!r}: text needs {total + 8:g}px of height, box has {h:g}")
        yy = y + (h - total) / 2
        for line in tl:
            yy += tlh
            self.text(x + w / 2, yy - 4.5, line, tcls, "middle", owner=id)
        if tl and sl:
            yy += 3
        for line in sl:
            yy += slh
            self.text(x + w / 2, yy - 4.5, line, scls, "middle", owner=id)
        return id

    def group(self, x, y, w, h, label=None, id=None):
        """A quiet plate that holds related boxes; ``label`` sits at its top left."""
        self._n += 1
        id = id or f"_g{self._n}"
        self.boxes[id] = (x, y, w, h)
        self.rects.append(((x, y, x + w, y + h), "group", id))
        self.p.append(
            f'<rect class="b-group" x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" '
            f'height="{h:.1f}" rx="8"/>'
        )
        if label:
            self.tag(x + 12, y + 19, label)
        return id

    def cells(self, x, y, w, h, n, on=None, gap=4):
        """A row of ``n`` equal cells (tokens, chunks, slots). ``on`` maps index -> kind
        (accent, control, soft, ghost). Returns the x centre of every cell."""
        on = on or {}
        cw = (w - (n - 1) * gap) / n
        xs = []
        for i in range(n):
            cx = x + i * (cw + gap)
            self.p.append(
                f'<rect class="c-{on.get(i, "plain")}" x="{cx:.1f}" y="{y:.1f}" '
                f'width="{cw:.1f}" height="{h:.1f}" rx="2"/>'
            )
            xs.append(cx + cw / 2)
        self.rects.append(((x, y, x + w, y + h), "cells", None))
        return xs

    # ---------------------------------------------------------------- arrows
    def arrow(self, p1, p2, label=None, via=None, dashed=False, accent=False, head=True,
              label_at=None, _ends=()):
        """An arrow from ``p1`` to ``p2`` through optional ``via`` points.

        ``label`` goes beside the longest segment (above a horizontal one, to the
        right of a vertical one); ``label_at=(x, y, anchor)`` places it by hand.
        """
        pts = [p1, *(via or []), p2]
        self._n += 1
        owner = f"_a{self._n}"
        cls = "l-arrow-accent" if accent else "l-arrow"
        hcls = "l-head-accent" if accent else "l-head"
        end = pts[-1]
        if head:
            a = math.atan2(pts[-1][1] - pts[-2][1], pts[-1][0] - pts[-2][0])
            hl = 8.5
            bx, by = end[0] - hl * math.cos(a), end[1] - hl * math.sin(a)
            nx, ny = -math.sin(a) * 4.6, math.cos(a) * 4.6
            self.p.append(
                f'<path class="{hcls}" d="M{end[0]:.1f},{end[1]:.1f} L{bx + nx:.1f},{by + ny:.1f} '
                f'L{bx - nx:.1f},{by - ny:.1f} Z"/>'
            )
            pts = [*pts[:-1], (bx, by)]
        d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        self.p.append(f'<path class="{cls}{" l-dash" if dashed else ""}" d="{d}"/>')
        for a_, b_ in zip(pts, pts[1:]):
            self.segs.append((a_, b_, owner, tuple(_ends)))
        if label:
            if label_at:
                self.text(label_at[0], label_at[1], label, "note",
                          label_at[2] if len(label_at) > 2 else "start", owner=owner)
            else:
                a_, b_ = max(zip(pts, pts[1:]), key=lambda s: math.dist(s[0], s[1]))
                mx, my = (a_[0] + b_[0]) / 2, (a_[1] + b_[1]) / 2
                if abs(a_[1] - b_[1]) <= abs(a_[0] - b_[0]):
                    self.text(mx, my - 7, label, "note", "middle", owner=owner)
                else:
                    self.text(mx + 9, my + 4, label, "note", "start", owner=owner)
        return owner

    def link(self, a, b, label=None, a_side=None, b_side=None, a_at=0.5, b_at=0.5, **kw):
        """An arrow between two boxes by id, routed with right angles.

        Sides are chosen from the boxes' positions; override with ``a_side`` /
        ``b_side`` ('l', 'r', 't', 'b'). ``a_at`` / ``b_at`` (0..1) move the end
        along its side so several arrows can share one side without overlapping.
        """
        ax, ay, aw, ah = self.boxes[a]
        bx, by, bw, bh = self.boxes[b]
        if not a_side or not b_side:
            if bx >= ax + aw:
                sa, sb = "r", "l"
            elif bx + bw <= ax:
                sa, sb = "l", "r"
            elif by >= ay + ah:
                sa, sb = "b", "t"
            else:
                sa, sb = "t", "b"
            a_side, b_side = a_side or sa, b_side or sb

        def pt(x, y, w, h, side, at):
            return {
                "l": (x, y + h * at), "r": (x + w, y + h * at),
                "t": (x + w * at, y), "b": (x + w * at, y + h),
            }[side]

        p1, p2 = pt(ax, ay, aw, ah, a_side, a_at), pt(bx, by, bw, bh, b_side, b_at)
        via = []
        horiz_a, horiz_b = a_side in "lr", b_side in "lr"
        if horiz_a and horiz_b and abs(p1[1] - p2[1]) > 0.5:
            mx = (p1[0] + p2[0]) / 2
            via = [(mx, p1[1]), (mx, p2[1])]
        elif not horiz_a and not horiz_b and abs(p1[0] - p2[0]) > 0.5:
            my = (p1[1] + p2[1]) / 2
            via = [(p1[0], my), (p2[0], my)]
        elif horiz_a and not horiz_b:
            via = [(p2[0], p1[1])]
        elif not horiz_a and horiz_b:
            via = [(p1[0], p2[1])]
        return self.arrow(p1, p2, label, via=via, _ends=(a, b), **kw)

    # ----------------------------------------------------------------- marks
    def rule(self, x1, y1, x2, y2):
        self.p.append(f'<line class="l-rule" x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}"/>')

    def leader(self, pts):
        d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        self.p.append(f'<path class="l-leader" d="{d}"/>')

    def number(self, n, x, y):
        """A numbered step marker, centred on (x, y)."""
        self.p.append(f'<circle class="n-ring" cx="{x:.1f}" cy="{y:.1f}" r="10.5"/>')
        self.p.append(f'<text class="n-text" x="{x:.1f}" y="{y + 3.8:.1f}" text-anchor="middle">{n}</text>')
        self.rects.append(((x - 11, y - 11, x + 11, y + 11), "mark", None))

    def check(self, x, y):
        self.p.append(
            f'<path class="l-check" d="M{x:.1f},{y:.1f} l4,4.5 l8,-10" '
            'stroke-linecap="round" stroke-linejoin="round"/>'
        )

    def cross(self, x, y):
        self.p.append(
            f'<path class="l-cross" d="M{x:.1f},{y - 5:.1f} l10,10 M{x + 10:.1f},{y - 5:.1f} l-10,10" '
            'stroke-linecap="round"/>'
        )

    def dot(self, x, y, role="accent", r=5):
        self.p.append(f'<circle class="m-{role} d-ring" cx="{x:.1f}" cy="{y:.1f}" r="{r:g}"/>')

    def raw(self, svg: str) -> None:
        """Anything else, using the classes in STYLE so it follows both schemes.
        Never write a colour value here."""
        if re.search(r"#[0-9a-fA-F]{3,8}\b|rgb\(|fill=\"(?!none)|stroke=\"(?!none)", svg):
            raise ValueError("raw(): use the style classes, not colour values")
        self.p.append(svg)

    # ------------------------------------------------------------------ lint
    def lint(self) -> list[str]:
        out = []
        for i, (b, s, o) in enumerate(self.texts):
            if b[0] < 4 or b[1] < 2 or b[2] > self.w - 4 or b[3] > self.h - 2:
                out.append(f"text leaves the canvas: {s!r}")
            for b2, s2, _ in self.texts[i + 1:]:
                if _hit(b, b2, 1.0):
                    out.append(f"text overlaps text: {s!r} / {s2!r}")
            for r, kind, rid in self.rects:
                if _hit(b, r) and not _inside(b, r):
                    out.append(f"text crosses the edge of a {kind}: {s!r}")
                elif kind in ("box", "cells", "mark") and _hit(b, r) and rid != o:
                    out.append(f"text sits on a {kind} it does not belong to: {s!r}")
            for p, q, so, _ in self.segs:
                if so != o and _seg_hits(p, q, (b[0] - 1, b[1] - 1, b[2] + 1, b[3] + 1)):
                    out.append(f"an arrow runs through text: {s!r}")
        for p, q, _, ends in self.segs:
            for r, kind, rid in self.rects:
                if kind == "box" and rid not in ends:
                    if _seg_hits(p, q, (r[0] + 2, r[1] + 2, r[2] - 2, r[3] - 2)):
                        out.append(f"an arrow runs through box {rid!r}")
        rs = [(r, rid) for r, kind, rid in self.rects if kind == "box"]
        for i, (r, rid) in enumerate(rs):
            if r[0] < 0 or r[1] < 0 or r[2] > self.w or r[3] > self.h:
                out.append(f"box {rid!r} leaves the canvas")
            for r2, rid2 in rs[i + 1:]:
                if _hit(r, r2, 1.0):
                    out.append(f"boxes overlap: {rid!r} / {rid2!r}")
        return sorted(set(out))

    # ------------------------------------------------------------------ save
    def svg(self, scheme: str) -> str:
        c = SCHEMES[scheme]
        style = STYLE.format(sans=SANS, mono=MONO, **c).replace("\n", "")
        pad = 16
        return (
            f'<svg viewBox="{-pad} {-pad} {self.w + 2 * pad:g} {self.h + 2 * pad:g}" '
            f'width="{self.w + 2 * pad:g}" role="img" aria-label="{esc(self.label)}" '
            f'xmlns="http://www.w3.org/2000/svg"><style>{style}</style>'
            f'<rect x="{-pad}" y="{-pad}" width="{self.w + 2 * pad:g}" '
            f'height="{self.h + 2 * pad:g}" rx="6" fill="{c["raised"]}" stroke="{c["border"]}"/>'
            + "".join(self.p)
            + "</svg>\n"
        )

    def save(self, stem, allow_lint: bool = False) -> str:
        """Write ``<stem>-light.svg`` and ``<stem>-dark.svg``. Returns the README markup.

        Refuses to write a figure with lint problems unless ``allow_lint`` is set;
        set it only after looking at the render and finding the report wrong.
        """
        problems = self.lint()
        for msg in problems:
            print(f"  lint: {msg}", file=sys.stderr)
        if problems and not allow_lint:
            raise SystemExit(f"{stem}: {len(problems)} lint problem(s); fix the layout")
        stem = Path(stem)
        stem.parent.mkdir(parents=True, exist_ok=True)
        for scheme in SCHEMES:
            Path(f"{stem}-{scheme}.svg").write_text(self.svg(scheme), encoding="utf-8")
        print(f"wrote {stem}-light.svg, {stem}-dark.svg")
        return picture(stem.as_posix(), self.label, int(min(self.w + 32, 820)))


def picture(stem: str, alt: str, width: int = 760) -> str:
    """README markup that shows the dark file to readers on a dark theme."""
    return (
        '<p align="center">\n  <picture>\n'
        f'    <source media="(prefers-color-scheme: dark)" srcset="{stem}-dark.svg">\n'
        f'    <img src="{stem}-light.svg" alt="{esc(alt)}" width="{width}">\n'
        "  </picture>\n</p>"
    )


# --------------------------------------------------------------------------- charts
def _fmt(v: float, unit: str = "") -> str:
    if abs(v) >= 100 or float(v).is_integer():
        s = f"{v:,.0f}"
    elif abs(v) >= 10:
        s = f"{v:,.1f}"
    else:
        s = f"{v:,.2f}".rstrip("0").rstrip(".")
    return f"{s}{unit}"


def _ticks(vmax: float, n: int = 4) -> list[float]:
    if vmax <= 0:
        return [0.0, 1.0]
    raw = vmax / n
    mag = 10 ** math.floor(math.log10(raw))
    step = next(s * mag for s in (1, 2, 2.5, 5, 10) if s * mag >= raw)
    ticks = [0.0]
    while ticks[-1] < vmax - 1e-9:
        ticks.append(round(ticks[-1] + step, 10))
    return ticks


def _bar(x0, x, y, h, role, r=4) -> str:
    w = max(x - x0, 0.8)
    r = min(r, w, h / 2)
    return (
        f'<path class="m-{role}" d="M{x0:.1f},{y:.1f} h{w - r:.1f} a{r:g},{r:g} 0 0 1 {r:g},{r:g} '
        f'v{h - 2 * r:.1f} a{r:g},{r:g} 0 0 1 -{r:g},{r:g} h-{w - r:.1f} Z"/>'
    )


def _legend(f: Fig, x, y, series) -> None:
    for name, role in series:
        f.p.append(f'<rect class="m-{role}" x="{x:.1f}" y="{y - 9:.1f}" width="10" height="10" rx="2"/>')
        f.text(x + 16, y, name, "label")
        x += 16 + text_width(name, "label") + 22


def hbars(rows, label, title=None, subtitle=None, unit="", fmt=None, width=720,
          xmax=None, axis=True, note=None):
    """Horizontal bars, one per row, value printed at the tip.

    rows: (name, value, role) or (name, value, role, small_note). role is one of
    accent (the subject), blue (a second subject), control (the baseline or the
    thing compared against), reference (an exact or ideal reference, drawn hollow).
    """
    fmt = fmt or (lambda v: _fmt(v, unit))
    lw = max(text_width(r[0], "label") for r in rows) + 14
    lw = max(lw, max((text_width(r[3], "q") + 14 for r in rows if len(r) > 3), default=0))
    vw = max(text_width(fmt(r[1]), "value") for r in rows) + 12
    top = 22 + (26 if title else 0) + (20 if subtitle else 0)
    step = 46 if any(len(r) > 3 for r in rows) else 36
    plot_x, plot_w = 24 + lw, width - 24 - lw - vw - 24
    hgt = top + len(rows) * step + (30 if axis else 8) + (26 if note else 0)
    f = Fig(width, hgt, label)
    y = 26
    if title:
        f.text(24, y, title, "title")
        y += 22
    if subtitle:
        f.text(24, y, subtitle, "note")
    vmax = xmax or max(r[1] for r in rows)
    ticks = _ticks(vmax) if axis else [0, vmax]
    top_v = ticks[-1]
    y0 = top
    if axis:
        for t in ticks:
            tx = plot_x + plot_w * t / top_v
            f.p.append(
                f'<line class="g-grid" x1="{tx:.1f}" y1="{y0 - 4:.1f}" x2="{tx:.1f}" '
                f'y2="{y0 + len(rows) * step:.1f}"/>'
            )
            f.text(tx, y0 + len(rows) * step + 17, fmt(t), "tick", "middle")
    for i, r in enumerate(rows):
        name, v, role = r[0], r[1], r[2]
        cy = y0 + i * step + step / 2
        x = plot_x + plot_w * v / top_v
        f.text(plot_x - 12, cy + (0 if len(r) > 3 else 4.5), name, "label", "end")
        if len(r) > 3:
            f.text(plot_x - 12, cy + 15, r[3], "q", "end")
        f.p.append(_bar(plot_x, x, cy - 9, 18, role))
        f.text(x + 8, cy + 4.5, fmt(v), "value")
    f.p.append(
        f'<line class="g-axis" x1="{plot_x:.1f}" y1="{y0 - 4:.1f}" x2="{plot_x:.1f}" '
        f'y2="{y0 + len(rows) * step:.1f}"/>'
    )
    if note:
        f.text(24, hgt - 12, note, "q")
    return f


def grouped(groups, series, values, label, title=None, subtitle=None, unit="", fmt=None,
            width=720, note=None):
    """Clustered horizontal bars: for each group, one bar per series, with a legend.

    groups: names. series: (name, role) pairs, at most three. values[g][s].
    """
    if len(series) > 3:
        raise ValueError("at most three series; use small multiples beyond that")
    fmt = fmt or (lambda v: _fmt(v, unit))
    lw = max(text_width(g, "label") for g in groups) + 14
    flat = [v for row in values for v in row]
    vw = max(text_width(fmt(v), "value") for v in flat) + 12
    top = 22 + (26 if title else 0) + (20 if subtitle else 0) + 28
    bh, gap = 16, 2
    gh = len(series) * (bh + gap) + 18
    plot_x, plot_w = 24 + lw, width - 24 - lw - vw - 24
    hgt = top + len(groups) * gh + 30 + (26 if note else 0)
    f = Fig(width, hgt, label)
    y = 26
    if title:
        f.text(24, y, title, "title")
        y += 22
    if subtitle:
        f.text(24, y, subtitle, "note")
        y += 20
    _legend(f, 24, y + 4, series)
    ticks = _ticks(max(flat))
    top_v = ticks[-1]
    for t in ticks:
        tx = plot_x + plot_w * t / top_v
        f.p.append(
            f'<line class="g-grid" x1="{tx:.1f}" y1="{top - 4:.1f}" x2="{tx:.1f}" '
            f'y2="{top + len(groups) * gh - 10:.1f}"/>'
        )
        f.text(tx, top + len(groups) * gh + 7, fmt(t), "tick", "middle")
    for gi, g in enumerate(groups):
        gy = top + gi * gh
        f.text(plot_x - 12, gy + (len(series) * (bh + gap)) / 2 + 4, g, "label", "end")
        for si, (_, role) in enumerate(series):
            v = values[gi][si]
            by = gy + si * (bh + gap)
            x = plot_x + plot_w * v / top_v
            f.p.append(_bar(plot_x, x, by, bh, role))
            f.text(x + 8, by + bh / 2 + 4.3, fmt(v), "value")
    f.p.append(
        f'<line class="g-axis" x1="{plot_x:.1f}" y1="{top - 4:.1f}" x2="{plot_x:.1f}" '
        f'y2="{top + len(groups) * gh - 10:.1f}"/>'
    )
    if note:
        f.text(24, hgt - 12, note, "q")
    return f


def lines(xs, series, label, title=None, subtitle=None, xlabel=None, ylabel=None,
          yfmt=None, xfmt=str, ymin=0.0, ymax=None, xscale="cat", width=720, height=320,
          note=None):
    """Lines over an ordered x axis, each named at its right end.

    xs: x values. series: (name, ys, role), at most four. xscale: 'cat' (evenly
    spaced), 'linear' or 'log'. One y axis only.
    """
    if len(series) > 4:
        raise ValueError("at most four lines; use small multiples beyond that")
    yfmt = yfmt or _fmt
    allv = [v for _, ys, _ in series for v in ys if v is not None]
    ticks = _ticks((ymax or max(allv)) - ymin)
    ticks = [t + ymin for t in ticks]
    y_top = ticks[-1]
    lw = max(text_width(yfmt(t), "tick") for t in ticks) + 12
    rw = max(text_width(n, "label") for n, _, _ in series) + 18
    top = 22 + (26 if title else 0) + (20 if subtitle else 0)
    left = 24 + lw + (16 if ylabel else 0)
    px0, px1 = left, width - 24 - rw
    py0, py1 = top + 8, height - 34 - (18 if xlabel else 0) - (24 if note else 0)
    f = Fig(width, height, label)
    y = 26
    if title:
        f.text(24, y, title, "title")
        y += 22
    if subtitle:
        f.text(24, y, subtitle, "note")

    def sx(i, x):
        if xscale == "cat":
            return px0 + (px1 - px0) * (i / max(len(xs) - 1, 1))
        if xscale == "log":
            lo, hi = math.log10(min(xs)), math.log10(max(xs))
            return px0 + (px1 - px0) * (math.log10(x) - lo) / (hi - lo)
        return px0 + (px1 - px0) * (x - min(xs)) / (max(xs) - min(xs))

    def sy(v):
        return py1 - (py1 - py0) * (v - ymin) / (y_top - ymin)

    for t in ticks:
        f.p.append(f'<line class="g-grid" x1="{px0:.1f}" y1="{sy(t):.1f}" x2="{px1:.1f}" y2="{sy(t):.1f}"/>')
        f.text(px0 - 8, sy(t) + 3.8, yfmt(t), "tick", "end")
    for i, x in enumerate(xs):
        f.text(sx(i, x), py1 + 18, xfmt(x), "tick", "middle")
    if xlabel:
        f.text((px0 + px1) / 2, py1 + 38, xlabel, "note", "middle")
    if ylabel:
        f.tag(24, top - 2, ylabel)
    ends = []
    for name, ys, role in series:
        pts = [(sx(i, x), sy(v)) for i, (x, v) in enumerate(zip(xs, ys)) if v is not None]
        d = "M" + " L".join(f"{a:.1f},{b:.1f}" for a, b in pts)
        f.p.append(f'<path class="s-{role}" d="{d}" stroke-linejoin="round" stroke-linecap="round"/>')
        mrole = "reference" if role == "reference" else role
        for a, b in pts:
            f.p.append(f'<circle class="m-{mrole} d-ring" cx="{a:.1f}" cy="{b:.1f}" r="4"/>')
        ends.append([pts[-1][1], name])
    ends.sort()
    for i in range(1, len(ends)):  # keep end labels at least a line apart
        if ends[i][0] - ends[i - 1][0] < 15:
            ends[i][0] = ends[i - 1][0] + 15
    for ey, name in ends:
        f.text(px1 + 10, ey + 4.2, name, "label")
    if note:
        f.text(24, height - 12, note, "q")
    return f


# ------------------------------------------------------------------------------ cli
def render(outdir: str, files: list[str], width: int = 1100) -> list[str]:
    out = []
    Path(outdir).mkdir(parents=True, exist_ok=True)
    for src in files:
        dst = str(Path(outdir) / (Path(src).stem + ".png"))
        subprocess.run(["rsvg-convert", "-w", str(width), src, "-o", dst], check=True)
        out.append(dst)
        print(dst)
    return out


def sheet(out: str, files: list[str], cols: int = 2, cell_w: int = 760) -> None:
    from PIL import Image, ImageDraw

    tmp = Path(out).with_suffix("")
    pngs = render(str(tmp) + "_cells", files, cell_w)
    ims = [Image.open(p).convert("RGB") for p in pngs]
    rows = [ims[i:i + cols] for i in range(0, len(ims), cols)]
    pad, cap = 14, 18
    w = cols * cell_w + (cols + 1) * pad
    h = sum(max(i.height for i in r) + cap + pad for r in rows) + pad
    canvas = Image.new("RGB", (w, h), (120, 124, 130))
    draw = ImageDraw.Draw(canvas)
    y, k = pad, 0
    for r in rows:
        for j, im in enumerate(r):
            x = pad + j * (cell_w + pad)
            draw.text((x, y), Path(files[k]).as_posix()[-96:], fill=(255, 255, 255))
            canvas.paste(im, (x, y + cap))
            k += 1
        y += max(i.height for i in r) + cap + pad
    canvas.save(out)
    print(out)


HYPE = (
    "production-grade|production-ready|revolutionar|blazing|state-of-the-art|world-class|"
    "game-chang|seamless|cutting-edge|perfect recall|unlimited|next-generation|"
    "enterprise-grade|supercharge|effortless|magic|killer feature|paradigm"
)


def check(readme: str) -> int:
    """Check a README: local links and images resolve, images have alt text and are
    light, no metadata header, no hype words. Exit status 1 on an error."""
    path = Path(readme)
    t = path.read_text(encoding="utf-8", errors="replace")
    errors, warns = [], []
    if t.lstrip().startswith("---"):
        errors.append("starts with a YAML header: GitHub renders it as a table above the title")
    body = re.sub(r"```.*?```", "", t, flags=re.S)
    refs = re.findall(r"!?\[[^\]]*\]\(([^)\s]+)", body)
    refs += re.findall(r'(?:src|srcset|href)=["\']([^"\']+)', body)
    weight = 0
    for ref in sorted(set(refs)):
        own = re.match(r"https://raw\.githubusercontent\.com/[^/]+/[^/]+/[^/]+/(.+)", ref)
        if own:  # an absolute link to a file of this repo (needed when PyPI shows the README)
            ref = own.group(1)
        elif re.match(r"[a-z]+:|#|//", ref):
            continue
        target = (path.parent / ref.split("#")[0].split("?")[0]).resolve()
        if not target.exists():
            errors.append(f"broken local link: {ref}")
        elif target.suffix.lower() in (".svg", ".png", ".jpg", ".jpeg", ".gif", ".webp"):
            weight += target.stat().st_size
            if target.stat().st_size > 400_000:
                errors.append(f"image over 400 KB: {ref} ({target.stat().st_size // 1000} KB)")
    for m in re.finditer(r"<img\b[^>]*>", body):
        if not re.search(r'alt="[^"]{12,}"', m.group(0)) and "shields.io" not in m.group(0):
            errors.append(f"image without descriptive alt text: {m.group(0)[:80]}")
    for m in re.finditer(r"!\[([^\]]*)\]\(([^)\s]+)", body):
        if len(m.group(1)) < 12 and "shields.io" not in m.group(2) and "badge" not in m.group(2):
            errors.append(f"image without descriptive alt text: {m.group(2)}")
    for m in re.finditer(HYPE, body, flags=re.I):
        line = body.count("\n", 0, m.start()) + 1
        warns.append(f"hype word near line {line}: {m.group(0)!r}")
    first = [ln for ln in t.splitlines() if ln.strip()][:40]
    if not any("<picture>" in ln or "<img" in ln or "![" in ln for ln in first):
        warns.append("no figure in the first 40 non-empty lines")
    words = len(re.findall(r"\w+", body))
    print(f"{readme}: {words} words, {weight / 1000:.0f} KB of local images")
    for e in errors:
        print(f"  ERROR {e}")
    for w in warns:
        print(f"  warn  {w}")
    return 1 if errors else 0


if __name__ == "__main__":
    cmd, args = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else ("", [])
    if cmd == "render" and len(args) >= 2:
        render(args[0], args[1:])
    elif cmd == "sheet" and len(args) >= 2:
        sheet(args[0], args[1:])
    elif cmd == "check" and args:
        sys.exit(max(check(a) for a in args))
    else:
        print(__doc__)
        sys.exit(2)
