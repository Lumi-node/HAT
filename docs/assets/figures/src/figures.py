#!/usr/bin/env python3
"""README figures for HAT, built with figkit (copied beside this file).

Run from anywhere:  python3 docs/assets/figures/src/figures.py
Writes <name>-light.svg and <name>-dark.svg into docs/assets/figures/.

The two charts read their numbers from the recorded benchmark output in
benchmarks/results/, so they can be rebuilt from the repository alone.
"""

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from figkit import Fig, hbars, lines  # noqa: E402

OUT = HERE.parent
REPO = HERE.parents[3]
RESULTS = REPO / "benchmarks" / "results" / "benchmark_results_20260110_181653.txt"


# ----------------------------------------------------------------------------- data
def recorded():
    """Recall by k and build times from the recorded run on hierarchical data."""
    text = RESULTS.read_text(encoding="utf-8")
    block = text.split("Recall Comparison (Hierarchical Data):", 1)[1]
    rows = re.findall(r"^\s+(\d+) \|\s+([\d.]+)% \|\s+([\d.]+)% \|", block, flags=re.M)
    ks = [int(k) for k, _, _ in rows]
    hat = [float(h) for _, h, _ in rows]
    hnsw = [float(n) for _, _, n in rows]

    build = text.split("Build Time Comparison:", 1)[1]

    def ms(name):
        value, unit = re.search(rf"{name}:\s+([\d.]+)(ms|s)", build).groups()
        return float(value) * (1000.0 if unit == "s" else 1.0)

    return ks, hat, hnsw, {"Flat": ms("Flat"), "HAT": ms("HAT"), "HNSW": ms("HNSW")}


# -------------------------------------------------------------------------- diagrams
def search() -> Fig:
    """The concept figure: one query going down the tree, with the beam lit."""
    f = Fig(
        800, 386,
        "A tree of four sessions, each holding documents, each holding chunks. A query "
        "embedding is compared with the mean of every session; only the best two sessions "
        "are opened. Their documents are compared and only the best two documents are "
        "opened. Their chunks are compared and the top three are returned. Sessions 1 and 4 "
        "and documents 2A and 3B are scored once and never opened, so their chunks are "
        "never compared.",
    )
    f.box(24, 30, 150, 40, "query embedding", kind="soft", id="q")
    for name, y in (("Sessions", 134), ("Documents", 220), ("Chunks", 301)):
        f.tag(24, y, name)

    f.box(110, 110, 104, 40, "Session 1", id="s1")
    f.box(234, 110, 104, 40, "Session 2", kind="accent", id="s2")
    f.box(534, 110, 104, 40, "Session 3", kind="accent", id="s3")
    f.box(662, 110, 104, 40, "Session 4", id="s4")

    f.box(170, 196, 110, 40, "Document 2A", id="d2a")
    f.box(292, 196, 110, 40, "Document 2B", kind="accent", id="d2b")
    f.box(470, 196, 110, 40, "Document 3A", kind="accent", id="d3a")
    f.box(592, 196, 110, 40, "Document 3B", id="d3b")

    ghost = {i: "ghost" for i in range(5)}
    f.cells(170, 282, 110, 30, 5, ghost)
    f.cells(292, 282, 110, 30, 5, {1: "accent", 3: "accent"})
    f.cells(470, 282, 110, 30, 5, {0: "accent"})
    f.cells(592, 282, 110, 30, 5, ghost)

    f.arrow((174, 50), (286, 108), via=[(286, 50)], accent=True, _ends=("q", "s2"))
    f.arrow((174, 50), (586, 108), via=[(586, 50)], accent=True, _ends=("q", "s3"))
    f.link("s2", "d2a", a_at=0.3)
    f.link("s2", "d2b", a_at=0.7, accent=True)
    f.link("s3", "d3a", a_at=0.3, accent=True)
    f.link("s3", "d3b", a_at=0.7)
    f.arrow((347, 236), (347, 280), accent=True, _ends=("d2b",))
    f.arrow((525, 236), (525, 280), accent=True, _ends=("d3a",))

    # legend for the three kinds of chunk cell
    x = 24
    for role, words in (
        ("accent", "returned (the top 3)"),
        ("plain", "compared with the query"),
        ("ghost", "never compared"),
    ):
        f.cells(x, 330, 16, 12, 1, {0: role})
        f.text(x + 24, 340, words, "note")
        x += 24 + len(words) * 6.3 + 28
    f.text(24, 372, "Every session is scored, but each level opens only the best few: "
           "the beam (2 in this drawing).", "say")
    return f


def build() -> Fig:
    """How the tree comes to exist: the caller's calls mark the boundaries."""
    f = Fig(
        800, 330,
        "Fourteen chunks added in order. The caller calls new_document after the fifth "
        "chunk and new_session after the ninth, so the chunks form three documents, and "
        "the first two documents form session 1 while the third starts session 2. Each "
        "session and document keeps the mean of the embeddings under it.",
    )
    for name, y in (("Sessions", 58), ("Documents", 134), ("Chunks", 209), ("Calls", 262)):
        f.tag(24, y, name)

    groups = [(130, 140, 5), (380, 112, 4), (602, 140, 5)]  # x, width, chunks
    f.box(130, 34, 362, 40, "Session 1", id="s1")
    f.box(602, 34, 140, 40, "Session 2", id="s2")
    for i, (x, w, n) in enumerate(groups):
        f.box(x, 110, w, 40, f"Document {i + 1}", id=f"d{i}")
        f.cells(x, 190, w, 30, n)
        f.arrow((x + w / 2, 150), (x + w / 2, 189), head=False, _ends=(f"d{i}",))
        f.text(x + w / 2, 262, f"add() × {n}", "code", "middle")
    f.arrow((200, 74), (200, 109), head=False, _ends=("s1", "d0"))
    f.arrow((436, 74), (436, 109), head=False, _ends=("s1", "d1"))
    f.arrow((672, 74), (672, 109), head=False, _ends=("s2", "d2"))

    # the boundaries the caller declares
    f.arrow((325, 92), (325, 242), accent=True, dashed=True, head=False)
    f.arrow((547, 26), (547, 242), accent=True, dashed=True, head=False)
    f.text(325, 262, "new_document()", "code", "middle")
    f.text(547, 262, "new_session()", "code", "middle")

    f.text(24, 294, "Each session and document keeps the mean of the embeddings under it.", "note")
    f.text(24, 318, "HAT does not cluster the data: the tree is the one the caller declares.", "say")
    return f


def missed() -> Fig:
    """The failure mode: a chunk unlike its neighbours sits under a mean that ranks low."""
    f = Fig(
        780, 262,
        "A query matches one chunk in document B, but the other nine chunks of document B "
        "are about something else, so the mean of document B ranks below the mean of "
        "document A. Document A is opened and its chunks compared; document B is not "
        "opened, and the matching chunk is never compared.",
    )
    f.box(24, 96, 170, 56, "query", "matches one chunk in B", kind="soft", id="q")
    f.box(240, 38, 220, 56, "Document A", "its mean is closer to the query", id="a")
    f.box(240, 154, 220, 56, "Document B", "its mean is set by nine other chunks", id="b")
    f.link("q", "a", a_at=0.3)
    f.link("q", "b", a_at=0.7, dashed=True)

    f.tag(496, 40, "opened: chunks compared")
    f.cells(496, 51, 260, 30, 10)
    f.tag(496, 156, "not opened: never compared")
    xs = f.cells(496, 167, 260, 30, 10, {i: ("accent" if i == 6 else "ghost") for i in range(10)})
    f.arrow((460, 66), (494, 66), _ends=("a",))
    f.arrow((460, 182), (494, 182), dashed=True, _ends=("b",))
    f.text(xs[6], 215, "the best match", "note", "middle")

    f.text(24, 248, "One chunk unlike its neighbours barely moves their mean, so its "
           "document can rank outside the beam.", "say")
    return f


# ---------------------------------------------------------------------------- charts
def recall() -> Fig:
    ks, hat, hnsw, _ = recorded()
    return lines(
        ks,
        [("HAT", hat, "accent"), ("HNSW", hnsw, "control")],
        "Recall at k on 1,000 synthetic points: HAT found all of the true nearest "
        "neighbours at every k from 1 to 30; the HNSW index found 76 percent at k = 1, "
        f"{hnsw[2]:g} percent at k = 10 and 66 percent at k = 30.",
        title="Recall at k, 1,000 synthetic points",
        subtitle="20 sessions × 5 documents × 10 chunks, 128 dimensions. One run.",
        xlabel="k, the number of results asked for",
        ymax=100,
        yfmt=lambda v: f"{v:.0f}%",
        xfmt=lambda v: f"{v}",
        note="Source: benchmarks/results/benchmark_results_20260110_181653.txt",
        height=330,
    )


def build_time() -> Fig:
    _, _, _, ms = recorded()
    return hbars(
        [
            ("Exact search (flat)", ms["Flat"], "reference"),
            ("HAT", ms["HAT"], "accent"),
            ("HNSW", ms["HNSW"], "control"),
        ],
        f"Time to build each index over the same 1,000 synthetic points: {ms['Flat']:.1f} ms "
        f"for exact flat search, {ms['HAT']:.1f} ms for HAT and {ms['HNSW']:,.0f} ms for HNSW, "
        "in one run of an unoptimized test build.",
        title="Index build time, the same 1,000 points",
        subtitle="Unoptimized test build (cargo test), one run. Lower is better.",
        unit=" ms",
        note="Source: benchmarks/results/benchmark_results_20260110_181653.txt",
    )


FIGURES = {
    "hat-search": search,
    "hat-build": build,
    "hat-missed": missed,
    "recall-at-k": recall,
    "build-time": build_time,
}

if __name__ == "__main__":
    for name, fn in FIGURES.items():
        print(fn().save(OUT / name))
