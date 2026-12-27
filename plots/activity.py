"""Rebuild the FreeInference figure from the published aggregate, in PDF points."""

import csv
from pathlib import Path

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects as pe
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

from doscope.data import ROOT
# Typography, line weights and palette from the NetFlow figure in the manuscript.
INK, TICK, EDGE = "#222F3D", "#374654", "#84919D"
BLUE, MID, RUST = "#164B82", "#8EB6D6", "#A33619"
WIDTH, HEIGHT = 252, 163
LEFT, RIGHT, BOTTOM, TOP = 27, 213, 44, 140
TOKENS, PRIOR = 404677, 15


def data():
    with (ROOT / "paper/inputs/activity.csv").open() as f:
        bins = list(csv.DictReader(f))
    x = sorted({int(b["tokens_min"]) for b in bins})
    assert x == sorted([*range(0, 1000001, 10000), TOKENS])
    edges = np.array([*x, 1010000])
    hist = np.full((41, len(x)), -1)
    for row in bins:
        i, j = x.index(int(row["tokens_min"])), int(row["prior_min"])
        assert row["prior_max"] == (str(j) if j < 40 else "")
        assert row["tokens_max"] == (str(edges[i + 1] - 1) if i < len(x) - 1 else "")
        assert hist[j, i] == -1
        hist[j, i] = int(row["requests"])
    assert hist.min() == 0 and hist.sum() == 641579
    k = x.index(TOKENS)
    totals = [
        hist[y, x].sum()
        for y in (slice(PRIOR, None), slice(PRIOR))
        for x in (slice(k), slice(k, None))
    ]
    assert totals == [46567, 2712, 501719, 90581]
    return edges, hist, totals


def draw(out):
    edges, hist, totals = data()
    mpl.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "font.size": 7.4,
            "mathtext.fontset": "stix",
            "text.color": INK,
            "xtick.color": TICK,
            "ytick.color": TICK,
            "axes.edgecolor": EDGE,
            "axes.labelcolor": "black",
            "axes.linewidth": 0.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "freeinference-paper",
        }
    )
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72), facecolor="white")

    def axis(x, y, w, h):
        return fig.add_axes([x / WIDTH, y / HEIGHT, w / WIDTH, h / HEIGHT])

    def label(x, y, s, **options):
        fig.text(x / WIDTH, y / HEIGHT, s, ha="center", va="center", **options)

    def rule(x1, y1, x2, y2, color=EDGE, thick=0.4):
        fig.add_artist(
            Line2D(
                [x1 / WIDTH, x2 / WIDTH],
                [y1 / HEIGHT, y2 / HEIGHT],
                lw=thick,
                color=color,
                solid_capstyle="butt",
                transform=fig.transFigure,
            )
        )

    ax = axis(LEFT, BOTTOM, RIGHT - LEFT, TOP - BOTTOM)
    # Density has one direction. Reserve the warm end of Fig. 1 for the cutoffs.
    cmap = LinearSegmentedColormap.from_list("counts", ["#D9E8F3", MID, "#4B82B2", BLUE, "#0B305A"])
    cmap.set_bad("white")
    z = ax.pcolormesh(
        edges,
        np.arange(42) - 0.5,
        np.ma.masked_equal(hist, 0),
        cmap=cmap,
        norm=LogNorm(1, hist.max()),
        edgecolors="face",
        linewidth=0.19,
        antialiased=False,
        snap=False,
    )
    ax.set(xlim=(0, edges[-1]), ylim=(-0.5, 40.5))
    ax.set_xticks(
        [0, 200000, TOKENS, 600000, 800000, 1005000],
        ["0", "200k", "404,677", "600k", "800k", "≥1M"],
    )
    ax.set_yticks(range(0, 41, 5), [str(i) for i in range(0, 40, 5)] + ["≥40"])
    ax.tick_params(pad=1.5, length=2, width=0.5)
    ax.set_ylabel("Prior requests per account (60 s)", labelpad=2.2, fontsize=8)
    ax.set_xlabel("Input tokens per request", labelpad=1.2, fontsize=8)
    for tick in [ax.get_xticklabels()[2], ax.get_yticklabels()[3]]:
        tick.set_color(RUST)
    for line in [ax.axvline(TOKENS), ax.axhline(PRIOR - 0.5)]:
        line.set(
            color=RUST,
            lw=0.84,
            linestyle=(0, (3, 1.65)),
            dash_capstyle="butt",
            path_effects=[pe.Stroke(linewidth=1.45, foreground="white"), pe.Normal()],
        )
    # Keep all four annotations out of the measured field.
    split = LEFT + (RIGHT - LEFT) * TOKENS / edges[-1]
    for i, (title, n) in enumerate(
        zip(["High rate only", "High rate and long input", "Neither", "Long input only"], totals)
    ):
        lo, hi = (split + 1, RIGHT) if i % 2 else (LEFT, split - 1)
        y = TOP + 3 if i < 2 else 19.6
        c = RUST if i == 1 else INK
        rule(lo, y, hi, y, color=RUST if i == 1 else EDGE, thick=0.72 if i == 1 else 0.4)
        center = (lo + hi) / 2
        label(center, y + (15 if i < 2 else -5.9), title, fontsize=7.7, color=c)
        label(
            center,
            y + (5.8 if i < 2 else -15.1),
            f"{n:,}  ({100 * n / hist.sum():.2f}%)",
            fontsize=8.2,
            color=c,
            weight="bold" if i == 1 else "normal",
        )
    cb = fig.colorbar(z, cax=axis(220, 51, 6.1, 75), ticks=[1, 10, 100, 1000, int(hist.max())])
    cb.ax.set_yticklabels(["1", "10", "100", "1,000", f"{hist.max():,}"])
    cb.ax.yaxis.set_minor_locator(NullLocator())
    cb.ax.tick_params(length=2, width=0.45, pad=1.5, labelsize=7.4)
    cb.outline.set_edgecolor(INK)
    cb.outline.set_linewidth(0.5)
    cb.solids.set_rasterized(False)
    cb.solids.set_edgecolor("face")
    cb.solids.set_linewidth(0.25)
    label(233.4, 142, "Requests", fontsize=7.5)
    label(233.4, 134.6, "per bin", fontsize=7.5)
    out.mkdir(exist_ok=True, parents=True)
    fig.savefig(
        out / "empirical-dual-char.pdf",
        dpi=360,
        metadata={
            "Creator": "DoScope | FreeInference (Nixon et al., CC BY 4.0), reaggregated",
            "CreationDate": None,
            "ModDate": None,
        },
    )
    preview_dir = out.parent / "previews"
    preview_dir.mkdir(exist_ok=True, parents=True)
    fig.savefig(preview_dir / "empirical-dual-char.png", dpi=300)
    plt.close(fig)
