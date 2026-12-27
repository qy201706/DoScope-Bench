"""Score histograms and the independent workload transfer grid."""

import json

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

from experiments.aggregate import INPUT, matrices

from . import transfer as style


def scores(counts=None, *, unbinned_rates=None):
    if counts is None:
        counts = json.loads((INPUT / "score-histogram.json").read_text())
    fig, ax = plt.subplots(figsize=(style.SINGLE_COL_IN, 2.03))
    fig.subplots_adjust(left=0.16, bottom=0.22, right=0.97, top=0.78)
    edges = np.arange(-50, 17) / 50
    series = [
        ("Heavy Benign", "Heavy Benign", style.INK, "fpr"),
        ("Attack", "All test attacks", "#AE552B", "fnr"),
    ]
    handles = []
    for category, label, color, metric in series:
        hist = np.array(counts[category])
        requests = hist.sum() // 5
        if unbinned_rates is not None and metric in unbinned_rates:
            rate = float(unbinned_rates[metric])
        else:
            errors = hist[edges[:-1] >= 0].sum() if metric == "fpr" else hist[edges[:-1] < 0].sum()
            rate = errors / hist.sum()
        fractions = hist / hist.sum()
        legend = f"{label} ({requests:,}; {metric.upper()} {rate:.2%})"
        ax.stairs(fractions, edges, fill=True, color=color, alpha=0.12, linewidth=0)
        handles.append(
            ax.stairs(fractions, edges, color=color, linewidth=1.05, baseline=None, label=legend)
        )
    handles.append(
        ax.axvline(0, color=style.INK, linewidth=0.85, linestyle=(0, (3, 2)), label="Threshold")
    )
    ax.set(
        xlim=(-1, 0.28),
        ylim=(0, None),
        xlabel=r"Attack score minus threshold, $s-\gamma$",
        ylabel="Requests in each class (%)",
    )
    ax.set_xticks([-1, -0.75, -0.50, -0.25, 0, 0.25])
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    fig.legend(
        handles=handles,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.985),
        handlelength=1.5,
        columnspacing=1.1,
        handletextpad=0.45,
        labelspacing=0.36,
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=style.GRID, linestyle="--", linewidth=0.45)
    style.save_cropped(fig, "robustness-scores-full")


def transfer(grid=None):
    settings = ("Single", "D1", "D2")
    if grid is None:
        grid = matrices()[0]
    fig = plt.figure(figsize=(style.SINGLE_COL_IN, 2.62))
    ax = fig.add_axes([0.045, 0.096, 0.77, 0.824], projection="3d")
    for i, train in enumerate(settings):
        for j, test in enumerate(settings):
            value = grid[i, j]
            assert 50 <= value <= 100
            ax.bar3d(
                i - 0.28,
                j - 0.28,
                0,
                0.56,
                0.56,
                value,
                color=style.AUROC_COLORS(style.AUROC_NORM(value)),
                shade=False,
                edgecolor="#EDF3F8",
                linewidth=0.55,
            )
    ax.view_init(elev=25, azim=-58)
    ax.set_box_aspect((1.3, 1.29, 1.03), zoom=1.06)
    ax.set(xlim=(-0.45, 2.48), ylim=(-0.45, 2.48), zlim=(0, 101))
    ax.set_xticks(range(3), settings)
    ax.set_yticks(range(3), settings)
    ax.set_zticks([0, 50, 100])
    ax.set_xlabel("Training", labelpad=-3)
    ax.set_ylabel("Test", labelpad=-3)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_tick_params(pad=-1)
        axis.line.set_color(style.EDGE)
        axis.line.set_linewidth(0.55)
        axis.pane.set_facecolor("white")
        axis.pane.set_edgecolor(style.GRID)
        axis._axinfo["grid"].update(color=style.GRID, linewidth=0.45, linestyle="--")
    fig.text(0.43, 0.96, "Binary AUROC (%)", ha="center", va="top")
    fig.colorbar(
        plt.cm.ScalarMappable(norm=style.AUROC_NORM, cmap=style.AUROC_COLORS),
        cax=fig.add_axes([0.873, 0.264, 0.043, 0.552]),
        ticks=range(50, 101, 10),
    )
    style.save_cropped(fig, "generalization-d1d2-matrix")
