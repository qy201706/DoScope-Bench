"""Figure 1. Four matched timing panels and shared scale."""

import matplotlib
import numpy as np

from experiments.aggregate import ROOT

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colorbar import ColorbarBase
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle
from matplotlib.transforms import Bbox

CASES = [
    ("pressure", "D1", "a-pressure-d1"),
    ("pressure", "D2", "b-pressure-d2"),
    ("cost", "D1", "c-cost-d1"),
    ("cost", "D2", "d-cost-d2"),
]
COLORS = ["#164B82", "#8EB6D6", "#FCF8F0", "#DE9A71", "#A33619"]


PANEL_WIDTH = 1.59
MATRIX_SIDE = 1.36
MATRIX_LEFT = 0.181
STRIP_HEIGHT = 0.09
STRIP_GAP = 0.036
TOP_PADDING = 0.016
PANEL_SCALE = 0.835
TICK_FONT = 7.4


def export(fig, width, path):
    fig.canvas.draw()
    extent = fig.get_tightbbox(fig.canvas.get_renderer())
    if extent.x0 < 0 or extent.x1 > width:
        raise ValueError(f"Graphic content extends past the fixed width of {path.name}")
    bbox = Bbox.from_extents(0, extent.y0 - 0.017, width, extent.y1 + TOP_PADDING)
    fig.savefig(path, bbox_inches=bbox, metadata={"CreationDate": None}, facecolor="white")
    preview_dir = path.parent.parent / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(preview_dir / f"{path.stem}.png", dpi=300, bbox_inches=bbox, facecolor="white")
    plt.close(fig)


def panel(heat, strip, edges, cmap, path, *, x_ticks, y_ticks):
    width = PANEL_WIDTH * PANEL_SCALE
    side = MATRIX_SIDE * PANEL_SCALE
    left = MATRIX_LEFT * PANEL_SCALE
    strip_height = STRIP_HEIGHT * PANEL_SCALE
    gap = STRIP_GAP * PANEL_SCALE
    strip_bottom = 0.137 if x_ticks else 0.02
    matrix_bottom = strip_bottom + strip_height + gap
    height = matrix_bottom + side + TOP_PADDING

    fig = plt.figure(figsize=(width, height))
    axis = fig.add_axes([left / width, matrix_bottom / height, side / width, side / height])
    band = fig.add_axes(
        [left / width, strip_bottom / height, side / width, strip_height / height], sharex=axis
    )
    colors = dict(cmap=cmap, vmin=-1, vmax=1, antialiased=False)
    axis.pcolormesh(edges, edges, heat, **colors)
    band.pcolormesh(edges, [0, 1], strip[None, :], **colors)
    for i, (start, end) in enumerate(zip(edges, edges[1:])):
        if np.isfinite(heat[i, i]):
            axis.add_patch(
                Rectangle(
                    (start, start),
                    end - start,
                    end - start,
                    fill=False,
                    edgecolor="#293C4D",
                    linewidth=0.31,
                )
            )

    interval = edges[0], edges[-1]
    ticks = np.arange(np.ceil(interval[0]), np.floor(interval[1]) + 1)
    axis.set(xlim=interval, ylim=interval, yticks=ticks)
    band.set(yticks=[], xticks=ticks)
    axis.tick_params(axis="x", bottom=False, labelbottom=False)
    axis.tick_params(axis="y", left=y_ticks, labelleft=y_ticks)
    band.tick_params(axis="x", bottom=x_ticks, labelbottom=x_ticks)
    for child in (axis, band):
        child.tick_params(length=2, width=0.5, pad=1.5, labelsize=TICK_FONT)
        for spine in child.spines.values():
            spine.set_linewidth(0.5)
            spine.set_color("#84919D")
    export(fig, width, path)


def scale(cmap, path, export):
    width, height = 0.54, 2.19
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0.09, 0.04, 0.18, 0.86])
    bar = ColorbarBase(
        ax, cmap=cmap, norm=Normalize(-1, 1), orientation="vertical", ticks=[-1, -0.5, 0, 0.5, 1]
    )
    bar.ax.tick_params(length=2, width=0.45, pad=1.5, labelsize=TICK_FONT)
    bar.outline.set_linewidth(0.5)
    fig.text(0.49, 0.977, "Pearson $r$", ha="center", va="top", fontsize=7.5)
    export(fig, width, path)


def render():
    assets = ROOT / "outputs/figures"
    assets.mkdir(parents=True, exist_ok=True)
    edges = np.arange(22) / 4
    from experiments.timing import profiles

    heat, strip = profiles()
    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "font.size": TICK_FONT,
            "text.color": "#222F3D",
            "xtick.color": "#374654",
            "ytick.color": "#374654",
            "pdf.fonttype": 42,
        }
    )
    cmap = LinearSegmentedColormap.from_list("timing-correlation", COLORS)
    cmap.set_bad("#CAD1D8")
    for label, scenario, name in CASES:
        key = label, scenario
        panel(
            heat[key],
            strip[key],
            edges,
            cmap,
            assets / f"{name}.pdf",
            x_ticks=label == "cost",
            y_ticks=scenario == "D1",
        )
    scale(cmap, assets / "color-scale.pdf", export)
