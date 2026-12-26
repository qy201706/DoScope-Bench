"""Figures 7–9. Layout and smoothing follow the manuscript plotting program."""

from io import BytesIO

import matplotlib as mpl

from experiments.aggregate import ROOT, matrices, read

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter, ScalarFormatter
from matplotlib.transforms import Bbox
from PIL import Image, ImageChops
from scipy.stats import norm

FIG_DIR = ROOT / "outputs/figures"
PREVIEW_DIR = ROOT / "outputs/previews"
SINGLE_COL_IN = 3.50
DPI = 300

INK = "#2B353F"
SLATE = "#4E5C6A"
MUTED = "#6B7784"
EDGE = "#64717D"
FRAME = "#8C98A4"
GRID = "#E5EBF0"
GRID_FINE = "#EDF1F5"
PRESSURE = "#245C8A"
COST = "#B85328"

AUROC_NORM = Normalize(50, 100)
AUROC_COLORS = LinearSegmentedColormap.from_list(
    "auroc",
    [
        (0.0, "#AE552B"),
        (0.4, "#EABB98"),
        (0.5, "#F4F2EE"),
        (0.6, "#C8DCEE"),
        (0.8, "#85ABCC"),
        (1.0, "#275C8B"),
    ],
)


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "font.size": 8.5,
            "axes.titlesize": 8.5,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 8.0,
            "legend.frameon": False,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": EDGE,
            "axes.linewidth": 0.6,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
            "xtick.major.size": 2.6,
            "ytick.major.size": 2.6,
            "xtick.minor.width": 0.4,
            "ytick.minor.width": 0.4,
            "xtick.minor.size": 1.6,
            "ytick.minor.size": 1.6,
            "grid.color": GRID,
            "grid.linewidth": 0.45,
            "grid.linestyle": "--",
            "axes.axisbelow": True,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "doscope-fig789",
            "mathtext.fontset": "stix",
            "savefig.facecolor": "white",
        }
    )


def measure_ink(fig: plt.Figure) -> tuple[tuple[int, int, int, int], tuple[int, int]]:
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=DPI)
    buf.seek(0)
    with Image.open(buf) as im:
        rgb = im.convert("RGB")
        diff = ImageChops.difference(rgb, Image.new("RGB", rgb.size, "white")).convert("L")
        mask = diff.point(lambda v: 255 if v > 12 else 0)
        bbox = mask.getbbox()
        assert bbox is not None, "Empty figure detected"
        return bbox, rgb.size


def save_cropped(
    fig: plt.Figure, stem: str, *, crop_x: bool = False, edge_pad: int = 5
) -> dict[str, float]:
    """Export PDF and preview PNG with reproducible metadata and verified margins."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    bbox, (w, h) = measure_ink(fig)
    sx = fig.get_figwidth() / w
    sy = fig.get_figheight() / h
    if crop_x:
        x0 = max(0.0, (bbox[0] - edge_pad) * sx)
        x1 = min(fig.get_figwidth(), (bbox[2] + edge_pad) * sx)
    else:
        x0, x1 = 0.0, fig.get_figwidth()
    y0 = max(0.0, (h - bbox[3] - edge_pad) * sy)
    y1 = min(fig.get_figheight(), (h - bbox[1] + edge_pad) * sy)
    crop = Bbox.from_extents(x0, y0, x1, y1)

    fig.savefig(
        FIG_DIR / f"{stem}.pdf",
        dpi=DPI,
        bbox_inches=crop,
        pad_inches=0,
        metadata={"CreationDate": None, "ModDate": None},
    )
    fig.savefig(
        PREVIEW_DIR / f"{stem}.png",
        dpi=DPI,
        bbox_inches=crop,
        pad_inches=0,
    )
    plt.close(fig)
    return {
        "width_in": round(crop.width, 4),
        "height_in": round(crop.height, 4),
        "left_pad_px": bbox[0],
        "right_pad_px": w - bbox[2],
        "top_pad_px": bbox[1],
        "bottom_pad_px": h - bbox[3],
    }


def cell_text_color(val: float) -> str:
    r, g, b = to_rgb(AUROC_COLORS(AUROC_NORM(val)))
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in (r, g, b)]
    lum = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    return "white" if lum < 0.22 else INK


# ---------------------------------------------------------------------------
# Figure 7: Four modular t-SNE subfigures + single shared legend strip
# ---------------------------------------------------------------------------
def render_fig7() -> dict[str, dict[str, float]]:
    primary = read("embedding.csv")
    # Shared isotropic (aspect='equal') bounds per representation (Input vs DoScope).
    # Panel aspect ratio (height/width = 0.78) removes empty top/bottom dead bands
    # while strictly preserving 1:1 Euclidean t-SNE coordinates across D1 and D2.
    panel_w, panel_h = 1.58, 1.24
    aspect_yx = (panel_h * 0.96) / (panel_w * 0.96)

    bounds: dict[str, tuple[np.ndarray, float, float]] = {}
    for rep in ("Input", "DoScope"):
        rep_rows = [r for r in primary if r["representation"] == rep]
        assert len(rep_rows) == 660
        xy = np.array([(float(r["x"]), float(r["y"])) for r in rep_rows])
        mid = (xy.max(axis=0) + xy.min(axis=0)) / 2.0
        half_x = float(np.ptp(xy[:, 0])) / 2.0
        half_y = float(np.ptp(xy[:, 1])) / 2.0
        rx = max(half_x, half_y / aspect_yx) * 1.13
        ry = rx * aspect_yx
        bounds[rep] = (mid, rx, ry)

    panel_specs = (
        ("fig7a-tsne-d1-ingress", "Input", "D1", 132),
        ("fig7b-tsne-d1-doscope", "DoScope", "D1", 132),
        ("fig7c-tsne-d2-ingress", "Input", "D2", 528),
        ("fig7d-tsne-d2-doscope", "DoScope", "D2", 528),
    )
    stats: dict[str, dict[str, float]] = {}
    for stem, rep, scen, expected_n in panel_specs:
        sub = [r for r in primary if r["representation"] == rep and r["scenario"] == scen]
        assert len(sub) == expected_n
        mid, rx, ry = bounds[rep]

        fig = plt.figure(figsize=(panel_w, panel_h))
        ax = fig.add_axes([0.02, 0.02, 0.96, 0.96])
        ax.set_facecolor("#FCFDFE")

        # Subtle isotropic reference grid
        for frac in (-0.5, 0.0, 0.5):
            ax.axvline(mid[0] + frac * rx, color=GRID_FINE, lw=0.45, ls=":", zorder=0)
            ax.axhline(mid[1] + frac * ry, color=GRID_FINE, lw=0.45, ls=":", zorder=0)

        # Plot P-DoS, C-DoS, then Benign on top
        for role, color, marker, sz, alpha, ec, lw, z in (
            ("Pressure", PRESSURE, "o", 11.0, 0.74, "white", 0.22, 3.0),
            ("Cost", COST, "^", 13.0, 0.78, "white", 0.22, 3.5),
            ("Benign", INK, "D", 17.5, 0.92, INK, 0.72, 5.0),
        ):
            g = np.array([(float(r["x"]), float(r["y"])) for r in sub if r["role"] == role])
            if role == "Benign":
                ax.scatter(
                    g[:, 0],
                    g[:, 1],
                    s=sz,
                    marker=marker,
                    facecolors="white",
                    edgecolors=ec,
                    linewidths=lw,
                    alpha=alpha,
                    zorder=z,
                )
            else:
                ax.scatter(
                    g[:, 0],
                    g[:, 1],
                    s=sz,
                    marker=marker,
                    facecolors=color,
                    edgecolors=ec,
                    linewidths=lw,
                    alpha=alpha,
                    zorder=z,
                )

        ax.set(xlim=(mid[0] - rx, mid[0] + rx), ylim=(mid[1] - ry, mid[1] + ry))
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(FRAME)
            sp.set_linewidth(0.65)

        stats[stem] = save_cropped(fig, stem, crop_x=True, edge_pad=2)

    # Shared standalone legend strip (matches exact marker geometry & font size)
    fig_leg = plt.figure(figsize=(3.20, 0.32))
    handles = [
        Line2D(
            [],
            [],
            marker="D",
            color="none",
            markerfacecolor="white",
            markeredgecolor=INK,
            markeredgewidth=0.75,
            markersize=4.3,
            label="Benign",
        ),
        Line2D(
            [],
            [],
            marker="o",
            color="none",
            markerfacecolor=PRESSURE,
            markeredgecolor="white",
            markeredgewidth=0.28,
            markersize=4.4,
            label="P-DoS",
        ),
        Line2D(
            [],
            [],
            marker="^",
            color="none",
            markerfacecolor=COST,
            markeredgecolor="white",
            markeredgewidth=0.28,
            markersize=4.8,
            label="C-DoS",
        ),
    ]
    fig_leg.legend(
        handles=handles,
        ncol=3,
        loc="center",
        frameon=False,
        columnspacing=1.55,
        handlelength=0.85,
        handletextpad=0.35,
        fontsize=8.2,
    )
    stats["fig7-tsne-legend"] = save_cropped(fig_leg, "fig7-tsne-legend", crop_x=True, edge_pad=3)
    return stats


# ---------------------------------------------------------------------------
# Figure 8: Symmetrically centered 7x7 cross-attack AUROC matrix
# ---------------------------------------------------------------------------
def _draw_fig8(mat: np.ndarray, names: tuple[str, ...], shift_x: float = 0.0) -> plt.Figure:
    fig_w, fig_h = SINGLE_COL_IN, 3.12
    fig = plt.figure(figsize=(fig_w, fig_h))
    ax_w = 0.612
    ax_h = (ax_w * fig_w) / fig_h
    ax_x = 0.218 + shift_x
    ax_y = 0.102
    ax = fig.add_axes([ax_x, ax_y, ax_w, ax_h])
    ax.imshow(mat, cmap=AUROC_COLORS, norm=AUROC_NORM, interpolation="none", aspect="equal")

    ax.set_xticks(range(7), names, rotation=42, ha="left", rotation_mode="anchor", fontsize=7.6)
    ax.set_yticks(
        range(7), [n.replace("ReasoningBomb", "Reasoning\nBomb") for n in names], fontsize=7.6
    )
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=2.8)
    ax.set_xticks(np.arange(-0.5, 7, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 7, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.80, linestyle="-")
    ax.tick_params(which="minor", length=0)

    # Crisp divider separating the 6x6 attack matrix from the Overview summary row/column
    ax.axvline(5.5, color=INK, linewidth=0.85)
    ax.axhline(5.5, color=INK, linewidth=0.85)

    for (i, j), v in np.ndenumerate(mat):
        ax.text(
            j,
            i,
            f"{v:.1f}",
            ha="center",
            va="center",
            fontsize=7.6,
            color=cell_text_color(float(v)),
            fontweight="bold" if (i == 6 or j == 6) else "normal",
        )

    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color("#B0BAC4")
        sp.set_linewidth(0.55)

    ax.set_ylabel("Attack type in training set", labelpad=3.2, fontsize=8.3)
    ax.set_xlabel("Attack type in test set", labelpad=4.5, fontsize=8.3)

    cb_h = ax_h * 0.78
    cb_y = ax_y + (ax_h - cb_h) / 2.0
    cax = fig.add_axes([ax_x + ax_w + 0.030, cb_y, 0.028, cb_h])
    bar = fig.colorbar(
        plt.cm.ScalarMappable(norm=AUROC_NORM, cmap=AUROC_COLORS),
        cax=cax,
        ticks=[50, 60, 70, 80, 90, 100],
    )
    bar.ax.tick_params(pad=2.2, length=2.2, labelsize=7.4, width=0.5)
    bar.outline.set_linewidth(0.55)
    bar.outline.set_edgecolor(EDGE)
    bar.set_label("AUROC (%)", labelpad=2.5, fontsize=7.9)
    return fig


def render_fig8(mat=None) -> dict[str, float]:
    names = (
        "Pressure",
        "Prefill",
        "AutoDoS",
        "OverThink",
        "ReasoningBomb",
        "ThinkTrap",
        "Overview",
    )
    if mat is None:
        mat = matrices()[1]
    # Two-pass automated horizontal centering within the exact 3.50 in column width
    fig_pass1 = _draw_fig8(mat, names, shift_x=0.0)
    bbox1, (w1, _) = measure_ink(fig_pass1)
    plt.close(fig_pass1)
    shift = (((w1 - bbox1[2]) - bbox1[0]) / 2.0) / w1

    fig_final = _draw_fig8(mat, names, shift_x=shift)
    stats = save_cropped(fig_final, "generalization-matrix", crop_x=False, edge_pad=6)
    assert abs(stats["left_pad_px"] - stats["right_pad_px"]) <= 2, f"Fig 8 not centered: {stats}"
    return stats


# ---------------------------------------------------------------------------
# Figure 9: Smooth, publication-grade log-scale gateway inspection latency CDF
# ---------------------------------------------------------------------------
def _log_kde_cdf(arr: np.ndarray, x_eval: np.ndarray, bw: float = 0.085) -> np.ndarray:
    """Analytical Gaussian kernel-smoothed CDF in log-latency space."""
    log_a = np.log(arr)
    hist, edges = np.histogram(log_a, bins=500)
    centers = 0.5 * (edges[:-1] + edges[1:])
    weights = hist / arr.size
    return 100.0 * np.sum(
        weights[None, :] * norm.cdf((np.log(x_eval)[:, None] - centers[None, :]) / bw), axis=1
    )


def render_fig9():
    records = read("gateway.csv")
    with np.load(ROOT / "paper/inputs/cdf.npz", allow_pickle=False) as z:
        arrs = {m: z[m] for m in ("ewp", "dense", "light_short")}
    after50 = {}
    for m, arr in arrs.items():
        assert arr.size == 18000 and np.all(np.isfinite(arr)) and arr[0] > 0
        assert np.all(arr[:-1] <= arr[1:])
        timely = sum(int(r["timely"]) for r in records if r["method"] == m)
        assert int((arr <= 50).sum()) == timely
        after50[m] = 18000 - timely
    styles = {
        "ewp": ("DoScope-Opt", PRESSURE, "-", 1.85, "o", 4.4, 5),
        "dense": ("DoScope (Native)", SLATE, (0, (4.2, 1.8)), 1.45, "s", 3.9, 4),
        "light_short": ("Light cascade", COST, (0, (4.5, 1.4, 1.2, 1.4)), 1.45, "^", 4.6, 4),
    }

    fig, ax = plt.subplots(figsize=(SINGLE_COL_IN, 2.24))
    fig.subplots_adjust(left=0.142, right=0.974, top=0.955, bottom=0.195)
    ax.set_facecolor("white")

    x_eval = np.geomspace(1.75, 65.0, 650)

    # Clean light background grid and key reference guides
    ax.grid(axis="y", color=GRID, lw=0.45, ls="--", zorder=0)
    ax.grid(axis="x", which="major", color=GRID_FINE, lw=0.45, ls=":", zorder=0)
    ax.axvline(10.0, color="#9AA6B2", lw=0.70, ls=(0, (3.0, 2.2)), zorder=1.5)
    ax.axvline(50.0, color="#8A96A3", lw=0.75, ls=(0, (3.0, 2.2)), zorder=1.5)
    ax.axhline(95.0, color="#B6C0CA", lw=0.65, ls=":", zorder=1.5)

    handles = []
    for m in ("ewp", "dense", "light_short"):
        name, col, ls, lw, mk, ms, zord = styles[m]
        y_sm = _log_kde_cdf(arrs[m], x_eval, bw=0.085)
        ax.plot(x_eval, y_sm, color=col, ls=ls, lw=lw, solid_capstyle="round", zorder=zord)

        # Exact empirical markers at 5 ms and 10 ms
        tx = np.array([5.0, 10.0])
        ty = 100.0 * np.searchsorted(arrs[m], tx, side="right") / arrs[m].size
        hollow = m == "dense"
        ax.plot(
            tx,
            ty,
            marker=mk,
            ms=ms,
            mfc="white" if hollow else col,
            mec=col if hollow else "white",
            mew=0.95 if hollow else 0.50,
            ls="none",
            zorder=zord + 3,
        )
        handles.append(
            Line2D(
                [],
                [],
                color=col,
                ls=ls,
                lw=lw,
                marker=mk,
                ms=ms,
                mfc="white" if hollow else col,
                mec=col if hollow else "white",
                mew=0.95 if hollow else 0.50,
                label=f"{name}: {after50[m]} > 50 ms",
            )
        )

    ax.set_xscale("log")
    ax.set_xlim(1.8, 63.0)
    ax.set_ylim(0, 103.5)
    ax.set_xticks([2, 5, 10, 20, 50])
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Time since gateway arrival (ms, log scale)", labelpad=2.4)
    ax.set_ylabel("Requests inspected (%)", labelpad=2.4)
    ax.spines[["top", "right"]].set_visible(False)

    # Subtle, non-intrusive reference annotations
    ax.text(1.96, 96.4, "P95", fontsize=7.0, color=MUTED, ha="left", va="bottom")
    ax.text(
        46.5,
        67.0,
        "50 ms\nbound",
        fontsize=6.9,
        color=MUTED,
        ha="right",
        va="center",
        linespacing=0.95,
    )

    # Compact legend placed cleanly inside the empty lower-right area,
    # keeping clear of both the Light cascade curve (left) and the 50 ms line (right).
    leg = ax.legend(
        handles=handles,
        loc="lower right",
        bbox_to_anchor=(0.915, 0.045),
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        edgecolor="#DCE3EA",
        fontsize=7.2,
        handlelength=2.05,
        handletextpad=0.48,
        labelspacing=0.36,
        borderpad=0.45,
    )
    leg.get_frame().set_linewidth(0.55)

    save_cropped(fig, "load-distribution", crop_x=False, edge_pad=5)
