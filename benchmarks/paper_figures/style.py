"""One look for every paper figure: LaTeX text, the legend below the axes,
and an encoding that never rests on hue alone.

Colours are the Okabe-Ito palette, as ggthemes' colorblind_pal gives it
(https://jrnold.github.io/ggthemes/reference/colorblind.html, the values from
ggthemes' data-raw/theme-data/colorblind.yml): CPU Blue, Metal Orange, CUDA
Bluish Green, what is neither backend Black; Yellow is not used (too pale on
white). A reader with no colour vision sees only lightness, so every series
also differs in something besides hue:

- CPU and Metal by lightness: both solid and equally wide, CPU dark Blue
  (L* 46), Metal light Orange (L* 71); where their traces are drawn faint
  over each other, both are near white and Metal's also carries sparse
  hollow markers, opaque;
- CUDA by line style (dotted);
- a Mac by marker (on every point of a curve of points, and on curves of
  many points only when a figure shows several Macs);
- a bar by its hatching.

legend_below refuses a legend in which two entries differ only in hue.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors as mcolors
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.axis import Axis
from matplotlib.spines import Spine
from matplotlib.ticker import FuncFormatter

from paper_figures.settings import Layout, Mac
from tooling.plotting.common import (  # one encoding for pages and paper
    PALETTE,
    check_distinct_without_colour,
)

CPU = PALETTE["Blue"]
METAL = PALETTE["Orange"]
CUDA = PALETTE["Bluish Green"]
NEUTRAL = PALETTE["Black"]  # what is neither backend: speedups, floors, references
WHITE = "#ffffff"  # the fill behind hatching: not a data colour
FAINT = 0.3  # alpha of what sits behind the lines (individual cells, floors)
ALPHA = 0.7  # lets coincident curves show through one another
# traces of the same particles by different backends, drawn over each other
# (loss curves, histograms): faint enough that each shows through the others
OVERLAY_ALPHA = 0.35
# loss curves, drawn in this order, each over the last: leg -> (alpha, width
# [pt]); CUDA a wide faint band underneath, Metal on top, thin, so the CPU
# curve it follows shows round it
STACKED = {"cuda": (0.25, 3.0), "cpu": (1.0, 2.0), "metal": (0.75, 1.0)}
DIFFERENCE_WIDTH = 1.0  # the black Metal-minus-CPU curve under them [pt]
TIMES = r"{\!\times}"  # "times faster", pulled in against its number (LaTeX math)
CELL_ASPECT = 1.0  # a cell's main panel: height over width (square)
CELL_FOOT = 0.5  # its foot panel's height, over the main panel's
CELL_MARGINS_IN = {  # room round the cells [in]
    "left": 0.72,  # left of a column whose panels carry y labels: tick labels and label
    "gap": 0.5,  # left of one whose panels carry tick labels only
    "right": 0.06,
    "title": 0.3,  # above a cell, for its title
    "top": 0.08,  # above an untitled cell
    "labels": 0.48,  # below it, for the foot's tick labels and x label
}
FAINT_WIDTH = 0.6  # line width of what sits behind [pt]

BACKENDS = {  # leg -> legend text, colour, line style, width [pt]
    "cpu": ("CPU, FP64", CPU, "-", 1.1),
    "metal": ("Metal GPU, FP32", METAL, "-", 1.1),
    "cuda": ("CUDA A100, FP64", CUDA, ":", 0.9),
}
# by Mac, in the config's order; the square and the diamond are left to the
# ensemble sizes of the forest plots
MAC_MARKERS = ("o", "^", "v", "P", "X", "*")
# a Mac's Metal bars, by its place in the config: solid, then dotted, ...
MAC_HATCHES = ("", "...", "ooo")
SPARSE_MARKERS = 0.12  # spacing of markers on dense curves, fraction of the axes

# the paper's names for the precisions (Float64 and Float32 introduced once
# in the text as FP64 and FP32), for labels the figures take from elsewhere
PRECISION_NAMES = {"float64": "FP64", "float32": "FP32"}


def precision_names(text: str) -> str:
    """Text with float64 and float32 written as the paper writes them."""
    for word, name in PRECISION_NAMES.items():
        text = text.replace(word, name)
    return text


def apply(layout: Layout) -> None:
    """Set matplotlib's defaults for the paper's figures."""
    size = layout.font_size_pt
    mpl.rcParams.update(
        {
            "text.usetex": layout.usetex,
            "text.latex.preamble": r"\usepackage{amsmath}",
            "font.family": "serif",
            "font.size": size,
            "axes.titlesize": size,
            "axes.labelsize": size,
            "xtick.labelsize": size - 1,
            "ytick.labelsize": size - 1,
            "legend.fontsize": size - 1,
            "axes.linewidth": 0.6,
            "lines.linewidth": 1.2,
            "lines.markersize": 3.5,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "axes.grid": True,
            "grid.color": "#e0e0e0",
            "grid.linewidth": 0.4,
            "hatch.linewidth": 0.6,
            "legend.frameon": False,
            "savefig.dpi": 300,
            "figure.constrained_layout.use": True,
        }
    )


def figure(
    layout: Layout, height_in: float, nrows: int = 1, ncols: int = 1, **kwargs
) -> tuple[Figure, list[Axes]]:
    """A full-width figure and its axes, flattened, row by row."""
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(layout.text_width_in, height_in), squeeze=False, **kwargs
    )
    return fig, list(axes.flat)


def backend(leg: str) -> dict[str, Any]:
    """A backend's line: colour, line style and width."""
    _, colour, ls, lw = BACKENDS[leg]
    return {"color": colour, "linestyle": ls, "lw": lw}


def mac_marker(macs: Sequence[Mac], mac: Mac) -> str:
    """The Mac's marker, fixed by its place in the config."""
    return MAC_MARKERS[list(macs).index(mac) % len(MAC_MARKERS)]


def mac_hatch(macs: Sequence[Mac], mac: Mac) -> str:
    """The hatching of the Mac's Metal bars, fixed by its place in the config."""
    return MAC_HATCHES[list(macs).index(mac) % len(MAC_HATCHES)]


def bar_look(colour: str, hatch: str) -> dict[str, Any]:
    """A bar's fill: solid in its colour without a hatch, else its hatch in
    its colour on white."""
    if not hatch:
        return {"facecolor": colour, "edgecolor": colour, "linewidth": 0.6}
    return {
        "facecolor": WHITE,
        "edgecolor": colour,
        "hatch": hatch,
        "linewidth": 0.6,
    }


def points(leg: str, macs: Sequence[Mac], mac: Mac) -> dict[str, Any]:
    """A backend's curve of a few points, each marked with the Mac's marker:
    the line at ALPHA (in its colour), the markers opaque, so that they keep
    the backend's full lightness (CPU's and Metal's lines at ALPHA are
    closer in lightness than MIN_LIGHTNESS_GAP)."""
    _, colour, ls, lw = BACKENDS[leg]
    return {
        "color": mcolors.to_rgba(colour, ALPHA),
        "linestyle": ls,
        "lw": lw,
        "marker": mac_marker(macs, mac),
        "markeredgecolor": colour,
        "markerfacecolor": colour,
    }


def trace(leg: str, macs: Sequence[Mac], mac: Mac, several: bool) -> dict[str, Any]:
    """A backend's curve of many points (loss curve, histogram), drawn over
    the other backends' (overlay): Metal's with the Mac's marker, hollow, and
    CPU's with it, filled, where the figure shows several Macs."""
    marker = mac_marker(macs, mac) if leg == "metal" or several else None
    return overlay(leg, marker)


def stacked(leg: str, marker: str | None = None) -> dict[str, Any]:
    """A backend's loss curve, drawn over those before it in STACKED, at its
    alpha and width there; with the Mac's sparse marker, opaque, where the
    figure shows several Macs."""
    _, colour, ls, _ = BACKENDS[leg]
    alpha, lw = STACKED[leg]
    kw: dict[str, Any] = {
        "color": mcolors.to_rgba(colour, alpha),
        "linestyle": ls,
        "lw": lw,
    }
    if marker is not None:
        kw |= {
            "marker": marker,
            "markevery": SPARSE_MARKERS,
            "markeredgecolor": colour,
            "markerfacecolor": colour,
        }
    return kw


def mac_handles(macs: Sequence[Mac], all_macs: Sequence[Mac]) -> list[Artist]:
    """Legend entries of the Macs shown, each its marker (from its place in
    all_macs), black."""
    return [
        Line2D(
            [],
            [],
            color=NEUTRAL,
            linestyle="none",
            marker=mac_marker(all_macs, mac),
            label=mac.label,
        )
        for mac in macs
    ]


def stacked_handles(backends: Sequence[str]) -> list[Artist]:
    """Legend entries of the backends' stacked curves, as drawn."""
    return [
        Line2D([], [], label=BACKENDS[b][0], **legend_line(stacked(b)))
        for b in backends
    ]


def times_ticks(axis: Axis) -> None:
    """Label a speedup axis's ticks as factors, 20x, 40x, ...; 0 stays bare."""
    axis.set_major_formatter(
        FuncFormatter(lambda v, _: "0" if v == 0 else f"${v:g}{TIMES}$")
    )


def cells(
    layout: Layout,
    n: int,
    ncols: int,
    legend_in: float,
    labelled: bool = False,
    titled: bool = True,
) -> tuple[Figure, list[tuple[Axes, Axes]]]:
    """A full-width grid of ncols equal cells per row, enough rows for n:
    each a main panel (CELL_ASPECT) on a foot panel CELL_FOOT as tall,
    touching it and sharing its x axis, whose tick labels only the foot
    shows. Placed by hand (no layout engine), so every cell is the same size
    and the panels touch: CELL_MARGINS_IN keeps room round each cell for its
    title, tick labels and axis labels, and legend_in below the grid for a
    legend. Every column has room for a y label if labelled, else the first
    only; each cell room for a title if titled. Returns every cell, the
    unused ones too, row by row."""
    m = CELL_MARGINS_IN
    above = m["title"] if titled else m["top"]
    nrows = -(-n // ncols)
    width_in = layout.text_width_in
    cell, gap = cell_width(layout, ncols, labelled)
    main, foot_in = cell * CELL_ASPECT, cell * CELL_ASPECT * CELL_FOOT
    row_in = above + main + foot_in + m["labels"]
    height_in = nrows * row_in + legend_in
    fig = plt.figure(figsize=(width_in, height_in), layout="none")
    grid = []
    for row in range(nrows):
        top_in = height_in - row * row_in - above  # the main panel's top edge
        for col in range(ncols):
            left = (m["left"] + col * (cell + gap)) / width_in
            top = fig.add_axes(
                (left, (top_in - main) / height_in, cell / width_in, main / height_in)
            )
            foot = fig.add_axes(
                (
                    left,
                    (top_in - main - foot_in) / height_in,
                    cell / width_in,
                    foot_in / height_in,
                ),
                sharex=top,
            )
            top.tick_params(labelbottom=False)
            grid.append((top, foot))
    return fig, grid


def squares(
    layout: Layout, ncols: int, labelled: bool = True
) -> tuple[Figure, list[Axes]]:
    """One full-width row of ncols square panels, each the size of a cell's
    main panel (cells), with cells' room round them but no foot or title:
    for a figure whose panels have no foot."""
    m = CELL_MARGINS_IN
    width_in = layout.text_width_in
    cell, gap = cell_width(layout, ncols, labelled)
    main = cell * CELL_ASPECT
    height_in = m["top"] + main + m["labels"]
    fig = plt.figure(figsize=(width_in, height_in), layout="none")
    panels = [
        fig.add_axes(
            (
                (m["left"] + col * (cell + gap)) / width_in,
                m["labels"] / height_in,
                cell / width_in,
                main / height_in,
            )
        )
        for col in range(ncols)
    ]
    return fig, panels


def cell_width(layout: Layout, ncols: int, labelled: bool) -> tuple[float, float]:
    """The width of a cell [in] in a full-width row of ncols, and the gap
    left of each but the first [in]: room for a y label too if labelled."""
    m = CELL_MARGINS_IN
    gap = m["left"] if labelled else m["gap"]
    usable = layout.text_width_in - m["left"] - m["right"] - (ncols - 1) * gap
    return usable / ncols, gap


def alone(top: Axes, foot: Axes) -> None:
    """A cell's main panel without a foot: it shows its own x tick labels,
    the foot's room left blank."""
    foot.axis("off")
    top.tick_params(labelbottom=True)


def legend_in(ax: Axes, handles: Sequence[Artist]) -> None:
    """A legend of one column filling an otherwise empty panel.

    Raises
    ------
    ValueError
        If two entries differ only in hue (check_distinct_without_colour).
    """
    check_distinct_without_colour(list(handles))
    ax.axis("off")
    ax.legend(  # from the panel's left edge: it may be wider than the panel
        handles=list(handles),
        loc="center left",
        bbox_to_anchor=(0.0, 0.5),
        ncols=1,
        handlelength=2.6,
        frameon=True,
    )


def overlay(leg: str, marker: str | None = None) -> dict[str, Any]:
    """A backend's line drawn over the others' at OVERLAY_ALPHA, the alpha in
    its colour so that its sparse markers, if any, stay opaque: hollow on
    Metal's, filled on the others'. At that alpha CPU and Metal are one grey;
    Metal's markers tell them apart without colour."""
    _, colour, ls, lw = BACKENDS[leg]
    kw: dict[str, Any] = {
        "color": mcolors.to_rgba(colour, OVERLAY_ALPHA),
        "linestyle": ls,
        "lw": lw,
    }
    if marker is not None:
        kw |= {
            "marker": marker,
            "markevery": SPARSE_MARKERS,
            "markeredgecolor": colour,
            "markerfacecolor": "none" if leg == "metal" else colour,
            "markeredgewidth": lw,
        }
    return kw


def legend_below(
    fig: Figure,
    backends: Sequence[str] = (),
    macs: Sequence[Mac] = (),
    all_macs: Sequence[Mac] = (),
    extra: Sequence[Artist] = (),
    ncols: int = 4,
    overlaid: bool = False,
) -> None:
    """The figure's legend, below its axes.

    Parameters
    ----------
    backends : Sequence[str]
        BACKENDS keys shown, each as its line.
    macs : Sequence[Mac]
        Macs shown, each as its marker (from its place in all_macs).
    all_macs : Sequence[Mac]
        The config's Macs, which fix the markers.
    extra : Sequence[Artist]
        Further handles (lines, patches), labelled.
    ncols : int
        Most entries per row.
    overlaid : bool
        Whether the backends' traces are drawn over each other (overlay):
        their entries then show them as drawn, faint, Metal's with the
        first shown Mac's marker.

    Raises
    ------
    ValueError
        If two entries differ only in hue: a reader without colour vision
        could not tell them apart.
    """
    marker = (
        mac_marker(all_macs, (list(macs) or list(all_macs))[0]) if all_macs else "o"
    )
    handles: list[Artist] = [
        Line2D([], [], label=BACKENDS[b][0], **legend_look(b, overlaid, marker))
        for b in backends
    ]
    handles += mac_handles(macs, all_macs)
    handles += list(extra)
    check_distinct_without_colour(handles)
    fig.legend(
        handles=handles,
        loc="outside lower center",
        ncols=min(len(handles), ncols),
        handlelength=2.6,
    )


def legend_look(leg: str, overlaid: bool, marker: str) -> dict[str, Any]:
    """A backend's legend line: as drawn, faint with Metal's marker, if the
    traces are overlaid, else full strength."""
    if not overlaid:
        return backend(leg)
    return legend_line(overlay(leg, marker if leg == "metal" else None))


def legend_line(look: dict[str, Any]) -> dict[str, Any]:
    """A line's look for its legend entry, which shows a single marker."""
    return {k: v for k, v in look.items() if k != "markevery"}


def data_colours(fig: Figure) -> set[str]:
    """Every colour the figure's data are drawn in (lines, markers, bars,
    bands), as lower-case hex; grid lines, spines, axes and white fills
    behind hatching excluded."""
    found: set[str] = set()
    for ax in fig.axes:
        grid = set(ax.get_xgridlines()) | set(ax.get_ygridlines())
        for line in ax.get_lines():
            if line in grid:
                continue
            found.add(mcolors.to_hex(line.get_color()))
            face = line.get_markerfacecolor()
            if not (isinstance(face, str) and face == "none"):
                found.add(mcolors.to_hex(face))
        for patch in ax.patches:
            if isinstance(patch, Spine) or patch is ax.patch:
                continue
            found |= visible({patch.get_facecolor(), patch.get_edgecolor()})
        for coll in ax.collections:
            rgba = np.concatenate(
                [
                    mcolors.to_rgba_array(coll.get_facecolor()),
                    mcolors.to_rgba_array(coll.get_edgecolor()),
                ]
            )
            found |= visible({tuple(c) for c in rgba})
    return found - {WHITE}


def visible(colours: set[Any]) -> set[str]:
    """The colours, as hex, that are not fully transparent."""
    return {mcolors.to_hex(c) for c in colours if mcolors.to_rgba(c)[3] > 0}


def save(fig: Figure, out: Path, name: str) -> Path:
    """Write the figure as a vector PDF and close it."""
    path = out / f"{name}.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path
