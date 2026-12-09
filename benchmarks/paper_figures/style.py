"""One look for every paper figure: LaTeX text, colour by backend, line
style and marker by Mac, the legend below the axes.

Colours are Okabe and Ito's, which stay apart under the common colour-vision
deficiencies: CPU blue, Metal vermilion, CUDA bluish green.
"""

from collections.abc import Sequence
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.typing import LineStyleType

from paper_figures.settings import Layout, Mac

CPU = "#0072B2"
METAL = "#D55E00"
CUDA = "#009E73"
NEUTRAL = "#4d4d4d"  # what is neither backend: speedups, floors
FAINT = 0.3  # alpha of what sits behind the lines (individual cells, floors)
ALPHA = 0.7  # lets coincident curves show through one another

BACKENDS = {  # leg -> legend text, colour
    "cpu": ("CPU, FP64", CPU),
    "metal": ("Metal GPU, FP32", METAL),
    "cuda": ("CUDA A100, FP64", CUDA),
}
# line widths by backend [pt]: drawn in this order, widest first, curves that
# coincide (the CPU's, Metal's and CUDA's of one ensemble) show as nested lines
WIDTHS = {"cpu": 2.0, "metal": 1.1, "cuda": 0.5}
LINESTYLES: tuple[LineStyleType, ...] = ("-", "--", ":", "-.")  # by Mac, config order
MARKERS = ("o", "s", "D", "^", "v", "P")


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


def linestyle(macs: Sequence[Mac], mac: Mac) -> LineStyleType:
    """The Mac's line style, fixed by its place in the config."""
    return LINESTYLES[list(macs).index(mac) % len(LINESTYLES)]


def marker(macs: Sequence[Mac], mac: Mac) -> str:
    """The Mac's marker, fixed by its place in the config."""
    return MARKERS[list(macs).index(mac) % len(MARKERS)]


def legend_below(
    fig: Figure,
    backends: Sequence[str] = (),
    macs: Sequence[tuple[Mac, LineStyleType | None, str | None]] = (),
    extra: Sequence[Artist] = (),
    ncols: int = 4,
) -> None:
    """The figure's legend, below its axes.

    Parameters
    ----------
    backends : Sequence[str]
        BACKENDS keys shown, by colour.
    macs : Sequence[tuple[Mac, LineStyleType | None, str | None]]
        (Mac, line style, marker) of each Mac shown, drawn in NEUTRAL; a
        line style or marker of None leaves it out.
    extra : Sequence[Artist]
        Further handles (lines, patches), labelled.
    ncols : int
        Most entries per row.
    """
    handles: list[Artist] = [
        Line2D([], [], color=BACKENDS[b][1], lw=WIDTHS[b], label=BACKENDS[b][0])
        for b in backends
    ]
    handles += [
        Line2D(
            [],
            [],
            color=NEUTRAL,
            linestyle="none" if ls is None else ls,
            marker="none" if mk is None else mk,
            label=mac.label,
        )
        for mac, ls, mk in macs
    ]
    handles += list(extra)
    fig.legend(
        handles=handles,
        loc="outside lower center",
        ncols=min(len(handles), ncols),
        handlelength=2.2,
    )


def save(fig: Figure, out: Path, name: str) -> Path:
    """Write the figure as a vector PDF and close it."""
    path = out / f"{name}.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path
