"""One look for every paper figure: LaTeX text, the legend below the axes,
and an encoding that never rests on colour alone.

Colours are the Okabe-Ito palette, as ggthemes' colorblind_pal gives it
(https://jrnold.github.io/ggthemes/reference/colorblind.html, the values from
ggthemes' data-raw/theme-data/colorblind.yml): CPU Blue, Metal Vermillion,
CUDA Bluish Green, what is neither backend Black; Yellow is not used (too
pale on white). Colour alone does not suffice: a reader with no colour vision
sees only lightness, in which Vermillion (L* 54) and Bluish Green (L* 58) are
one grey. So every series also differs in something other than colour:

- a backend by line style and width (CPU solid and widest, Metal dashed,
  CUDA dotted and thinnest; nested, so that coinciding curves all show);
- a Mac by marker (on every point of a curve of points, and on curves of
  many points only when a figure shows several Macs);
- a bar by its hatching.

legend_below refuses a legend in which two entries differ only in colour.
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
from matplotlib.patches import Patch
from matplotlib.spines import Spine

from paper_figures.settings import Layout, Mac

PALETTE = {  # ggthemes' colorblind_pal (Okabe-Ito), in its order
    "Black": "#000000",
    "Orange": "#E69F00",
    "Sky Blue": "#56B4E9",
    "Bluish Green": "#009E73",
    "Yellow": "#F0E442",
    "Blue": "#0072B2",
    "Vermillion": "#D55E00",
    "Reddish Purple": "#CC79A7",
}
CPU = PALETTE["Blue"]
METAL = PALETTE["Vermillion"]
CUDA = PALETTE["Bluish Green"]
NEUTRAL = PALETTE["Black"]  # what is neither backend: speedups, floors, references
WHITE = "#ffffff"  # the fill behind hatching: not a data colour
FAINT = 0.3  # alpha of what sits behind the lines (individual cells, floors)
ALPHA = 0.7  # lets coincident curves show through one another
FAINT_WIDTH = 0.6  # line width of what sits behind [pt]

BACKENDS = {  # leg -> legend text, colour, line style, width [pt]
    "cpu": ("CPU, FP64", CPU, "-", 2.0),
    "metal": ("Metal GPU, FP32", METAL, "--", 1.1),
    "cuda": ("CUDA A100, FP64", CUDA, ":", 0.9),
}
# by Mac, in the config's order; the square and the diamond are left to the
# ensemble sizes of the forest plots
MAC_MARKERS = ("o", "^", "v", "P", "X", "*")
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


def points(leg: str, macs: Sequence[Mac], mac: Mac) -> dict[str, Any]:
    """A backend's curve of a few points, each marked with the Mac's marker."""
    return backend(leg) | {"marker": mac_marker(macs, mac), "alpha": ALPHA}


def trace(leg: str, macs: Sequence[Mac], mac: Mac, several: bool) -> dict[str, Any]:
    """A backend's curve of many points (loss curve, histogram); sparse Mac
    markers on it where the figure shows several Macs."""
    kw = backend(leg) | {"alpha": ALPHA}
    if several:
        kw |= {"marker": mac_marker(macs, mac), "markevery": SPARSE_MARKERS}
    return kw


def step_histogram(
    ax: Axes, values: np.ndarray, bins: Sequence[float] | np.ndarray, **kw: Any
) -> Line2D:
    """A probability-density histogram drawn as a step line, so that it takes
    a line style and markers like any curve."""
    density, edges = np.histogram(values, bins=bins, density=True)
    return step_density(ax, density, edges, **kw)


def step_density(
    ax: Axes,
    density: Sequence[float] | np.ndarray,
    edges: Sequence[float] | np.ndarray,
    **kw: Any,
) -> Line2D:
    """Densities per bin drawn as a step line over the bin edges."""
    y = np.append(density, density[-1])
    (line,) = ax.step(edges, y, where="post", **kw)
    return line


def legend_below(
    fig: Figure,
    backends: Sequence[str] = (),
    macs: Sequence[Mac] = (),
    all_macs: Sequence[Mac] = (),
    extra: Sequence[Artist] = (),
    ncols: int = 4,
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

    Raises
    ------
    ValueError
        If two entries differ only in colour: a reader without colour vision
        could not tell them apart.
    """
    handles: list[Artist] = [
        Line2D([], [], label=BACKENDS[b][0], **backend(b)) for b in backends
    ]
    handles += [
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
    handles += list(extra)
    check_distinct_without_colour(handles)
    fig.legend(
        handles=handles,
        loc="outside lower center",
        ncols=min(len(handles), ncols),
        handlelength=2.6,
    )


def check_distinct_without_colour(handles: Sequence[Artist]) -> None:
    """Refuse legend entries that only colour tells apart.

    Raises
    ------
    ValueError
        If two handles have the same look but for colour.
    """
    seen: dict[tuple, str] = {}
    for h in handles:
        key = look(h)
        label = str(h.get_label())
        if key in seen:
            raise ValueError(
                f"legend entries {seen[key]!r} and {label!r} differ only in "
                "colour; give one a line style, marker or hatch of its own"
            )
        seen[key] = label


def look(h: Artist) -> tuple:
    """What tells a legend handle apart without colour."""
    if isinstance(h, Line2D):
        fill = h.get_markerfacecolor()
        hollow = isinstance(fill, str) and fill == "none"
        return (
            "line",
            h.get_linestyle(),
            h.get_marker(),
            round(float(h.get_linewidth()), 2),
            hollow,
        )
    if isinstance(h, Patch):
        face = mcolors.to_hex(h.get_facecolor())
        return (
            "patch",
            h.get_hatch() or "",
            face == WHITE,
            round(h.get_alpha() or 1, 2),
        )
    raise TypeError(f"legend handle of type {type(h).__name__}")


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
