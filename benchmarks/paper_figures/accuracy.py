"""Conservation figure: p_eta drift against tolerance, and accuracy against
tracing time (the work-precision front), CPU float64 against Metal float32."""

from pathlib import Path

import numpy as np
from matplotlib.axes import Axes

from paper_figures import data, style
from paper_figures.data import Benchmark
from paper_figures.settings import Settings
from tooling.plotting import conservation as cons

HEIGHT_IN = 2.6  # the whole figure [in]
DRIFT_LABEL = r"Median $|\Delta p_\eta| / (q\,|\psi_\mathrm{edge}|)$"
LEGS = ("cpu", "metal")
# a backend's individual cells behind its front: the CPU's filled, Metal's
# open, so that they part without colour
CELL_FILLED = {"cpu": True, "metal": False}


def conservation(settings: Settings, out: Path) -> list[dict[str, str | None]]:
    """Drift against tolerance at the finest table (left; coarser tables
    faint) and drift against wall time (right; every cell faint, each
    backend's front drawn)."""
    b = data.benchmark(settings.figures.conservation, settings)
    fig, (left, right) = style.figure(settings.layout, HEIGHT_IN, ncols=2)
    draw_drift_vs_tolerance(left, b, settings)
    draw_work_precision(right, b, settings)
    style.legend_below(
        fig,
        backends=("cpu", "metal"),
        macs=[m.mac for m in b.macs],
        all_macs=settings.macs,
    )
    style.save(fig, out, "conservation")
    return data.sources(b)


def draw_drift_vs_tolerance(ax: Axes, b: Benchmark, settings: Settings) -> None:
    """Median drift against solver tolerance, one line per table resolution."""
    resolutions = b.cfg.sweep().resolutions
    finest = max(resolutions)
    for m in b.macs:
        for leg in LEGS:
            for res in resolutions:
                cells = [
                    c for c in cons.leg_cells(m.run, leg) if c["resolution"] == res
                ]
                kw = style.points(leg, settings.macs, m.mac)
                if res != finest:  # behind: fainter and thinner
                    kw |= {"alpha": style.FAINT, "lw": style.FAINT_WIDTH}
                ax.loglog(
                    [c["tol"] for c in cells], [c["drift"]["p50"] for c in cells], **kw
                )
    ax.invert_xaxis()  # tighter tolerances to the right
    ax.set_xlabel(rf"Solver tolerance (dark: ${finest}^3$ table; faint: coarser)")
    ax.set_ylabel(DRIFT_LABEL)


def draw_work_precision(ax: Axes, b: Benchmark, settings: Settings) -> None:
    """Median drift against tracing wall time: each cell, and the front."""
    for m in b.macs:
        for leg in LEGS:
            cells = cons.leg_cells(m.run, leg)
            times = np.array([c["wall_s"] for c in cells])
            drifts = np.array([c["drift"]["p50"] for c in cells])
            colour = style.BACKENDS[leg][1]
            ax.loglog(
                times,
                drifts,
                linestyle="none",
                marker=style.mac_marker(settings.macs, m.mac),
                color=colour,
                markerfacecolor=colour if CELL_FILLED[leg] else "none",
                alpha=style.FAINT,
            )
            front_t, front_d = cons.front(times, drifts)
            ax.loglog(front_t, front_d, **style.points(leg, settings.macs, m.mac))
    ax.set_xlabel(r"Tracing wall time [s]")
    ax.set_ylabel(DRIFT_LABEL)
