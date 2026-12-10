"""Throughput figures: the speedup of every benchmark, wall time against
ensemble size, and the Metal wall time of each Mac."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import make_plots as mp
from paper_figures import data, style
from paper_figures.data import Benchmark, MacRun
from paper_figures.settings import Settings
from tooling.plotting import conservation as cons

CAPPED_MARK = r"$^\dagger$"  # on a speedup whose CPU leg ran on fewer ranks than cores
CAPPED_LABEL = CAPPED_MARK + r"\,CPU on fewer MPI ranks than cores (memory cap)"
COLUMNS = 3  # scaling cells per row
CELL_IN = 3.1  # height of one row of scaling cells, main and foot panels [in]
LEGEND_IN = 0.45  # room for the legend below the axes [in]
BAR_IN = 0.11  # thickness of one Mac's bar [in]
BAR_GAP_IN = 0.06  # space between two benchmarks' bars [in]
VALUE_PAD = 0.01  # gap between a bar's end and its value, fraction of the x range
VALUE_ROOM = 1.12  # the x axis reaches this factor past the longest bar, for its value


def speedup(b: Benchmark, m: MacRun) -> float | None:
    """A Mac's speedup on a benchmark, CPU wall time over Metal's.

    That of the validation ensemble; for conservation, that of tracing at
    the best accuracy the GPU reaches (tooling.plotting.conservation), None
    if no CPU cell reaches it.
    """
    if b.cfg.kind == "conservation":
        return cons.at_gpu_best(m.run).speedup
    return m.run.cpu["validation"]["wall_s"] / m.run.metal["validation"]["wall_s"]


def grouped_rows(settings: Settings) -> list[tuple[str, str | None]]:
    """(y-tick label, benchmark or None for a group heading), top to bottom."""
    rows: list[tuple[str, str | None]] = []
    for group, heading in settings.groups.items():
        members = [n for n, e in settings.benchmarks.items() if e.group == group]
        if members:
            rows.append((heading, None))
            rows += [(settings.short_name(n), n) for n in members]
    return rows


def speedup_overview(settings: Settings, out: Path) -> list[dict[str, str | None]]:
    """Every suite benchmark's speedup, CPU wall time over Metal's
    (bar_overview); a dagger marks a capped CPU leg."""
    return bar_overview(
        settings,
        out,
        "speedup_overview",
        value=speedup,
        unit=style.TIMES,
        capped=cpu_capped,
        xlabel=r"Speedup, CPU wall time / Metal wall time",
    )


def metal_by_mac(settings: Settings, out: Path) -> list[dict[str, str | None]]:
    """Each benchmark's Metal wall time on its validation ensemble
    (bar_overview); conservation, a sweep, has none."""
    return bar_overview(
        settings,
        out,
        "metal_by_mac",
        value=lambda b, m: (
            None
            if b.cfg.kind == "conservation"
            else m.run.metal["validation"]["wall_s"]
        ),
        unit=r"\,\mathrm{s}",
        capped=lambda b, m: False,
        xlabel=r"Metal wall time [s]",
    )


def bar_overview(
    settings: Settings,
    out: Path,
    name: str,
    value: Callable[[Benchmark, MacRun], float | None],
    unit: str,
    capped: Callable[[Benchmark, MacRun], bool],
    xlabel: str,
) -> list[dict[str, str | None]]:
    """Every suite benchmark as a bar, one per Mac, grouped, each labelled
    with its value and unit (bar_value), a dagger after it where capped
    says so.

    value(benchmark, mac_run) gives a bar's length, or None to leave it out.
    The x axis is linear, so a bar's length is in proportion to its value.
    One Mac's bars are solid; with several, each Mac's has its hatching
    (style.mac_hatch) and the legend names them.
    """
    rows = grouped_rows(settings)
    drawn = [data.benchmark(n, settings) for _, n in rows if n is not None]
    bars = {  # benchmark -> Mac -> (value, capped)
        b.name: {
            m.mac: (x, capped(b, m)) for m in b.macs if (x := value(b, m)) is not None
        }
        for b in drawn
    }
    macs = [m for m in settings.macs if any(m in v for v in bars.values())]
    any_capped = any(c for v in bars.values() for _, c in v.values())
    legend = len(macs) > 1 or any_capped
    row_in = len(macs) * BAR_IN + BAR_GAP_IN
    fig, (ax,) = style.figure(
        settings.layout, row_in * len(rows) + (LEGEND_IN if legend else 0.0)
    )
    height = BAR_IN / row_in  # one bar, in rows
    xmax = max(x for v in bars.values() for x, _ in v.values()) * VALUE_ROOM
    for y, (_, bench) in enumerate(rows):
        if bench is None:
            continue
        for i, mac in enumerate(macs):
            if mac not in bars[bench]:
                continue
            x, mark = bars[bench][mac]
            centre = y - height * len(macs) / 2 + (i + 0.5) * height
            ax.barh(
                centre,
                x,
                height=height,
                **style.bar_look(style.METAL, style.mac_hatch(settings.macs, mac)),
            )
            text = bar_value(x, unit)
            ax.text(
                x + VALUE_PAD * xmax,
                centre,
                text + (CAPPED_MARK if mark else ""),
                ha="left",
                va="center",
                fontsize="small",
            )
    ax.set_xlim(0.0, xmax)
    if unit == style.TIMES:
        style.times_ticks(ax.xaxis)
    benchmark_rows(ax, rows)
    ax.set_xlabel(xlabel)
    if legend:
        handles: list[Artist] = []
        if len(macs) > 1:
            handles += [
                Patch(
                    label=m.label,
                    **style.bar_look(style.METAL, style.mac_hatch(settings.macs, m)),
                )
                for m in macs
            ]
        if any_capped:
            handles.append(Line2D([], [], linestyle="none", label=CAPPED_LABEL))
        style.legend_below(fig, extra=handles)
    style.save(fig, out, name)
    return data.sources(*drawn)


def bar_value(x: float, unit: str) -> str:
    """A bar's value with its unit (LaTeX math): whole above 10, else to
    one decimal, e.g. 13{\times} or 9.7{\times}."""
    return f"${x:.0f}{unit}$" if x >= 10 else f"${x:.1f}{unit}$"


def cpu_capped(b: Benchmark, m: MacRun) -> bool:
    """Whether the Mac's CPU leg ran on fewer MPI ranks than its cores (the
    memory cap), which slows the CPU and so flatters the speedup."""
    return m.run.record["mpi_ranks"] < m.run.record["machine"]["cpu_cores"]


def benchmark_rows(ax: Axes, rows: list[tuple[str, str | None]]) -> None:
    """The y axis of grouped_rows: one row each, top to bottom, group
    headings in bold."""
    labels = [label if b else rf"\textbf{{{label}}}" for label, b in rows]
    ax.set_yticks(range(len(rows)), labels)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)


def scaling(settings: Settings, out: Path) -> list[dict[str, str | None]]:
    """Wall time against the number of particles (main panel) and the
    speedup (foot), one cell per benchmark, COLUMNS to a row."""
    names = settings.figures.scaling
    nrows = -(-len(names) // COLUMNS)
    fig, grid = style.cells(
        settings.layout, len(names), COLUMNS, CELL_IN * nrows + LEGEND_IN
    )
    drawn = [data.benchmark(n, settings) for n in names]
    shown = set()
    for (top, foot), b in zip(grid, drawn, strict=False):
        for m in b.macs:
            draw_scaling(top, foot, b, m, settings)
            shown.add(m.mac)
        top.set_title(settings.short_name(b.name))
        foot.set_xlabel(r"Particles")
        foot.set_ylim(bottom=0)
    for top, foot in grid[len(drawn) :]:
        top.axis("off")
        foot.axis("off")
    for top, foot in grid[::COLUMNS]:
        top.set_ylabel(r"Wall time [s]")
        foot.set_ylabel(r"Speedup")
    macs = [m for m in settings.macs if m in shown]
    style.legend_below(
        fig, backends=("cpu", "metal"), macs=macs, all_macs=settings.macs
    )
    style.save(fig, out, "scaling")
    return data.sources(*drawn)


def draw_scaling(
    top: Axes, bottom: Axes, b: Benchmark, m: MacRun, settings: Settings
) -> None:
    """A Mac's wall times and speedups on one benchmark's column."""
    n, t_cpu, t_gpu = scaling_points(b, m)
    top.loglog(n, t_cpu, **style.points("cpu", settings.macs, m.mac))
    top.loglog(n, t_gpu, **style.points("metal", settings.macs, m.mac))
    bottom.semilogx(
        n,
        t_cpu / t_gpu,
        color=style.NEUTRAL,
        marker=style.mac_marker(settings.macs, m.mac),
        alpha=style.ALPHA,
    )
    style.times_ticks(bottom.yaxis)


def scaling_points(b: Benchmark, m: MacRun) -> tuple[np.ndarray, ...]:
    """Ensemble sizes and CPU and Metal wall times [s], the validation
    ensemble included where it traces for the scaling ensembles' time."""
    n, t_cpu, t_gpu = mp.scaling_arrays(m.run)
    val = b.cfg.validation
    if val is not None and val.tmax_s == b.cfg.tracing.tmax_s:
        n = np.append(n, val.nparticles)
        t_cpu = np.append(t_cpu, m.run.cpu["validation"]["wall_s"])
        t_gpu = np.append(t_gpu, m.run.metal["validation"]["wall_s"])
    return n, t_cpu, t_gpu
