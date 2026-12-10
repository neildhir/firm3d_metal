"""Throughput figures: the speedup of every benchmark, wall time against
ensemble size, and the Metal wall time of each Mac."""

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
ROW_IN = 0.16  # height of one row of the dot plots [in]
LEGEND_IN = 0.45  # room for the legend below the axes [in]
SPEEDUP_XLABEL = r"Speedup, CPU wall time / Metal wall time"
BAR_IN = 0.11  # thickness of one Mac's speedup bar [in]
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
    """Every suite benchmark's speedup as a bar, one per Mac, grouped, each
    labelled with its value; a dagger marks a capped CPU leg.

    The x axis is linear, so a bar's length is in proportion to its speedup.

    One Mac's bars are solid; with several, each Mac's has its hatching
    (style.mac_hatch) and the legend names them.
    """
    rows = grouped_rows(settings)
    drawn = [data.benchmark(n, settings) for _, n in rows if n is not None]
    bars = {  # benchmark -> Mac -> (speedup, CPU leg capped)
        b.name: {
            m.mac: (s, cpu_capped(b, m))
            for m in b.macs
            if (s := speedup(b, m)) is not None
        }
        for b in drawn
    }
    macs = [m for m in settings.macs if any(m in v for v in bars.values())]
    capped = any(c for v in bars.values() for _, c in v.values())
    legend = len(macs) > 1 or capped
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
            x, cpu_short = bars[bench][mac]
            centre = y - height * len(macs) / 2 + (i + 0.5) * height
            hatch = style.mac_hatch(settings.macs, mac)
            draw_speedup_bar(ax, centre, height, x, cpu_short, hatch, VALUE_PAD * xmax)
    ax.set_xlim(0.0, xmax)
    benchmark_rows(ax, rows)
    ax.set_xlabel(SPEEDUP_XLABEL)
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
        if capped:
            handles.append(Line2D([], [], linestyle="none", label=CAPPED_LABEL))
        style.legend_below(fig, extra=handles)
    style.save(fig, out, "speedup_overview")
    return data.sources(*drawn)


def draw_speedup_bar(
    ax: Axes, y: float, height: float, x: float, capped: bool, hatch: str, pad: float
) -> None:
    """A Metal speedup x as a bar from 0, centred on y, its value pad past
    its end."""
    ax.barh(y, x, height=height, **style.bar_look(style.METAL, hatch))
    text = (
        (f"{x:.0f}" if x >= 10 else f"{x:.1f}")
        + r"$\times$"
        + (CAPPED_MARK if capped else "")
    )
    ax.text(x + pad, y, text, ha="left", va="center", fontsize="small")


def cpu_capped(b: Benchmark, m: MacRun) -> bool:
    """Whether the Mac's CPU leg ran on fewer MPI ranks than its cores (the
    memory cap), which slows the CPU and so flatters the speedup."""
    return m.run.record["mpi_ranks"] < m.run.record["machine"]["cpu_cores"]


def metal_by_mac(settings: Settings, out: Path) -> list[dict[str, str | None]]:
    """Each benchmark's Metal wall time on its validation ensemble, one marker
    per Mac, grouped, log x."""
    rows = grouped_rows(settings)
    fig, (ax,) = style.figure(settings.layout, ROW_IN * len(rows) + LEGEND_IN)
    drawn, shown = [], set()
    for y, (_, bench) in enumerate(rows):
        if bench is None:
            continue
        b = data.benchmark(bench, settings)
        drawn.append(b)
        if b.cfg.kind == "conservation":
            continue
        for m in b.macs:
            ax.plot(
                m.run.metal["validation"]["wall_s"],
                y,
                linestyle="none",
                marker=style.mac_marker(settings.macs, m.mac),
                color=style.NEUTRAL,
                alpha=style.ALPHA,
            )
            shown.add(m.mac)
    ax.set_xscale("log")
    benchmark_rows(ax, rows)
    ax.set_xlabel(r"Metal wall time [s]")
    macs = [m for m in settings.macs if m in shown]
    style.legend_below(fig, macs=macs, all_macs=settings.macs)
    style.save(fig, out, "metal_by_mac")
    return data.sources(*drawn)


def benchmark_rows(ax: Axes, rows: list[tuple[str, str | None]]) -> None:
    """The y axis of grouped_rows: one row each, top to bottom, group
    headings in bold."""
    labels = [label if b else rf"\textbf{{{label}}}" for label, b in rows]
    ax.set_yticks(range(len(rows)), labels)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)


def scaling(settings: Settings, out: Path) -> list[dict[str, str | None]]:
    """Wall time against ensemble size (top) and the speedup (bottom), one
    column per benchmark."""
    names = settings.figures.scaling
    fig, axes = style.figure(
        settings.layout,
        2.9,
        nrows=2,
        ncols=len(names),
        sharex="col",
        height_ratios=[1.6, 1.0],
    )
    drawn = [data.benchmark(n, settings) for n in names]
    shown = set()
    for col, b in enumerate(drawn):
        top, bottom = axes[col], axes[len(names) + col]
        for m in b.macs:
            draw_scaling(top, bottom, b, m, settings)
            shown.add(m.mac)
        top.set_title(settings.short_name(b.name))
        bottom.set_xlabel(r"Particles")
        bottom.set_ylim(bottom=0)
    axes[0].set_ylabel(r"Wall time [s]")
    axes[len(names)].set_ylabel(r"Speedup")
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
