"""Throughput figures: the speedup of every benchmark, wall time against
ensemble size, and the Metal wall time of each Mac."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.lines import Line2D

import make_plots as mp
from paper_figures import data, style
from paper_figures.data import Benchmark, MacRun
from paper_figures.settings import Settings
from tooling.plotting import conservation as cons

CAPPED_LABEL = "hollow: CPU on fewer MPI ranks than cores (memory cap)"
ROW_IN = 0.16  # height of one row of the dot plots [in]
LEGEND_IN = 0.45  # room for the legend below the axes [in]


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
    """Every suite benchmark's speedup, one marker per Mac, grouped."""
    return dot_plot(
        settings,
        out,
        "speedup_overview",
        value=speedup,
        xlabel=r"Speedup, CPU wall time / Metal wall time",
        reference=1.0,
        hollow=(cpu_capped, CAPPED_LABEL),
    )


def cpu_capped(b: Benchmark, m: MacRun) -> bool:
    """Whether the Mac's CPU leg ran on fewer MPI ranks than its cores (the
    memory cap), which slows the CPU and so flatters the speedup."""
    return m.run.record["mpi_ranks"] < m.run.record["machine"]["cpu_cores"]


def metal_by_mac(settings: Settings, out: Path) -> list[dict[str, str | None]]:
    """Each benchmark's Metal wall time on its validation ensemble, per Mac."""
    return dot_plot(
        settings,
        out,
        "metal_by_mac",
        value=lambda b, m: (
            None
            if b.cfg.kind == "conservation"
            else m.run.metal["validation"]["wall_s"]
        ),
        xlabel=r"Metal wall time, validation ensemble [s]",
        reference=None,
        hollow=None,
    )


def dot_plot(
    settings: Settings,
    out: Path,
    name: str,
    value: Callable[[Benchmark, MacRun], float | None],
    xlabel: str,
    reference: float | None,
    hollow: tuple[Callable[[Benchmark, MacRun], bool], str] | None,
) -> list[dict[str, str | None]]:
    """One row per benchmark, grouped, one marker per Mac, log x.

    value(benchmark, mac_run) gives a marker's x, or None to leave it out;
    hollow, if given, is (which markers to draw hollow, legend text for them).
    """
    rows = grouped_rows(settings)
    fig, (ax,) = style.figure(settings.layout, ROW_IN * len(rows) + LEGEND_IN)
    drawn, shown, any_hollow = [], set(), False
    for y, (_, bench) in enumerate(rows):
        if bench is None:
            continue
        b = data.benchmark(bench, settings)
        drawn.append(b)
        for m in b.macs:
            x = value(b, m)
            if x is None:
                continue
            open_marker = hollow is not None and hollow[0](b, m)
            any_hollow |= open_marker
            ax.plot(
                x,
                y,
                linestyle="none",
                marker=style.marker(settings.macs, m.mac),
                color=style.NEUTRAL,
                markerfacecolor="none" if open_marker else style.NEUTRAL,
                alpha=style.ALPHA,
            )
            shown.add(m.mac)
    if reference is not None:
        ax.axvline(reference, color=style.NEUTRAL, linewidth=0.6)
    ax.set_xscale("log")
    labels = [label if b else rf"\textbf{{{label}}}" for label, b in rows]
    ax.set_yticks(range(len(rows)), labels)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel)
    macs = [m for m in settings.macs if m in shown]
    extra = []
    if hollow is not None and any_hollow:
        extra.append(
            Line2D(
                [],
                [],
                linestyle="none",
                marker="o",
                color=style.NEUTRAL,
                markerfacecolor="none",
                label=hollow[1],
            )
        )
    style.legend_below(
        fig,
        macs=[(m, None, style.marker(settings.macs, m)) for m in macs],
        extra=extra,
    )
    style.save(fig, out, name)
    return data.sources(*drawn)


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
        fig,
        backends=("cpu", "metal"),
        macs=[(m, style.linestyle(settings.macs, m), None) for m in macs],
    )
    style.save(fig, out, "scaling")
    return data.sources(*drawn)


def draw_scaling(
    top: Axes, bottom: Axes, b: Benchmark, m: MacRun, settings: Settings
) -> None:
    """A Mac's wall times and speedups on one benchmark's column."""
    n, t_cpu, t_gpu = scaling_points(b, m)
    ls = style.linestyle(settings.macs, m.mac)
    line = {"linestyle": ls, "alpha": style.ALPHA, "marker": "o"}
    top.loglog(n, t_cpu, color=style.CPU, lw=style.WIDTHS["cpu"], **line)
    top.loglog(n, t_gpu, color=style.METAL, lw=style.WIDTHS["metal"], **line)
    bottom.semilogx(n, t_cpu / t_gpu, color=style.NEUTRAL, **line)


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
