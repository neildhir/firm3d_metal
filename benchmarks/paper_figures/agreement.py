"""Loss figures: loss fraction against time, and the change in markers lost
between traces, marker by marker (tooling/analysis/physics_check.py)."""

import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from paper_figures import data, reference_cache, style
from paper_figures.data import Benchmark, MacRun
from paper_figures.settings import Mac, Settings
from tooling.analysis import physics_check as phys
from tooling.plotting.common import warn

CELL_IN = 3.1  # height of one row of loss-curve cells, main and foot panels [in]
LEGEND_IN = 0.45  # room for the legend below the axes [in]
FOREST_ROW_IN = 0.26  # height of one benchmark's row in the loss-agreement figure [in]
FOREST_EXTRA_IN = 0.85  # its titles, axis labels and legend [in]
NOISE_ALPHA = 0.18  # of the band CUDA single against double spans
NOISE_HALF_HEIGHT = 0.38  # of that band, in rows
PERCENT = 100.0  # the loss changes are drawn in per cent
COLUMNS = 3  # loss-curve panels per row
CUDA_100K = "100,000"  # how the figures name the cuda-100k study's ensembles


def loss_curves(settings: Settings, out: Path) -> list[dict[str, str | None]]:
    """Loss fraction against time, CPU then Metal then CUDA double drawn
    over one another (style.stacked), and below it Metal's minus CPU's, one
    cell per benchmark; the legend fills a spare cell, if there is one."""
    names = settings.figures.loss_curves
    nrows = math.ceil(len(names) / COLUMNS)
    full = nrows * COLUMNS == len(names)  # no spare cell: the legend goes below
    fig, grid = style.cells(
        settings.layout,
        len(names),
        COLUMNS,
        CELL_IN * nrows + (LEGEND_IN if full else 0.0),
    )
    drawn = [data.benchmark(n, settings) for n in names]
    shown = {m.mac for b in drawn for m in b.macs}
    several = len(shown) > 1
    with_cuda = with_noise = False

    def look(leg: str, mac: Mac | None) -> dict[str, Any]:
        if several and mac is not None:
            return style.stacked(leg, style.mac_marker(settings.macs, mac))
        return style.stacked(leg)

    for (top, foot), b in zip(grid, drawn, strict=False):
        with_cuda |= draw_loss_curves(top, b, look)
        with_noise |= draw_loss_difference(foot, b, settings, several)
        top.set_title(settings.short_name(b.name))
        foot.set_xlabel(r"Time [s]")
    for top, foot in grid[::COLUMNS]:
        top.set_ylabel(r"Fraction lost")
        foot.set_ylabel(r"Metal $-$ CPU")
    backends = ("cpu", "metal", "cuda") if with_cuda else ("cpu", "metal")
    handles: list[Artist] = [
        Line2D(
            [], [], label=style.BACKENDS[b][0], **style.legend_line(style.stacked(b))
        )
        for b in backends
    ]
    if with_noise:
        handles.append(LOSS_NOISE_PATCH)
    if several:
        handles += [
            Line2D(
                [],
                [],
                color=style.NEUTRAL,
                linestyle="none",
                marker=style.mac_marker(settings.macs, m),
                label=m.label,
            )
            for m in settings.macs
            if m in shown
        ]
    spare = grid[len(drawn) :]
    for top, foot in spare:
        top.axis("off")
        foot.axis("off")
    if spare:
        style.legend_in(spare[0][0], handles)
    else:
        style.legend_below(fig, extra=handles)
    style.save(fig, out, "loss_curves")
    return data.sources(*drawn)


def draw_loss_curves(
    ax: Axes,
    b: Benchmark,
    look: Callable[[str, Mac | None], dict[str, Any]],
) -> bool:
    """One benchmark's loss curves, CPU then Metal per Mac, then CUDA
    double's, each in look(leg, its Mac, None for CUDA); whether CUDA's was
    drawn."""
    tmax = b.cfg.ensemble().tmax_s
    for m in b.macs:
        for leg, (times, lost) in backend_loss_curves(m, tmax).items():
            ax.step(times, lost, where="post", **look(leg, m.mac))

    def cuda_curve() -> dict[str, list[float]]:
        times, lost = data.loss_curve(data.cuda_trace(b, "double"), tmax)
        return {"times": times.tolist(), "fraction": lost.tolist()}

    curve = reference_cache.get(b, "loss-curve", cuda_curve)
    if curve is not None:
        ax.step(curve["times"], curve["fraction"], where="post", **look("cuda", None))
    ax.set_xscale("log")
    ax.set_yscale("log")
    return curve is not None


def draw_loss_difference(
    ax: Axes, b: Benchmark, settings: Settings, several: bool
) -> bool:
    """Each Mac's Metal loss curve minus its CPU's, black, the Mac's marker
    on it if several are shown, over a line at zero and, where CUDA ran the
    benchmark, a grey band of plus and minus CUDA single's minus double's:
    the difference roundoff alone makes on the same particles. Whether the
    band was drawn."""
    tmax = b.cfg.ensemble().tmax_s

    def noise() -> dict[str, list[float]]:
        double, single = (
            data.loss_curve(data.cuda_trace(b, p), tmax) for p in ("double", "single")
        )
        times, change = data.loss_difference(double, single)
        return {"times": times.tolist(), "change": change.tolist()}

    band = reference_cache.get(b, "loss-noise", noise)
    if band is not None:
        half = np.abs(band["change"])
        ax.fill_between(
            band["times"],
            -half,
            half,
            step="post",
            color=style.NEUTRAL,
            alpha=NOISE_ALPHA,
            linewidth=0,
        )
    for m in b.macs:
        curves = backend_loss_curves(m, tmax)
        times, change = data.loss_difference(curves["cpu"], curves["metal"])
        marker = (
            {
                "marker": style.mac_marker(settings.macs, m.mac),
                "markevery": style.SPARSE_MARKERS,
            }
            if several
            else {}
        )
        ax.step(
            times,
            change,
            where="post",
            color=style.NEUTRAL,
            lw=style.BACKENDS["metal"][3] * style.STACK_WIDTH,
            **marker,
        )
    ax.axhline(0.0, color=style.NEUTRAL, linewidth=style.FAINT_WIDTH, alpha=style.FAINT)
    return band is not None


def backend_loss_curves(
    m: MacRun, tmax: float
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """A Mac's CPU and Metal loss curves (data.loss_curve), by leg."""
    return {
        leg: data.loss_curve(data.final_states(m, leg, 5), tmax)
        for leg in ("cpu", "metal")
    }


LOSS_NOISE_PATCH = Patch(
    facecolor=style.NEUTRAL,
    alpha=NOISE_ALPHA,
    label=r"$\pm$ CUDA FP32 $-$ FP64",
)
NOISE_PATCH = Patch(
    facecolor=style.NEUTRAL,
    alpha=NOISE_ALPHA,
    label="CUDA single vs CUDA double, same particles: roundoff alone",
)


def record(change: float, ci: tuple[float, float]) -> dict[str, Any]:
    """A change and its interval, as reference_cache records them."""
    return {"change": float(change), "ci": [float(ci[0]), float(ci[1])]}


def loss_agreement(settings: Settings, out: Path) -> list[dict[str, str | None]]:
    """Change in particles lost, with its interval, per benchmark (rows), one
    panel per comparison: Metal against CPU on the same Mac, against CUDA
    double on the suite's ensemble, and on all of upstream's 100,000. Behind
    each row, the band CUDA single against CUDA double spans on the same
    particles: the change roundoff alone makes."""
    drawn = [data.benchmark(n, settings) for n in settings.figures.loss_agreement]
    columns = [
        c for c in (vs_cpu(drawn), vs_cuda(drawn), vs_cuda_100k(settings)) if c.points
    ]
    names = [b.name for b in drawn]
    fig, axes = style.figure(
        settings.layout,
        FOREST_ROW_IN * len(names) + FOREST_EXTRA_IN,
        ncols=len(columns),
        sharex=True,
        sharey=True,
    )
    for ax, column in zip(axes, columns, strict=True):
        draw_column(ax, column, names, settings, PERCENT)
        ax.set_title(column.title)
    axes[len(axes) // 2].set_xlabel(
        r"Change in particles lost, Metal against the reference [\%]"
    )
    axes[0].set_yticks(range(len(names)), [settings.short_name(n) for n in names])
    shown = {mac for c in columns for found in c.points.values() for mac, _ in found}
    macs = [m for m in settings.macs if m in shown]
    style.legend_below(
        fig,
        macs=macs if len(macs) > 1 else (),
        all_macs=settings.macs,
        extra=[NOISE_PATCH] if any(c.noise for c in columns) else [],
    )
    style.save(fig, out, "loss_agreement")
    return data.sources(*drawn)


@dataclass(frozen=True)
class Change:
    """A relative change in markers lost, b against a, and its 95% interval
    (physics_check.CONFIDENCE)."""

    change: float
    ci: tuple[float, float]

    @classmethod
    def recorded(cls, rec: dict[str, Any]) -> "Change":
        """A change from its record (record)."""
        return cls(rec["change"], (rec["ci"][0], rec["ci"][1]))


@dataclass(frozen=True)
class Column:
    """One comparison of the loss-agreement figure, by benchmark: the Metal
    runs' changes, by Mac, and CUDA single against double on the same
    particles."""

    title: str
    points: dict[str, list[tuple[Mac, Change]]]
    noise: dict[str, Change]


def draw_column(
    ax: Axes, column: Column, names: list[str], settings: Settings, scale: float
) -> None:
    """One comparison's intervals, x scaled by scale, a row per benchmark
    (Macs side by side), each over its row's noise band."""
    for y, name in enumerate(names):
        noise = column.noise.get(name)
        if noise is not None:
            lo, hi = noise.ci
            ax.fill_betweenx(
                [y - NOISE_HALF_HEIGHT, y + NOISE_HALF_HEIGHT],
                scale * lo,
                scale * hi,
                color=style.NEUTRAL,
                alpha=NOISE_ALPHA,
                lw=0,
            )
        found = column.points.get(name, [])
        offsets = (
            np.linspace(-0.2, 0.2, len(found)) if len(found) > 1 else [0.0] * len(found)
        )
        for dy, (mac, c) in zip(offsets, found, strict=True):
            lo, hi = c.ci
            ax.errorbar(
                scale * c.change,
                y + dy,
                xerr=[[scale * (c.change - lo)], [scale * (hi - c.change)]],
                color=style.NEUTRAL,
                marker=style.mac_marker(settings.macs, mac),
                linestyle="none",
                capsize=1.5,
                elinewidth=0.8,
            )
    ax.axvline(0.0, color=style.NEUTRAL, linewidth=0.6)
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)


def vs_cpu(drawn: list[Benchmark]) -> Column:
    """Metal against the CPU on the same Mac, each benchmark's runs; behind
    them CUDA single against double on the same ensemble, where recorded."""
    points = {
        b.name: [
            (
                m.mac,
                change(
                    data.final_states(m, "cpu", 5), data.final_states(m, "metal", 5), b
                ),
            )
            for m in b.macs
        ]
        for b in drawn
    }
    return Column("Metal vs CPU\n(same Mac)", points, suite_noise(drawn))


def vs_cuda(drawn: list[Benchmark]) -> Column:
    """Metal against CUDA double on the suite's ensemble, where recorded."""
    points: dict[str, list[tuple[Mac, Change]]] = {}
    for b in drawn:
        for m in b.macs:

            def metal_vs_double(m: MacRun = m, b: Benchmark = b) -> dict[str, Any]:
                c = change(
                    data.cuda_trace(b, "double"), data.final_states(m, "metal", 5), b
                )
                return record(c.change, c.ci)

            rec = reference_cache.get(
                b, f"metal-vs-double/{m.mac.key}", metal_vs_double
            )
            if rec is not None:
                points.setdefault(b.name, []).append((m.mac, Change.recorded(rec)))
    return Column(
        "Metal vs CUDA double\n(suite's particles)", points, suite_noise(drawn)
    )


def suite_noise(drawn: list[Benchmark]) -> dict[str, Change]:
    """CUDA single against CUDA double on the suite's ensemble, by benchmark,
    where recorded."""
    noise = {}
    for b in drawn:

        def single_vs_double(b: Benchmark = b) -> dict[str, Any]:
            c = change(data.cuda_trace(b, "double"), data.cuda_trace(b, "single"), b)
            return record(c.change, c.ci)

        rec = reference_cache.get(b, "single-vs-double", single_vs_double)
        if rec is not None:
            noise[b.name] = Change.recorded(rec)
    return noise


def change(a: np.ndarray, b_states: np.ndarray, b: Benchmark) -> Change:
    """The change in markers lost, b_states against a, at the benchmark's
    tmax (physics_check.compare)."""
    c = phys.compare(a, b_states, b.cfg.ensemble().tmax_s)
    return Change(c.loss_change, c.loss_change_ci)


def vs_cuda_100k(settings: Settings) -> Column:
    """Metal against CUDA double on all 100,000 particles of upstream's
    runs, and CUDA single against double there, by benchmark: the cuda-100k
    study's summary.json in each of its result folders."""
    points: dict[str, list[tuple[Mac, Change]]] = {}
    noise: dict[str, Change] = {}
    for folder in settings.figures.cuda_100k:
        path = data.study_folder(folder) / "summary.json"
        if not path.is_file():
            warn(f"{path}: not found; the 100,000-particle comparisons are left out")
            continue
        mac = data.study_mac(data.study_folder(folder), settings)
        for bench, case in json.loads(path.read_text()).items():
            for c in case["comparisons"]:
                found = Change(c["loss_change"], tuple(c["loss_change_ci"]))
                if (c["a"], c["b"]) == ("CUDA double", "Metal single"):
                    points.setdefault(bench, []).append((mac, found))
                elif (c["a"], c["b"]) == ("CUDA double", "CUDA single"):
                    noise[bench] = found
    return Column(f"Metal vs CUDA double\n({CUDA_100K} particles)", points, noise)
