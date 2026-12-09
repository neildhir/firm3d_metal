"""Loss figures: loss fraction against time, and the change in markers lost
between traces, marker by marker (tooling/analysis/physics_check.py)."""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.lines import Line2D

from paper_figures import data, style
from paper_figures.data import Benchmark
from paper_figures.settings import Settings
from tooling.analysis import physics_check as phys
from tooling.plotting.common import warn

PANEL_IN = 1.75  # height of one row of loss-curve panels [in]
LEGEND_IN = 0.45  # room for the legend below the axes [in]
ROW_IN = 0.42  # height of one benchmark's row in the forest plot [in]
COLUMNS = 3  # loss-curve panels per row
CUDA_100K = "100,000"  # how the forest plot names the cuda-100k study's ensembles


def loss_curves(settings: Settings, out: Path) -> list[dict[str, str | None]]:
    """Loss fraction against time: CPU, Metal and CUDA double, per benchmark."""
    names = settings.figures.loss_curves
    nrows = math.ceil(len(names) / COLUMNS)
    fig, axes = style.figure(
        settings.layout, PANEL_IN * nrows + LEGEND_IN, nrows=nrows, ncols=COLUMNS
    )
    drawn = [data.benchmark(n, settings) for n in names]
    with_cuda, shown = False, set()
    for ax, b in zip(axes, drawn, strict=False):
        with_cuda |= draw_loss_curves(ax, b, settings)
        shown |= {m.mac for m in b.macs}
        ax.set_title(settings.short_name(b.name))
    for ax in axes[len(drawn) :]:
        ax.set_visible(False)
    for ax in axes[: len(drawn)]:
        ax.set_xlabel(r"time [s]")
    for ax in axes[::COLUMNS]:
        ax.set_ylabel(r"fraction lost")
    macs = [m for m in settings.macs if m in shown]
    style.legend_below(
        fig,
        backends=("cpu", "metal", "cuda") if with_cuda else ("cpu", "metal"),
        macs=[(m, style.linestyle(settings.macs, m), None) for m in macs],
    )
    style.save(fig, out, "loss_curves")
    return data.sources(*drawn)


def draw_loss_curves(ax: Axes, b: Benchmark, settings: Settings) -> bool:
    """One benchmark's loss curves; whether CUDA's was drawn."""
    tmax = b.cfg.ensemble().tmax_s
    for m in b.macs:
        ls = style.linestyle(settings.macs, m.mac)
        for leg, color in (("cpu", style.CPU), ("metal", style.METAL)):
            times, lost = data.loss_curve(data.final_states(m, leg, 5), tmax)
            ax.step(
                times, lost, where="post", color=color, linestyle=ls, alpha=style.ALPHA
            )
    traces = data.cuda_traces(b)
    if traces is not None:
        times, lost = data.loss_curve(traces.traces["double"], tmax)
        ax.step(times, lost, where="post", color=style.CUDA, alpha=style.ALPHA)
    ax.set_xscale("log")
    ax.set_yscale("log")
    return traces is not None


@dataclass(frozen=True)
class Interval:
    """One comparison's relative change in markers lost, b against a."""

    label: str  # legend text
    change: float
    ci: tuple[float, float]  # 95% (physics_check.CONFIDENCE)
    color: str
    marker: str


def loss_agreement(settings: Settings, out: Path) -> list[dict[str, str | None]]:
    """Change in markers lost, with its interval, per benchmark: Metal
    against CPU (each Mac), Metal against CUDA double, and CUDA single
    against CUDA double, the change roundoff alone makes."""
    drawn = [data.benchmark(n, settings) for n in settings.figures.loss_agreement]
    study = cuda_100k_comparisons(settings)
    rows = [(b, intervals(b, settings, study.get(b.name, []))) for b in drawn]
    fig, (ax,) = style.figure(settings.layout, ROW_IN * len(rows) + LEGEND_IN)
    legend: dict[str, Line2D] = {}
    for y, (_, found) in enumerate(rows):
        offsets = np.linspace(-0.25, 0.25, len(found)) if len(found) > 1 else [0.0]
        for dy, iv in zip(offsets, found, strict=True):
            lo, hi = iv.ci
            ax.errorbar(
                100 * iv.change,
                y + dy,
                xerr=[[100 * (iv.change - lo)], [100 * (hi - iv.change)]],
                fmt=iv.marker,
                color=iv.color,
                capsize=1.5,
                elinewidth=0.8,
            )
            legend.setdefault(
                iv.label,
                Line2D([], [], color=iv.color, marker=iv.marker, label=iv.label),
            )
    ax.axvline(0.0, color=style.NEUTRAL, linewidth=0.6)
    ax.set_yticks(range(len(rows)), [settings.short_name(b.name) for b, _ in rows])
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(r"change in markers lost, first named against second [\%]")
    style.legend_below(fig, extra=list(legend.values()), ncols=2)
    style.save(fig, out, "loss_agreement")
    return data.sources(*drawn)


def intervals(
    b: Benchmark, settings: Settings, study: list[Interval]
) -> list[Interval]:
    """A benchmark's comparisons, those of the cuda-100k study last."""
    tmax = b.cfg.ensemble().tmax_s
    n = b.cfg.ensemble().nparticles
    found = []
    for m in b.macs:
        c = phys.compare(
            data.final_states(m, "cpu", 5), data.final_states(m, "metal", 5), tmax
        )
        found.append(
            interval(
                c,
                f"Metal ({m.mac.label}) vs CPU",
                style.METAL,
                style.marker(settings.macs, m.mac),
            )
        )
    traces = data.cuda_traces(b)
    if traces is not None:
        double, single = traces.traces["double"], traces.traces["single"]
        for m in b.macs:
            c = phys.compare(double, data.final_states(m, "metal", 5), tmax)
            label = f"Metal ({m.mac.label}) vs CUDA double, {n:,}"
            found.append(interval(c, label, style.CUDA, "s"))
        c = phys.compare(double, single, tmax)
        found.append(
            interval(c, f"CUDA single vs CUDA double, {n:,}", style.NEUTRAL, "s")
        )
    return found + study


def interval(c: phys.Comparison, label: str, color: str, marker: str) -> Interval:
    """A physics_check comparison as a forest-plot interval."""
    return Interval(label, c.loss_change, c.loss_change_ci, color, marker)


def cuda_100k_comparisons(settings: Settings) -> dict[str, list[Interval]]:
    """By benchmark, the cuda-100k study's Metal-vs-CUDA-double and
    CUDA-single-vs-double changes (its summary.json), each study folder's."""
    found: dict[str, list[Interval]] = {}
    pairs = {
        ("CUDA double", "Metal single"): (
            style.CUDA,
            "D",
            "Metal ({mac}) vs CUDA double",
        ),
        ("CUDA double", "CUDA single"): (
            style.NEUTRAL,
            "D",
            "CUDA single vs CUDA double",
        ),
    }
    for folder in settings.figures.cuda_100k:
        path = data.study_folder(folder) / "summary.json"
        if not path.is_file():
            warn(f"{path}: not found; the 100,000-particle comparisons are left out")
            continue
        mac = data.study_mac(data.study_folder(folder), settings).label
        for bench, case in json.loads(path.read_text()).items():
            for c in case["comparisons"]:
                if (c["a"], c["b"]) in pairs:
                    color, marker, text = pairs[(c["a"], c["b"])]
                    found.setdefault(bench, []).append(
                        Interval(
                            f"{text.format(mac=mac)}, {CUDA_100K}",
                            c["loss_change"],
                            tuple(c["loss_change_ci"]),
                            color,
                            marker,
                        )
                    )
    return found
