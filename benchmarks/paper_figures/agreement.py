"""Loss figures: loss fraction against time, and the change in markers lost
between traces, marker by marker (tooling/analysis/physics_check.py)."""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.lines import Line2D

from paper_figures import data, reference_cache, style
from paper_figures.data import Benchmark, MacRun
from paper_figures.settings import Settings
from tooling.analysis import physics_check as phys
from tooling.plotting.common import warn

PANEL_IN = 1.75  # height of one row of loss-curve panels [in]
LEGEND_IN = 0.45  # room for the legend below the axes [in]
ROW_IN = 0.42  # height of one benchmark's row in the forest plot [in]
PERCENT = 100.0  # the loss changes are drawn in per cent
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
    shown = {m.mac for b in drawn for m in b.macs}
    with_cuda = False
    for ax, b in zip(axes, drawn, strict=False):
        with_cuda |= draw_loss_curves(ax, b, settings, several=len(shown) > 1)
        ax.set_title(settings.short_name(b.name))
    for ax in axes[len(drawn) :]:
        ax.set_visible(False)
    for ax in axes[: len(drawn)]:
        ax.set_xlabel(r"Time [s]")
    for ax in axes[::COLUMNS]:
        ax.set_ylabel(r"Fraction lost")
    macs = [m for m in settings.macs if m in shown]
    style.legend_below(
        fig,
        backends=("cpu", "metal", "cuda") if with_cuda else ("cpu", "metal"),
        macs=macs if len(macs) > 1 else (),
        all_macs=settings.macs,
    )
    style.save(fig, out, "loss_curves")
    return data.sources(*drawn)


def draw_loss_curves(ax: Axes, b: Benchmark, settings: Settings, several: bool) -> bool:
    """One benchmark's loss curves, Macs marked if several are shown;
    whether CUDA's was drawn."""
    tmax = b.cfg.ensemble().tmax_s
    for m in b.macs:
        for leg in ("cpu", "metal"):
            times, lost = data.loss_curve(data.final_states(m, leg, 5), tmax)
            ax.step(
                times,
                lost,
                where="post",
                **style.trace(leg, settings.macs, m.mac, several),
            )

    def cuda_curve() -> dict[str, list[float]]:
        times, lost = data.loss_curve(data.cuda_trace(b, "double"), tmax)
        return {"times": times.tolist(), "fraction": lost.tolist()}

    curve = reference_cache.get(b, "loss-curve", cuda_curve)
    if curve is not None:
        ax.step(
            curve["times"],
            curve["fraction"],
            where="post",
            **style.backend("cuda"),
            alpha=style.ALPHA,
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    return curve is not None


@dataclass(frozen=True)
class Interval:
    """One comparison's relative change in markers lost, b against a."""

    label: str  # legend text
    change: float
    ci: tuple[float, float]  # 95% (physics_check.CONFIDENCE)
    color: str
    marker: str
    hollow: bool = False  # an open marker: tells it apart without colour

    @classmethod
    def recorded(
        cls,
        record: dict[str, Any],
        label: str,
        color: str,
        marker: str,
        hollow: bool = False,
    ) -> "Interval":
        """An interval from its record (record)."""
        return cls(label, record["change"], tuple(record["ci"]), color, marker, hollow)

    def style(self) -> dict[str, Any]:
        """Its marker and colours, for errorbar and its legend handle."""
        return {
            "color": self.color,
            "marker": self.marker,
            "markerfacecolor": "none" if self.hollow else self.color,
        }


def draw_forest(ax: Axes, rows: list[list[Interval]], scale: float) -> list[Line2D]:
    """Each row's intervals stacked about its y, x scaled by scale; the
    legend's handles, one per label."""
    legend: dict[str, Line2D] = {}
    for y, found in enumerate(rows):
        offsets = np.linspace(-0.25, 0.25, len(found)) if len(found) > 1 else [0.0]
        for dy, iv in zip(offsets, found, strict=True):
            lo, hi = iv.ci
            ax.errorbar(
                scale * iv.change,
                y + dy,
                xerr=[[scale * (iv.change - lo)], [scale * (hi - iv.change)]],
                linestyle="none",
                capsize=1.5,
                elinewidth=0.8,
                **iv.style(),
            )
            legend.setdefault(iv.label, Line2D([], [], label=iv.label, **iv.style()))
    ax.axvline(0.0, color=style.NEUTRAL, linewidth=0.6)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    return list(legend.values())


def record(change: float, ci: tuple[float, float]) -> dict[str, Any]:
    """A change and its interval, as reference_cache records them."""
    return {"change": float(change), "ci": [float(ci[0]), float(ci[1])]}


def loss_agreement(settings: Settings, out: Path) -> list[dict[str, str | None]]:
    """Change in markers lost, with its interval, per benchmark: Metal
    against CPU (each Mac), Metal against CUDA double, and CUDA single
    against CUDA double, the change roundoff alone makes."""
    drawn = [data.benchmark(n, settings) for n in settings.figures.loss_agreement]
    study = cuda_100k_comparisons(settings)
    rows = [(b, intervals(b, settings, study.get(b.name, []))) for b in drawn]
    fig, (ax,) = style.figure(settings.layout, ROW_IN * len(rows) + LEGEND_IN)
    handles = draw_forest(ax, [found for _, found in rows], PERCENT)
    ax.set_yticks(range(len(rows)), [settings.short_name(b.name) for b, _ in rows])
    ax.set_xlabel(r"Change in markers lost, first named against second [\%]")
    style.legend_below(fig, extra=handles, ncols=2)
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
                style.mac_marker(settings.macs, m.mac),
            )
        )
    for m in b.macs:

        def metal_vs_double(m: MacRun = m) -> dict[str, Any]:
            c = phys.compare(
                data.cuda_trace(b, "double"), data.final_states(m, "metal", 5), tmax
            )
            return record(c.loss_change, c.loss_change_ci)

        rec = reference_cache.get(b, f"metal-vs-double/{m.mac.key}", metal_vs_double)
        if rec is not None:
            label = f"Metal ({m.mac.label}) vs CUDA double, {n:,}"
            found.append(Interval.recorded(rec, label, style.CUDA, "s"))

    def single_vs_double() -> dict[str, Any]:
        c = phys.compare(
            data.cuda_trace(b, "double"), data.cuda_trace(b, "single"), tmax
        )
        return record(c.loss_change, c.loss_change_ci)

    rec = reference_cache.get(b, "single-vs-double", single_vs_double)
    if rec is not None:
        label = f"CUDA single vs CUDA double, {n:,}"
        found.append(Interval.recorded(rec, label, style.NEUTRAL, "s", hollow=True))
    return found + study


def interval(c: phys.Comparison, label: str, color: str, marker: str) -> Interval:
    """A physics_check comparison as a forest-plot interval."""
    return Interval(label, c.loss_change, c.loss_change_ci, color, marker)


def cuda_100k_comparisons(settings: Settings) -> dict[str, list[Interval]]:
    """By benchmark, the cuda-100k study's Metal-vs-CUDA-double and
    CUDA-single-vs-double changes (its summary.json), each study folder's."""
    found: dict[str, list[Interval]] = {}
    pairs = {  # (a, b) -> colour, marker, hollow, legend text
        ("CUDA double", "Metal single"): (
            style.CUDA,
            "D",
            False,
            "Metal ({mac}) vs CUDA double",
        ),
        ("CUDA double", "CUDA single"): (
            style.NEUTRAL,
            "D",
            True,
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
                    color, marker, hollow, text = pairs[(c["a"], c["b"])]
                    found.setdefault(bench, []).append(
                        Interval(
                            f"{text.format(mac=mac)}, {CUDA_100K}",
                            c["loss_change"],
                            tuple(c["loss_change_ci"]),
                            color,
                            marker,
                            hollow,
                        )
                    )
    return found
