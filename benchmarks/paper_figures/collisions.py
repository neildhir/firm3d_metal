"""Collision figure: final-state distributions of one collisional benchmark,
and the shift in mean speed at tmax between traces, at upstream's tolerance
and at the tight one (tooling/analysis/collision_stats.py)."""

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.lines import Line2D

import make_plots as mp
from paper_figures import data, reference_cache, style
from paper_figures.agreement import Interval, record
from paper_figures.data import Benchmark, MacRun
from paper_figures.settings import Settings
from tooling.analysis import collision_stats as cs
from tooling.common import lost_mask
from tooling.plotting.common import warn

HEIGHT_IN = 3.6  # the whole figure [in]
SHIFT_SCALE = 1e4  # speed shifts are plotted in units of 1e-4 v0
VARIABLES = {  # collision_stats.VARIABLES key -> x label
    "v": r"Speed at $t_\mathrm{max}$, $v/v_0$",
    "xi": r"Pitch at $t_\mathrm{max}$, $v_\parallel/v$",
    "s": r"Flux label at $t_\mathrm{max}$, $s$",
}


def collisions(settings: Settings, out: Path) -> list[dict[str, str | None]]:
    """Distributions (top) and mean-speed shifts (bottom)."""
    fig = plt.figure(figsize=(settings.layout.text_width_in, HEIGHT_IN))
    axes = fig.subplot_mosaic([list(VARIABLES), ["shift"] * len(VARIABLES)])
    dist = data.benchmark(settings.figures.collision_distributions, settings)
    with_cuda = draw_distributions([axes[k] for k in VARIABLES], dist, settings)
    shifts = [data.benchmark(n, settings) for n in settings.figures.collision_shifts]
    legend = draw_shifts(axes["shift"], shifts, settings)
    macs = [m.mac for m in dist.macs]
    style.legend_below(
        fig,
        backends=("cpu", "metal", "cuda") if with_cuda else ("cpu", "metal"),
        macs=[(m, style.linestyle(settings.macs, m), None) for m in macs],
        extra=legend,
        ncols=3,
    )
    style.save(fig, out, "collisions")
    return data.sources(dist, *[b for b in shifts if b is not dist])


def draw_distributions(
    axes: list[Axes],
    b: Benchmark,
    settings: Settings,
    keys: tuple[str, ...] = tuple(VARIABLES),
) -> bool:
    """Histograms of each variable (keys) over each trace's confined
    particles, one axes each; whether CUDA's trace was drawn."""
    tmax, v0 = b.cfg.ensemble().tmax_s, b.cfg.particle.velocity
    curves = []  # (final states, backend, line style)
    for m in b.macs:
        ls = style.linestyle(settings.macs, m.mac)
        curves += [
            (data.final_states(m, "cpu"), "cpu", ls),
            (data.final_states(m, "metal"), "metal", ls),
        ]
    variables = [confined_variables(states, tmax, v0) for states, _, _ in curves]
    drew_cuda = False
    for ax, key in zip(axes, keys, strict=True):
        pooled = np.concatenate([v[key] for v in variables])

        def cuda_histogram(key: str = key, pooled: np.ndarray = pooled) -> dict:
            x = confined_variables(data.cuda_collisional(b), tmax, v0)[key]
            edges = np.linspace(
                min(pooled.min(), x.min()),
                max(pooled.max(), x.max()),
                mp.DISTRIBUTION_BINS + 1,
            )
            density, _ = np.histogram(x, edges, density=True)
            return {"edges": edges.tolist(), "density": density.tolist()}

        hist = reference_cache.get(b, f"histogram/{key}", cuda_histogram)
        bins: list[float] = (
            np.linspace(pooled.min(), pooled.max(), mp.DISTRIBUTION_BINS + 1).tolist()
            if hist is None
            else hist["edges"]
        )
        for v, (_, leg, ls) in zip(variables, curves, strict=True):
            ax.hist(
                v[key],
                bins=bins,
                density=True,
                histtype="step",
                color=style.BACKENDS[leg][1],
                lw=style.WIDTHS[leg],
                linestyle=ls,
                alpha=style.ALPHA,
            )
        if hist is not None:  # last and thinnest, over the others
            ax.stairs(
                hist["density"],
                bins,
                color=style.CUDA,
                lw=style.WIDTHS["cuda"],
                alpha=style.ALPHA,
            )
            drew_cuda = True
        ax.set_xlabel(VARIABLES[key])
    axes[0].set_ylabel(r"Probability density")
    axes[0].set_title(settings.short_name(b.name), loc="left")
    return drew_cuda


def confined_variables(
    states: np.ndarray, tmax: float, v0: float
) -> dict[str, np.ndarray]:
    """collision_stats.final_variables of the particles confined at tmax."""
    return cs.final_variables(states[~lost_mask(states[:, 0], tmax)], v0)


def draw_shifts(ax: Axes, benches: list[Benchmark], settings: Settings) -> list[Line2D]:
    """Paired shift in mean v/v0, with its interval, per benchmark; the
    legend's handles."""
    study = cuda_100k_shifts(settings)
    legend: dict[str, Line2D] = {}
    for y, b in enumerate(benches):
        found = shifts(b, settings) + study.get(b.name, [])
        offsets = np.linspace(-0.25, 0.25, len(found)) if len(found) > 1 else [0.0]
        for dy, iv in zip(offsets, found, strict=True):
            lo, hi = iv.ci
            ax.errorbar(
                SHIFT_SCALE * iv.change,
                y + dy,
                xerr=[
                    [SHIFT_SCALE * (iv.change - lo)],
                    [SHIFT_SCALE * (hi - iv.change)],
                ],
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
    ax.set_yticks(range(len(benches)), [settings.short_name(b.name) for b in benches])
    ax.set_ylim(len(benches) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(
        r"Shift in mean $v/v_0$ at $t_\mathrm{max}$, first named minus second "
        r"[$10^{-4}$]"
    )
    return list(legend.values())


def shifts(b: Benchmark, settings: Settings) -> list[Interval]:
    """A benchmark's mean-speed shifts: Metal against CPU (each Mac), and
    against CUDA double where its reference data are here."""
    tmax, v0 = b.cfg.ensemble().tmax_s, b.cfg.particle.velocity
    found = []
    for m in b.macs:
        cpu, metal = data.final_states(m, "cpu"), data.final_states(m, "metal")
        found.append(
            speed_interval(
                cs.compare(cpu, metal, tmax, v0),
                f"Metal ({m.mac.label}) vs CPU",
                style.METAL,
                style.marker(settings.macs, m.mac),
            )
        )
    n = b.cfg.ensemble().nparticles
    for m in b.macs:

        def metal_vs_double(m: MacRun = m) -> dict[str, Any]:
            c = cs.compare(
                data.cuda_collisional(b), data.final_states(m, "metal"), tmax, v0
            )
            v = c.variables["v"]
            return record(v.mean_shift, v.mean_shift_ci)

        rec = reference_cache.get(b, f"speed-shift/{m.mac.key}", metal_vs_double)
        if rec is not None:
            label = f"Metal ({m.mac.label}) vs CUDA double, {n:,}"
            found.append(Interval.recorded(rec, label, style.CUDA, "s"))
    return found


def speed_interval(
    c: cs.FinalStateComparison, label: str, color: str, marker: str
) -> Interval:
    """A final-state comparison's shift in mean v/v0, as an interval."""
    v = c.variables["v"]
    return Interval(label, v.mean_shift, v.mean_shift_ci, color, marker)


def cuda_100k_shifts(settings: Settings) -> dict[str, list[Interval]]:
    """By benchmark, the cuda-100k study's Metal-vs-CUDA-double speed shift."""
    found: dict[str, list[Interval]] = {}
    for folder in settings.figures.cuda_100k:
        path = data.study_folder(folder) / "summary.json"
        if not path.is_file():
            warn(f"{path}: not found; the 100,000-particle shifts are left out")
            continue
        mac = data.study_mac(data.study_folder(folder), settings).label
        for bench, case in json.loads(path.read_text()).items():
            for d in case["distributions"]:
                if (d["a"], d["b"]) == ("CUDA double", "Metal single"):
                    v = d["variables"]["v"]
                    found.setdefault(bench, []).append(
                        Interval(
                            f"Metal ({mac}) vs CUDA double, 100,000",
                            v["mean_shift"],
                            tuple(v["mean_shift_ci"]),
                            style.CUDA,
                            "D",
                        )
                    )
    return found
