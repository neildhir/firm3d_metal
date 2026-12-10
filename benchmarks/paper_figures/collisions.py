"""Collision figure: final-state distributions of one collisional benchmark,
and the shift in mean speed at tmax between traces, at upstream's tolerance
and at the tight one (tooling/analysis/collision_stats.py)."""

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

import make_plots as mp
from paper_figures import data, reference_cache, style
from paper_figures.agreement import Change, Column, draw_column, record
from paper_figures.data import Benchmark, MacRun
from paper_figures.settings import Mac, Settings
from tooling.analysis import collision_stats as cs
from tooling.common import lost_mask
from tooling.plotting.common import step_density, step_histogram
from tooling.plotting.common import warn

HISTOGRAM_IN = 1.5  # height of the distributions' row [in]
SHIFT_ROW_IN = 0.3  # height of one benchmark's row of the shifts [in]
SHIFT_EXTRA_IN = 1.1  # the shifts' titles and axis label, and the legend [in]
SHIFT_SCALE = 1e4  # speed shifts are plotted in units of 1e-4 v0
VARIABLES = {  # collision_stats.VARIABLES key -> x label
    "v": r"Speed at $t_\mathrm{max}$, $v/v_0$",
    "xi": r"Pitch at $t_\mathrm{max}$, $v_\parallel/v$",
    "s": r"Flux label at $t_\mathrm{max}$, $s$",
}


def collisions(settings: Settings, out: Path) -> list[dict[str, str | None]]:
    """Distributions (top) and mean-speed shifts (bottom)."""
    dist = data.benchmark(settings.figures.collision_distributions, settings)
    shifts = [data.benchmark(n, settings) for n in settings.figures.collision_shifts]
    height = HISTOGRAM_IN + SHIFT_ROW_IN * len(shifts) + SHIFT_EXTRA_IN
    fig = plt.figure(figsize=(settings.layout.text_width_in, height))
    rows = fig.subfigures(
        2, 1, squeeze=False, height_ratios=[HISTOGRAM_IN, height - HISTOGRAM_IN]
    )
    top, bottom = rows[0, 0], rows[1, 0]
    macs = [m.mac for m in dist.macs]
    several = len(macs) > 1
    with_cuda = draw_distributions(
        list(top.subplots(1, len(VARIABLES))), dist, settings, several
    )
    shown = draw_shifts(bottom, shifts, settings)
    style.legend_below(
        fig,
        macs=[m for m in settings.macs if m in set(macs) | shown]
        if len(set(macs) | shown) > 1
        else (),
        all_macs=settings.macs,
        extra=style.stacked_handles(
            ("cpu", "metal", "cuda") if with_cuda else ("cpu", "metal")
        ),
    )
    style.save(fig, out, "collisions")
    return data.sources(dist, *[b for b in shifts if b is not dist])


def draw_distributions(
    axes: list[Axes],
    b: Benchmark,
    settings: Settings,
    several: bool,
    keys: tuple[str, ...] = tuple(VARIABLES),
) -> bool:
    """Histograms of each variable (keys) over each trace's confined
    particles, one axes each, Macs marked if several are shown; whether
    CUDA's trace was drawn."""
    tmax, v0 = b.cfg.ensemble().tmax_s, b.cfg.particle.velocity
    curves = []  # (final states, backend, Mac)
    for m in b.macs:
        curves += [
            (data.final_states(m, "cpu"), "cpu", m.mac),
            (data.final_states(m, "metal"), "metal", m.mac),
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
        if hist is not None:  # first, wide and faint, under the others
            step_density(ax, hist["density"], bins, **style.stacked("cuda"))
            drew_cuda = True
        for leg in ("cpu", "metal"):  # Metal last, thin, over the CPU
            for v, (_, trace_leg, mac) in zip(variables, curves, strict=True):
                if trace_leg == leg:
                    marker = style.mac_marker(settings.macs, mac) if several else None
                    step_histogram(ax, v[key], bins, **style.stacked(leg, marker))
        ax.set_xlabel(VARIABLES[key])
    axes[0].set_ylabel(r"Probability density")
    axes[0].set_title(settings.short_name(b.name), loc="left")
    return drew_cuda


def confined_variables(
    states: np.ndarray, tmax: float, v0: float
) -> dict[str, np.ndarray]:
    """collision_stats.final_variables of the particles confined at tmax."""
    return cs.final_variables(states[~lost_mask(states[:, 0], tmax)], v0)


def draw_shifts(fig: Any, benches: list[Benchmark], settings: Settings) -> set[Mac]:
    """Paired shift in mean v/v0, with its interval, a row per benchmark and
    a panel per comparison: Metal against CPU on the same Mac, against CUDA
    double on the suite's particles, and on all 100,000; the Macs shown."""
    columns = [
        c
        for c in (
            Column("Metal vs CPU\n(same Mac)", shifts_vs_cpu(benches), {}),
            Column(
                "Metal vs CUDA double\n(suite's particles)", shifts_vs_cuda(benches), {}
            ),
            Column(
                "Metal vs CUDA double\n(100,000 particles)",
                cuda_100k_shifts(settings),
                {},
            ),
        )
        if c.points
    ]
    names = [b.name for b in benches]
    axes = fig.subplots(1, len(columns), sharex=True, sharey=True, squeeze=False)[0]
    for ax, column in zip(axes, columns, strict=True):
        draw_column(ax, column, names, settings, SHIFT_SCALE)
        ax.set_title(column.title)
    axes[0].set_yticks(range(len(names)), [settings.short_name(n) for n in names])
    axes[len(axes) // 2].set_xlabel(
        r"Shift in mean $v/v_0$ at $t_\mathrm{max}$, Metal minus the reference "
        r"[$10^{-4}$]"
    )
    return {mac for c in columns for found in c.points.values() for mac, _ in found}


def shifts_vs_cpu(benches: list[Benchmark]) -> dict[str, list[tuple[Mac, Change]]]:
    """By benchmark, Metal's shift in mean v/v0 against the CPU, each Mac's."""
    found = {}
    for b in benches:
        tmax, v0 = b.cfg.ensemble().tmax_s, b.cfg.particle.velocity
        found[b.name] = [
            (
                m.mac,
                speed_shift(
                    cs.compare(
                        data.final_states(m, "cpu"),
                        data.final_states(m, "metal"),
                        tmax,
                        v0,
                    )
                ),
            )
            for m in b.macs
        ]
    return found


def shifts_vs_cuda(benches: list[Benchmark]) -> dict[str, list[tuple[Mac, Change]]]:
    """By benchmark, Metal's shift against CUDA double on the suite's
    particles, where recorded."""
    found: dict[str, list[tuple[Mac, Change]]] = {}
    for b in benches:
        for m in b.macs:

            def metal_vs_double(m: MacRun = m, b: Benchmark = b) -> dict[str, Any]:
                tmax, v0 = b.cfg.ensemble().tmax_s, b.cfg.particle.velocity
                cuda = data.cuda_collisional(b)
                shift = speed_shift(
                    cs.compare(cuda, data.final_states(m, "metal"), tmax, v0)
                )
                return record(shift.change, shift.ci)

            rec = reference_cache.get(b, f"speed-shift/{m.mac.key}", metal_vs_double)
            if rec is not None:
                found.setdefault(b.name, []).append((m.mac, Change.recorded(rec)))
    return found


def speed_shift(c: cs.FinalStateComparison) -> Change:
    """A final-state comparison's shift in mean v/v0 and its interval."""
    v = c.variables["v"]
    return Change(v.mean_shift, v.mean_shift_ci)


def cuda_100k_shifts(settings: Settings) -> dict[str, list[tuple[Mac, Change]]]:
    """By benchmark, the cuda-100k study's Metal-vs-CUDA-double speed shift,
    each result folder's."""
    found: dict[str, list[tuple[Mac, Change]]] = {}
    for folder in settings.figures.cuda_100k:
        path = data.study_folder(folder) / "summary.json"
        if not path.is_file():
            warn(f"{path}: not found; the 100,000-particle shifts are left out")
            continue
        mac = data.study_mac(data.study_folder(folder), settings)
        for bench, case in json.loads(path.read_text()).items():
            for d in case["distributions"]:
                if (d["a"], d["b"]) == ("CUDA double", "Metal single"):
                    v = d["variables"]["v"]
                    shift = Change(v["mean_shift"], tuple(v["mean_shift_ci"]))
                    found.setdefault(bench, []).append((mac, shift))
    return found
