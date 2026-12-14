"""The appendix's study figures, from the studies' filed results (studies/):

- loss-convergence: markers lost against field-table resolution, and the
  change in markers lost between runs that differ in one error source,
  against the floor of starts nudged by FP32 roundoff;
- outside-code: loss fraction against time for FIRM3D's two tracers, SIMPLE
  and ASCOT5 on the same markers;
- saw-nok fresh sample: CPU and Metal loss curves on 20,000 fresh alphas, and
  the change in markers lost there and in the suite's own sample.

Each study's own loaders and comparisons are reused (tooling/convergence,
tooling/outside, tooling/analysis/physics_check.py).
"""

import textwrap
from typing import Any
from pathlib import Path

import numpy as np
from matplotlib import colors as mcolors
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from paper_figures import data, style
from paper_figures.settings import Mac, Settings
from tooling import common as bc
from tooling.analysis import physics_check as phys
from tooling.convergence import report as conv_report
from tooling.convergence import study as conv
from tooling.outside import compare as outside_cmp
from tooling.outside import report as outside_report
from tooling.outside import study as outside

PANEL_IN = 2.2  # height of a row of panels [in]
LEGEND_IN = 0.5  # room for the legend below the axes [in]
ROW_IN = 0.22  # height of one comparison's row [in]: the stack fits a page
PANEL_TITLE_IN = 0.45  # title and x axis of a stacked panel [in]
LABEL_WIDTH = 45  # characters per line of a comparison's label
CURVE_POINTS = 400  # times of an outside-code loss curve, log-spaced
CURVE_TMIN_S = 1.0e-6  # start of an outside-code loss curve [s]
BAND_ALPHA = 0.12  # of the exact 95% bands behind the loss curves
# FIRM3D's traces in the outside-code study, by label: drawn as the backends
FIRM3D_TRACES = {"firm3d-cpu": "cpu", "firm3d-gpu": "metal"}
# the outside codes' traces, in the config's order: palette colours other than
# the backends', and line styles no two alike and none solid, so that each
# reads without colour (Sky Blue and Orange share a grey)
OTHER_COLOURS = (
    style.PALETTE["Reddish Purple"],
    style.PALETTE["Sky Blue"],
    style.PALETTE["Vermillion"],
    style.PALETTE["Black"],
)
OTHER_STYLES = ("--", "-.", ":", (0, (6, 1.5, 1, 1.5, 1, 1.5)), (0, (1, 2)))
# in the convergence scans, a backend's marker beside its line style
SCAN_MARKERS = {"cpu": "o", "metal": "s"}
# in the convergence comparisons: a Metal run compared, or two CPU runs
COMPARED_MARKERS = {"metal": "o", "cpu": "s"}
OFF_SCAN_MARKERS = {"tol": "^", "table": "D", "nudge": "v"}


def loss_convergence(settings: Settings, out: Path) -> list[dict[str, str | None]]:
    """Two figures: losses against resolution, and the comparisons."""
    s = settings.studies.loss_convergence
    study = conv.Study.from_config(bc.load_config(data.study_folder(s.config)))
    folder = data.study_folder(s.results)
    results = {
        name: conv_report.load_case(folder, case) for name, case in study.cases.items()
    }
    names = {k: s.cases.get(k, k) for k in study.cases}
    draw_losses_vs_resolution(settings, out, study, results, names)
    draw_convergence_comparisons(settings, out, study, results, names)
    return [{"run": s.results, "commit": None}]


def draw_losses_vs_resolution(
    settings: Settings,
    out: Path,
    study: conv.Study,
    results: dict[str, dict[str, conv_report.RunResult]],
    names: dict[str, str],
) -> None:
    """Particles lost [%] against table resolution, exact 95% intervals; scan
    runs joined, runs off the scan open."""
    fig, axes = style.figure(
        settings.layout, PANEL_IN + LEGEND_IN, ncols=len(study.cases)
    )
    for ax, (name, runs) in zip(axes, results.items(), strict=True):
        scan_tol = study.cases[name].scan_tol
        for leg in ("cpu", "metal"):
            mine = [r for r in runs.values() if r.spec.backend == leg]
            scan = sorted(
                (r for r in mine if conv_report.is_scan(r.spec, scan_tol)),
                key=lambda r: r.spec.resolution,
            )
            draw_loss_points(ax, scan, leg, SCAN_MARKERS[leg], scan=True)
            for r in mine:
                if not conv_report.is_scan(r.spec, scan_tol):
                    marker = OFF_SCAN_MARKERS[conv_report.off_scan_kind(r.spec)]
                    draw_loss_points(ax, [r], leg, marker, scan=False)
        resolutions = sorted({r.spec.resolution for r in runs.values()})
        ax.set_xscale("log", base=2)
        ax.set_xticks(resolutions, [str(n) for n in resolutions])
        ax.minorticks_off()
        ax.set_xlabel(r"Field-table cells per dimension")
        ax.set_title(names[name])
    axes[0].set_ylabel(r"Particles lost by $t_\mathrm{max}$ [\%]")

    def off_scan(colour: str, marker: str, label: str) -> Line2D:
        return Line2D(
            [],
            [],
            color=colour,
            marker=marker,
            markerfacecolor="none",
            linestyle="none",
            label=label,
        )

    style.legend_below(
        fig,
        extra=[
            Line2D(
                [],
                [],
                marker=SCAN_MARKERS["cpu"],
                label="CPU FP64, its interpolant",
                **style.backend("cpu"),
            ),
            Line2D(
                [],
                [],
                marker=SCAN_MARKERS["metal"],
                label="Metal FP32, table of the exact field",
                **style.backend("metal"),
            ),
            off_scan(style.NEUTRAL, "^", "tighter tolerance"),
            off_scan(style.METAL, "D", "Metal, table of the CPU's interpolant"),
            off_scan(style.METAL, "v", "Metal, starts nudged by FP32 roundoff"),
        ],
        ncols=2,
    )
    style.save(fig, out, "study_convergence_losses")


def draw_loss_points(
    ax: Axes, runs: list[conv_report.RunResult], leg: str, marker: str, scan: bool
) -> None:
    """A backend's runs' loss fractions [%] with their intervals, joined in
    its line style on a scan, open markers off it."""
    if not runs:
        return
    x = np.array([r.spec.resolution * conv_report.x_offset(r.spec, scan) for r in runs])
    y = np.array([100 * r.loss.fraction for r in runs])
    err = np.array(
        [
            [yi - 100 * r.loss.low, 100 * r.loss.high - yi]
            for r, yi in zip(runs, y, strict=True)
        ]
    ).T
    line = style.backend(leg)
    if not scan:
        line |= {"linestyle": "none"}
    ax.errorbar(
        x,
        y,
        yerr=err,
        marker=marker,
        markerfacecolor=line["color"] if scan else "none",
        alpha=style.ALPHA,
        **line,
        capsize=1.5,
        elinewidth=0.8,
    )


def draw_convergence_comparisons(
    settings: Settings,
    out: Path,
    study: conv.Study,
    results: dict[str, dict[str, conv_report.RunResult]],
    names: dict[str, str],
) -> None:
    """Each comparison's change in markers lost, the floor's interval shaded."""
    checks = {
        name: conv.compare_runs(
            conv_report.filed_final_states(results[name]),
            case.comparisons,
            case.tmax_s,
        )
        for name, case in study.cases.items()
    }
    counts = [len(c) for c in checks.values()]
    fig, axes = style.figure(
        settings.layout,
        ROW_IN * sum(counts) + PANEL_TITLE_IN * len(counts) + LEGEND_IN,
        nrows=len(counts),
        height_ratios=counts,
    )
    for ax, (name, pairs) in zip(axes, checks.items(), strict=True):
        runs = study.cases[name].runs
        for i, (spec, c) in enumerate(pairs):
            lo, hi = c.loss_change_ci
            if conv_report.is_floor(runs[spec.a], runs[spec.b]):
                ax.axvspan(100 * lo, 100 * hi, color=style.NEUTRAL, alpha=0.15, lw=0)
            leg = (
                "metal"
                if "metal" in (runs[spec.a].backend, runs[spec.b].backend)
                else "cpu"
            )
            ax.errorbar(
                100 * c.loss_change,
                i,
                xerr=[[100 * (c.loss_change - lo)], [100 * (hi - c.loss_change)]],
                color=style.BACKENDS[leg][1],
                marker=COMPARED_MARKERS[leg],
                capsize=1.5,
                elinewidth=0.8,
            )
        ax.axvline(0.0, color=style.NEUTRAL, linewidth=0.6)
        ax.set_yticks(
            range(len(pairs)),
            [
                textwrap.fill(style.precision_names(spec.isolates), LABEL_WIDTH)
                for spec, _ in pairs
            ],
            fontsize=settings.layout.font_size_pt - 2,
        )
        ax.set_ylim(len(pairs) - 0.5, -0.5)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel(r"Change in particles lost [\%]")
        ax.set_title(names[name])
    style.legend_below(
        fig,
        extra=[
            Line2D(
                [],
                [],
                color=style.METAL,
                marker=COMPARED_MARKERS["metal"],
                label="a Metal run compared",
            ),
            Line2D(
                [],
                [],
                color=style.CPU,
                marker=COMPARED_MARKERS["cpu"],
                label="two CPU runs compared",
            ),
            Patch(
                color=style.NEUTRAL,
                alpha=0.15,
                label="floor: starts nudged by FP32 roundoff",
            ),
        ],
        ncols=3,
    )
    style.save(fig, out, "study_convergence_comparisons")


def outside_code(settings: Settings, out: Path) -> list[dict[str, str | None]]:
    """Loss fraction against time, one panel per case, each trace with its
    exact 95% band; the traces are those the config names."""
    s = settings.studies.outside_code
    study = outside.Study.from_config(bc.load_config(data.study_folder(s.config)))
    folder = data.study_folder(s.results)
    fig, axes = style.figure(
        settings.layout, PANEL_IN + LEGEND_IN, ncols=len(study.cases)
    )
    looks = trace_looks(s.traces, settings)
    for ax, case in zip(axes, study.cases.values(), strict=True):
        traces = outside_report.load_case(folder, case).traces
        times = np.geomspace(CURVE_TMIN_S, case.tmax_s, CURVE_POINTS)
        for label in s.traces:
            if label not in traces:
                continue
            frac, low, high = outside_cmp.loss_curve(traces[label], times, case.tmax_s)
            ax.step(
                times,
                100 * frac,
                where="post",
                **looks[label],
            )
            ax.fill_between(
                times,
                100 * low,
                100 * high,
                step="post",
                lw=0,
                color=looks[label]["color"],
                alpha=BAND_ALPHA,
            )
        ax.set_xscale("log")
        ax.set_xlabel(r"Time [s]")
        ax.set_title(s.cases.get(case.name, case.name))
    axes[0].set_ylabel(r"Particles lost [\%]")
    style.legend_below(
        fig,
        extra=[
            Line2D([], [], **style.legend_line(looks[label]), label=name)
            for label, name in s.traces.items()
        ],
        ncols=3,
    )
    style.save(fig, out, "study_outside_code")
    return [{"run": s.results, "commit": None}]


def trace_looks(
    traces: dict[str, str], settings: Settings
) -> dict[str, dict[str, Any]]:
    """Each trace's look, all drawn over one another (style.overlay): FIRM3D's
    CPU and Metal traces as those backends' (Metal's with the study Mac's
    marker), the outside codes' in the other colours and line styles, in the
    config's order; all as wide as Metal's line.

    Raises
    ------
    ValueError
        If there are more outside traces than colours or line styles.
    """
    others = [label for label in traces if label not in FIRM3D_TRACES]
    if len(others) > min(len(OTHER_COLOURS), len(OTHER_STYLES)):
        raise ValueError(
            f"{len(others)} outside-code traces; at most "
            f"{min(len(OTHER_COLOURS), len(OTHER_STYLES))} have a look"
        )
    looks = {
        label: style.trace(leg, settings.macs, study_mac(settings), False)
        for label, leg in FIRM3D_TRACES.items()
    }
    width = style.backend("metal")["lw"]
    for label, colour, ls in zip(others, OTHER_COLOURS, OTHER_STYLES, strict=False):
        looks[label] = {
            "color": mcolors.to_rgba(colour, style.OVERLAY_ALPHA),
            "linestyle": ls,
            "lw": width,
        }

    return {label: looks[label] for label in traces}


def study_mac(settings: Settings) -> Mac:
    """The Mac the outside-code and fresh-sample studies ran on: their
    result files record none, and their folders name the first Mac's
    hardware (Mac16-1_M4-10gpu)."""
    return settings.macs[0]


def saw_nok_fresh(settings: Settings, out: Path) -> list[dict[str, str | None]]:
    """Left: CPU and Metal loss curves of the fresh sample. Right: the change
    in markers lost, Metal against CPU, in the suite's sample and the fresh."""
    s = settings.studies.saw_nok_fresh
    folder = data.study_folder(s.results)
    fresh = {
        leg: np.load(folder / f"{leg}_final_states.npz")["final_states"][:, :5]
        for leg in ("cpu", "metal")
    }
    suite = data.benchmark(s.benchmark, settings)
    mac = study_mac(settings)
    tmax = suite.cfg.ensemble().tmax_s
    fig, (left, right) = style.figure(settings.layout, PANEL_IN + LEGEND_IN, ncols=2)
    for leg in ("cpu", "metal"):
        times, lost = data.loss_curve(fresh[leg], tmax)
        left.step(
            times, lost, where="post", **style.trace(leg, settings.macs, mac, False)
        )
    left.set_xscale("log")
    left.set_yscale("log")
    left.set_xlabel(r"Time [s]")
    left.set_ylabel(r"Fraction lost")
    rows = [
        (
            f"suite, {m.mac.label}, {len(cpu):,}".replace(",", "{,}"),
            phys.compare(cpu, metal, tmax),
        )
        for m in suite.macs
        for cpu, metal in [
            (data.final_states(m, "cpu", 5), data.final_states(m, "metal", 5))
        ]
    ]
    rows.append(
        (
            f"fresh sample, {len(fresh['cpu']):,}".replace(",", "{,}"),
            phys.compare(fresh["cpu"], fresh["metal"], tmax),
        )
    )
    for y, (_, c) in enumerate(rows):
        lo, hi = c.loss_change_ci
        right.errorbar(
            100 * c.loss_change,
            y,
            xerr=[[100 * (c.loss_change - lo)], [100 * (hi - c.loss_change)]],
            fmt="o",
            color=style.METAL,
            capsize=1.5,
            elinewidth=0.8,
        )
    right.axvline(0.0, color=style.NEUTRAL, linewidth=0.6)
    right.set_yticks(range(len(rows)), [label for label, _ in rows])
    right.set_ylim(len(rows) - 0.5, -0.5)
    right.tick_params(axis="y", length=0)
    right.grid(axis="y", visible=False)
    right.set_xlabel(r"Change in particles lost, Metal against CPU [\%]")
    style.legend_below(
        fig,
        backends=("cpu", "metal"),
        macs=[mac],
        all_macs=settings.macs,
        overlaid=True,
    )
    style.save(fig, out, "study_saw_nok_fresh")
    return [{"run": s.results, "commit": None}, *data.sources(suite)]
