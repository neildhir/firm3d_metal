"""The appendix: one figure per suite benchmark, and the LaTeX that places
them (appendix_benchmarks.tex), its captions written from each workload.

Each figure shows wall time and speedup against ensemble size, and the
benchmark's physics check by kind: loss fraction against time; where no
marker is lost, the radial label of the markers at tmax; the speed at tmax
of a collisional benchmark; conservation's work-precision front.
"""

from pathlib import Path

import numpy as np
from matplotlib.axes import Axes

import make_plots as mp
from paper_figures import (
    accuracy,
    agreement,
    collisions,
    data,
    latex,
    style,
    throughput,
)
from paper_figures.data import Benchmark
from paper_figures.settings import Settings
from tooling import survivor_fields as sf
from tooling.common import lost_mask
from tooling.plotting.common import step_histogram

HEIGHT_IN = 2.0  # one benchmark's figure [in]
COLLISION_KINDS = ("collisions", "cartesian_collisions")


def appendix(settings: Settings, out: Path) -> list[dict[str, str | None]]:
    """Every suite benchmark's figure, and appendix_benchmarks.tex."""
    blocks, drawn = [], []
    for label, name in throughput.grouped_rows(settings):
        if name is None:
            blocks.append(rf"\subsection*{{{label}}}")
            continue
        b = data.benchmark(name, settings)
        figure_name = f"app_{name}"
        draw(b, settings, out, figure_name)
        blocks.append(figure_tex(b, settings, figure_name))
        drawn.append(b)
    (out / "appendix_benchmarks.tex").write_text(
        latex.GENERATED + "\n\n".join(blocks) + "\n"
    )
    return data.sources(*drawn)


def draw(b: Benchmark, settings: Settings, out: Path, name: str) -> None:
    """One benchmark's three panels."""
    fig, (wall, speed, physics) = style.figure(settings.layout, HEIGHT_IN, ncols=3)
    if b.cfg.kind == "conservation":
        accuracy.draw_drift_vs_tolerance(wall, b, settings)
        accuracy.draw_work_precision(speed, b, settings)
        physics.set_visible(False)
        with_cuda = False
    else:
        for m in b.macs:
            throughput.draw_scaling(wall, speed, b, m, settings)
        wall.set_xlabel(r"Particles")
        wall.set_ylabel(r"Wall time [s]")
        speed.set_xlabel(r"Particles")
        speed.set_ylabel(r"Speedup")
        speed.set_ylim(bottom=0)
        with_cuda = draw_physics(physics, b, settings)
    style.legend_below(
        fig,
        backends=("cpu", "metal", "cuda") if with_cuda else ("cpu", "metal"),
        macs=[m.mac for m in b.macs],  # marked on every scaling point
        all_macs=settings.macs,
        overlaid=True,  # the physics panel's traces
    )
    style.save(fig, out, name)


def draw_physics(ax: Axes, b: Benchmark, settings: Settings) -> bool:
    """The benchmark's physics check, by kind; whether CUDA's was drawn."""
    if b.cfg.kind in COLLISION_KINDS:
        drew_cuda = collisions.draw_distributions(
            [ax], b, settings, several=len(b.macs) > 1, keys=("v",)
        )
        ax.set_title("", loc="left")
        return drew_cuda
    if any_lost(b):
        several = len(b.macs) > 1
        drew_cuda = agreement.draw_loss_curves(
            ax,
            b,
            lambda leg, mac: (
                style.overlay(leg)
                if mac is None
                else style.trace(leg, settings.macs, mac, several)
            ),
        )
        ax.set_xlabel(r"Time [s]")
        ax.set_ylabel(r"Fraction lost")
        return drew_cuda
    draw_survivors(ax, b, settings)
    return False


def any_lost(b: Benchmark) -> bool:
    """Whether any trace of a collisionless benchmark lost a marker."""
    tmax = b.cfg.ensemble().tmax_s
    return any(
        lost_mask(data.final_states(m, leg, 5)[:, 0], tmax).any()
        for m in b.macs
        for leg in ("cpu", "metal")
    )


def draw_survivors(ax: Axes, b: Benchmark, settings: Settings) -> None:
    """Histogram of the radial label of every marker at tmax, by trace."""
    tmax = b.cfg.ensemble().tmax_s
    traces = [
        (m, leg, data.final_states(m, leg, 5))
        for m in b.macs
        for leg in ("cpu", "metal")
    ]
    ends = sf.survivors(b.cfg, [t for _, _, t in traces], tmax)
    pooled = np.concatenate([e.radial for e in ends])
    bins = np.linspace(pooled.min(), pooled.max(), mp.DISTRIBUTION_BINS + 1)
    for (m, leg, _), e in zip(traces, ends, strict=True):
        step_histogram(
            ax,
            e.radial,
            bins,
            **style.trace(leg, settings.macs, m.mac, several=len(b.macs) > 1),
        )
    radial = sf.radial_name(b.cfg).replace("_", r"\_")
    ax.set_xlabel(radial[:1].upper() + radial[1:])
    ax.set_ylabel(r"Probability density")


def figure_tex(b: Benchmark, settings: Settings, name: str) -> str:
    """The figure float of one benchmark, its caption from its workload."""
    runs = ", ".join(
        rf"\texttt{{{m.run.folder.name.replace('_', r'\_')}}}" for m in b.macs
    )
    return (
        "\\begin{figure}[htbp]\n\\centering\n"
        f"\\includegraphics[width=\\textwidth]{{figures/{name}.pdf}}\n"
        f"\\caption{{\\textbf{{{settings.short_name(b.name)}}} "
        f"(\\texttt{{{b.name}}}). {caption(b)} Runs: {runs}.}}\n"
        f"\\label{{fig:app-{b.name}}}\n\\end{{figure}}"
    )


def caption(b: Benchmark) -> str:
    """What the panels show, and the workload behind them."""
    if b.cfg.kind == "conservation":
        sweep = b.cfg.sweep()
        return (
            f"Left: median drift of $p_\\eta$ against the integrator's "
            f"tolerance. Right: median drift against tracing wall time for every "
            f"field-table "
            f"resolution and tolerance (faint); the line joins each backend's "
            f"runs that no other run beats on both time and drift. "
            f"{thousands(sweep.nparticles)} particles, traced for "
            f"{b.cfg.tracing.tmax_s * 1e3:g}\\,ms."
        )
    if b.cfg.kind in COLLISION_KINDS:
        physics = "speed at $t_\\mathrm{max}$ of the particles still confined"
    elif any_lost(b):
        physics = "fraction of particles lost against time"
    else:
        physics = "radial position at $t_\\mathrm{max}$ (no particle is lost)"
    val = b.cfg.ensemble()
    return (
        f"Left: wall time against the number of particles traced. Middle: "
        f"speedup, CPU wall time over Metal's. Right: {physics}, for the "
        f"{thousands(val.nparticles)} particles traced for "
        f"{val.tmax_s * 1e3:g}\\,ms to compare the CPU and Metal results."
    )


def thousands(n: int) -> str:
    """An integer with LaTeX thousands separators, e.g. 10{,}000."""
    return f"{n:,}".replace(",", "{,}")
