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
from matplotlib.lines import Line2D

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
        banded = draw(b, settings, out, figure_name)
        blocks.append(figure_tex(b, settings, figure_name, banded))
        drawn.append(b)
    (out / "appendix_benchmarks.tex").write_text(
        latex.GENERATED + "\n\n".join(blocks) + "\n"
    )
    return data.sources(*drawn)


def draw(b: Benchmark, settings: Settings, out: Path, name: str) -> bool:
    """One benchmark's figure: three cells (style.cells), the legend in the
    third. Conservation: drift against tolerance and against wall time, as
    square panels without feet (style.squares). Otherwise: wall time on the
    speedup, against the number of particles; then the physics check
    (draw_physics). Whether a roundoff band was drawn."""
    if b.cfg.kind == "conservation":
        fig, (tolerance, work, spare) = style.squares(settings.layout, 3)
        accuracy.draw_drift_vs_tolerance(tolerance, b, settings)
        tolerance.set_xlabel(r"Solver tolerance")  # dark and faint: in the caption
        accuracy.draw_work_precision(work, b, settings)
        handles = [
            Line2D([], [], label=style.BACKENDS[leg][0], **style.backend(leg))
            for leg in ("cpu", "metal")
        ]
        with_noise = False
    else:
        fig, grid = style.cells(settings.layout, 3, 3, 0.0, labelled=True, titled=False)
        (wall, speed), (physics, foot), (spare, spare_foot) = grid
        spare_foot.axis("off")
        for m in b.macs:
            throughput.draw_scaling(wall, speed, b, m, settings)
        wall.set_ylabel(r"Wall time [s]")
        speed.set_xlabel(r"Particles")
        speed.set_ylabel(r"Speedup")
        speed.set_ylim(bottom=0)
        with_cuda, with_noise = draw_physics(physics, foot, b, settings)
        handles = style.stacked_handles(
            ("cpu", "metal", "cuda") if with_cuda else ("cpu", "metal")
        )
        if with_noise:
            handles.append(agreement.LOSS_NOISE_PATCH)
    # every scaling and conservation point carries its Mac's marker
    handles += style.mac_handles([m.mac for m in b.macs], settings.macs)
    style.legend_in(spare, handles)
    style.save(fig, out, name)
    return with_noise


def draw_physics(
    top: Axes, foot: Axes, b: Benchmark, settings: Settings
) -> tuple[bool, bool]:
    """The benchmark's physics check, by kind, in figure 3's style: loss
    curves over Metal's minus the CPU's; else a density alone (the speed of a
    collisional benchmark's confined particles, or the radial label where no
    particle is lost). Whether CUDA's curve and its roundoff band were drawn."""
    several = len(b.macs) > 1
    if b.cfg.kind in COLLISION_KINDS:
        drew_cuda = collisions.draw_distributions(
            [top], b, settings, several, keys=("v",)
        )
        top.set_title("", loc="left")
        style.alone(top, foot)
        return drew_cuda, False
    if any_lost(b):
        drew_cuda = agreement.draw_loss_curves(
            top, b, agreement.stacked_look(settings, several)
        )
        drew_noise = agreement.draw_loss_difference(foot, b, settings, several)
        top.set_ylabel(r"Fraction lost")
        foot.set_ylabel(r"Metal $-$ CPU")
        foot.set_xlabel(r"Time [s]")
        return drew_cuda, drew_noise
    draw_survivors(top, b, settings)
    style.alone(top, foot)
    return False, False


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
    several = len(b.macs) > 1
    for leg in ("cpu", "metal"):  # Metal last, thin, over the CPU
        for (m, trace_leg, _), e in zip(traces, ends, strict=True):
            if trace_leg == leg:
                marker = style.mac_marker(settings.macs, m.mac) if several else None
                step_histogram(ax, e.radial, bins, **style.stacked(leg, marker))
    radial = sf.radial_name(b.cfg).replace("_", r"\_")
    ax.set_xlabel(radial[:1].upper() + radial[1:])
    ax.set_ylabel(r"Probability density")


def figure_tex(b: Benchmark, settings: Settings, name: str, banded: bool) -> str:
    """The figure float of one benchmark, its caption from its workload."""
    runs = ", ".join(
        rf"\texttt{{{m.run.folder.name.replace('_', r'\_')}}}" for m in b.macs
    )
    return (
        "\\begin{figure}[htbp]\n\\centering\n"
        f"\\includegraphics[width=\\textwidth]{{figures/{name}.pdf}}\n"
        f"\\caption{{\\textbf{{{settings.short_name(b.name)}}} "
        f"(\\texttt{{{b.name}}}). {caption(b, banded)} Runs: {runs}.}}\n"
        f"\\label{{fig:app-{b.name}}}\n\\end{{figure}}"
    )


def caption(b: Benchmark, banded: bool) -> str:
    """What the panels show, and the workload behind them; banded, whether
    the difference panel has CUDA's roundoff band."""
    if b.cfg.kind == "conservation":
        sweep = b.cfg.sweep()
        return (
            f"Left: median drift of $p_\\eta$ against the integrator's "
            f"tolerance, on the finest field table (dark) and coarser ones "
            f"(faint). Right: median drift against tracing wall time for every "
            f"field-table resolution and tolerance (faint); the line joins each "
            f"backend's runs that no other run beats on both time and drift. "
            f"{thousands(sweep.nparticles)} particles, traced for "
            f"{b.cfg.tracing.tmax_s * 1e3:g}\\,ms."
        )
    val = b.cfg.ensemble()
    sample = (
        f"the {thousands(val.nparticles)} particles traced for "
        f"{val.tmax_s * 1e3:g}\\,ms to compare the CPU and Metal results"
    )
    if b.cfg.kind in COLLISION_KINDS:
        physics = (
            f"distribution of the speed at $t_\\mathrm{{max}}$ of the particles "
            f"still confined, of {sample}"
        )
    elif any_lost(b):
        physics = (
            f"fraction of particles lost against time (top) and Metal's minus "
            f"the CPU's (bottom), of {sample}"
        )
        if banded:
            physics += (
                "; the grey band spans plus and minus CUDA's FP32 minus FP64 "
                "on the same particles, one sample of rounding error alone"
            )
    else:
        physics = (
            f"distribution of the radial position at $t_\\mathrm{{max}}$ "
            f"(no particle is lost), of {sample}"
        )
    return (
        f"Left: wall time against the number of particles traced (top) and "
        f"speedup, CPU wall time over Metal's (bottom). Right: {physics}."
    )


def thousands(n: int) -> str:
    """An integer with LaTeX thousands separators, e.g. 10{,}000."""
    return f"{n:,}".replace(",", "{,}")
