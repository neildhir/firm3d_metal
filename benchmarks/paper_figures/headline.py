"""The paper's opening figure: the particles each backend traces in a second,
on a Mac's CPU and its Metal GPU and on an NVIDIA A100 running FIRM3D's CUDA
tracer, for the benchmarks the config lists.

A rate is a trace's particles over its tracing wall time [1/s]. The traces
differ in size, and their rates compare all the same:

- the CPU's is that of the suite run's validation ensemble, the run every
  other figure draws;
- Metal's and the A100's are those of the cuda-100k study, which traces the
  benchmark's whole population on both GPUs.

Every trace of a benchmark follows its particles for the same time, which
rates checks: a rate over another tracing time would not compare.

The CPU's rates are tens to hundreds of times below the GPUs', so the axis
is logarithmic: every backend's bar shows. A bar's height is then not in
proportion to its rate, and each bar carries its rate.
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from matplotlib.artist import Artist
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

from paper_figures import a100, data, style, throughput
from paper_figures.data import Benchmark
from paper_figures.settings import Mac, Settings
from tooling.plotting.common import warn

HEIGHT_IN = 2.4  # the figure, its legend included [in]
LEGEND_COLUMNS = 2  # the Mac's bars in the first, the A100's in the second
GROUP = 0.84  # of a benchmark's place along the x axis, taken by its bars
FILL = 0.88  # of a bar's slot in its group, filled: the rest parts it from the next
VALUE_PAD = 1.07  # a bar's value sits this factor above its top
VALUE_ROOM = 2.6  # the y axis reaches this factor past the tallest bar, for its value
# a logarithmic axis has no zero to stand the bars on: it starts this factor
# below the lowest rate, so that the shortest bar still shows
BAR_FLOOR = 3.0
METAL_TRACE = "Metal single"  # the study's label of the Mac's trace
# the study's labels of the A100's traces -> precision, hatch (the hatches of
# the A100 comparison, a100.TRACES)
A100_TRACES = {"CUDA double": ("FP64", "xxxx"), "CUDA single": ("FP32", "////")}
A100_NAME = "NVIDIA A100"


@dataclass(frozen=True)
class MacRates:
    """One Mac's rates [particles/s], by benchmark."""

    mac: Mac
    cpu: dict[str, float]
    metal: dict[str, float]
    capped: frozenset[str]  # benchmarks whose CPU leg ran on fewer ranks than cores


@dataclass(frozen=True)
class Rates:
    macs: tuple[MacRates, ...]  # in the config's order of study folders
    a100: dict[str, dict[str, float]]  # study trace label -> benchmark -> rate
    sources: list[dict[str, str | None]]  # the runs read, for the provenance


@dataclass(frozen=True)
class Series:
    """One bar of every group: a backend on a machine, in one precision."""

    label: str  # its legend text (LaTeX)
    colour: str
    hatch: str
    rate: dict[str, float]  # benchmark -> particles traced per second
    capped: frozenset[str] = frozenset()


def headline(settings: Settings, out: Path) -> list[dict[str, str | None]]:
    """Grouped vertical bars, one group per benchmark: each Mac's CPU and
    Metal rates, then the A100's in FP64 and FP32, on a logarithmic y axis
    that starts BAR_FLOOR below the lowest rate. Each bar carries its rate
    (rate_text)."""
    found = rates(settings)
    bars = series(found, settings)
    names = list(settings.figures.headline)
    fig, (ax,) = style.figure(settings.layout, HEIGHT_IN)
    drawn = [x for s in bars for x in s.rate.values()] or [1.0]
    slot = GROUP / max(len(bars), 1)
    for group, name in enumerate(names):
        for i, s in enumerate(bars):
            if name not in s.rate:
                continue
            x = group - GROUP / 2 + (i + 0.5) * slot
            ax.bar(
                x, s.rate[name], width=slot * FILL, **style.bar_look(s.colour, s.hatch)
            )
            mark = throughput.CAPPED_MARK if name in s.capped else ""
            ax.text(
                x,
                s.rate[name] * VALUE_PAD,
                rate_text(s.rate[name]) + mark,
                ha="center",
                va="bottom",
                fontsize="small",
            )
    ax.set_xticks(range(len(names)), [settings.short_name(n) for n in names])
    ax.set_xlim(-0.5, len(names) - 0.5)
    ax.set_yscale("log")
    ax.set_ylim(min(drawn) / BAR_FLOOR, max(drawn) * VALUE_ROOM)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: grouped(f"{v:.10g}")))
    ax.set_ylabel(r"Particles traced per second")
    handles: list[Artist] = [
        Patch(label=s.label, **style.bar_look(s.colour, s.hatch)) for s in bars
    ]
    if any(s.capped for s in bars):
        handles.append(Line2D([], [], linestyle="none", label=throughput.CAPPED_LABEL))
    style.legend_below(fig, extra=handles, ncols=LEGEND_COLUMNS)
    style.save(fig, out, "headline")
    return found.sources


def rates(settings: Settings) -> Rates:
    """The rates the figure draws: per study folder, its Mac's CPU and Metal
    rates on the figure's benchmarks; and the A100's, from the first folder
    that holds them.

    Raises
    ------
    ValueError
        If a study summary lacks one of the figure's benchmarks, or a CPU
        trace followed its particles for another time than the study's.
    """
    benches = {n: data.benchmark(n, settings) for n in settings.figures.headline}
    sources = data.sources(*benches.values())
    macs: list[MacRates] = []
    cuda: dict[str, dict[str, float]] = {}
    for folder in settings.figures.cuda_100k:
        path = data.study_folder(folder) / "summary.json"
        if not path.is_file():
            warn(f"{path}: not found; left out of the opening figure")
            continue
        mac = data.study_mac(path.parent, settings)
        summary = json.loads(path.read_text())
        sources.append({"run": folder, "commit": a100.study_commit(path.parent)})
        cpu: dict[str, float] = {}
        metal: dict[str, float] = {}
        capped: set[str] = set()
        for name, b in benches.items():
            if name not in summary:
                raise ValueError(f"{path}: no case {name}, which the figure draws")
            traced = {t["label"]: rate(t) for t in summary[name]["traces"]}
            metal[name] = traced[METAL_TRACE]
            for label in A100_TRACES:
                if label in traced:
                    cuda.setdefault(label, {}).setdefault(name, traced[label])
            tmax = json.loads((path.parent / f"{name}.json").read_text())["tmax_s"]
            cpu_rate, cap = cpu_trace(b, mac, tmax)
            if cpu_rate is not None:
                cpu[name] = cpu_rate
            if cap:
                capped.add(name)
        macs.append(MacRates(mac, cpu, metal, frozenset(capped)))
    return Rates(tuple(macs), cuda, sources)


def rate(trace: dict[str, Any]) -> float:
    """A trace's particles over its tracing wall time [1/s]."""
    return trace["nparticles"] / trace["wall_s"]


def cpu_trace(b: Benchmark, mac: Mac, tmax_s: float) -> tuple[float | None, bool]:
    """The rate of the Mac's CPU leg on the benchmark's validation ensemble,
    and whether the leg ran on fewer MPI ranks than the Mac has cores; (None,
    False), with a warning, if the Mac has no current run of the benchmark.

    Raises
    ------
    ValueError
        If the leg followed its particles for another time than tmax_s.
    """
    run = next((m for m in b.macs if m.mac == mac), None)
    if run is None:
        warn(f"{b.name}: no current run on {mac.key}; its CPU bar is left out")
        return None, False
    validation = run.run.cpu["validation"]
    if not math.isclose(validation["tmax_s"], tmax_s):
        raise ValueError(
            f"{b.name}: the CPU traced for {validation['tmax_s']:g} s and the "
            f"cuda-100k study for {tmax_s:g} s; their rates do not compare"
        )
    return rate(validation), throughput.cpu_capped(b, run)


def series(found: Rates, settings: Settings) -> list[Series]:
    """A group's bars, left to right: every Mac's CPU, every Mac's Metal
    GPU, then the A100 in each precision it ran. A Mac's bars carry its
    hatching (style.mac_hatch), and its name once the figure shows several."""
    several = len(found.macs) > 1

    def name(m: Mac) -> str:
        return f"{m.chip} {m.label}" if several else m.chip

    bars = [
        Series(
            f"CPU, {name(m.mac)} (FP64)",
            style.CPU,
            style.mac_hatch(settings.macs, m.mac),
            m.cpu,
            m.capped,
        )
        for m in found.macs
        if m.cpu
    ]
    bars += [
        Series(
            f"Metal GPU, {name(m.mac)} (FP32)",
            style.METAL,
            style.mac_hatch(settings.macs, m.mac),
            m.metal,
        )
        for m in found.macs
    ]
    bars += [
        Series(f"CUDA GPU, {A100_NAME} ({precision})", style.CUDA, hatch, found.a100[t])
        for t, (precision, hatch) in A100_TRACES.items()
        if t in found.a100
    ]
    return bars


def macros(settings: Settings) -> dict[str, str]:
    """\\paperresult keys of the figure, per Mac: the least and the greatest
    of Metal's rate over the CPU's (headline-speedup-min, -max), whole, and of
    the A100's over Metal's in either precision (headline-a100-min, -max), to
    one decimal."""
    found = rates(settings)
    values: dict[str, str] = {}
    for m in found.macs:
        speedups = [m.metal[b] / m.cpu[b] for b in m.cpu]
        behind = [
            a100_rate[b] / m.metal[b]
            for a100_rate in found.a100.values()
            for b in a100_rate
            if b in m.metal
        ]
        if speedups:
            values[f"headline-speedup-min/{m.mac.key}"] = f"{min(speedups):.0f}"
            values[f"headline-speedup-max/{m.mac.key}"] = f"{max(speedups):.0f}"
        if behind:
            values[f"headline-a100-min/{m.mac.key}"] = f"{min(behind):.1f}"
            values[f"headline-a100-max/{m.mac.key}"] = f"{max(behind):.1f}"
    return values


def rate_text(x: float) -> str:
    """A rate to two significant figures (LaTeX math), its thousands set
    apart: 9{,}500, 46 or 9.7."""
    rounded = float(f"{x:.2g}")
    return grouped(f"{rounded:.0f}" if rounded >= 10 else f"{rounded:.1f}")


def grouped(digits: str) -> str:
    """A whole or decimal number (LaTeX math) with its thousands set apart
    by commas that add no space: 12{,}000."""
    whole, dot, rest = digits.partition(".")
    return "$" + f"{int(whole):,}".replace(",", "{,}") + dot + rest + "$"
