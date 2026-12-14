"""The filed runs a paper figure draws, chosen as the benchmark pages choose them.

A benchmark's runs are those of the current suite version and workload
(make_plots.current_runs) that passed their sanity check, one Mac's runs
combined into medians when their code and setup match (select_series,
comparable_runs): runs of different kernels are never pooled.
"""

import functools
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import make_plots as mp
from paper_figures.settings import Mac, Settings
from tooling import config
from tooling.analysis import reference_runs as refs
from tooling.common import lost_mask
from tooling.plotting.common import Run, load_runs, select_series


@dataclass(frozen=True)
class MacRun:
    """One Mac's runs of one benchmark, combined (combined_run)."""

    mac: Mac
    run: Run
    runs: int  # how many filed runs its timings are the medians over


@dataclass(frozen=True, eq=False)  # hashed by identity, for the CUDA caches
class Benchmark:
    name: str
    cfg: config.BenchmarkConfig
    macs: tuple[MacRun, ...]  # in the paper's Mac order


@functools.cache
def benchmark(name: str, settings: Settings) -> Benchmark:
    """A benchmark's current runs, one per Mac.

    Raises
    ------
    ValueError
        If the benchmark has no current passing run, or a run's Mac is not
        in the config.
    """
    folder = mp.RESULTS_DIR / name
    runs = mp.current_runs(load_runs(folder) if folder.is_dir() else [], name)
    series = select_series(runs)
    if not series:
        raise ValueError(f"{name}: no current run passed its sanity check")
    macs = [
        MacRun(
            settings.mac(s.run.record["machine"], s.run.record["tag"]),
            s.run,
            s.runs,
        )
        for s in series
    ]
    macs.sort(key=lambda m: settings.macs.index(m.mac))
    cfg = config.parse(series[0].run.record["config"])
    return Benchmark(name, cfg, tuple(macs))


def final_states(m: MacRun, leg: str, ncols: int | None = None) -> np.ndarray:
    """A leg's validation final states (make_plots.final_states)."""
    return mp.final_states(m.run, leg, ncols)


@functools.cache
def cuda_traces(b: Benchmark) -> refs.ReferenceTraces | None:
    """The CUDA reference run's traces of the benchmark's validation
    particles, or None if no reference covers it or its data are absent."""
    ref = refs.reference_for(b.name, refs.load_references(mp.BENCH_DIR / "references"))
    if ref is None:
        return None
    return refs.load_traces(ref, b.name, b.cfg.ensemble().nparticles)


def cuda_trace(b: Benchmark, precision: str) -> np.ndarray:
    """CUDA's (n, 5) final states in "double" or "single" precision.

    Raises
    ------
    RuntimeError
        If the reference data are not here (reference_cache.get computes
        only where they are).
    """
    return required_traces(b).traces[precision]


@functools.cache
def cuda_collisional(b: Benchmark) -> np.ndarray:
    """CUDA's (n, 6) collisional final states, as the legs file them (a
    Cartesian file's mapped to s once: seconds of field build).

    Raises
    ------
    RuntimeError
        If the reference data are not here.
    """
    return refs.reference_final_states(required_traces(b), b.cfg)


def required_traces(b: Benchmark) -> refs.ReferenceTraces:
    """The benchmark's CUDA traces, which must be here.

    Raises
    ------
    RuntimeError
        If they are not.
    """
    traces = cuda_traces(b)
    if traces is None:
        raise RuntimeError(f"{b.name}: CUDA reference data needed but absent")
    return traces


def loss_curve(final: np.ndarray, tmax: float) -> tuple[np.ndarray, np.ndarray]:
    """Fraction of markers lost by each loss time, as a step curve.

    Parameters
    ----------
    final : np.ndarray
        (n, >= 1) final states, time first [s].
    tmax : float
        Tracing time [s].

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (k,) sorted loss times [s] and (k,) fraction of the n markers lost
        by each.
    """
    times = np.sort(final[lost_mask(final[:, 0], tmax), 0])
    return times, np.arange(1, len(times) + 1) / len(final)


def loss_difference(
    a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """Loss curve b minus loss curve a (loss_curve's), as a step curve.

    Parameters
    ----------
    a, b : tuple[np.ndarray, np.ndarray]
        Each (k,) sorted loss times [s] and (k,) fraction lost by each.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (m,) every loss time of either, sorted, and (m,) b's fraction lost
        minus a's by each.
    """
    times = np.union1d(a[0], b[0])
    return times, fraction_by(b, times) - fraction_by(a, times)


def fraction_by(curve: tuple[np.ndarray, np.ndarray], times: np.ndarray) -> np.ndarray:
    """A loss curve's fraction lost by each of times (0 before its first loss)."""
    steps = np.concatenate([[0.0], curve[1]])
    return steps[np.searchsorted(curve[0], times, side="right")]


def sources(*benchmarks: Benchmark) -> list[dict[str, str | None]]:
    """The run folders the benchmarks' figures draw, with their commits
    (None for a run filed before runs recorded theirs)."""
    return [
        {
            "run": str(m.run.folder.relative_to(mp.BENCH_DIR)),
            "commit": m.run.record.get("software", {}).get("commit"),
        }
        for b in benchmarks
        for m in b.macs
    ]


def study_folder(relative: str) -> Path:
    """A study result folder named in the config, relative to benchmarks/."""
    return mp.BENCH_DIR / relative


def study_mac(folder: Path, settings: Settings) -> Mac:
    """The Mac a cuda-100k result folder was run on, from its case files.

    Raises
    ------
    ValueError
        If the folder holds no case file with a machine record, or the Mac
        is not in the config.
    """
    for path in sorted(folder.glob("*.json")):
        record = json.loads(path.read_text())
        if "machine" in record:
            return settings.mac(record["machine"])
    raise ValueError(f"{folder}: no case file names its machine")
