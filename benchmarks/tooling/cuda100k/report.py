"""Tables of the cuda-100k study's runs.

From benchmarks/:

Usage
-----
python -m tooling.cuda100k.report studies/cuda-100k/config.yaml OUT

reads every case filed under OUT (tooling/cuda100k/run.py) and the reference
run's traces of the same particles, checks that the reference traced the
case's workload, and writes OUT/summary.md and OUT/summary.json. A case not
run yet is left out.
"""

import json
import sys
import textwrap
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from tooling import common as bc
from tooling import config
from tooling.analysis import collision_stats as cs
from tooling.analysis import physics_check as phys
from tooling.analysis import reference_runs as rr
from tooling.convergence import study as convergence
from tooling.cuda100k import run as runs
from tooling.cuda100k import study as st
from tooling.plotting import common as pc

METAL = "Metal single"  # the study's own trace, as the tables name it


@dataclass(frozen=True)
class Energy:
    """Where a collisional trace's energy goes, as upstream's example reports it."""

    lost: float  # energy carried out by lost particles, sum (v / v0)^2 / n
    confined_mean: float  # mean (v / v0)^2 of the confined particles


@dataclass(frozen=True)
class Trace:
    """One trace of a case's particles: its losses and tracing time."""

    label: str
    loss: convergence.LossFraction
    wall_s: float  # tracing time [s], as its run timed it
    # (n, 5) float64 (t, s, theta, zeta, vpar); collisional: (n, 6), v appended
    final_states: np.ndarray
    energy: Energy | None  # collisional traces only


@dataclass(frozen=True)
class CaseResult:
    """A case's traces and their comparisons.

    A loss case compares its traces particle by particle (``comparisons``);
    a collisional one, whose kicks differ between backends, in distribution
    (``distributions``). Each pair is (a, b, b against a).
    """

    case: st.Case
    traces: list[Trace]  # Metal first, then the reference's, double first
    comparisons: list[tuple[str, str, phys.Comparison]]
    distributions: list[tuple[str, str, cs.FinalStateComparison]]


def main(argv: list[str]) -> None:
    """Write the study's tables (see the module docstring).

    Raises
    ------
    SystemExit
        On the wrong number of arguments.
    """
    if len(argv) != 2:
        sys.exit(__doc__)
    study = st.Study.from_config(bc.load_config(Path(argv[0])))
    out_dir = Path(argv[1])
    results = []
    for case in study.cases.values():
        path = runs.result_path(out_dir, case.name)
        if not path.exists():
            pc.warn(f"{case.name}: not run yet, left out")
            continue
        results.append(load_case(study, case, path))
    reference = rr.load_references()
    label = next(r.label for r in reference if r.name == study.reference)
    (out_dir / "summary.md").write_text(summary_markdown(study, label, results))
    bc.write_json(out_dir / "summary.json", summary_json(results))


def load_case(study: st.Study, case: st.Case, path: Path) -> CaseResult:
    """A filed case with the reference run's traces of its particles.

    Raises
    ------
    ValueError
        If the run traced another workload than the config's, the reference
        traced another workload or its data are missing, or the reference's
        own loss fractions disagree with its summary.
    """
    record = json.loads(path.read_text())
    if record["nparticles"] != case.nparticles or record["tmax_s"] != case.tmax_s:
        raise ValueError(f"{path}: traced another workload than the config's")
    reference = runs.reference_of(study, case)
    summary = json.loads((reference.data_dir / case.cuda_summary).read_text())
    st.check_workload(case, config.load(bc.config_path(case.benchmark)), summary)
    data = rr.load_traces(reference, case.benchmark, case.nparticles)
    if data is None:
        raise ValueError(f"{case.name}: no reference data in {reference.data_dir}")

    base = config.load(bc.config_path(case.benchmark))
    collisional = st.is_collisional(base)
    v0 = base.particle.velocity
    energy_v0 = v0 if collisional else None  # energy only where collisions change it
    metal = np.load(bc.final_states_path(path))["final_states"]
    traces = [trace(METAL, metal, float(record["trace"]["wall_s"]), case, energy_v0)]
    if collisional:
        references = {"double": rr.reference_final_states(data, base)}
    else:
        references = data.traces
    for name, final in references.items():
        suffix = rr.TRACES[name]
        label = f"{reference.label} {name}"
        wall_s = summary["times"][f"tracing_{suffix}"]
        traced = trace(label, final, wall_s, case, energy_v0)
        filed = summary[f"loss_fraction_{suffix}"]
        if traced.loss.fraction != filed:
            raise ValueError(
                f"{case.name}: {label} loses {traced.loss.fraction} of its "
                f"particles, its summary says {filed}"
            )
        traces.append(traced)
    if collisional:
        double = traces[1]
        return CaseResult(
            case=case,
            traces=traces,
            comparisons=[],
            distributions=[
                (
                    double.label,
                    METAL,
                    cs.compare(double.final_states, metal, case.tmax_s, v0),
                )
            ],
        )
    double, single = traces[1], traces[2]
    pairs = [(double, traces[0]), (single, traces[0]), (double, single)]
    return CaseResult(
        case=case,
        traces=traces,
        comparisons=[
            (
                a.label,
                b.label,
                phys.compare(a.final_states, b.final_states, case.tmax_s),
            )
            for a, b in pairs
        ],
        distributions=[],
    )


def trace(
    label: str,
    final_states: np.ndarray,
    wall_s: float,
    case: st.Case,
    v0: float | None,
) -> Trace:
    """A Trace of final states, with its loss fraction, and its energy if
    v0, the birth speed [m/s], is given (a collisional trace)."""
    loss = convergence.loss_fraction(final_states, case.tmax_s)
    energy = None
    if v0 is not None:
        lost = bc.lost_mask(final_states[:, cs.T], case.tmax_s)
        e = (final_states[:, cs.V] / v0) ** 2
        energy = Energy(float(np.sum(e[lost]) / len(e)), float(np.mean(e[~lost])))
    return Trace(label, loss, wall_s, final_states, energy)


def summary_markdown(study: st.Study, label: str, results: list[CaseResult]) -> str:
    """The study's tables, one section per case."""
    intro = (
        f"Each case traces the reference run's particles on this Mac's GPU "
        f"(float32). A collisionless case compares them, particle by particle, "
        f"with {label}'s double and single traces of the same particles; "
        f"{label} against itself, double against single, is the scale of "
        f"disagreement roundoff alone produces. A collisional case compares "
        f"them with {label}'s double trace (the only one it made) in "
        f"distribution, at tmax over the particles confined in both, as the "
        f"kicks differ between the backends' random generators. Its energy "
        f"columns are upstream's example's: the energy lost particles carry "
        f"out, sum (v / v0)^2 / n, and the mean (v / v0)^2 of the confined."
    )
    parts = [f"# {study.description}", prose(intro)]
    for r in results:
        parts += [f"## {r.case.name}", traces_table(r)]
        parts.append(
            distributions_table(r) if r.distributions else comparisons_table(r)
        )
    return "\n\n".join(parts) + "\n"


def prose(text: str) -> str:
    """A paragraph wrapped as the pages' prose is (reference_runs.PROSE_WIDTH)."""
    return "\n".join(textwrap.wrap(text, rr.PROSE_WIDTH, break_on_hyphens=False))


def traces_table(r: CaseResult) -> str:
    """Markdown table of each trace's losses and tracing time."""
    metal_s = r.traces[0].wall_s
    energy = r.traces[0].energy is not None
    extra = " Energy lost | Mean energy, confined |" if energy else ""
    rows = [
        f"| Trace | Lost | Loss fraction (95% CI) |{extra} Tracing time | vs Metal |",
        "| --- " * (7 if energy else 5) + "|",
    ]
    for t in r.traces:
        loss = t.loss
        cells = [
            t.label,
            f"{loss.n_lost:,} of {loss.nparticles:,}",
            f"{loss.fraction:.3%} ({loss.low:.3%} to {loss.high:.3%})",
        ]
        if t.energy is not None:
            cells += [f"{t.energy.lost:.3e}", f"{t.energy.confined_mean:.5f}"]
        cells += [f"{t.wall_s:.1f} s", f"{t.wall_s / metal_s:.2f}×"]
        rows.append(f"| {' | '.join(cells)} |")
    return "\n".join(rows)


def distributions_table(r: CaseResult) -> str:
    """Markdown table of the in-distribution comparisons, one row per variable."""
    rows = [
        "| a → b | Variable at tmax | Paired | Comparison |",
        "| --- | --- | --- | --- |",
    ]
    for a, b, c in r.distributions:
        for key, name in cs.VARIABLES.items():
            rows.append(
                f"| {a} → {b} | {name} | {c.n_paired:,} | "
                f"{cs.describe(c.variables[key])} |"
            )
    return "\n".join(rows)


def comparisons_table(r: CaseResult) -> str:
    """Markdown table of the particle-by-particle comparisons."""
    rows = [
        "| a → b | Fates differ (a only / b only) | McNemar p | "
        "Losses, b vs a (95% CI) | Loss time, b / a (median) |",
        "| --- | --- | --- | --- | --- |",
    ]
    for a, b, c in r.comparisons:
        if c.identical:
            cells = ["identical", "", "", ""]
        else:
            lo, hi = c.loss_change_ci
            cells = [
                f"{c.only_a + c.only_b:,} ({c.only_a:,} / {c.only_b:,})",
                f"{c.fate_p:.2g}",
                f"{c.loss_change:+.1%} ({lo:+.1%} to {hi:+.1%})",
                f"×{c.time_ratio:.4f}, p {c.time_p:.2g}",
            ]
        rows.append(f"| {a} → {b} | {' | '.join(cells)} |")
    return "\n".join(rows)


def summary_json(results: list[CaseResult]) -> dict[str, Any]:
    """The tables' numbers, by case."""
    return {
        r.case.name: {
            "traces": [
                {
                    "label": t.label,
                    "wall_s": t.wall_s,
                    **asdict(t.loss),
                    "energy": None if t.energy is None else asdict(t.energy),
                }
                for t in r.traces
            ],
            "comparisons": [{"a": a, "b": b, **asdict(c)} for a, b, c in r.comparisons],
            "distributions": [
                {"a": a, "b": b, **asdict(c)} for a, b, c in r.distributions
            ],
        }
        for r in results
    }


if __name__ == "__main__":
    main(sys.argv[1:])
