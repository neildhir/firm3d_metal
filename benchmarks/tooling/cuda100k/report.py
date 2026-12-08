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
from tooling.analysis import physics_check as phys
from tooling.analysis import reference_runs as rr
from tooling.convergence import study as convergence
from tooling.cuda100k import run as runs
from tooling.cuda100k import study as st
from tooling.plotting import common as pc

METAL = "Metal single"  # the study's own trace, as the tables name it


@dataclass(frozen=True)
class Trace:
    """One trace of a case's particles: its losses and tracing time."""

    label: str
    loss: convergence.LossFraction
    wall_s: float  # tracing time [s], as its run timed it
    final_states: np.ndarray  # (n, 5) float64 (t, s, theta, zeta, vpar)


@dataclass(frozen=True)
class CaseResult:
    """A case's three traces and their particle-by-particle comparisons."""

    case: st.Case
    traces: list[Trace]  # Metal first, then the reference's double and single
    comparisons: list[tuple[str, str, phys.Comparison]]  # (a, b, b against a)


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

    metal = np.load(bc.final_states_path(path))["final_states"]
    traces = [trace(METAL, metal, float(record["trace"]["wall_s"]), case)]
    for name, time_key in st.SUMMARY_TIMES.items():
        label = f"{reference.label} {name}"
        traced = trace(label, data.traces[name], summary["times"][time_key], case)
        filed = summary[f"loss_fraction_{rr.TRACES[name]}"]
        if traced.loss.fraction != filed:
            raise ValueError(
                f"{case.name}: {label} loses {traced.loss.fraction} of its "
                f"particles, its summary says {filed}"
            )
        traces.append(traced)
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
    )


def trace(label: str, final_states: np.ndarray, wall_s: float, case: st.Case) -> Trace:
    """A Trace of final states, with its loss fraction."""
    return Trace(
        label,
        convergence.loss_fraction(final_states, case.tmax_s),
        wall_s,
        final_states,
    )


def summary_markdown(study: st.Study, label: str, results: list[CaseResult]) -> str:
    """The study's tables, one section per case."""
    intro = (
        f"Each case traces the reference run's particles on this Mac's GPU "
        f"(float32) and compares them, particle by particle, with {label}'s "
        f"double and single traces of the same particles. {label} against "
        f"itself, double against single, is the scale of disagreement roundoff "
        f"alone produces."
    )
    parts = [f"# {study.description}", prose(intro)]
    for r in results:
        parts += [f"## {r.case.name}", traces_table(r), comparisons_table(r)]
    return "\n\n".join(parts) + "\n"


def prose(text: str) -> str:
    """A paragraph wrapped as the pages' prose is (reference_runs.PROSE_WIDTH)."""
    return "\n".join(textwrap.wrap(text, rr.PROSE_WIDTH, break_on_hyphens=False))


def traces_table(r: CaseResult) -> str:
    """Markdown table of each trace's losses and tracing time."""
    metal_s = r.traces[0].wall_s
    rows = [
        "| Trace | Lost | Loss fraction (95% CI) | Tracing time | vs Metal |",
        "| --- | --- | --- | --- | --- |",
    ]
    for t in r.traces:
        loss = t.loss
        rows.append(
            f"| {t.label} | {loss.n_lost:,} of {loss.nparticles:,} | "
            f"{loss.fraction:.3%} ({loss.low:.3%} to {loss.high:.3%}) | "
            f"{t.wall_s:.1f} s | {t.wall_s / metal_s:.2f}× |"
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
                {"label": t.label, "wall_s": t.wall_s, **asdict(t.loss)}
                for t in r.traces
            ],
            "comparisons": [{"a": a, "b": b, **asdict(c)} for a, b, c in r.comparisons],
        }
        for r in results
    }


if __name__ == "__main__":
    main(sys.argv[1:])
