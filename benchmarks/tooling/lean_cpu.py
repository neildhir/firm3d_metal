"""The lean-cpu study: lean CPU legs against the filed suite runs' CPU legs.

For each benchmark of the study's config (studies/lean-cpu/config.yaml),
compares the lean leg's cpu.json with its baseline run's: the headline wall
time (the validation ensemble's, or a conservation sweep's total), the
speedup of the baseline's Metal leg over each CPU, and whether the lean leg's
outputs (final states or drifts) are bitwise those of the baseline.

Usage, from benchmarks/
-----------------------
python -m tooling.lean_cpu studies/lean-cpu/config.yaml
"""

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

OUTPUTS = ("cpu_final_states.npz", "cpu_drift.npz")  # a leg's per-marker output


@dataclass(frozen=True)
class Study:
    lean_commit: str
    upstream_pr: int
    results: Path  # the lean legs' folder, one subfolder per benchmark
    baselines: dict[str, Path]  # benchmark -> its baseline run folder


@dataclass(frozen=True)
class Row:
    benchmark: str
    upstream_s: float  # baseline CPU headline wall time [s]
    lean_s: float  # lean CPU headline wall time [s]
    metal_s: float  # baseline Metal headline wall time [s]
    identical: bool  # lean outputs bitwise equal to the baseline's

    @property
    def lean_speedup(self) -> float:
        """How many times faster the lean CPU leg is."""
        return self.upstream_s / self.lean_s


def load(path: Path, bench_dir: Path) -> Study:
    """Read the study config; paths in it are relative to bench_dir.

    Raises
    ------
    ValueError
        If a section or key is missing or unknown.
    """
    raw = yaml.safe_load(path.read_text())
    if set(raw) != {"lean", "results", "baselines"}:
        raise ValueError(f"{path}: sections {sorted(raw)}")
    lean = raw["lean"]
    if set(lean) != {"branch", "commit", "upstream_pr"}:
        raise ValueError(f"{path}: lean keys {sorted(lean)}")
    return Study(
        lean_commit=lean["commit"],
        upstream_pr=int(lean["upstream_pr"]),
        results=bench_dir / raw["results"],
        baselines={b: bench_dir / p for b, p in raw["baselines"].items()},
    )


def compare(study: Study) -> list[Row]:
    """One row per benchmark, in the config's order.

    Raises
    ------
    ValueError
        If a lean leg's or baseline's files are missing.
    """
    rows = []
    for bench, baseline in study.baselines.items():
        lean_dir = study.results / bench
        if not (lean_dir / "cpu.json").is_file() or not baseline.is_dir():
            raise ValueError(f"{bench}: no lean leg in {lean_dir} or no {baseline}")
        lean = json.loads((lean_dir / "cpu.json").read_text())
        cpu = json.loads((baseline / "cpu.json").read_text())
        metal = json.loads((baseline / "metal.json").read_text())
        rows.append(
            Row(
                bench,
                headline_wall(cpu),
                headline_wall(lean),
                headline_wall(metal),
                same_outputs(baseline, lean_dir),
            )
        )
    return rows


def headline_wall(leg: dict[str, Any]) -> float:
    """A leg's headline wall time [s]: its validation ensemble's, or for a
    conservation sweep the sum over its cells."""
    if "cells" in leg:
        return float(sum(c["wall_s"] for c in leg["cells"]))
    return float(leg["validation"]["wall_s"])


def same_outputs(a: Path, b: Path) -> bool:
    """Whether two legs' per-marker outputs hold bitwise equal arrays.

    Raises
    ------
    ValueError
        If the folders do not hold the same output file.
    """
    names = [n for n in OUTPUTS if (a / n).is_file() and (b / n).is_file()]
    if not names:
        raise ValueError(f"no common output file in {a} and {b}")
    with np.load(a / names[0]) as x, np.load(b / names[0]) as y:
        return set(x.files) == set(y.files) and all(
            x[k].dtype == y[k].dtype
            and x[k].shape == y[k].shape
            and x[k].tobytes() == y[k].tobytes()
            for k in x.files
        )


def table(rows: list[Row]) -> str:
    """The comparison as a Markdown table."""
    lines = [
        "| Benchmark | CPU, upstream | CPU, lean | Lean faster by | "
        "Metal over upstream CPU | Metal over lean CPU | Outputs |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        lines.append(
            f"| {r.benchmark} | {r.upstream_s:.1f} s | {r.lean_s:.1f} s | "
            f"{r.lean_speedup:.2f}× | {r.upstream_s / r.metal_s:.1f}× | "
            f"{r.lean_s / r.metal_s:.1f}× | "
            f"{'bitwise identical' if r.identical else 'differ'} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    bench = Path(__file__).resolve().parents[1]
    print(table(compare(load(Path(sys.argv[1]), bench))))
