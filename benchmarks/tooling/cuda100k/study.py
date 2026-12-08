"""The cuda-100k study's config, typed at load, and its checks of a reference.

Each case traces one suite benchmark's whole population on the Metal GPU
and compares it, particle by particle, with a reference run's traces of the
same particles (benchmarks/references/). The config
(benchmarks/studies/cuda-100k/config.yaml) holds every parameter; this
module checks and types it, so that a misspelt key fails at load.
"""

import math
from dataclasses import dataclass
from typing import Any

from tooling import common as bc
from tooling import config
from tooling import kinds

STUDY_KEYS = {"description", "reference", "cases"}
CASE_KEYS = {"benchmark", "nparticles", "tmax_s", "cuda_summary"}
# the kinds of benchmark (tooling/kinds.py) compared in distribution, not
# particle by particle: collisions draw random kicks, which differ between
# backends
COLLISIONAL_KINDS = {"collisions", "cartesian_collisions"}
# the keys of a reference run's summary the study checks or reports
SUMMARY_KEYS = {"nparticles", "tolerance", "resolution", "tmax", "times"}


def is_collisional(base: config.BenchmarkConfig) -> bool:
    """Whether a benchmark traces collisions (COLLISIONAL_KINDS)."""
    return kinds.kind_of(base.raw) in COLLISIONAL_KINDS


class StudyConfigError(ValueError):
    """The study's config is malformed: a key missing, unknown, or invalid."""


@dataclass(frozen=True)
class Case:
    """One benchmark's population, traced on Metal and compared with the reference."""

    name: str
    benchmark: str  # the suite benchmark whose field, particle and markers it uses
    nparticles: int  # the reference run's particles, dimensionless
    tmax_s: float  # tracing time [s]
    cuda_summary: str  # the reference run's summary JSON, in its data_dir

    @classmethod
    def from_entry(cls, name: str, entry: dict[str, Any]) -> "Case":
        """Build from the study's ``cases`` entry, checking every key.

        Raises
        ------
        StudyConfigError
            On a missing or unknown key, a benchmark the suite does not
            have, or a non-positive size or tracing time.
        """
        _check_keys(f"case {name}", entry, CASE_KEYS)
        case = cls(
            name=name,
            benchmark=str(entry["benchmark"]),
            nparticles=int(entry["nparticles"]),
            tmax_s=float(entry["tmax_s"]),
            cuda_summary=str(entry["cuda_summary"]),
        )
        if not bc.config_path(case.benchmark).exists():
            raise StudyConfigError(f"case {name}: no benchmark {case.benchmark!r}")
        if case.nparticles < 1 or not 0 < case.tmax_s < math.inf:
            raise StudyConfigError(f"case {name}: nparticles and tmax_s must be > 0")
        return case


@dataclass(frozen=True)
class Study:
    """The study's config."""

    description: str
    reference: str  # the reference run, a file of benchmarks/references/
    cases: dict[str, Case]

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "Study":
        """Build from the parsed YAML, checking every key.

        Raises
        ------
        StudyConfigError
            On a missing or unknown key anywhere in the config.
        """
        _check_keys("study", cfg, STUDY_KEYS)
        return cls(
            description=str(cfg["description"]),
            reference=str(cfg["reference"]),
            cases={k: Case.from_entry(k, v) for k, v in cfg["cases"].items()},
        )


def _check_keys(where: str, entry: Any, keys: set[str]) -> None:
    """Raise StudyConfigError unless entry is a mapping with exactly keys."""
    if not isinstance(entry, dict):
        raise StudyConfigError(f"{where}: expected a section of keys, got {entry!r}")
    if missing := keys - set(entry):
        raise StudyConfigError(f"{where}: missing key(s) {sorted(missing)}")
    if unknown := set(entry) - keys:
        raise StudyConfigError(f"{where}: unknown key(s) {sorted(unknown)}")


def check_workload(
    case: Case, base: config.BenchmarkConfig, summary: dict[str, Any]
) -> None:
    """Fail unless the reference run traced the case's workload.

    Parameters
    ----------
    case : Case
        The case.
    base : config.BenchmarkConfig
        The suite benchmark it traces.
    summary : dict[str, Any]
        The reference run's summary JSON.

    Raises
    ------
    ValueError
        Naming each of size, tracing time, table resolution and tolerance
        in which the reference run differs from the case and its benchmark.
    """
    if missing := SUMMARY_KEYS - set(summary):
        raise ValueError(f"{case.cuda_summary}: no key(s) {sorted(missing)}")
    expected = {
        "nparticles": case.nparticles,
        "tmax": case.tmax_s,
        "resolution": base.resolution(),
        "tolerance": base.tracing.tol("metal"),
    }
    if differ := [
        f"{k} {summary[k]} vs {v}" for k, v in expected.items() if summary[k] != v
    ]:
        raise ValueError(
            f"{case.name}: the reference run traced another workload: "
            + ", ".join(differ)
        )
