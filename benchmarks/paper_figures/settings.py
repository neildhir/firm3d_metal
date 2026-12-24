"""The paper's figure config (paper_figures/config.yaml), typed.

A misspelt or missing key fails here, at load time, naming the key.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from tooling import machine as mach

HARDWARE_KEYS = (
    "model_identifier",
    "chip",
    "cpu_performance_cores",
    "cpu_efficiency_cores",
    "gpu_cores",
    "memory_gb",
)  # the order of tooling.machine.hardware_key


@dataclass(frozen=True)
class Layout:
    text_width_in: float  # the paper's \textwidth [in]
    font_size_pt: float  # figure text [pt]
    usetex: bool  # typeset figure text with LaTeX (needs a TeX installation)


@dataclass(frozen=True)
class Mac:
    """A Mac as the paper names it, and the runs that are its."""

    number: int  # its row in the paper's machines table: M_1, M_2, ...
    tag: str  # the run tag its runs are filed under
    hardware: tuple[str | int, ...]  # tooling.machine.hardware_key

    @property
    def label(self) -> str:
        """Its name in the figures (LaTeX math), e.g. M_1 in sans serif."""
        return rf"$\mathsf{{M}}_{{{self.number}}}$"

    @property
    def tex(self) -> str:
        """Its name in generated LaTeX: the paper's \\mac macro."""
        return rf"\mac{{{self.number}}}"

    @property
    def key(self) -> str:
        """Its name in \\paperresult and record keys, e.g. "M1"."""
        return f"M{self.number}"

    @property
    def chip(self) -> str:
        """Its chip, as its hardware record names it, e.g. "Apple M4"."""
        return str(self.hardware[HARDWARE_KEYS.index("chip")])

    def matches(self, machine: dict[str, Any], tag: str | None) -> bool:
        """Whether a run's machine record (and tag, if it has one) is this Mac's."""
        same_tag = tag is None or tag == self.tag
        return same_tag and mach.hardware_key(machine) == self.hardware


@dataclass(frozen=True)
class Equilibrium:
    name: str  # the configuration, as upstream's examples name it
    cite: str  # the paper's bibliography key of the work that introduced it

    @property
    def tex(self) -> str:
        """Its name with its citation, for the paper's tables."""
        return rf"{self.name} \citep{{{self.cite}}}"


@dataclass(frozen=True)
class BenchmarkName:
    name: str  # short name in the figures (LaTeX)
    group: str  # key of Settings.groups


@dataclass(frozen=True)
class Figures:
    headline: tuple[str, ...]  # the opening figure's benchmarks, left to right
    scaling: tuple[str, ...]
    loss_curves: tuple[str, ...]
    loss_agreement: tuple[str, ...]
    collision_distributions: str
    collision_shifts: tuple[str, ...]
    conservation: str
    cuda_100k: tuple[str, ...]  # study result folders, relative to benchmarks/


@dataclass(frozen=True)
class LossConvergence:
    config: str  # the study's config, relative to benchmarks/
    results: str  # its result folder, relative to benchmarks/
    cases: dict[str, str]  # case -> its panel title (LaTeX)


@dataclass(frozen=True)
class OutsideCode:
    config: str  # the study's config, relative to benchmarks/
    results: str  # its result folder, relative to benchmarks/
    cases: dict[str, str]  # case -> its panel title (LaTeX)
    traces: dict[str, str]  # trace label -> legend text; the traces drawn, in order


@dataclass(frozen=True)
class SawNokFresh:
    results: str  # the study's result folder, relative to benchmarks/
    benchmark: str  # the suite benchmark it draws a fresh sample of


@dataclass(frozen=True)
class Studies:
    loss_convergence: LossConvergence
    outside_code: OutsideCode
    saw_nok_fresh: SawNokFresh


@dataclass(frozen=True, eq=False)  # hashed by identity, for the data caches
class Settings:
    layout: Layout
    macs: tuple[Mac, ...]
    equilibria: dict[str, Equilibrium]  # input file name -> configuration
    groups: dict[str, str]  # group key -> heading, in order
    benchmarks: dict[str, BenchmarkName]  # suite name -> how the paper shows it

    figures: Figures
    studies: Studies

    def mac(self, machine: dict[str, Any], tag: str | None = None) -> Mac:
        """The listed Mac a run's machine record (and tag) belongs to.

        Raises
        ------
        ValueError
            If no listed Mac matches, or (without a tag) more than one does.
        """
        found = [m for m in self.macs if m.matches(machine, tag)]
        if len(found) == 1:
            return found[0]
        what = "no Mac" if not found else f"{len(found)} Macs"
        raise ValueError(
            f"{what} in the paper's config match the run's machine "
            f"{mach.label(machine)} (tag {tag}); list it under machines:"
        )

    def short_name(self, benchmark: str) -> str:
        """The benchmark's short name in the figures.

        Raises
        ------
        ValueError
            If the config does not name the benchmark.
        """
        if benchmark not in self.benchmarks:
            raise ValueError(f"{benchmark}: not under benchmarks: in the config")
        return self.benchmarks[benchmark].name


def load(path: Path) -> Settings:
    """Read and check the figure config.

    Raises
    ------
    ValueError
        If a section or key is missing or unknown, a benchmark names an
        unknown group, or a figure names a benchmark the config does not.
    """
    raw = yaml.safe_load(path.read_text())
    top = _keys(
        raw,
        {
            "layout",
            "machines",
            "equilibria",
            "groups",
            "benchmarks",
            "figures",
            "studies",
        },
    )
    layout = Layout(**_keys(top["layout"], {"text_width_in", "font_size_pt", "usetex"}))
    macs = tuple(
        Mac(
            number=int(m["number"]),
            tag=m["tag"],
            hardware=tuple(m[k] for k in HARDWARE_KEYS),
        )
        for m in (_keys(m, {"number", "tag", *HARDWARE_KEYS}) for m in top["machines"])
    )
    if len({m.number for m in macs}) != len(macs):
        raise ValueError("machines: two Macs share a number")
    groups = dict(top["groups"])
    benchmarks = {
        name: BenchmarkName(**_keys(entry, {"name", "group"}))
        for name, entry in top["benchmarks"].items()
    }
    if bad := [b for b, e in benchmarks.items() if e.group not in groups]:
        raise ValueError(f"benchmarks with an unknown group: {', '.join(bad)}")
    figures = figures_section(top["figures"])
    named = {
        *figures.headline,
        *figures.scaling,
        *figures.loss_curves,
        *figures.loss_agreement,
        figures.collision_distributions,
        *figures.collision_shifts,
        figures.conservation,
    }
    studies = studies_section(top["studies"])
    named.add(studies.saw_nok_fresh.benchmark)
    if unknown := sorted(named - benchmarks.keys()):
        raise ValueError(f"figures name unknown benchmarks: {', '.join(unknown)}")
    return Settings(
        layout=layout,
        macs=macs,
        equilibria={
            file: Equilibrium(**_keys(entry, {"name", "cite"}))
            for file, entry in top["equilibria"].items()
        },
        groups=groups,
        benchmarks=benchmarks,
        figures=figures,
        studies=studies,
    )


def studies_section(raw: Any) -> Studies:
    """The studies: section, typed."""
    s = _keys(raw, {"loss_convergence", "outside_code", "saw_nok_fresh"})
    return Studies(
        loss_convergence=LossConvergence(
            **_keys(s["loss_convergence"], {"config", "results", "cases"})
        ),
        outside_code=OutsideCode(
            **_keys(s["outside_code"], {"config", "results", "cases", "traces"})
        ),
        saw_nok_fresh=SawNokFresh(
            **_keys(s["saw_nok_fresh"], {"results", "benchmark"})
        ),
    )


def figures_section(raw: Any) -> Figures:
    """The figures: section, typed."""
    f = _keys(
        raw,
        {
            "headline",
            "scaling",
            "loss_curves",
            "loss_agreement",
            "collision_distributions",
            "collision_shifts",
            "conservation",
            "cuda_100k",
        },
    )
    return Figures(
        headline=tuple(f["headline"]),
        scaling=tuple(f["scaling"]),
        loss_curves=tuple(f["loss_curves"]),
        loss_agreement=tuple(f["loss_agreement"]),
        collision_distributions=f["collision_distributions"],
        collision_shifts=tuple(f["collision_shifts"]),
        conservation=f["conservation"],
        cuda_100k=tuple(f["cuda_100k"]),
    )


def _keys(section: Any, keys: set[str]) -> dict[str, Any]:
    """A section as a dict with exactly the given keys.

    Raises
    ------
    ValueError
        If the section is not a mapping, or its keys differ.
    """
    if not isinstance(section, dict):
        raise ValueError(
            f"expected a mapping with keys {sorted(keys)}, got {section!r}"
        )
    missing, unknown = keys - section.keys(), section.keys() - keys
    if missing or unknown:
        raise ValueError(
            f"section {sorted(section)}: missing {sorted(missing)}, "
            f"unknown {sorted(unknown)}"
        )
    return section
