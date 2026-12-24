"""Draw the Metal paper's figures and tables from the filed benchmark runs.

Reads the figure config (paper_figures/config.yaml: what each figure shows,
the Macs' names, the paper's names for the benchmarks), the suite's filed
runs (results/) and the studies' results, and writes into OUT:

- one vector PDF per figure;
- the LaTeX tables (tab_*.tex) and the numbers the text quotes
  (results_macros.tex), so that the paper follows new runs;
- provenance.json: the fork's commit, and for each figure the run folders
  it draws and their commits.

Runs are chosen as the benchmark pages choose them (make_plots.py): the
current suite version and workload, sanity check passed, one Mac's runs
pooled only where their code and setup match. Upstream's A100 runs are not
ours to publish and stay on the machine that holds them (references/):
where they are, every CUDA quantity the figures draw is recorded in
OUT/cuda_reference.json, and elsewhere the figures draw it from there
(paper_figures/reference_cache.py). OUT is the paper's private repository,
never the fork.

Usage
-----
python make_paper_figures.py paper_figures/config.yaml OUT
"""

import json
import logging
import subprocess
import sys
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from paper_figures import settings as paper_settings
from paper_figures import (
    a100,
    accuracy,
    agreement,
    appendix,
    collisions,
    headline,
    latex,
    reference_cache,
    studies,
    style,
    throughput,
)
from paper_figures.settings import Settings
from tooling.common import REPO_ROOT

log = logging.getLogger("make_paper_figures")

# figure name -> what draws it; each returns the runs it drew
FIGURES: dict[str, Callable[[Settings, Path], list[dict[str, str | None]]]] = {
    "headline": headline.headline,
    "speedup_overview": throughput.speedup_overview,
    "scaling": throughput.scaling,
    "metal_by_mac": throughput.metal_by_mac,
    "loss_curves": agreement.loss_curves,
    "loss_agreement": agreement.loss_agreement,
    "collisions": collisions.collisions,
    "conservation": accuracy.conservation,
    "a100": a100.a100,
    "appendix": appendix.appendix,
    "study_convergence": studies.loss_convergence,
    "study_outside_code": studies.outside_code,
    "study_saw_nok_fresh": studies.saw_nok_fresh,
}


def main(config_path: Path, out: Path) -> None:
    """Draw every figure and table into out, with their provenance."""
    settings = paper_settings.load(config_path)
    style.apply(settings.layout)
    out.mkdir(parents=True, exist_ok=True)
    cache = reference_cache.use(out)
    figures = {}
    for name, draw in FIGURES.items():
        figures[name] = draw(settings, out)
        log.info("%s: %d run(s)", name, len(figures[name]))
    cache.save()
    fork = git_state()
    latex.write_all(settings, out, fork)
    provenance = {
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "fork": fork,
        "config": str(config_path),
        "figures": figures,
    }
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")


def git_state() -> dict[str, str | bool]:
    """The fork's commit and whether its tree was dirty."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(REPO_ROOT), *args],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    return {
        "commit": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
