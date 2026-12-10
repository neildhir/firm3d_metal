"""The data-centre comparison: tracing time of 100,000 particles on a Mac's
Metal GPU against upstream's CUDA runs on an NVIDIA A100 (cuda-100k study).

Only the study's summary is read (summary.json, in the fork): the A100 run's
own files stay out of the repository and out of the paper.
"""

import json
from pathlib import Path
from typing import Any

from matplotlib.patches import Patch

from paper_figures import data, style
from paper_figures.settings import Settings
from tooling.plotting.common import warn

ROW_IN = 0.36  # height of one case's row [in]
LEGEND_IN = 0.45  # room for the legend below the axes [in]
BAR_HEIGHT = 0.8  # of a case's row, shared by its bars
# every bar differs in its hatching, not only in colour: Metal (one per Mac,
# in the config's order) solid, then dotted; the A100's cross- and
# diagonal-hatched
METAL_HATCHES = ("", "...", "ooo")
TRACES = {  # study trace label -> legend text, colour, hatch
    "CUDA double": ("A100, FP64", style.CUDA, "xxxx"),
    "CUDA single": ("A100, FP32", style.CUDA, "////"),
}


def a100(settings: Settings, out: Path) -> list[dict[str, str | None]]:
    """Wall time per case: each study folder's Metal trace, and the A100's
    double and (collisionless cases) single traces."""
    cases: dict[str, dict[str, float]] = {}  # benchmark -> bar label -> wall [s]
    metal_labels: list[str] = []
    metal_hatches: dict[str, str] = {}
    drawn = []
    for folder in settings.figures.cuda_100k:
        path = data.study_folder(folder) / "summary.json"
        if not path.is_file():
            warn(f"{path}: not found; left out of the A100 comparison")
            continue
        mac = data.study_mac(data.study_folder(folder), settings)
        metal = f"Metal ({mac.label}), FP32"
        metal_labels.append(metal)
        index = settings.macs.index(mac) % len(METAL_HATCHES)
        metal_hatches[metal] = METAL_HATCHES[index]
        drawn.append({"run": folder, "commit": study_commit(path.parent)})
        for bench, case in json.loads(path.read_text()).items():
            for t in case["traces"]:
                label = metal if t["label"] == "Metal single" else t["label"]
                cases.setdefault(bench, {})[label] = t["wall_s"]
    bars = metal_labels + list(TRACES)
    looks = {m: (style.METAL, metal_hatches[m]) for m in metal_labels} | {
        k: (c, h) for k, (_, c, h) in TRACES.items()
    }
    names = [n for n in settings.benchmarks if n in cases]
    fig, (ax,) = style.figure(settings.layout, ROW_IN * len(names) + LEGEND_IN)
    height = BAR_HEIGHT / len(bars)
    for y, name in enumerate(names):
        for i, bar in enumerate(bars):
            if bar not in cases[name]:
                continue
            ax.barh(
                y - BAR_HEIGHT / 2 + (i + 0.5) * height,
                cases[name][bar],
                height=height,
                **bar_look(*looks[bar]),
            )
    ax.set_yticks(range(len(names)), [settings.short_name(n) for n in names])
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(r"Tracing wall time, 100{,}000 particles [s]")
    handles = [Patch(label=m, **bar_look(*looks[m])) for m in metal_labels]
    handles += [Patch(label=text, **bar_look(c, h)) for text, c, h in TRACES.values()]
    style.legend_below(fig, extra=handles, ncols=len(handles))
    style.save(fig, out, "a100")
    return drawn


def bar_look(colour: str, hatch: str) -> dict[str, Any]:
    """A bar's fill: solid in its colour without a hatch, else its hatch in
    its colour on white."""
    if not hatch:
        return {"facecolor": colour, "edgecolor": colour, "linewidth": 0.6}
    return {
        "facecolor": style.WHITE,
        "edgecolor": colour,
        "hatch": hatch,
        "linewidth": 0.6,
    }


def study_commit(folder: Path) -> str:
    """The fork commit a study folder's case files were traced at.

    Raises
    ------
    ValueError
        If its case files name no commit, or several.
    """
    commits = {
        json.loads(p.read_text()).get("commit")
        for p in folder.glob("*.json")
        if p.name != "summary.json"
    } - {None}
    if len(commits) != 1:
        raise ValueError(f"{folder}: case files name commits {sorted(commits)}")
    return commits.pop()
