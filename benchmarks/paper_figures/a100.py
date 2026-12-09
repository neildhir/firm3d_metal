"""The data-centre comparison: tracing time of 100,000 particles on a Mac's
Metal GPU against upstream's CUDA runs on an NVIDIA A100 (cuda-100k study).

Only the study's summary is read (summary.json, in the fork): the A100 run's
own files stay out of the repository and out of the paper.
"""

import json
from pathlib import Path

from matplotlib.patches import Patch

from paper_figures import data, style
from paper_figures.settings import Settings
from tooling.plotting.common import warn

ROW_IN = 0.36  # height of one case's row [in]
LEGEND_IN = 0.45  # room for the legend below the axes [in]
BAR_HEIGHT = 0.8  # of a case's row, shared by its bars
TRACES = {  # study trace label -> legend text, colour, hatch
    "CUDA double": ("A100, float64", style.CUDA, ""),
    "CUDA single": ("A100, float32", style.CUDA, "////"),
}


def a100(settings: Settings, out: Path) -> list[dict[str, str | None]]:
    """Wall time per case: each study folder's Metal trace, and the A100's
    double and (collisionless cases) single traces."""
    cases: dict[str, dict[str, float]] = {}  # benchmark -> bar label -> wall [s]
    metal_labels: list[str] = []
    drawn = []
    for folder in settings.figures.cuda_100k:
        path = data.study_folder(folder) / "summary.json"
        if not path.is_file():
            warn(f"{path}: not found; left out of the A100 comparison")
            continue
        mac = data.study_mac(data.study_folder(folder), settings)
        metal = f"Metal ({mac.label}), float32"
        metal_labels.append(metal)
        drawn.append({"run": folder, "commit": study_commit(path.parent)})
        for bench, case in json.loads(path.read_text()).items():
            for t in case["traces"]:
                label = metal if t["label"] == "Metal single" else t["label"]
                cases.setdefault(bench, {})[label] = t["wall_s"]
    bars = metal_labels + list(TRACES)
    colours = dict.fromkeys(metal_labels, (style.METAL, "")) | {
        k: (c, h) for k, (_, c, h) in TRACES.items()
    }
    names = [n for n in settings.benchmarks if n in cases]
    fig, (ax,) = style.figure(settings.layout, ROW_IN * len(names) + LEGEND_IN)
    height = BAR_HEIGHT / len(bars)
    for y, name in enumerate(names):
        for i, bar in enumerate(bars):
            if bar not in cases[name]:
                continue
            colour, hatch = colours[bar]
            ax.barh(
                y - BAR_HEIGHT / 2 + (i + 0.5) * height,
                cases[name][bar],
                height=height,
                color=colour if not hatch else "white",
                edgecolor=colour,
                hatch=hatch,
                linewidth=0.6,
            )
    ax.set_yticks(range(len(names)), [settings.short_name(n) for n in names])
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(r"tracing wall time, 100{,}000 particles [s]")
    handles = [
        Patch(facecolor=style.METAL, edgecolor=style.METAL, label=m)
        for m in metal_labels
    ]
    handles += [
        Patch(facecolor="white", edgecolor=c, hatch=h, label=text)
        if h
        else Patch(facecolor=c, edgecolor=c, label=text)
        for text, c, h in TRACES.values()
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=len(handles))
    style.save(fig, out, "a100")
    return drawn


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
