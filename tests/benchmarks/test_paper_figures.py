"""Tests of the paper's figures and tables (make_paper_figures.py), on
synthetic runs: one loss, one collisional and one conservation benchmark,
and a synthetic cuda-100k summary, drawn without LaTeX (CI has none)."""

import contextlib
import io
import json
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import matplotlib.pyplot as plt
import numpy as np
import yaml

import make_paper_figures as mpf
import make_plots as mp
from matplotlib.artist import Artist
from matplotlib.container import ErrorbarContainer
from matplotlib.lines import Line2D

from paper_figures import (
    agreement,
    data,
    headline,
    latex,
    reference_cache,
    style,
    throughput,
    vision,
)
from paper_figures import settings as paper_settings
from tests.benchmarks.support import (
    N,
    TMAX,
    final_states,
    machine_record,
    synthetic_survivors,
    write_collision_run,
    write_conservation_run,
    write_loss_run,
)
from tooling import survivor_fields as sf
from tooling.plotting import common as pc

LOSS, COLLISIONS, CONSERVATION = "synth-loss", "synth-collisions", "synth-conservation"
STUDY = "studies/cuda-100k/results/synthetic"
FRESH = "studies/fresh/results/synthetic"  # a synthetic fresh-sample study
# the fork's own filed studies, linked into the synthetic benchmarks folder
REAL_STUDIES = ("loss-convergence", "outside-code")
PDFS = (
    "headline",
    "speedup_overview",
    "scaling",
    "metal_by_mac",
    "loss_curves",
    "loss_agreement",
    "collisions",
    "conservation",
    "a100",
    "study_convergence_losses",
    "study_convergence_comparisons",
    "study_outside_code",
    "study_saw_nok_fresh",
)
CPU_WALL_SCALE = 7.0  # support.write_loss_run's default: CPU wall over GPU wall
# support.loss_results: the validation ensemble's GPU wall time [s], which
# the CPU's is CPU_WALL_SCALE times
VALIDATION_GPU_WALL = 20.0
STUDY_N = 100_000  # particles of the synthetic cuda-100k study's traces
STUDY_METAL_WALL = 30.0  # its Metal trace's wall time [s]
# particles traced per second: the loss run's CPU leg, the study's Metal trace
CPU_RATE = N / (VALIDATION_GPU_WALL * CPU_WALL_SCALE)
METAL_RATE = STUDY_N / STUDY_METAL_WALL
COMMIT = "0" * 40
CREATED = "2026-12-09T12:00:00-08:00"  # when the synthetic runs were filed


def results_dir(root: Path) -> Path:
    """Where the synthetic runs are filed under root."""
    return root / "results"


def paper_config(tag: str = "neil") -> dict[str, Any]:
    """A figure config over the synthetic benchmarks, its Mac the
    synthetic runs' machine (support.machine_record) under tag."""
    m = machine_record()
    return {
        "layout": {"text_width_in": 6.5, "font_size_pt": 8, "usetex": False},
        "machines": [
            {
                "number": 1,
                "tag": tag,
                **{k: m[k] for k in paper_settings.HARDWARE_KEYS},
            }
        ],
        "equilibria": {"synthetic_boozmn.nc": {"name": "Synthetic", "cite": "key"}},
        "groups": {"losses": "Losses", "collisional": "Collisions", "other": "Other"},
        "benchmarks": {
            LOSS: {"name": "loss", "group": "losses"},
            COLLISIONS: {"name": "collisions", "group": "collisional"},
            CONSERVATION: {"name": "conservation", "group": "other"},
        },
        "figures": {
            "headline": [LOSS],
            "scaling": [LOSS],
            "loss_curves": [LOSS],
            "loss_agreement": [LOSS],
            "collision_distributions": COLLISIONS,
            "collision_shifts": [COLLISIONS],
            "conservation": CONSERVATION,
            "cuda_100k": [STUDY],
        },
        "studies": real_studies_config()
        | {"saw_nok_fresh": {"results": FRESH, "benchmark": LOSS}},
    }


def real_studies_config() -> dict[str, Any]:
    """The fork config's loss-convergence and outside-code entries."""
    fork = yaml.safe_load((mp.BENCH_DIR / "paper_figures" / "config.yaml").read_text())[
        "studies"
    ]
    return {k: fork[k] for k in ("loss_convergence", "outside_code")}


def link_real_studies(root: Path) -> None:
    """The fork's filed studies, linked under root/studies."""
    (root / "studies").mkdir(exist_ok=True)
    for name in REAL_STUDIES:
        (root / "studies" / name).symlink_to(mp.BENCH_DIR / "studies" / name)


def write_fresh_sample(root: Path) -> None:
    """A fresh-sample result folder: CPU and Metal traces of other markers."""
    folder = root / FRESH
    folder.mkdir(parents=True)
    for leg, offset in (("cpu", 5), ("metal", 6)):
        states = final_states(N, TMAX, lost_fraction=0.1, offset=offset)
        np.savez_compressed(folder / f"{leg}_final_states.npz", final_states=states)


def write_study(root: Path, tmax_s: float = TMAX) -> None:
    """A cuda-100k result folder: one case file and the summary of one
    collisionless case, STUDY_N particles traced for tmax_s, Metal 3x
    slower than the A100 in double."""
    folder = root / STUDY
    folder.mkdir(parents=True)
    case = {"machine": machine_record(), "commit": COMMIT, "tmax_s": tmax_s}
    (folder / f"{LOSS}.json").write_text(json.dumps(case))
    traces = [
        {"label": label, "wall_s": wall, "n_lost": lost, "nparticles": STUDY_N}
        for label, wall, lost in (
            ("Metal single", STUDY_METAL_WALL, 100),
            ("CUDA double", 10.0, 101),
            ("CUDA single", 6.0, 99),
        )
    ]
    comparison = {
        "only_a": 5,
        "only_b": 4,
        "fate_p": 1.0,
        "loss_change": -0.01,
        "loss_change_ci": [-0.05, 0.03],
    }
    summary = {
        LOSS: {
            "traces": traces,
            "comparisons": [
                {"a": "CUDA double", "b": "Metal single", **comparison},
                {"a": "CUDA double", "b": "CUDA single", **comparison},
            ],
            "distributions": [],
        }
    }
    (folder / "summary.json").write_text(json.dumps(summary))


def draw(root: Path, config: dict[str, Any]) -> Path:
    """make_paper_figures.main over the benchmarks laid out under root;
    returns the output folder."""
    path = root / "paper.yaml"
    path.write_text(yaml.safe_dump(config))
    out = root / "out"
    with (
        mock.patch.object(mp, "RESULTS_DIR", root / "results"),
        mock.patch.object(mp, "BENCH_DIR", root),
        mock.patch.object(sf, "survivors", synthetic_survivors),
        contextlib.redirect_stderr(io.StringIO()),
    ):
        mpf.main(path, out)
    return out


class TestMakePaperFigures(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        results = results_dir(self.root)
        created = CREATED
        write_loss_run(results / LOSS, "run-loss", created=created)
        write_collision_run(results / COLLISIONS, "run-coll", created=created)
        write_conservation_run(
            results / CONSERVATION, "run-cons", created=created, mpi_ranks=8
        )
        write_study(self.root)
        link_real_studies(self.root)
        write_fresh_sample(self.root)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_draws_every_figure_and_table(self) -> None:
        out = draw(self.root, paper_config())
        for name in PDFS:
            self.assertTrue((out / f"{name}.pdf").is_file(), name)
        for bench in (LOSS, COLLISIONS, CONSERVATION):
            self.assertTrue((out / f"app_{bench}.pdf").is_file(), bench)
        for name in ("tab_machines", "tab_suite", "tab_cuda100k", "results_macros"):
            self.assertIn("AUTO-GENERATED", (out / f"{name}.tex").read_text())
        self.assertIn(
            r"\includegraphics[width=\textwidth]{figures/app_synth-loss.pdf}",
            (out / "appendix_benchmarks.tex").read_text(),
        )

    def test_suite_table_gives_the_compared_particles_time_and_cuda_marks(self) -> None:
        suite = (draw(self.root, paper_config()) / "tab_suite.tex").read_text()
        loss = next(
            row for row in suite.splitlines() if row.startswith(r"\quad loss &")
        )
        # the loss run's scaling legs trace for 1 ms, its compared particles for TMAX
        particles = f"{N:,}".replace(",", "{,}")
        self.assertIn(rf"& {TMAX * 1e3:g}\,ms & {particles} &", loss)
        # no synthetic benchmark has a CUDA reference
        self.assertTrue(loss.endswith(rf"& {latex.CUDA_NOT_RAN} \\"), loss)

    def test_provenance_names_the_runs_each_figure_draws(self) -> None:
        out = draw(self.root, paper_config())
        provenance = json.loads((out / "provenance.json").read_text())
        self.assertEqual(set(provenance["figures"]), set(mpf.FIGURES))
        self.assertEqual(
            [s["run"] for s in provenance["figures"]["scaling"]],
            [f"results/{LOSS}/run-loss"],
        )
        self.assertEqual(
            provenance["figures"]["a100"], [{"run": STUDY, "commit": COMMIT}]
        )
        # the opening figure draws the suite's run and the study
        self.assertEqual(
            [s["run"] for s in provenance["figures"]["headline"]],
            [f"results/{LOSS}/run-loss", STUDY],
        )
        self.assertIn("commit", provenance["fork"])

    def test_macros_carry_the_runs_numbers(self) -> None:
        macros = (draw(self.root, paper_config()) / "results_macros.tex").read_text()
        # identical CPU and GPU traces: no change in markers lost
        for key, value in (
            (f"speedup/{LOSS}/M1", f"{CPU_WALL_SCALE:.1f}"),
            (f"losschange/{LOSS}/M1", r"+0\%"),
            (f"a100-f64/{LOSS}/M1", "3.0"),
            (f"a100-f32/{LOSS}/M1", "5.0"),
            # one benchmark: the least and the greatest ratio are the same
            ("headline-speedup-min/M1", f"{METAL_RATE / CPU_RATE:.0f}"),
            ("headline-speedup-max/M1", f"{METAL_RATE / CPU_RATE:.0f}"),
            ("headline-a100-min/M1", "3.0"),
            ("headline-a100-max/M1", "5.0"),
        ):
            self.assertIn(rf"\csname paperresult@{key}\endcsname{{{value}}}", macros)

    def test_machines_table_lists_the_ranks_of_every_run(self) -> None:
        table = (draw(self.root, paper_config()) / "tab_machines.tex").read_text()
        self.assertIn(r"\mac{1} & MacBook Pro (Mac16,1) & Apple M4", table)
        self.assertIn("& 8, 10 \\\\", table)

    def test_a_cpu_leg_on_fewer_ranks_than_cores_is_capped(self) -> None:
        # the conservation run's CPU leg ran on 8 of the synthetic Mac's 10 cores
        macros = (draw(self.root, paper_config()) / "results_macros.tex").read_text()
        self.assertIn(rf"paperresult@cpuranks/{CONSERVATION}/M1\endcsname{{8}}", macros)
        settings = paper_settings.load(self.root / "paper.yaml")
        with mock.patch.object(mp, "RESULTS_DIR", self.root / "results"):
            capped = {
                name: throughput.cpu_capped(b, b.macs[0])
                for name in (LOSS, CONSERVATION)
                for b in [data.benchmark(name, settings)]
            }
        self.assertEqual(capped, {LOSS: False, CONSERVATION: True})

    def test_a_mac_not_in_the_config_stops_the_figures(self) -> None:
        with self.assertRaisesRegex(ValueError, "no Mac in the paper's config"):
            draw(self.root, paper_config(tag="someone-else"))


class TestColourVision(unittest.TestCase):
    """For colour-blind readers: the figures use only the Okabe-Ito palette
    and never tell two things apart by colour alone."""

    def test_every_figure_draws_in_palette_colours_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_loss_run(results_dir(root) / LOSS, "run-loss", created=CREATED)
            write_collision_run(
                results_dir(root) / COLLISIONS, "run-coll", created=CREATED
            )
            write_conservation_run(
                results_dir(root) / CONSERVATION, "run-cons", created=CREATED
            )
            write_study(root)
            link_real_studies(root)
            write_fresh_sample(root)
            used: dict[str, set[str]] = {}
            save = style.save

            def recording_save(fig: Any, out: Path, name: str) -> Path:
                used[name] = style.data_colours(fig)
                return save(fig, out, name)

            with mock.patch.object(style, "save", recording_save):
                draw(root, paper_config())
        palette = {c.lower() for c in style.PALETTE.values()}
        self.assertGreater(len(used), 10)
        for name, colours in used.items():
            self.assertLessEqual(colours, palette, f"{name}: {colours - palette}")

    def test_legend_entries_differing_only_in_hue_are_refused(self) -> None:
        a = Line2D([], [], color=style.CPU, linestyle="-", label="a")
        b = Line2D([], [], color=style.PALETTE["Vermillion"], linestyle="-", label="b")
        with self.assertRaisesRegex(ValueError, "differ only in colour"):
            pc.check_distinct_without_colour([a, b])
        dashed = Line2D([], [], color=b.get_color(), linestyle="--", label="c")
        pc.check_distinct_without_colour([a, dashed])

    def test_cpu_and_metal_differ_in_lightness(self) -> None:
        # both solid and equally wide: told apart by lightness alone
        cpu, metal = (
            Line2D([], [], label=style.BACKENDS[b][0], **style.backend(b))
            for b in ("cpu", "metal")
        )
        handles: list[Artist] = [cpu, metal]
        pc.check_distinct_without_colour(handles)
        self.assertEqual(cpu.get_linestyle(), metal.get_linestyle())
        self.assertEqual(cpu.get_linewidth(), metal.get_linewidth())

    def test_faint_cpu_and_metal_need_metals_markers(self) -> None:
        # at OVERLAY_ALPHA both lines are near white: lightness no longer
        # tells them apart, Metal's hollow markers do
        bare: list[Artist] = [
            Line2D([], [], label=leg, **style.overlay(leg)) for leg in ("cpu", "metal")
        ]
        with self.assertRaisesRegex(ValueError, "differ only in colour"):
            pc.check_distinct_without_colour(bare)
        marked: list[Artist] = [
            Line2D([], [], label=leg, **style.legend_look(leg, True, "o"))
            for leg in ("cpu", "metal")
        ]
        pc.check_distinct_without_colour(marked)

    def test_metal_traces_carry_opaque_hollow_markers(self) -> None:
        settings = paper_settings.load(mp.BENCH_DIR / "paper_figures" / "config.yaml")
        mac = settings.macs[0]
        metal = style.trace("metal", settings.macs, mac, several=False)
        self.assertEqual(metal["markerfacecolor"], "none")
        self.assertEqual(metal["markeredgecolor"], style.METAL)  # opaque
        self.assertAlmostEqual(metal["color"][3], style.OVERLAY_ALPHA)
        self.assertNotIn("marker", style.trace("cpu", settings.macs, mac, False))

    def test_white_and_black_survive_every_deficiency(self) -> None:
        for kind in vision.DEFICIENCIES:
            # Machado's rows sum to 1 within 1e-6: white maps to white to 1e-3
            np.testing.assert_allclose(
                vision.simulate(np.ones(3), kind), np.ones(3), atol=1e-3, err_msg=kind
            )
            np.testing.assert_allclose(
                vision.simulate(np.zeros(3), kind), np.zeros(3), atol=1e-12
            )

    def test_achromatopsia_sees_greys(self) -> None:
        for colour in style.PALETTE.values():
            seen = vision.simulate(vision.hex_rgb(colour), "achromatopsia")
            self.assertAlmostEqual(float(np.ptp(seen)), 0.0, places=12, msg=colour)


class TestSpeedupOverview(unittest.TestCase):
    """Figure 1: a bar from 1 per benchmark and Mac, its value printed at
    its end; ready for more Macs than the paper has so far."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        results = results_dir(self.root)
        write_loss_run(results / LOSS, "run-loss", created=CREATED)
        write_collision_run(results / COLLISIONS, "run-coll", created=CREATED)
        write_conservation_run(
            results / CONSERVATION, "run-cons", created=CREATED, mpi_ranks=8
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def overview(self, config: dict[str, Any]) -> tuple[Any, paper_settings.Settings]:
        """The speedup figure of config's Macs, unsaved, and its settings."""
        path = self.root / "paper.yaml"
        path.write_text(yaml.safe_dump(config))
        settings = paper_settings.load(path)
        figures: dict[str, Any] = {}
        with (
            mock.patch.object(mp, "RESULTS_DIR", results_dir(self.root)),
            mock.patch.object(mp, "BENCH_DIR", self.root),
            mock.patch.object(
                style, "save", lambda fig, out, name: figures.setdefault(name, fig)
            ),
        ):
            throughput.speedup_overview(settings, self.root)
        return figures["speedup_overview"], settings

    def test_one_mac_draws_solid_labelled_bars_and_no_mac_legend(self) -> None:
        fig, _ = self.overview(paper_config())
        (ax,) = fig.axes
        bars = ax.patches
        self.assertEqual(len(bars), 3)  # one per benchmark
        self.assertEqual({b.get_hatch() for b in bars}, {None})
        self.assertTrue(all(b.get_x() == 0.0 for b in bars))  # linear, from 0
        texts = [t.get_text() for t in ax.texts]
        self.assertIn(throughput.bar_value(CPU_WALL_SCALE, style.TIMES), texts)
        # the conservation run's CPU leg ran on 8 of 10 cores: daggered
        self.assertEqual(sum(t.endswith(throughput.CAPPED_MARK) for t in texts), 1)
        (legend,) = fig.legends
        self.assertEqual(
            [t.get_text() for t in legend.get_texts()], [throughput.CAPPED_LABEL]
        )

    def test_several_macs_get_a_hatched_bar_each_and_a_legend(self) -> None:
        pro = machine_record(chip="Apple M4 Pro", gpu_cores=20, cpu_cores=14)
        write_loss_run(
            results_dir(self.root) / LOSS,
            "run-loss-pro",
            created=CREATED,
            machine=pro,
            cpu_wall_scale=20.0,
        )
        config = paper_config()
        second = {"number": 2, "tag": "neil"}
        config["machines"].append(
            second | {k: pro[k] for k in paper_settings.HARDWARE_KEYS}
        )
        fig, settings = self.overview(config)
        (ax,) = fig.axes
        row = [n for _, n in throughput.grouped_rows(settings)].index(LOSS)
        loss = [
            b for b in ax.patches if abs(b.get_y() + b.get_height() / 2 - row) < 0.5
        ]
        self.assertEqual(len(loss), 2)
        self.assertEqual(
            [b.get_hatch() for b in sorted(loss, key=lambda b: b.get_y())],
            [None, style.MAC_HATCHES[1]],
        )
        self.assertIn(
            throughput.bar_value(20.0, style.TIMES), [t.get_text() for t in ax.texts]
        )
        (legend,) = fig.legends
        labels = [t.get_text() for t in legend.get_texts()]
        self.assertEqual(labels[:2], [m.label for m in settings.macs])
        self.assertIn(throughput.CAPPED_LABEL, labels)


class TestHeadline(unittest.TestCase):
    """The opening figure: per benchmark a bar for the Mac's CPU, its Metal
    GPU and the A100 in each precision, each as tall as its rate."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        write_loss_run(results_dir(self.root) / LOSS, "run-loss", created=CREATED)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def figure(self) -> Any:
        """The opening figure of the synthetic runs under root, unsaved."""
        path = self.root / "paper.yaml"
        path.write_text(yaml.safe_dump(paper_config()))
        settings = paper_settings.load(path)
        figures: dict[str, Any] = {}
        with (
            mock.patch.object(mp, "RESULTS_DIR", results_dir(self.root)),
            mock.patch.object(mp, "BENCH_DIR", self.root),
            mock.patch.object(
                style, "save", lambda fig, out, name: figures.setdefault(name, fig)
            ),
        ):
            headline.headline(settings, self.root)
        return figures["headline"]

    def test_each_bar_is_as_tall_as_its_trace_s_rate(self) -> None:
        write_study(self.root)
        (ax,) = self.figure().axes
        bars = sorted(ax.patches, key=lambda b: b.get_x())
        # the CPU traced N particles, the GPUs STUDY_N: the rates compare
        np.testing.assert_allclose(
            [b.get_height() for b in bars],
            [CPU_RATE, METAL_RATE, STUDY_N / 10.0, STUDY_N / 6.0],
            rtol=1e-12,
        )
        # logarithmic, from below the lowest rate: the CPU's bar shows too
        self.assertEqual(ax.get_yscale(), "log")
        low, high = ax.get_ylim()
        self.assertLess(low, CPU_RATE)
        self.assertGreater(high, STUDY_N / 6.0)
        # the Mac's bars solid, the A100's hatched: no bar told by hue alone
        self.assertEqual([b.get_hatch() for b in bars], [None, None, "xxxx", "////"])
        self.assertEqual(
            [t.get_text() for t in ax.texts],
            [headline.rate_text(b.get_height()) for b in bars],
        )

    def test_the_panel_keeps_its_box_and_labels_whole_rates(self) -> None:
        write_study(self.root)
        (ax,) = self.figure().axes
        self.assertTrue(all(ax.spines[side].get_visible() for side in ax.spines))
        label = ax.yaxis.get_major_formatter()
        self.assertEqual(label(10_000.0, 0), "$10{,}000$")
        self.assertEqual(label(0.1, 1), "$0.1$")

    def test_the_legend_names_each_bar_s_hardware_and_precision(self) -> None:
        write_study(self.root)
        (legend,) = self.figure().legends
        self.assertEqual(
            [t.get_text() for t in legend.get_texts()],
            [
                "CPU, Apple M4 (FP64)",
                "Metal GPU, Apple M4 (FP32)",
                "CUDA GPU, NVIDIA A100 (FP64)",
                "CUDA GPU, NVIDIA A100 (FP32)",
            ],
        )

    def test_a_cpu_leg_on_fewer_ranks_than_cores_is_daggered(self) -> None:
        write_study(self.root)
        with mock.patch.object(throughput, "cpu_capped", return_value=True):
            fig = self.figure()
        texts = [t.get_text() for t in fig.axes[0].texts]
        self.assertEqual(
            [t.endswith(throughput.CAPPED_MARK) for t in texts],
            [True, False, False, False],
        )
        (legend,) = fig.legends
        self.assertEqual(legend.get_texts()[-1].get_text(), throughput.CAPPED_LABEL)

    def test_traces_of_different_tracing_times_stop_the_figure(self) -> None:
        # a rate over another tracing time would not compare
        write_study(self.root, tmax_s=10 * TMAX)
        with self.assertRaisesRegex(ValueError, "their rates do not compare"):
            self.figure()


class TestCellFigures(unittest.TestCase):
    """Figures 2 and 3: a square main panel over a foot half as tall, one
    cell per benchmark; figure 3's legend fills its spare cell."""

    def test_loss_curves_leave_their_legend_in_the_spare_cell(self) -> None:
        figures: dict[str, Any] = {}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_loss_run(results_dir(root) / LOSS, "run-loss", created=CREATED)
            write_collision_run(
                results_dir(root) / COLLISIONS, "run-coll", created=CREATED
            )
            write_conservation_run(
                results_dir(root) / CONSERVATION, "run-cons", created=CREATED
            )
            write_study(root)
            link_real_studies(root)
            write_fresh_sample(root)
            save = style.save

            def keep(fig: Any, out: Path, name: str) -> Path:
                figures[name] = fig
                return save(fig, out, name)

            with mock.patch.object(style, "save", keep):
                draw(root, paper_config())
        axes = figures["loss_curves"].axes
        top, foot = axes[0], axes[1]  # the first cell: its main panel, its foot
        width_in, height_in = figures["loss_curves"].get_size_inches()
        main, under = top.get_position(), foot.get_position()
        # height over width in inches; only float rounding of the placement
        for box, aspect in (
            (main, style.CELL_ASPECT),
            (under, style.CELL_ASPECT * style.CELL_FOOT),
        ):
            np.testing.assert_allclose(
                box.height * height_in / (box.width * width_in), aspect, rtol=1e-12
            )
        np.testing.assert_allclose(under.y1, main.y0, rtol=0, atol=1e-12)  # touching
        self.assertEqual(foot.get_ylabel(), r"Metal $-$ CPU")
        # identical CPU and Metal traces: the difference is zero throughout
        (difference, *_) = foot.get_lines()
        np.testing.assert_array_equal(np.asarray(difference.get_ydata()), 0.0)
        spare = axes[2]  # one benchmark in three columns: the next cell is spare
        self.assertIsNotNone(spare.get_legend())
        self.assertEqual(figures["loss_curves"].legends, [])
        # figure 8: one bar per benchmark with a Metal wall time
        (bars_ax,) = figures["metal_by_mac"].axes
        self.assertEqual(len(bars_ax.patches), 2)  # conservation has none
        self.assertTrue(
            all(t.get_text().endswith(r"\,\mathrm{s}$") for t in bars_ax.texts)
        )

    def test_stacked_cpu_and_metal_differ_in_lightness(self) -> None:
        # CPU opaque, Metal at 0.75 over it: told apart without colour or markers
        handles: list[Artist] = [
            Line2D([], [], label=leg, **style.legend_line(style.stacked(leg)))
            for leg in ("cpu", "metal", "cuda")
        ]
        pc.check_distinct_without_colour(handles)


class TestLossAgreement(unittest.TestCase):
    def test_a_benchmark_without_a_comparison_leaves_its_row_empty(self) -> None:
        settings = paper_settings.load(mp.BENCH_DIR / "paper_figures" / "config.yaml")
        mac = settings.macs[0]
        column = agreement.Column(
            "Metal vs CUDA double",
            {"b": [(mac, agreement.Change(0.01, (-0.02, 0.04)))]},
            {"b": agreement.Change(0.0, (-0.01, 0.01))},
        )
        fig, (ax,) = style.figure(settings.layout, 2.0)
        agreement.draw_column(ax, column, ["a", "b"], settings, agreement.PERCENT)
        (bar,) = ax.containers
        assert isinstance(bar, ErrorbarContainer)
        data_line = bar.lines[0]
        assert data_line is not None
        y = np.asarray(data_line.get_ydata())
        self.assertEqual(float(y[0]), 1.0)  # b's row, not a's
        self.assertEqual(len(ax.collections), 1 + 1)  # b's band and its bar's line
        plt.close(fig)


class TestLossDifference(unittest.TestCase):
    def test_cudas_roundoff_spans_a_band_either_side_of_zero(self) -> None:
        band = {"times": [1e-4, 1e-3], "change": [-0.002, 0.001]}
        for recorded, drawn in ((band, True), (None, False)):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                write_loss_run(results_dir(root) / LOSS, "run-loss", created=CREATED)
                path = root / "paper.yaml"
                path.write_text(yaml.safe_dump(paper_config()))
                settings = paper_settings.load(path)
                fig, (ax,) = style.figure(settings.layout, 2.0)
                with (
                    mock.patch.object(mp, "RESULTS_DIR", results_dir(root)),
                    mock.patch.object(mp, "BENCH_DIR", root),
                    mock.patch.object(reference_cache, "get", return_value=recorded),
                ):
                    b = data.benchmark(LOSS, settings)
                    self.assertEqual(
                        agreement.draw_loss_difference(ax, b, settings, False), drawn
                    )
                if drawn:
                    (fill,) = ax.collections
                    (_, low), (_, high) = fill.get_datalim(ax.transData).get_points()
                    # either side of zero by the larger |change|, exactly
                    self.assertEqual((low, high), (-0.002, 0.002))
                else:
                    self.assertEqual(list(ax.collections), [])
                plt.close(fig)


class TestSettings(unittest.TestCase):
    def load(self, config: dict[str, Any]) -> paper_settings.Settings:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "paper.yaml"
            path.write_text(yaml.safe_dump(config))
            return paper_settings.load(path)

    def test_the_fork_config_loads(self) -> None:
        settings = paper_settings.load(mp.BENCH_DIR / "paper_figures" / "config.yaml")
        self.assertEqual(settings.macs[0].label, r"$\mathsf{M}_{1}$")

    def test_unknown_key_fails_at_load(self) -> None:
        config = paper_config()
        config["layout"]["font_size"] = 9
        with self.assertRaisesRegex(ValueError, "unknown \\['font_size'\\]"):
            self.load(config)

    def test_figure_naming_an_unknown_benchmark_fails_at_load(self) -> None:
        config = paper_config()
        config["figures"]["scaling"] = ["no-such-benchmark"]
        with self.assertRaisesRegex(ValueError, "no-such-benchmark"):
            self.load(config)

    def test_unknown_group_fails_at_load(self) -> None:
        config = paper_config()
        config["benchmarks"][LOSS]["group"] = "nowhere"
        with self.assertRaisesRegex(ValueError, "unknown group: synth-loss"):
            self.load(config)

    def test_two_macs_sharing_a_number_fail_at_load(self) -> None:
        config = paper_config()
        config["machines"].append({**config["machines"][0], "tag": "other"})
        with self.assertRaisesRegex(ValueError, "share a number"):
            self.load(config)


class TestReferenceCache(unittest.TestCase):
    """The record of CUDA quantities (paper_figures/reference_cache.py)."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / reference_cache.FILE
        self.bench = mock.Mock(spec=data.Benchmark)
        self.bench.name = "bench"
        self.traces = types.SimpleNamespace(path=Path("ref.csv"), sha256="abc")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def cache(self, traces: Any) -> reference_cache.Cache:
        """A cache over the record, the reference data present if traces."""
        patcher = mock.patch.object(data, "cuda_traces", return_value=traces)
        patcher.start()
        self.addCleanup(patcher.stop)
        return reference_cache.Cache(self.path)

    def test_computes_and_records_where_the_data_are(self) -> None:
        cache = self.cache(self.traces)
        self.assertEqual(cache.get(self.bench, "k", lambda: [1.0, 2.0]), [1.0, 2.0])
        cache.save()
        record = json.loads(self.path.read_text())["benchmarks"]["bench"]
        self.assertEqual(record["k"], [1.0, 2.0])
        self.assertEqual(record["source"], {"file": "ref.csv", "sha256": "abc"})

    def test_reads_the_record_without_the_data_and_never_computes(self) -> None:
        cache = self.cache(self.traces)
        cache.get(self.bench, "k", lambda: {"change": 0.1})
        cache.save()
        mock.patch.stopall()

        def compute() -> None:
            raise AssertionError("computed without the reference data")

        again = self.cache(None)
        self.assertEqual(again.get(self.bench, "k", compute), {"change": 0.1})
        again.save()  # nothing recomputed: the record stays as written
        self.assertEqual(
            json.loads(self.path.read_text())["benchmarks"]["bench"]["k"],
            {"change": 0.1},
        )

    def test_no_data_and_no_record_gives_nothing(self) -> None:
        cache = self.cache(None)
        self.assertIsNone(cache.get(self.bench, "k", lambda: 1.0))
        cache.save()
        self.assertFalse(self.path.exists())

    def test_recomputing_a_benchmark_drops_its_stale_keys(self) -> None:
        cache = self.cache(self.traces)
        cache.get(self.bench, "metal-vs-double/Mac 9", lambda: 1.0)
        cache.save()
        fresh = reference_cache.Cache(self.path)
        fresh.get(self.bench, "loss-curve", lambda: 2.0)
        fresh.save()
        record = json.loads(self.path.read_text())["benchmarks"]["bench"]
        self.assertNotIn("metal-vs-double/Mac 9", record)


class TestHelpers(unittest.TestCase):
    def test_a_rate_reads_to_two_figures_with_its_thousands_apart(self) -> None:
        for rate, text in (
            (9523.8, "$9{,}500$"),
            (909.1, "$910$"),
            (46.4, "$46$"),
            (9.68, "$9.7$"),
            (12_345_678.0, "$12{,}000{,}000$"),
        ):
            self.assertEqual(headline.rate_text(rate), text)

    def test_speedup_ticks_read_as_factors(self) -> None:
        fig, ax = plt.subplots()
        style.times_ticks(ax.yaxis)
        label = ax.yaxis.get_major_formatter()
        self.assertEqual(label(0.0, 0), "0")
        self.assertEqual(label(20.0, 1), f"$20{style.TIMES}$")
        self.assertEqual(label(2.5, 2), f"$2.5{style.TIMES}$")
        plt.close(fig)

    def test_loss_difference_steps_at_every_loss_time_of_either(self) -> None:
        cpu = (np.array([1.0, 3.0]), np.array([0.1, 0.2]))
        metal = (np.array([2.0]), np.array([0.1]))
        times, change = data.loss_difference(cpu, metal)
        np.testing.assert_array_equal(times, [1.0, 2.0, 3.0])
        # exact: sums and differences of the given fractions
        np.testing.assert_allclose(change, [-0.1, 0.0, -0.1], rtol=0, atol=1e-15)

    def test_loss_curve_counts_lost_markers_over_the_ensemble(self) -> None:
        states = final_states(N, TMAX, lost_fraction=0.1)
        times, lost = data.loss_curve(states, TMAX)
        self.assertEqual(len(times), N // 10)
        self.assertTrue(np.all(np.diff(times) >= 0))
        self.assertAlmostEqual(lost[-1], 0.1)

    def test_power_writes_powers_of_ten_as_exponents(self) -> None:
        self.assertEqual(latex.power(1e-6), "$10^{-6}$")
        self.assertEqual(latex.power(2.5e-3), "$0.0025$")

    def test_percent_is_signed(self) -> None:
        self.assertEqual(latex.percent(0.12), r"+12\%")
        self.assertEqual(latex.percent(-0.06), r"-6\%")


if __name__ == "__main__":
    unittest.main()
