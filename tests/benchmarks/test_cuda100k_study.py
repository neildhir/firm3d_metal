"""Tests of the cuda-100k study's config, checks and report (no tracing)."""

import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

from tooling import common as bc
from tooling import config
from tooling.analysis import reference_runs as rr
from tooling.cuda100k import report
from tooling.cuda100k import run as runs
from tooling.cuda100k import study as st
from tests.benchmarks.support import (
    CONFIG,
    N,
    TMAX,
    collisional_final_states,
    final_states,
    rng,
)

STUDY_CONFIG = bc.BENCH_DIR / "studies" / "cuda-100k" / "config.yaml"
LOST_FRACTION = float(CONFIG["lost_fraction"])
BENCHMARK = "upstream-boozer-vacuum"  # a suite benchmark the synthetic case names
SUMMARY_FILE = "summary.json"
SPEED = 1.3e7  # particles' speed [m/s], synthetic
SYNTHETIC_STUDY: dict[str, Any] = {
    "description": "synthetic study",
    "reference": "synthetic-reference",
    "cases": {
        "toy": {
            "benchmark": BENCHMARK,
            "nparticles": N,
            "tmax_s": TMAX,
            "cuda_summary": SUMMARY_FILE,
        }
    },
}


def synthetic_study() -> dict[str, Any]:
    """A fresh copy of the synthetic study's config."""
    return copy.deepcopy(SYNTHETIC_STUDY)


def summary_for(base: config.BenchmarkConfig, **overrides: Any) -> dict[str, Any]:
    """A reference summary of the synthetic case's workload."""
    return {
        "nparticles": N,
        "tolerance": base.tracing.tol("metal"),
        "resolution": base.resolution(),
        "tmax": TMAX,
        "times": {"tracing_dbl": 20.0, "tracing_flt": 10.0},
        **overrides,
    }


class TestStudyConfig(unittest.TestCase):
    def test_the_study_config_parses(self) -> None:
        study = st.Study.from_config(bc.load_config(STUDY_CONFIG))
        self.assertIn("upstream-boozer-vacuum", study.cases)
        for case in study.cases.values():
            self.assertTrue(bc.config_path(case.benchmark).exists())

    def test_an_unknown_key_fails(self) -> None:
        cfg = synthetic_study()
        cfg["cases"]["toy"]["nparticle"] = N
        with self.assertRaisesRegex(st.StudyConfigError, "nparticle"):
            st.Study.from_config(cfg)

    def test_a_missing_key_fails(self) -> None:
        cfg = synthetic_study()
        del cfg["reference"]
        with self.assertRaisesRegex(st.StudyConfigError, "reference"):
            st.Study.from_config(cfg)

    def test_an_unknown_benchmark_fails(self) -> None:
        cfg = synthetic_study()
        cfg["cases"]["toy"]["benchmark"] = "no-such-benchmark"
        with self.assertRaisesRegex(st.StudyConfigError, "no-such-benchmark"):
            st.Study.from_config(cfg)

    def test_a_non_positive_size_fails(self) -> None:
        cfg = synthetic_study()
        cfg["cases"]["toy"]["nparticles"] = 0
        with self.assertRaises(st.StudyConfigError):
            st.Study.from_config(cfg)


class TestCheckWorkload(unittest.TestCase):
    def setUp(self) -> None:
        self.case = st.Study.from_config(synthetic_study()).cases["toy"]
        self.base = config.load(bc.config_path(BENCHMARK))

    def test_the_same_workload_passes(self) -> None:
        st.check_workload(self.case, self.base, summary_for(self.base))

    def test_another_tolerance_fails_naming_it(self) -> None:
        summary = summary_for(self.base, tolerance=1e-8)
        with self.assertRaisesRegex(ValueError, "tolerance"):
            st.check_workload(self.case, self.base, summary)

    def test_a_missing_key_fails(self) -> None:
        summary = summary_for(self.base)
        del summary["resolution"]
        with self.assertRaisesRegex(ValueError, "resolution"):
            st.check_workload(self.case, self.base, summary)


class SyntheticReference(unittest.TestCase):
    """A temporary output folder and a reference run whose data lie in it."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name)
        self.cfg = synthetic_study()
        self.config = self.out / "config.yaml"
        self.config.write_text(json.dumps(self.cfg))  # JSON is YAML
        self.study = st.Study.from_config(self.cfg)
        self.case = self.study.cases["toy"]
        self.base = config.load(bc.config_path(BENCHMARK))
        self.starts = np.column_stack(
            (rng(1).uniform(0.0, 1.0, (N, 3)), rng(2).uniform(-SPEED, SPEED, N))
        )
        self.double = final_states(N, TMAX, LOST_FRACTION, offset=3)
        self.single = final_states(N, TMAX, LOST_FRACTION, offset=4)
        self.single[0, 0] = TMAX  # a particle double loses, single keeps
        reference = rr.Reference(
            name="synthetic-reference",
            label="CUDA",
            description="a synthetic reference run",
            data_dir=self.out,
            particle_data={BENCHMARK: "particles.csv"},
        )
        patcher = mock.patch.object(rr, "load_references", return_value=[reference])
        patcher.start()
        self.addCleanup(patcher.stop)
        self.write_reference(summary_for(self.base))

    def write_reference(self, summary: dict[str, Any]) -> None:
        """Write the reference's particle CSV, and summary with its loss fractions."""
        header = list(rr.START_COLUMNS)
        for suffix in rr.TRACES.values():
            header += [f"{c}_{suffix}" for c in rr.END_COLUMNS]
        rows = np.hstack((self.starts, self.double, self.single))
        np.savetxt(
            self.out / "particles.csv",
            rows,
            delimiter=",",
            header=",".join(header),
            comments="",
        )
        for name, states in (("dbl", self.double), ("flt", self.single)):
            lost = bc.lost_mask(states[:, 0], TMAX)
            summary.setdefault(f"loss_fraction_{name}", int(lost.sum()) / N)
        (self.out / SUMMARY_FILE).write_text(json.dumps(summary))

    def write_metal_run(self, metal: np.ndarray, wall_s: float = 5.0) -> None:
        """File a Metal run of the toy case, as tooling.cuda100k.run does."""
        record = {
            "case": "toy",
            "nparticles": N,
            "tmax_s": TMAX,
            "trace": {"wall_s": wall_s},
            "n_lost": int(bc.lost_mask(metal[:, 0], TMAX).sum()),
        }
        bc.write_results(runs.result_path(self.out, "toy"), record, metal)


class TestStarts(SyntheticReference):
    def test_the_reference_starts_pass(self) -> None:
        points, vpar = self.read_starts()
        runs.check_starts(self.study, self.case, points, vpar, SPEED)

    def test_a_moved_position_fails(self) -> None:
        points, vpar = self.read_starts()
        points[5, 0] = np.nextafter(points[5, 0], 2.0)
        with self.assertRaisesRegex(ValueError, "positions"):
            runs.check_starts(self.study, self.case, points, vpar, SPEED)

    def test_a_speed_beyond_one_spacing_fails(self) -> None:
        points, vpar = self.read_starts()
        vpar[7] += 4 * np.spacing(SPEED)
        with self.assertRaisesRegex(ValueError, "speeds"):
            runs.check_starts(self.study, self.case, points, vpar, SPEED)

    def test_missing_reference_data_fail(self) -> None:
        points, vpar = self.read_starts()
        (self.out / "particles.csv").unlink()
        with self.assertRaisesRegex(ValueError, "no reference data"):
            runs.check_starts(self.study, self.case, points, vpar, SPEED)

    def read_starts(self) -> tuple[np.ndarray, np.ndarray]:
        """The starts as the CSV holds them (rounded by its text format)."""
        data = rr.load_traces(rr.load_references()[0], BENCHMARK, N)
        assert data is not None
        return data.starts[:, :3].copy(), data.starts[:, 3].copy()


class TestPlan(SyntheticReference):
    def test_plan_lists_the_cases_not_filed(self) -> None:
        self.assertEqual(len(runs.plan(self.config, self.out)), 1)
        self.write_metal_run(self.double)
        self.assertEqual(runs.plan(self.config, self.out), [])


class TestReport(SyntheticReference):
    def test_report_writes_the_tables(self) -> None:
        metal = self.double.copy()
        metal[1, 0] = TMAX  # a particle double loses, Metal keeps
        self.write_metal_run(metal)
        report.main([str(self.config), str(self.out)])
        summary = (self.out / "summary.md").read_text()
        self.assertIn("## toy", summary)
        self.assertIn("| CUDA double → Metal single | 1 (1 / 0) |", summary)
        self.assertIn("| CUDA double → CUDA single | 1 (1 / 0) |", summary)
        numbers = bc.load_config(self.out / "summary.json")
        traces = {t["label"]: t for t in numbers["toy"]["traces"]}
        n_lost = int(LOST_FRACTION * N)
        self.assertEqual(traces["Metal single"]["n_lost"], n_lost - 1)
        self.assertEqual(traces["CUDA double"]["n_lost"], n_lost)
        self.assertEqual(traces["CUDA single"]["wall_s"], 10.0)
        # prose wrapped for markdownlint (tables are exempt from line length)
        prose = [line for line in summary.splitlines() if not line.startswith("|")]
        self.assertLessEqual(max(map(len, prose)), rr.PROSE_WIDTH)

    def test_a_reference_disagreeing_with_its_summary_fails(self) -> None:
        self.write_reference(summary_for(self.base, loss_fraction_dbl=0.5))
        self.write_metal_run(self.double)
        with self.assertRaisesRegex(ValueError, "its summary says"):
            report.main([str(self.config), str(self.out)])

    def test_a_case_not_run_is_left_out(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()) as err:
            report.main([str(self.config), str(self.out)])
        self.assertIn("toy", err.getvalue())
        self.assertNotIn("## toy", (self.out / "summary.md").read_text())


COLLISIONAL = "upstream-boozer-collisional"  # a collisional suite benchmark, Boozer
CARTESIAN = "upstream-cartesian-collisional"  # ... and its Cartesian counterpart


def collisional_study() -> dict[str, Any]:
    """The synthetic study with its one case on the collisional benchmark."""
    cfg = synthetic_study()
    cfg["cases"]["toy"]["benchmark"] = COLLISIONAL
    return cfg


class TestIsCollisional(unittest.TestCase):
    def test_collisional_kinds_and_others(self) -> None:
        for benchmark, expected in (
            (COLLISIONAL, True),
            (CARTESIAN, True),
            (BENCHMARK, False),
        ):
            with self.subTest(benchmark=benchmark):
                base = config.load(bc.config_path(benchmark))
                self.assertEqual(st.is_collisional(base), expected)


class CollisionalReference(unittest.TestCase):
    """A collisional case and a reference run that traced it in double only."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name)
        self.config = self.out / "config.yaml"
        self.config.write_text(json.dumps(collisional_study()))  # JSON is YAML
        base = config.load(bc.config_path(COLLISIONAL))
        self.v0 = base.particle.velocity
        # the synthetic states' speeds are in units of the birth speed
        self.cuda = collisional_final_states(N, TMAX, offset=1)
        self.cuda[:, 4:6] *= self.v0
        self.metal = collisional_final_states(N, TMAX, offset=2)
        self.metal[:, 4:6] *= self.v0
        self.metal[:, 2:4] = np.nan  # as the study files them
        starts = np.column_stack(
            (rng(1).uniform(0.0, 1.0, (N, 3)), rng(2).uniform(-1.0, 1.0, N))
        )
        header = [*rr.START_COLUMNS, *rr.END_COLUMNS, rr.SPEED_COLUMN]
        np.savetxt(
            self.out / "particles.csv",
            np.hstack((starts, self.cuda[:, :5], self.cuda[:, 5:6])),
            delimiter=",",
            header=",".join(header),
            comments="",
        )
        lost = bc.lost_mask(self.cuda[:, 0], TMAX)
        summary = summary_for(base, loss_fraction_dbl=int(lost.sum()) / N)
        summary["times"] = {"tracing_dbl": 20.0}
        (self.out / SUMMARY_FILE).write_text(json.dumps(summary))
        reference = rr.Reference(
            name="synthetic-reference",
            label="CUDA",
            description="a synthetic reference run",
            data_dir=self.out,
            particle_data={COLLISIONAL: "particles.csv"},
        )
        patcher = mock.patch.object(rr, "load_references", return_value=[reference])
        patcher.start()
        self.addCleanup(patcher.stop)
        record = {
            "case": "toy",
            "nparticles": N,
            "tmax_s": TMAX,
            "trace": {"wall_s": 5.0},
        }
        bc.write_results(runs.result_path(self.out, "toy"), record, self.metal)


class TestCollisionalReport(CollisionalReference):
    def test_report_compares_in_distribution(self) -> None:
        report.main([str(self.config), str(self.out)])
        summary = (self.out / "summary.md").read_text()
        self.assertIn("| CUDA double → Metal single | v / v0 |", summary)
        self.assertIn("Energy lost", summary)
        numbers = bc.load_config(self.out / "summary.json")["toy"]
        self.assertEqual(numbers["comparisons"], [])
        self.assertEqual(len(numbers["distributions"]), 1)
        self.assertEqual(
            [t["label"] for t in numbers["traces"]], ["Metal single", "CUDA double"]
        )

    def test_energy_is_upstreams_definition(self) -> None:
        report.main([str(self.config), str(self.out)])
        traces = bc.load_config(self.out / "summary.json")["toy"]["traces"]
        cuda = next(t for t in traces if t["label"] == "CUDA double")
        lost = bc.lost_mask(self.cuda[:, 0], TMAX)
        energy = (self.cuda[:, 5] / self.v0) ** 2
        # sums of N float64 terms, in another order: roundoff only
        np.testing.assert_allclose(
            cuda["energy"]["lost"], energy[lost].sum() / N, rtol=1e-12
        )
        np.testing.assert_allclose(
            cuda["energy"]["confined_mean"], energy[~lost].mean(), rtol=1e-12
        )


class TestCartesianStarts(unittest.TestCase):
    """Cartesian starts are mapped from Boozer births, so they match to rounding."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        out = Path(self.tmp.name)
        cfg = synthetic_study()
        cfg["cases"]["toy"]["benchmark"] = CARTESIAN
        self.study = st.Study.from_config(cfg)
        self.points = rng(1).uniform(5.0, 10.0, (N, 3))  # [m]
        self.vpar = rng(2).uniform(-SPEED, SPEED, N)
        header = [
            *rr.CARTESIAN_START_COLUMNS,
            *rr.CARTESIAN_END_COLUMNS,
            rr.SPEED_COLUMN,
        ]
        rows = np.hstack(
            (self.points, self.vpar[:, None], collisional_final_states(N, TMAX))
        )
        np.savetxt(
            out / "cart.csv", rows, delimiter=",", header=",".join(header), comments=""
        )
        reference = rr.Reference(
            name="synthetic-reference",
            label="CUDA",
            description="a synthetic reference run",
            data_dir=out,
            particle_data={CARTESIAN: "cart.csv"},
        )
        patcher = mock.patch.object(rr, "load_references", return_value=[reference])
        patcher.start()
        self.addCleanup(patcher.stop)
        data = rr.load_traces(reference, CARTESIAN, N)
        assert data is not None
        self.points, self.vpar = data.starts[:, :3].copy(), data.starts[:, 3].copy()

    def check(self, points: np.ndarray) -> None:
        case = self.study.cases["toy"]
        runs.check_starts(self.study, case, points, self.vpar, SPEED)

    def test_positions_rounded_apart_pass(self) -> None:
        self.check(self.points * (1 + 1e-14))

    def test_positions_beyond_rounding_fail(self) -> None:
        with self.assertRaisesRegex(ValueError, "positions"):
            self.check(self.points * (1 + 1e-9))


if __name__ == "__main__":
    unittest.main()
