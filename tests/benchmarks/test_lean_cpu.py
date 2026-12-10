"""Tests of the lean-cpu study's comparison (tooling/lean_cpu.py), on a
synthetic baseline run and lean legs made from it."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from tests.benchmarks.support import N, TMAX, final_states, write_loss_run
from tooling import lean_cpu

CPU_WALL_SCALE = 7.0  # support.write_loss_run's default: CPU wall over GPU wall
LEAN_FACTOR = 2.5  # how much faster the synthetic lean leg is


def write_lean_leg(baseline: Path, lean: Path, states: np.ndarray | None) -> None:
    """A lean leg of the baseline run: its cpu.json with every wall time
    divided by LEAN_FACTOR, and the given final states (default: the
    baseline's, bitwise)."""
    lean.mkdir(parents=True)
    cpu = json.loads((baseline / "cpu.json").read_text())
    cpu["validation"]["wall_s"] /= LEAN_FACTOR
    (lean / "cpu.json").write_text(json.dumps(cpu))
    if states is None:
        shutil.copy(baseline / "cpu_final_states.npz", lean)
    else:
        np.savez_compressed(lean / "cpu_final_states.npz", final_states=states)


class TestLeanCpu(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.baseline = write_loss_run(
            self.root / "results" / "bench", "run", created="2026-12-08T01:00:00"
        )
        self.config = self.root / "study.yaml"
        self.config.write_text(
            yaml.safe_dump(
                {
                    "lean": {"branch": "b", "commit": "c", "upstream_pr": 111},
                    "results": "lean",
                    "baselines": {"bench": "results/bench/run"},
                }
            )
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def rows(self) -> list[lean_cpu.Row]:
        return lean_cpu.compare(lean_cpu.load(self.config, self.root))

    def test_same_outputs_and_the_speedups_against_both_cpus(self) -> None:
        write_lean_leg(self.baseline, self.root / "lean" / "bench", None)
        (row,) = self.rows()
        self.assertTrue(row.identical)
        # ratios of the synthetic wall times, exact up to float rounding
        np.testing.assert_allclose(row.lean_speedup, LEAN_FACTOR, rtol=1e-12)
        np.testing.assert_allclose(row.upstream_s / row.metal_s, CPU_WALL_SCALE)
        np.testing.assert_allclose(
            row.lean_s / row.metal_s, CPU_WALL_SCALE / LEAN_FACTOR
        )
        self.assertIn("bitwise identical", lean_cpu.table([row]))

    def test_outputs_differing_in_one_marker_are_reported(self) -> None:
        states = final_states(N, TMAX, lost_fraction=0.1)
        states[0, 1] = np.nextafter(states[0, 1], 1.0)
        write_lean_leg(self.baseline, self.root / "lean" / "bench", states)
        (row,) = self.rows()
        self.assertFalse(row.identical)

    def test_a_missing_lean_leg_fails(self) -> None:
        with self.assertRaisesRegex(ValueError, "no lean leg"):
            self.rows()

    def test_conservation_headline_is_the_sum_over_cells(self) -> None:
        leg = {"cells": [{"wall_s": 1.0}, {"wall_s": 2.5}]}
        self.assertEqual(lean_cpu.headline_wall(leg), 3.5)


if __name__ == "__main__":
    unittest.main()
