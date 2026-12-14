"""Run one case of the cuda-100k study on the Metal GPU, or list the commands of all.

Each case is its own process, so that the machine lock serialises them one
at a time. From benchmarks/:

Usage
-----
python -m tooling.cuda100k.run plan studies/cuda-100k/config.yaml OUT
python -m tooling.cuda100k.run metal studies/cuda-100k/config.yaml OUT CASE

``plan`` prints one command line per case that OUT does not hold yet, in the
config's order. A run first checks that its sampled particles are the
reference run's, then traces them once, and writes OUT/CASE.json (this
config, the benchmark config it traced, git commit and dirty flag, machine,
timings, losses) and OUT/CASE_final_states.npz.
"""

import shlex
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from tooling import common as bc
from tooling import config
from tooling import collisions as bcc
from tooling import fingerprints as fp
from tooling import kinds
from tooling import machine as mach
from tooling.analysis import reference_runs as rr
from tooling.convergence import run as convergence_run
from tooling.convergence.study import ensemble_digest
from tooling.cuda100k import study as st

# Cartesian starts against the reference's (check_starts): relative, and absolute [m]
CARTESIAN_START_RTOL = 1e-12
CARTESIAN_START_ATOL_M = 1e-12


def main(argv: list[str]) -> None:
    """Dispatch the command line (see the module docstring).

    Raises
    ------
    SystemExit
        On an unknown command or the wrong number of arguments.
    """
    if len(argv) == 3 and argv[0] == "plan":
        print("\n".join(plan(Path(argv[1]), Path(argv[2]))))
        return
    if len(argv) != 4 or argv[0] != "metal":
        sys.exit(__doc__)
    _, config_path, out_dir, case_name = argv
    cfg = bc.load_config(Path(config_path))
    study = st.Study.from_config(cfg)
    run_metal(cfg, study, study.cases[case_name], Path(out_dir))


def plan(config_path: Path, out_dir: Path) -> list[str]:
    """Command lines of the cases out_dir does not hold yet, from benchmarks/."""
    study = st.Study.from_config(bc.load_config(config_path))
    python = shlex.quote(sys.executable)
    return [
        f"{python} -m tooling.cuda100k.run metal {config_path} {out_dir} {case.name}"
        for case in study.cases.values()
        if not result_path(out_dir, case.name).exists()
    ]


def result_path(out_dir: Path, case: str) -> Path:
    """Where a case's JSON is written."""
    return out_dir / f"{case}.json"


# columns of a collisional final state the study files NaN: the angles,
# which the comparison does not read (collision_stats compares t, s, vpar
# and v) and which, at 100,000 particles, would take a Boozer run's file past
# the 2 MB the repository allows a study result; the trace is seeded and
# deterministic, so a rerun reproduces them
UNFILED_COLUMNS = slice(2, 4)


def run_metal(
    cfg: dict[str, Any], study: st.Study, case: st.Case, out_dir: Path
) -> None:
    """Trace a case's particles on the Metal GPU and file the run.

    Raises
    ------
    ValueError
        If the reference run's data are missing, or its particles are not
        the ones the benchmark samples.
    """
    base = config.load(bc.config_path(case.benchmark))
    record = provenance(cfg, case, base)
    trace_final, sample = tracing(base, record)
    print(f"{case.name}: table built in {record['table_build_s']:.1f} s", flush=True)

    points, vpar = sample(case.nparticles)
    check_starts(study, case, points, vpar, base.particle.velocity)
    warm_points, warm_vpar = sample(bc.WARMUP_PARTICLES)
    trace_final(warm_points, warm_vpar, bc.WARMUP_TMAX_S)  # compiles the pipelines

    record["ensemble_sha256"] = ensemble_digest(points, vpar)
    with mach.Stopwatch(bc.stopwatch_job(True)) as clock:
        # copies: a tracer may modify its inputs
        final = trace_final(points.copy(), vpar.copy(), case.tmax_s)
    record["trace"] = clock.timing
    record["n_lost"] = int(np.sum(bc.lost_mask(final[:, 0], case.tmax_s)))
    print(
        f"{case.name}: {record['n_lost']} of {case.nparticles} lost, "
        f"{clock.wall_s:.1f} s",
        flush=True,
    )
    if st.is_collisional(base):
        final[:, UNFILED_COLUMNS] = np.nan
    out_dir.mkdir(parents=True, exist_ok=True)
    bc.write_results(result_path(out_dir, case.name), record, final)


def tracing(
    base: config.BenchmarkConfig, record: dict[str, Any]
) -> tuple[Callable[[np.ndarray, np.ndarray, float], np.ndarray], bc.Sampler]:
    """The benchmark's Metal trace and sampler, as its suite leg builds them,
    with the field and table build times added to record.

    Returns
    -------
    tuple
        The trace, (points, vpar, tmax) -> final states, survivors' times
        snapped onto tmax: (n, 5) (t, s, theta, zeta, vpar) for a loss
        benchmark, (n, 6) with v appended for a collisional one. And the
        sampler, n -> the benchmark's first n particles.
    """
    if st.is_collisional(base):
        # imported when used: the Cartesian leg needs simsopt
        if kinds.kind_of(base.raw) == "cartesian_collisions":
            from tooling.legs import metal_cartesian_collisions as leg
        else:
            from tooling.legs import metal_collisions as leg
        leg_trace, leg_sample = leg.build(base, record)
        return (
            lambda p, v, tmax: bcc.snap_survivor_times(leg_trace(p, v, tmax), tmax),
            leg_sample,
        )
    from tooling.legs import metal_loss

    species = base.particle
    t0 = time.time()
    bri, field = bc.build_field(base)
    record["field_build_s"] = time.time() - t0
    t0 = time.time()
    tracer = metal_loss.make_tracer(
        base, bri, field, species, base.tracing.tol("metal")
    )
    record["table_build_s"] = time.time() - t0

    def trace_final(points: np.ndarray, vpar: np.ndarray, tmax: float) -> np.ndarray:
        res_tys = tracer(points, vpar, tmax)
        bc.snap_survivor_times_inplace(res_tys, tmax)
        return np.array([ty[-1, :] for ty in res_tys])

    def sample(n: int) -> tuple[np.ndarray, np.ndarray]:
        return bc.sample_ensemble(field, n, base, species.velocity)

    return trace_final, sample


def check_starts(
    study: st.Study,
    case: st.Case,
    points: np.ndarray,
    vpar: np.ndarray,
    velocity: float,
) -> None:
    """Fail unless the sampled particles are the reference run's.

    As tests/benchmarks/test_reference_data.py checks them: Boozer positions
    bitwise; Cartesian ones, mapped from Boozer births, to 1e-12 (relative,
    and absolute in metres), as two machines' maths libraries round the
    mapping's trig apart; the parallel speeds, which the reference's file
    rounds, within one float64 spacing of the speed.

    Parameters
    ----------
    points : np.ndarray
        (n, 3) float64 sampled positions: (s, theta, zeta), or (x, y, z) [m]
        for a Cartesian reference.
    vpar : np.ndarray
        (n,) float64 sampled parallel speeds [m/s].
    velocity : float
        The particles' speed [m/s].

    Raises
    ------
    ValueError
        If the reference's data are missing, or the starts differ.
    """
    reference = reference_of(study, case)
    data = rr.load_traces(reference, case.benchmark, case.nparticles)
    if data is None:
        raise ValueError(
            f"{case.name}: no reference data in {reference.data_dir}; the study "
            "compares with them, so it does not trace without them"
        )
    if data.coordinates == "cartesian":
        same = np.allclose(
            points,
            data.starts[:, :3],
            rtol=CARTESIAN_START_RTOL,
            atol=CARTESIAN_START_ATOL_M,
        )
    else:
        same = np.array_equal(points, data.starts[:, :3])
    if not same:
        raise ValueError(f"{case.name}: the sampled positions are not the reference's")
    if np.max(np.abs(vpar - data.starts[:, 3])) > np.spacing(velocity):
        raise ValueError(f"{case.name}: the sampled speeds are not the reference's")


def reference_of(study: st.Study, case: st.Case) -> rr.Reference:
    """The study's reference run, which must cover the case's benchmark.

    Raises
    ------
    ValueError
        If benchmarks/references/ has no such run, or it has no data for the
        case's benchmark.
    """
    references = {r.name: r for r in rr.load_references()}
    if study.reference not in references:
        raise ValueError(f"no reference run {study.reference!r} in {rr.REFERENCES_DIR}")
    reference = references[study.reference]
    if case.benchmark not in reference.particle_data:
        raise ValueError(f"{study.reference} has no data for {case.benchmark}")
    return reference


def provenance(
    cfg: dict[str, Any], case: st.Case, base: config.BenchmarkConfig
) -> dict[str, Any]:
    """What a run records about what it computed and with which code."""
    import firm3dpp

    extension = firm3dpp.__file__
    if extension is None:
        raise RuntimeError("firm3dpp has no file: the build that traces is unknown")
    return {
        "case": case.name,
        "benchmark": case.benchmark,
        "nparticles": case.nparticles,
        "tmax_s": case.tmax_s,
        "study_config": cfg,
        "benchmark_config": base.raw,
        "fingerprints": {
            **fp.workload_fingerprints(base.raw),
            "metal_sources": fp.metal_sources_sha256(),
        },
        "firm3d_build": {"path": extension, "sha256": fp.sha256_file(Path(extension))},
        "commit": convergence_run.git("rev-parse", "HEAD"),
        "dirty": bool(
            convergence_run.git("status", "--porcelain", "--untracked-files=no")
        ),
        "machine": mach.machine(),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


if __name__ == "__main__":
    with mach.kept_awake():
        main(sys.argv[1:])
