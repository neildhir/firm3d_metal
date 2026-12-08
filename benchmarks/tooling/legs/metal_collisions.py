"""Metal GPU collisional benchmark for FIRM3D tracing.

Traces fusion-birth ensembles with Monte Carlo Coulomb collisions on the
Metal CATAPULT backend, in single precision, and writes timings and
final-state moments to JSON, final states to a sibling .npz. Normally
launched by run_benchmark.py; by hand:

Usage
-----
python -m tooling.legs.metal_collisions \
    suite/upstream-boozer-collisional/config.yaml metal.json
"""

import sys
import time
from pathlib import Path

import numpy as np

from tooling import collisions as bcc
from tooling import common as bc
from tooling import config
from firm3d.catapult.field import CatapultBoozerField
from firm3d.catapult.tracing import trace_particles_boozer_with_collisions_gpu


def main(config_path: Path, out_path: Path) -> None:
    """Run the GPU benchmark and write results.

    Parameters
    ----------
    config_path : Path
        Benchmark YAML config.
    out_path : Path
        JSON results file to write.
    """
    cfg = config.load(config_path)  # a misspelt key fails here
    results: dict = {
        "backend": "metal",
        "resolution": cfg.resolution(),
        "tol": cfg.tracing.tol("metal"),
    }
    trace, sample = build(cfg, results)

    pts, vp = sample(bc.WARMUP_PARTICLES)
    trace(pts, vp, bc.WARMUP_TMAX_S)

    final = bcc.run_workloads(
        cfg, trace, sample, results["backend"], results, verbose=True
    )
    bc.write_results(out_path, results, final)


def build(cfg: config.BenchmarkConfig, results: dict) -> tuple[bcc.Tracer, bcc.Sampler]:
    """Build the field and its table, timing both into results.

    Returns
    -------
    tuple
        The trace, (points, vpar, tmax) -> (n, 6) final (t, s, theta,
        zeta, vpar, v), and the sampler, n -> the config's first n
        particles: (n, 3) Boozer positions and (n,) parallel speeds.
    """
    species = cfg.particle
    res = cfg.resolution()
    tol = cfg.tracing.tol("metal")
    rng_seed = cfg.tracing.collision_seed()
    backgrounds = cfg.thermal_plasma().thermal_backgrounds()

    t0 = time.time()
    bri, field = bc.build_field(cfg)
    results["field_build_s"] = time.time() - t0
    print(f"equilibrium build: {results['field_build_s']:.1f} s", flush=True)

    t0 = time.time()
    source = bc.gpu_table_source(cfg, bri, field)
    cfield = CatapultBoozerField(source, res, res, res, precision="single")
    results["table_build_s"] = time.time() - t0
    print(f"CATAPULT table build: {results['table_build_s']:.1f} s", flush=True)

    def trace(points: np.ndarray, vpar: np.ndarray, tmax: float) -> np.ndarray:
        out = trace_particles_boozer_with_collisions_gpu(
            cfield,
            points,
            vpar,
            backgrounds,
            tmax=tmax,
            mass=species.mass,
            charge=species.charge,
            Ekin=species.energy,
            tol=tol,
            rng_seed=rng_seed,
        )
        # (t, s, theta, zeta, vpar, v, dt): drop the final step size
        return np.asarray(out[:, :6], dtype=np.float64)

    def sample(n: int) -> tuple[np.ndarray, np.ndarray]:
        return bc.sample_ensemble(field, n, cfg, species.velocity)

    return trace, sample


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
