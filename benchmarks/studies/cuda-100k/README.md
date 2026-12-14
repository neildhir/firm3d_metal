# Study: does Metal lose the same alphas as upstream's CUDA, all 100,000 of them?

[← All benchmarks](../../README.md)

**Question.** The suite compares the Metal GPU with upstream's CUDA runs on
NERSC Perlmutter on the first 10,000 alphas of each upstream example. The CUDA
runs traced 100,000. On all of them, does Metal lose the same particles, at
the same times, as CUDA does in double and in single precision? With
collisions, do its alphas end in the same distribution? And how does an
M4's tracing time compare with an A100's?

**Method.** Each case is one suite benchmark with a CUDA reference
([../../references/perlmutter-a100.yaml](../../references/perlmutter-a100.yaml)):
vacuum, SAW, SAW without K and finite beta, collisionless; and the Boozer
and Cartesian collisional examples. Each case is set up as follows:

- **Particles:** the benchmark's whole sampled population, which is the
  reference run's 100,000 particles. Before tracing, the run checks that its
  starts are the reference's: Boozer positions bitwise, Cartesian ones
  (mapped from Boozer births) to 1e-12, and the parallel speeds within one
  Float64 (FP64) spacing of the speed.
- **Field, table, particle, tolerance and tracing time:** the benchmark's own
  ([its config.yaml](../../suite/)).
- **Precision:** Metal traces once, in Float32 (FP32).

The report then compares Metal particle by particle with the CUDA double
and single traces of the same particles, as the suite's physics check does.
It also compares CUDA double with CUDA single, which is the disagreement
roundoff alone produces. A collisional case is compared in distribution
instead, against CUDA double only, as described below. Before comparing,
the report checks two things:

- the CUDA summary names the case's workload: size, tracing time, table
  resolution and tolerance;
- its loss fractions are the ones its per-particle file gives.

**GPU only.** The CPU tracer would take hours per case at this size.

**Data.** The reference data are not in the repository (see the reference
file). Without them a run stops before tracing, and the report stops too.

## Answer (M4 MacBook Pro, 2026-12-08)

**Collisionless: Metal loses the same share of particles as CUDA, and
disagrees with it particle by particle no more than CUDA disagrees with
itself.** Collisional: see below. The full
tables are in
[results/2026-12-08-suite4_Mac16-1_M4-10gpu/summary.md](results/2026-12-08-suite4_Mac16-1_M4-10gpu/summary.md),
from suite version 4. The earlier
[results/2026-12-08_Mac16-1_M4-10gpu](results/2026-12-08_Mac16-1_M4-10gpu/summary.md)
is the same study at version 3, where Metal's survivors stopped at tmax
rounded to FP32, just short of it: the collisionless results are the
same, and the collisional distributions differ in the fourth significant
figure.

| Case | Lost: Metal / CUDA double / CUDA single | Fates differ: Metal vs CUDA double | CUDA double vs single |
| --- | --- | --- | --- |
| vacuum | 10,385 / 10,434 / 10,422 | 7,339 (p 0.58) | 7,254 (p 0.90) |
| SAW | 11,903 / 11,866 / 11,858 | 8,717 (p 0.70) | 8,730 (p 0.94) |
| SAW without K | 16,701 / 16,740 / 16,691 | 9,835 (p 0.70) | 9,987 (p 0.63) |
| finite beta | 10,919 / 10,918 / 10,858 | 7,197 (p 1.0) | 7,324 (p 0.49) |

- **Loss fractions.** Metal's are within 0.05 percentage points of CUDA
  double's, well inside each other's 95% intervals (±0.2 points). Against
  CUDA double, Metal loses between 0.5% fewer and 0.3% more particles. The
  95% intervals of these changes all hold zero and span about ±1.5%.
- **Particle by particle.** At 10 ms these orbits are chaotic: CUDA double
  and CUDA single, which differ only in roundoff, disagree on the fate of
  7–10% of the particles. Metal disagrees with CUDA double on the same
  share. The disagreements split evenly between the two directions (McNemar
  p 0.58–1.0), and the median loss time of particles lost in both traces
  agrees to within 2 parts in 10,000.
- **Speed.** Metal traced 100,000 particles in 46 s (vacuum), 125 s (SAW),
  89 s (SAW without K) and 110 s (finite beta). The A100 is faster:
  - in single precision, by 3.0–6.0×;
  - in double precision, by 2.1–3.5×.

  This is a 10-core laptop GPU against a data-centre GPU. Both times cover
  the tracing only, not the field or table builds. Finite beta is relatively
  the slowest on Metal: 2.4× the vacuum case's time, where CUDA's single
  takes 1.75×.

Each case peaked at 0.33–0.38 GB of memory.

### Collisional cases

CUDA traced collisions in double precision only, and its random kicks
differ from Metal's, so these cases compare in distribution: the final
speed, pitch and s of the particles confined in both traces. The energy
columns follow upstream's example: the energy lost particles carry out,
Σ (v / v0)² / N, and the mean (v / v0)² of the confined particles.

| Case | Lost: Metal / CUDA | Energy lost: Metal / CUDA | v / v0 at 10 ms, Metal − CUDA (95% CI) | Time: Metal / A100 |
| --- | --- | --- | --- | --- |
| Boozer | 33 / 33 | 2.96e-4 / 2.99e-4 | +9.0e-5 (+7.9e-6 to +1.7e-4) | 60 s / 21 s |
| Cartesian | 73 / 73 | 6.75e-4 / 6.81e-4 | +2.1e-4 (+1.3e-4 to +2.9e-4) | 163 s / 43 s |

- **Losses.** The counts are equal, but the particles are not all the
  same. In Boozer 17 are lost in both traces, 16 by CUDA only and 16 by
  Metal only. In Cartesian, 50 are lost in both and 23 each way. The even
  splits are what different kicks produce. The energy lost particles carry
  out agrees to about 1%.
- **Pitch and s** agree. Their shifts' intervals hold zero, and KS and
  Anderson–Darling find no difference (p ≥ 0.9).
- **Speed.** Metal's confined alphas end slightly faster than CUDA's: by
  9.0e-5 v0 in Boozer (KS p 0.09) and 2.1e-4 v0 in Cartesian (KS p
  2.4e-5). At 10,000 particles the suite could not resolve the Cartesian
  shift (+1.7e-4, interval −8.4e-5 to +4.2e-4); at 100,000 it can.
  - The shift is about a twentieth of the energy the orbit integration
    itself loses at upstream's tolerance, 1e-6. Every tracer loses about
    4e-3 v0 over 10 ms there, and tracers differ in it by up to 6e-4
    ([upstream-boozer-collisional](../../suite/upstream-boozer-collisional/README.md)).
  - A difference in integration error is therefore the likely cause, not
    the collisions. This study did not test that. The suite's
    tight-tolerance variants are where the backends are compared at
    matched physics.
- **Speed of tracing.** The A100 traced them 2.9× (Boozer) and 3.8×
  (Cartesian) faster, in double precision against Metal's single.

The Boozer case peaked at 0.52 GB and the Cartesian case at 1.27 GB. The
angle columns of the filed collisional final states are NaN: nothing
compares them, and at 100,000 particles they would take the Boozer file
past the 2 MB the repository allows a study result.

## Running it

From `benchmarks/`, each case is one process:

```sh
OUT=studies/cuda-100k/results/$(date +%F)_<machine>
../.venv/bin/python -m tooling.cuda100k.run plan studies/cuda-100k/config.yaml "$OUT"
# run each printed command, one at a time; then
../.venv/bin/python -m tooling.cuda100k.report studies/cuda-100k/config.yaml "$OUT"
```

`plan` lists only the cases that `OUT` does not hold yet, so an interrupted
study resumes where it stopped. Each run writes two files:

- `CASE.json`: this config, the benchmark config it traced, the git commit
  and dirty flag, the machine, timings and losses;
- `CASE_final_states.npz`: the final states.

`report` writes `summary.md` and `summary.json`. The study is not part of
`run_benchmark.py --all`, and CI runs only its unit tests
(`tests/benchmarks/test_cuda100k_study.py`).
