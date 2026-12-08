# Study: does Metal lose the same alphas as upstream's CUDA, all 100,000 of them?

[← All benchmarks](../../README.md)

**Question.** The suite compares the Metal GPU with upstream's CUDA runs on
NERSC Perlmutter on the first 10,000 alphas of each upstream example. The CUDA
runs traced 100,000. On all of them, does Metal lose the same particles, at
the same times, as CUDA does in double and in single precision? And how
does an M4's tracing time compare with an A100's?

**Method.** Each case is one suite benchmark with a CUDA reference
([../../references/perlmutter-a100.yaml](../../references/perlmutter-a100.yaml)):
vacuum, SAW, SAW without K, and finite beta. Each case is set up as follows:

- **Particles:** the benchmark's whole sampled population, which is the
  reference run's 100,000 particles. Before tracing, the run checks that its
  starts are the reference's: the positions bitwise, the parallel speeds
  within one float64 spacing of the speed.
- **Field, table, particle, tolerance and tracing time:** the benchmark's own
  ([its config.yaml](../../suite/)).
- **Precision:** Metal traces once, in float32.

The report then compares Metal particle by particle with the CUDA double
and single traces of the same particles, as the suite's physics check does.
It also compares CUDA double with CUDA single, which is the disagreement
roundoff alone produces. Before comparing, it checks two things:

- the CUDA summary names the case's workload: size, tracing time, table
  resolution and tolerance;
- its loss fractions are the ones its per-particle file gives.

**GPU only.** The CPU tracer would take hours per case at this size.

**Data.** The reference data are not in the repository (see the reference
file). Without them a run stops before tracing, and the report stops too.

## Answer

Not run yet. The plumbing was piloted on the first 2,000 particles of each
case (M4, 2026-12-08). Every case's starts match the reference's. Metal lost
9.7% (vacuum), 13.1% (SAW), 16.3% (SAW without K) and 10.7% (finite beta)
of them, against CUDA's 10.4%, 11.9%, 16.7% and 10.9% of 100,000. It took
1.5–4.1 s per case, at a peak of 0.37 GB.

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

Extrapolated from the suite's Metal timings at 5,000 particles, a case
should take about 1–2 minutes on an M4 at 100,000 particles.
