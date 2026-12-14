# Study: how much faster is a lean CPU tracer, and what is the GPU's speedup over it?

[← All benchmarks](../../README.md)

**Question.** The suite's CPU legs run upstream firm3d's guiding-centre tracer
as it ships. Profiling found 40–50% of a CPU rank's time goes to allocating
numpy arrays inside the field evaluation rather than to the physics
([profiling report](../../../docs/metal/profiling-2026-12.md)). Without those
allocations, how much faster is the CPU, are its results unchanged, and how
large are the GPU's speedups against it?

**Method.** The lean build is the fork's branch `exp/lean-cpu-rhs` at
`4bc1d483`: references instead of copies of field arrays, scratch buffers,
arguments passed by reference, in the C++ right-hand side only. The same
change is upstream PR #111. With it, each Boozer-path benchmark's CPU leg was
run again on the M4 as `run_benchmark.py` runs it: the benchmark's config, the
same leg module, MPI environment and 10 ranks. The legs ran one at a time,
through the machine lock, from 01:22 to 02:21 on 2026-12-08, right after the
suite run they are compared with ([config.yaml](config.yaml) names each
baseline run). The Cartesian benchmarks are not included: their CPU tracer is
a different code path that the change does not touch.

The comparison is `tooling/lean_cpu.py`:

```sh
cd benchmarks
../.venv/bin/python -m tooling.lean_cpu studies/lean-cpu/config.yaml
```

## Answer (M4 MacBook Pro, 2026-12-08)

**The lean CPU is 1.9–3.4 times faster, and every output is bitwise
identical.** Against it the GPU's speedups are 30–52% of the suite's.

| Benchmark | CPU, upstream | CPU, lean | Lean faster by | Metal over upstream CPU | Metal over lean CPU | Outputs |
| --- | --- | --- | --- | --- | --- | --- |
| upstream-saw | 1028.6 s | 340.8 s | 3.02× | 75.8× | 25.1× | bitwise identical |
| upstream-saw-nok | 994.1 s | 295.6 s | 3.36× | 99.0× | 29.4× | bitwise identical |
| upstream-boozer-vacuum | 214.9 s | 94.6 s | 2.27× | 41.6× | 18.3× | bitwise identical |
| upstream-boozer-finitebeta | 558.9 s | 183.3 s | 3.05× | 51.9× | 17.0× | bitwise identical |
| alpha-loss-wistell-a | 145.5 s | 75.7 s | 1.92× | 13.1× | 6.8× | bitwise identical |
| upstream-boozer-collisional | 190.7 s | 88.5 s | 2.15× | 29.6× | 13.7× | bitwise identical |
| upstream-boozer-trajectories | 90.4 s | 41.1 s | 2.20× | 8.7× | 3.9× | bitwise identical |
| upstream-boozer-collisional-tight | 633.3 s | 287.5 s | 2.20× | 51.9× | 23.6× | bitwise identical |
| conservation-qh | 77.0 s | 28.5 s | 2.70× | 7.0× | 2.6× | bitwise identical |

- **Times** are each leg's validation ensemble, timed once; for
  conservation-qh, the sum over all its resolution-tolerance cells, whose
  ratio is not the conservation page's speedup (that compares the backends
  at the GPU's best accuracy).
- **Metal** is the baseline run's own Metal leg, so both speedups divide the
  same GPU time.
- **Outputs** compares the legs' per-marker files (final states, or the
  conservation drifts) byte for byte.

The suite keeps upstream's tracer as its CPU baseline until upstream firm3d
adopts the change; the [benchmarks README](../../README.md) quotes these
figures as the caveat on its speedups.

## Results

`results/2026-12-08_Mac16-1_M4-10gpu/` holds, per benchmark, the lean leg's
`cpu.json`, its per-marker output and the leg's log (`leg.log`), and the
driver's log of the whole pass (`run.log`). The machine: MacBook Pro
(Mac16,1), Apple M4, CPU 10 (4P+6E), GPU 10-core, 16 GB, macOS 27.2.1.
