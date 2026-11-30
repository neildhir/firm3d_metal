# CLAUDE.md — CATAPULT GPU guiding-center tracing (CUDA + Metal)

This file covers the **CATAPULT** GPU tracer in firm3d and its **Apple Metal port**. The rest of firm3d (the CPU
tracers, fields, optimization code inherited from SIMSOPT) is out of scope here; see `docs/` for it.

Formatting rule (from the user's global config): write math in LaTeX (`$...$`, `$$...$$`), not Unicode symbols.

## Context

- **firm3d** (FIRM3D, "Fast Ion Reduced Models in 3D") is a standalone fork of **SIMSOPT**, the stellarator
  optimization suite. `firm3dpp` is the C++/pybind11 extension (SIMSOPT's `simsoptpp`, renamed). In GPU code,
  "simsopt" usually means *the CPU reference implementation*, e.g. `simsopt_derivs_boozer`.
- **CATAPULT** traces Monte Carlo ensembles of energetic particles (typically 3.5 MeV fusion alphas) on the GPU.
  Upstream is CUDA-only (ColumbiaStellaratorTheory/firm3d).
- **This repo** adds a Metal backend for Apple Silicon. The Metal code (`metal_kernel.metal`, `metal_wrapper.mm`)
  is a direct, near line-by-line port of `cuda_kernel.cu`, layered onto upstream's templated single/double
  interface. An earlier independent Metal port lives in the sibling checkout `../firm3d` on branch
  `origin/metal-port` (`apple_kernel.metal`). It was **not** merged, but its Cartesian tracing loop is useful
  reference for adding Cartesian mode here.
- Apple GPUs have **no FP64**: Metal is float32 only, and the `<double>` entry points throw.

## Guiding-center formulation

Every mode integrates guiding-center (GC) motion: a 4D state (3 position coordinates plus $v_\parallel$), with the
magnetic moment per unit mass $\mu = v_\perp^2/(2B)$ held fixed as a parameter. When the host passes `mu = -1`
(sentinel), the setup kernel computes $\mu = (v^2 - v_\parallel^2)/(2B)$. Full derivations: `docs/guiding_center.rst`,
`docs/shear_alfven_waves.rst`, `docs/collisions.rst`.

### Boozer coordinates

The Boozer equations come from the Littlejohn Lagrangian, with the covariant field

$$
\mathbf{B} = G(\psi)\nabla\zeta + I(\psi)\nabla\theta + K(\psi,\theta,\zeta)\nabla\psi, \qquad s = \psi/\psi_0 .
$$

**Vacuum** ($G$ constant, $I = 0$; `rhs_GC_BoozerVacuum`):

$$
\dot s = -B_{,\theta}\frac{m(v_\parallel^2/B + \mu)}{q\psi_0}, \quad
\dot\theta = B_{,s}\frac{m(v_\parallel^2/B + \mu)}{q\psi_0} + \frac{\iota v_\parallel B}{G}, \quad
\dot\zeta = \frac{v_\parallel B}{G}, \quad
\dot v_\parallel = -(\iota B_{,\theta} + B_{,\zeta})\frac{\mu B}{G}.
$$

**General / finite-beta** (`rhs_GC_Boozer`, CPU `GuidingCenterBoozerRHS`), with $' = d/d\psi$:

$$
C = -\frac{m v_\parallel K_{,\zeta}}{B} - q\iota + \frac{m v_\parallel G'}{B}, \quad
F = -\frac{m v_\parallel K_{,\theta}}{B} + q + \frac{m v_\parallel I'}{B}, \quad
D = \frac{FG - CI}{\iota},
$$

$$
\dot s = \frac{(I B_{,\zeta} - G B_{,\theta})\,m(v_\parallel^2/B + \mu)}{\iota D \psi_0}, \quad
\dot\theta = \frac{(G B_{,\psi} - K B_{,\zeta})\,m(v_\parallel^2/B + \mu) - C v_\parallel B}{\iota D},
$$

$$
\dot\zeta = \frac{F v_\parallel B - (B_{,\psi} I - B_{,\theta} K)\,m(v_\parallel^2/B + \mu)}{\iota D}, \quad
\dot v_\parallel = \frac{(C B_{,\theta} - F B_{,\zeta})\,\mu B}{\iota D}.
$$

**No-K** (`"nok"`) uses the general equations with $K = 0$. In this repo, a `"nok"` field passed to
`CatapultBoozerField` is tabulated with $K \equiv 0$ and traced by the general RHS on either backend
(`boozer_interpolant` in `catapult/utils.py`).

**Pseudo-Cartesian state.** The GPU stores $x_1 = s\cos\theta$, $x_2 = s\sin\theta$ (state
$(x_1, x_2, \zeta, v_\parallel)$) to avoid the singularity at the magnetic axis:
$\dot x_1 = \dot s\cos\theta - x_2\dot\theta$ and $\dot x_2 = \dot s\sin\theta + x_1\dot\theta$.
The conversions happen in Python (`_to_pseudo_cartesian`, `_to_boozer` in `catapult/tracing.py`). The kernels wrap
$\zeta$ to $[0, 2\pi)$ after each accepted step.

### Boozer + shear Alfvén waves (SAW)

A time-dependent perturbation is added, with $\delta\mathbf{A} = \alpha\mathbf{B}_0$:

$$
\Phi = \sum_{mn}\hat\Phi_{mn}(s)\sin(m\theta - n\zeta + \omega t), \qquad
\nabla_\parallel\Phi = -B_0\,\partial_t\alpha \;\Rightarrow\;
\alpha = -\sum_{mn}\frac{\iota m - n}{\omega}\hat\Phi_{mn}(s)\sin(m\theta - n\zeta + \omega t).
$$

- The GPU uses **one frequency $\omega$** for all harmonics. $\hat\Phi_{mn}(s)$ is linearly interpolated on
  `saw_srange`, and the wave terms are evaluated analytically each RHS call; the harmonics are split across 4 threads
  per particle and reduced with shuffles.
- Energy is **not** conserved (wave–particle resonance is the point of this mode). $\mu$ is still conserved.
- Variants: `GC_BoozerVacuumSAW`, and `GC_BoozerNoKSAW` (non-vacuum equilibrium with $K$ dropped). There is no
  full-$K$ perturbed RHS.
- Equations: `docs/guiding_center.rst`, "Perturbed Guiding Center Integration".

### Cartesian (`rhs_GC_CartesianVacuum`)

The field comes from coils (SIMSOPT `InterpolatedField`), tabulated on a cylindrical $(r, \phi, z)$ grid. The state
is $(x, y, z, v_\parallel)$, and the RHS rotates $B$ and $\nabla B$ from cylindrical to Cartesian components:

$$
\dot{\mathbf{X}} = \frac{v_\parallel}{B}\mathbf{B} + \frac{m}{qB^3}\left(\mu B + v_\parallel^2\right)\mathbf{B}\times\nabla B,
\qquad
\dot v_\parallel = -\mu\,\frac{\mathbf{B}\cdot\nabla B}{B}.
$$

- No flux surfaces are needed, so it works with islands, chaotic regions and the region outside the plasma.
- A particle is lost when the signed distance to a `SurfaceClassifier` boundary goes negative. The distance is an
  interpolated column, passed through as a 5th derivative output.
- Vacuum only.

### Collisions (CUDA only today)

Test-particle Monte Carlo (Hirvijoki et al. 2013; ASCOT5): fixed Maxwellian backgrounds (`ThermalBackground`:
$n(s)$, $T(s)$, mass, charge; at most `COLL_MAX_SPECIES` = 8 species). There are **no particle–particle
interactions**, so particles stay independent. Each step uses Lie–Trotter splitting:

1. An accepted DP5 orbit step at fixed $\mu$.
2. `collision_kick` on $(v, \xi = v_\parallel/v)$, using $|B|$ at the step endpoint:

$$
dv = K\,dt + \sqrt{2D_\parallel}\,dW_v, \qquad d\xi = -\xi\nu_D\,dt + \sqrt{\nu_D(1-\xi^2)}\,dW_\xi ,
$$

The kick is a Milstein step, sub-cycled when the collision rates are fast compared with the orbit step.
$v_\parallel$ and $\mu$ are then rewritten from the new $(v, \xi)$, so $\mu$ changes only in the kick.

- **Inputs.** Needs the flux label $s$ at the particle: $s = |(x_1, x_2)|$ in Boozer coordinates, and an extra
  `flux_label` table column in Cartesian.
- **RNG.** Per-particle Philox (`curandStatePhilox4_32_10_t`) seeded with `(rng_seed, particle index)`.
- **Precision.** The kick is always computed in **double**, and the Python entry points require
  `precision="double"`.
- **Output.** Reports total speed $v$ in place of $\mu$.
- **Supported modes.** Cartesian, Boozer vacuum and Boozer general. Not SAW.

### Integrator and interpolation (shared by all modes)

**Integrator.** Adaptive Dormand–Prince 5(4) with first-same-as-last (FSAL), so stage 6's derivative becomes the next
step's stage 0.
- **Error norm.** Max over the 4 state components of $|err_i| / (atol_i + rtol(|y_i| + dt|k_{0,i}|))$, with
  `atol = rtol = tol`. The $v_\parallel$ component uses $atol \cdot v_{total}$ (`rescale_abstol`).
- **Step control.** Safety factor 0.9. The exponent is $-1/3$ on reject and $-1/5$ when $err < 0.5$. The step change
  is clamped to $[0.2, 5]\times$, and the step is kept unchanged when $0.5 < err \le 1$.
- **Maximum step.** `dtmax` is a quarter revolution: $|G|/B \cdot \pi/2 / v_{total}$ in Boozer, $r \cdot \pi/2 / v_{total}$
  in Cartesian.
- **Initial step.** `dt = -1` (sentinel) means $10^{-3}\,dtmax$.

**Interpolation.** Piecewise tricubic Lagrange on a regular grid.
- **Table layout.** Cells span 3 grid intervals (4 nodes per axis), so each axis has $3n_{cells}+1$ points. The table
  is stored per cell as a 64-node window with `n` contiguous components per node, i.e. `64*n` floats per cell
  (`interpolate`).
- **Precomputation.** Shape functions and cell indices are computed once per stage in `build_state`.
- **Symmetry reduction.** Field periodicity and stellarator symmetry fold each point into the tabulated domain:
  - Boozer: fold when $x_2 < 0$ ($\theta \to -\theta$, $\zeta \to \text{period} - \zeta$).
  - Cartesian: fold when $z < 0$.
  - Folding flips the sign of some interpolants inside each RHS: $B_{,\theta}$, $B_{,\zeta}$ and $K$ in Boozer;
    $B_r$, $\partial_\phi|B|$ and $\partial_z|B|$ in Cartesian.

## Coordinate modes

| `RHS` (cuda_kernel.cu) | Field object | Table columns (`catapult/utils.py`) | Deriv outputs | Loss | CUDA | Metal |
|---|---|---|---|---|---|---|
| `GC_CartesianVacuum` | `CatapultCartesianField` | 7: $B_r, B_\phi, B_z$, $\nabla\lvert B\rvert$ $(r,\phi,z)$, signed dist (+ flux label if collisional) | 5 (+2 coll) | dist $< 0$ | f32/f64, coll | ✗ |
| `GC_BoozerVacuum` | `CatapultBoozerField` (`"vac"`) | 6: $B$, $B_{,s}, B_{,\theta}, B_{,\zeta}$, $G$, $\iota$ | 4 (+1 coll) | $s \ge 1$ | f32/f64, coll | f32 |
| `GC_Boozer` | `CatapultBoozerField` (`""`, or `"nok"` tabulated with $K \equiv 0$) | 12: above + $G', I, I'$, $K, K_{,\theta}, K_{,\zeta}$ (order: B, derivs, G, G', I, I', ι, K, K derivs) | 4 (+1 coll) | $s \ge 1$ | f32/f64, coll | f32 |
| `GC_BoozerVacuumSAW` | `CatapultPerturbedBoozerField` (vacuum $B_0$) | 10: $B$, derivs, $G, G', I, I', \iota, \iota'$ + wave arrays | 4 | $s \ge 1$ | f32/f64 | ✗ |
| `GC_BoozerNoKSAW` | `CatapultPerturbedBoozerField` (`"nok"` $B_0$) | same 10 | 4 | $s \ge 1$ | f32/f64 | ✗ |

Python entry points (`catapult/tracing.py`):
- `trace_particles_boozer_gpu`
- `trace_particles_boozer_perturbed_gpu`
- `trace_particles_cartesian_gpu`
- `trace_particles_{boozer,cartesian}_with_collisions_gpu`
- `save_trajectories_{boozer,cartesian}_gpu`

They mirror the CPU `trace_particles_boozer`, `trace_particles_boozer_perturbed` and `trace_particles` and return
`(res_tys, res_hits)`. A loss is reported as hit index `-1`.

## Interface stack

```
catapult/field.py      precision="single"|"double" -> dtype; builds quad_info (+ page-aligned flat quad_pts)
catapult/tracing.py    trace_particles_*_gpu -> _launch_boozer / _launch_cartesian / _launch_*_collision
                       casts every T-array to field dtype (tmax always float64), calls firm3dpp.<name>(**kw)
python_tracing.cpp     #ifdef USE_CUDA : binds <double> then <float> overloads of each entry point
                       #ifdef USE_METAL: binds <float> then <double> (double throws); .noconvert() on T-arrays,
                       so the numpy dtype picks the overload. firm3dpp.gpu_backend = "cuda" | "metal"
tracing.h              template<typename T> declarations under #if defined(USE_CUDA) || defined(USE_METAL);
                       collisional functions are NON-template, double-only;
                       #ifdef USE_METAL block declares the explicit specializations metal_wrapper.mm defines
CUDA host              bottom of cuda_kernel.cu: generic gpu_tracing<T, RHS id, bool coll, Args...> driver,
                       thin per-mode wrappers, explicit instantiations for float and double
                       (cuda_wrapper.cpp holds only stale extern "C" declarations; it is dead code)
Metal host             metal_wrapper.mm: explicit specializations boozer_gpu_tracing<float>,
                       test_gpu_interpolation<float>, test_derivatives_boozer<float>; the <double> ones throw
CUDA kernels           cuda_kernel.cu: template<T, RHS id, bool coll, int deriv_id>; constants in __constant__
Metal kernels          metal_kernel.metal: float only; RHS chosen at runtime by TraceParams.rhs_id
build                  CMakeLists.txt: CUDA if nvcc works; else on APPLE with USE_METAL=ON, Metal.
                       Backends are mutually exclusive in one build.
```

### Python layer

- Field objects build the table once, which takes minutes at production resolution. `precision` sets `dtype` for
  the table and the kernels.
- `quad_pts` is the table copied into page-aligned mmap memory padded to whole pages. Metal wraps it with
  `newBufferWithBytesNoCopy` instead of copying it each launch. Only the Boozer fields build `quad_pts`;
  `CatapultCartesianField` does not yet.
- The output is a flat `nparticles*7` array: `(t, x1, x2, x3, vpar, dt, mu)`, or `(t, …, vpar, v, dt)` for
  collisional runs.

### CUDA kernel design

- **Block layout.** 32 threads per block handle 8 particles (`PARTICLES_PER_BLOCK`). In `adjust_time` each particle
  gets 4 threads, one per state component. Interpolation uses 8 threads per particle with a shuffle reduction.
- **Persistent kernel.** `particle_trace_kernel` keeps running and work-steals: when a slot finishes, it takes the
  next particle via `atomicAdd(&next_particle_d)`.
- **Specialization.** RHS choice, collisions and stage index are all compile-time template parameters.

### Metal kernel and host design

How it differs structurally from CUDA (see the header comment in `metal_kernel.metal`):

- **Threadgroups.** One CUDA block is one 32-lane SIMD-group, so warp shuffles and ballots map 1:1 (`simd_shuffle_down`,
  `simd_ballot`; `tg_count` stands in for `__syncthreads_count`). The host checks that `threadExecutionWidth == 32`.
- **Bounded dispatches.** macOS kills long command buffers, so the persistent loop becomes **bounded dispatches**.
  `trace_boozer` runs at most `max_steps` DP5 steps, then exits with all state in device buffers, and the host
  redispatches.
  - `next_dispatch_steps` sizes each dispatch to `TARGET_DISPATCH_S = 0.05` s of GPU time.
  - Particles keep **fixed slots** (no work stealing), so the FSAL derivative stored in device memory stays valid
    across dispatches. Finished particles sit out the stages.
- **Parameters.** `__constant__` symbols become a `TraceParams` struct passed with `setBytes`. **The struct is
  defined twice, in the kernel and in the wrapper, and the two definitions must match field for field.** The same
  goes for the `RHS_*` ids.
- **RHS selection.** Uniform runtime branch on `rhs_id`: 0 = Boozer vacuum (6 interpolants), 1 = Boozer general (12).
- **Barriers.** `derivs` lives in device memory, so stage barriers use `mem_flags::mem_device | mem_threadgroup`;
  a threadgroup-only fence is not enough.
- **Shader compilation.** The MSL source is embedded at configure time (CMake writes `metal_kernel_embedded.h`) and
  compiled at runtime with `MTLMathModeSafe`. No Xcode Metal toolchain is needed.
- **Env knobs.** `FIRM3D_METAL_PROFILE`, `FIRM3D_METAL_MAX_STEPS`, `FIRM3D_METAL_FAST_MATH`, `FIRM3D_METAL_CAPTURE`.
  Benchmarks refuse to run while any of them is set.

### Adding or changing an entry point (touch every layer)

1. Kernel: `metal_kernel.metal` (or `cuda_kernel.cu`).
2. Host: an explicit specialization in `metal_wrapper.mm`, with a signature **identical** to the primary template in
   `tracing.h`.
3. Header: declare the specialization in the `#ifdef USE_METAL` block of `tracing.h`.
4. Binding: `python_tracing.cpp` USE_METAL block. Bind float first, then double, with `.noconvert()` on T-arrays, and
   use the **same argument names as the CUDA block** so `catapult/tracing.py` stays backend-agnostic.
5. Python: `catapult/` changes only if the call signature changes.
6. Tests: `tests/field/test_metal.py`.

## Build, test, benchmark

- **Install / rebuild:** `bash install/macOS/install_firm3d_metal.sh`. It uses a uv-managed `.venv` (no conda, no
  OpenMP), installs `pip -e ".[dev]"`, then runs `tests/field/test_metal.py`. Re-run it after any C++/MSL change.
- **Tests:**
  - `.venv/bin/python -m pytest tests/field/test_metal.py -q` runs the Metal tests.
  - `tests/field/test_gpu.py` and `test_gpu_collisions.py` are CUDA-only; they skip themselves when
    `gpu_backend != "cuda"`.
  - Metal is validated against the CPU float64 tracer, within the orbits' own sensitivity (CPU spread between
    tol $10^{-8}$ and $10^{-9}$), not bit-for-bit.
- **Benchmarks:** `benchmarks/run_benchmark.py <config>.yaml --tag <handle>`.
  - `alpha-loss-*` measures speedup and loss fraction; `conservation-qh*` measures $p_\eta$ drift.
  - The build embeds a SHA-256 of `metal_kernel.metal` + `metal_wrapper.mm`, and `run_benchmark.py` refuses a build
    whose hash differs from the checkout. **Even comment-only edits to those two files require a rebuild.**
  - Current state: Metal is ~8× faster than all CPU cores on M4 and M1 Pro. Its conservation drift is about 10× the
    CPU's ($1.9\times10^{-6}$ vs $1.7\times10^{-7}$), which motivates the precision work below.
- **Single precision guidance** (`docs/gpu_tracing.rst`): fine for ensemble statistics (loss fractions, confinement
  times). Not for individual orbits, orbit classification, or trajectory-to-trajectory comparisons.

## Next steps

TODOs are tagged in the code; list them with `git grep -n "TODO(metal-<tag>)"`.

1. **`TODO(metal-cartesian)` — Cartesian mode on Metal (21 sites).** Add `RHS_CARTESIAN_VACUUM` and port these from
   CUDA:
   - `rhs_GC_CartesianVacuum`
   - `map_to_grid_cartesian` (fold on $z < 0$)
   - `max_stepsize_cartesian`
   - `check_has_left_cartesian` (reads the stage-6 distance output)
   - `account_for_symmetry_cartesian`
   - Cartesian $|B|$ in setup

   Main structural changes:
   - `N_DERIV_OUTPUTS` is fixed at 4 and must become per-RHS: Cartesian has 5 outputs.
   - `adjust_time` wraps state 2 as $\zeta$, which must not happen for Cartesian $z$.
   - Prefer generalizing `setup_boozer` / `trace_boozer` over `rhs_id`, and share the host dispatch loop, rather than
     duplicating them.
   - Add `cartesian_gpu_tracing<float>` and `test_derivatives_cartesian<float>`, plus their bindings.
   - Build page-aligned `quad_pts` in `CatapultCartesianField`.
   - Add Cartesian tests in `test_metal.py`.

   Reference: `../firm3d` branch `origin/metal-port`.
2. **`TODO(metal-precision)` — accuracy beyond plain float (9 sites).** In order:
   1. Float-float (hi/lo) only for the state and $t$ accumulation in `build_state` / `adjust_time`. This is cheap and
      targets the dominant roundoff: tiny increments added onto large values. $t$ and `tmax` are float today.
   2. Float-float in the RHS, if (1) leaves the RHS as the limit. **Not in `interpolate`**: it is $64n$ FMAs per
      point, and the float32 table caps accuracy near $10^{-7}$.
   3. Symplectic or variational integrators: Boozer only, since canonical variables exist there (cf. the SIMPLE
      code). They need fixed steps, and implicit stages cause SIMD divergence.

   Float-float requires `MTLMathModeSafe`, with no fast-math. Choose a separate precision name rather than redefining
   `"double"`. Measure with `bench_metal_conservation.py`, and add sharper tests than the current
   sensitivity-bounded comparison.
3. **`TODO(metal-collisions)` — collisional tracing on Metal (11 sites).**
   - Port `collision_kick` and the coefficient code; the kick goes after acceptance and before the loss check in
     `adjust_time`.
   - Implement Philox4x32-10 in MSL with a per-particle draw counter in device memory, so streams survive across
     dispatches. Validate statistically: streams won't match CUDA's.
   - Write $|B|$ (and the Cartesian flux label) as extra stage-6 outputs.
   - Add a background-profile buffer and seed.
   - Gate collisions with a Metal function constant, the analogue of `bool coll`.
   - **Decide the interface.** The collisional functions in `tracing.h` are double-only non-templates. Templating
     them on `T` (preferred) keeps one Python name across backends.
   - **Decide the kick precision:** float-float, a reformulated float kick, or CPU-side kicks between dispatches.
   - Relax the double-only checks in `catapult/field.py` / `catapult/tracing.py` per backend.
4. **Not yet scoped:** the SAW modes on Metal (time-dependent RHS plus wave arrays; the 10-column table already exists
   in `boozer_saw_interpolant`).
