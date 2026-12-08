# Metal against upstream's CUDA runs, all 100,000 alphas

Each case traces the reference run's particles on this Mac's GPU (float32).
A collisionless case compares them, particle by particle, with CUDA's double
and single traces of the same particles; CUDA against itself, double against
single, is the scale of disagreement roundoff alone produces. A collisional
case compares them with CUDA's double trace (the only one it made) in
distribution, at tmax over the particles confined in both, as the kicks
differ between the backends' random generators. Its energy columns are
upstream's example's: the energy lost particles carry out, sum (v / v0)^2 /
n, and the mean (v / v0)^2 of the confined.

## upstream-boozer-vacuum

| Trace | Lost | Loss fraction (95% CI) | Tracing time | vs Metal |
| --- | --- | --- | --- | --- |
| Metal single | 10,385 of 100,000 | 10.385% (10.197% to 10.576%) | 45.7 s | 1.00× |
| CUDA double | 10,434 of 100,000 | 10.434% (10.245% to 10.625%) | 16.5 s | 0.36× |
| CUDA single | 10,422 of 100,000 | 10.422% (10.233% to 10.613%) | 10.5 s | 0.23× |

| a → b | Fates differ (a only / b only) | McNemar p | Losses, b vs a (95% CI) | Loss time, b / a (median) |
| --- | --- | --- | --- | --- |
| CUDA double → Metal single | 7,339 (3,694 / 3,645) | 0.58 | -0.5% (-2.0% to +1.2%) | ×1.0000, p 0.77 |
| CUDA single → Metal single | 7,273 (3,655 / 3,618) | 0.67 | -0.4% (-1.9% to +1.3%) | ×0.9999, p 0.9 |
| CUDA double → CUDA single | 7,254 (3,633 / 3,621) | 0.9 | -0.1% (-1.7% to +1.5%) | ×0.9999, p 0.33 |

## upstream-saw

| Trace | Lost | Loss fraction (95% CI) | Tracing time | vs Metal |
| --- | --- | --- | --- | --- |
| Metal single | 11,903 of 100,000 | 11.903% (11.703% to 12.105%) | 125.9 s | 1.00× |
| CUDA double | 11,866 of 100,000 | 11.866% (11.666% to 12.068%) | 60.4 s | 0.48× |
| CUDA single | 11,858 of 100,000 | 11.858% (11.658% to 12.060%) | 41.4 s | 0.33× |

| a → b | Fates differ (a only / b only) | McNemar p | Losses, b vs a (95% CI) | Loss time, b / a (median) |
| --- | --- | --- | --- | --- |
| CUDA double → Metal single | 8,717 (4,340 / 4,377) | 0.7 | +0.3% (-1.2% to +1.9%) | ×1.0000, p 0.052 |
| CUDA single → Metal single | 8,661 (4,308 / 4,353) | 0.64 | +0.4% (-1.1% to +1.9%) | ×1.0001, p 0.23 |
| CUDA double → CUDA single | 8,730 (4,369 / 4,361) | 0.94 | -0.1% (-1.6% to +1.5%) | ×0.9999, p 0.87 |

## upstream-saw-nok

| Trace | Lost | Loss fraction (95% CI) | Tracing time | vs Metal |
| --- | --- | --- | --- | --- |
| Metal single | 16,701 of 100,000 | 16.701% (16.470% to 16.934%) | 87.9 s | 1.00× |
| CUDA double | 16,740 of 100,000 | 16.740% (16.509% to 16.973%) | 40.7 s | 0.46× |
| CUDA single | 16,691 of 100,000 | 16.691% (16.460% to 16.924%) | 27.8 s | 0.32× |

| a → b | Fates differ (a only / b only) | McNemar p | Losses, b vs a (95% CI) | Loss time, b / a (median) |
| --- | --- | --- | --- | --- |
| CUDA double → Metal single | 9,835 (4,937 / 4,898) | 0.7 | -0.2% (-1.4% to +0.9%) | ×1.0002, p 0.26 |
| CUDA single → Metal single | 9,908 (4,949 / 4,959) | 0.93 | +0.1% (-1.1% to +1.2%) | ×1.0000, p 0.77 |
| CUDA double → CUDA single | 9,987 (5,018 / 4,969) | 0.63 | -0.3% (-1.5% to +0.9%) | ×1.0002, p 0.24 |

## upstream-boozer-finitebeta

| Trace | Lost | Loss fraction (95% CI) | Tracing time | vs Metal |
| --- | --- | --- | --- | --- |
| Metal single | 10,919 of 100,000 | 10.919% (10.726% to 11.114%) | 110.1 s | 1.00× |
| CUDA double | 10,918 of 100,000 | 10.918% (10.725% to 11.113%) | 31.4 s | 0.28× |
| CUDA single | 10,858 of 100,000 | 10.858% (10.666% to 11.052%) | 18.4 s | 0.17× |

| a → b | Fates differ (a only / b only) | McNemar p | Losses, b vs a (95% CI) | Loss time, b / a (median) |
| --- | --- | --- | --- | --- |
| CUDA double → Metal single | 7,197 (3,598 / 3,599) | 1 | +0.0% (-1.5% to +1.5%) | ×1.0001, p 0.35 |
| CUDA single → Metal single | 7,231 (3,585 / 3,646) | 0.48 | +0.6% (-0.9% to +2.1%) | ×1.0000, p 0.98 |
| CUDA double → CUDA single | 7,324 (3,692 / 3,632) | 0.49 | -0.5% (-2.1% to +1.0%) | ×1.0001, p 0.65 |

## upstream-boozer-collisional

| Trace | Lost | Loss fraction (95% CI) | Energy lost | Mean energy, confined | Tracing time | vs Metal |
| --- | --- | --- | --- | --- | --- | --- |
| Metal single | 33 of 100,000 | 0.033% (0.023% to 0.046%) | 2.959e-04 | 0.92325 | 60.3 s | 1.00× |
| CUDA double | 33 of 100,000 | 0.033% (0.023% to 0.046%) | 2.994e-04 | 0.92307 | 20.7 s | 0.34× |

| a → b | Variable at tmax | Paired | Comparison |
| --- | --- | --- | --- |
| CUDA double → Metal single | v / v0 | 99,951 | shift +9.0e-05 (+7.9e-06 to +1.7e-04); spread ×1.005; KS D 0.006, p 0.09; AD p 0.087 |
| CUDA double → Metal single | pitch | 99,951 | shift +7.1e-04 (-2.1e-04 to +1.6e-03); spread ×1.000; KS D 0.002, p 0.96; AD p ≥ 0.25 |
| CUDA double → Metal single | s | 99,951 | shift -2.5e-04 (-5.4e-04 to +3.2e-05); spread ×0.999; KS D 0.002, p 0.96; AD p ≥ 0.25 |

## upstream-cartesian-collisional

| Trace | Lost | Loss fraction (95% CI) | Energy lost | Mean energy, confined | Tracing time | vs Metal |
| --- | --- | --- | --- | --- | --- | --- |
| Metal single | 73 of 100,000 | 0.073% (0.057% to 0.092%) | 6.751e-04 | 0.93536 | 160.5 s | 1.00× |
| CUDA double | 73 of 100,000 | 0.073% (0.057% to 0.092%) | 6.811e-04 | 0.93496 | 43.0 s | 0.27× |

| a → b | Variable at tmax | Paired | Comparison |
| --- | --- | --- | --- |
| CUDA double → Metal single | v / v0 | 99,904 | shift +2.1e-04 (+1.3e-04 to +2.9e-04); spread ×1.003; KS D 0.011, p 2.4e-05; AD p ≤ 0.001 |
| CUDA double → Metal single | pitch | 99,904 | shift +6.3e-04 (-3.0e-04 to +1.5e-03); spread ×0.999; KS D 0.002, p 0.93; AD p ≥ 0.25 |
| CUDA double → Metal single | s | 99,904 | shift -2.5e-04 (-5.8e-04 to +7.5e-05); spread ×0.998; KS D 0.002, p 1; AD p ≥ 0.25 |
