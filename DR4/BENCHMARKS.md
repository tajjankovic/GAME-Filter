# CPU benchmarks and numerical checks

Measurements on 28 December 2026 used one Linux x86-64 workstation with an AMD Ryzen 9 5950X (16 physical cores, 32 hardware threads). Batch runs used 32 workers with one numerical thread each. The native v2 environment used CPython 3.11, NumPy 1.26.4, SciPy 1.12.0 and PyArrow 14.0.2. The measurements describe this host and these samples. No GPU or Geneva throughput was measured.

## Public Gaia DR4 CU7

We ran v1.2.2 (commit `a0438f71c95ccef0416615f38c25422a36ebf5d1`) and the v2 candidate in separate processes, in sequence, on the same prepared public epoch data (solution `2888461026632663040`). Both baselines recorded per-start diagnostics. Of 1,360 sources, one lacked complete catalogue parameters. The other 1,359 had matching retained counts, covering 754,212 CCD observations.

| Timing | v1.2.2 | v2 native | Ratio |
| --- | ---: | ---: | ---: |
| Elapsed from command launch to exit | 619.92 s | 5.41 s | 114.6× |
| Sum of fit timers across workers | 12,693.60 s | 144.11 s | 88.1× |

The first row includes imports, worker startup, JAX startup and compilation where applicable, prepared input, fitting and writing results. It excludes data acquisition, preparation, installation and the separate C++ build. Each version had one timed invocation on a shared host. This small-sample speed-up includes fixed costs and should not be extrapolated to a full catalogue.

The second row sums elapsed times reported inside workers. These are overlapping intervals, not a second wall-clock measurement or CPU accounting. Each implementation times its own fitting routine. The v2 timer starts after constructing the weighted source model. Some compilation may occur within a timed call. Earlier estimates used different runs. These paired measurements supersede those estimates.

| Comparison of v2 MUWE against v1.2.2 | Sources |
| --- | ---: |
| Lower by more than 0.000001 | 1,242 |
| Within 0.000001 either way | 59 |
| Higher by more than 0.000001 | 58 |
| Lower by more than 0.01 | 445 |
| Higher by more than 0.01 | 15 |

The last two rows are subsets. Median MUWE fell from 1.0390 to 1.0297. A lower residual does not establish a correct physical solution. v2 reported 1,354 successful solver terminations and five other completed fits. The v1 convergence criterion differs, so raw convergence counts are not comparable.

The two fresh runs reproduced their respective archived result CSVs byte for byte. The v2 attempt file also matched its CPU reference. For the [40-source example](examples/cu7_reference_40/), evaluating the v2 solutions independently with the v1 JAX model gave a maximum absolute MUWE difference of 2.72 × 10⁻¹³. This checks the fitted model at fixed parameters. The two searches can select different solutions.

## Portable implementations

Each test below used all 40 example sources on the same Linux CPU. All chose the same 1,280 starting trial IDs. Differences can arise during refinement. A changed winner identifies a different starting point, even when both converge to nearly equal scores.

| Public SciPy optimizer | Results outside numerical tolerance | Changed winners | Changed statuses | Maximum absolute MUWE difference |
| --- | ---: | ---: | ---: | ---: |
| 1.12.0, scalar C++ | 0 | 0 | 0 | 0 |
| 1.12.0, NumPy only | 4 | 13 | 0 | 3.22 × 10⁻⁶ |
| 1.15.3, scalar C++ | 2 | 16 | 0 | 3.22 × 10⁻⁶ |
| 1.15.3, NumPy only | 3 | 14 | 1 | 3.49 × 10⁻⁵ |

The numerical count covers fitted parameters and both MUWE columns. The last column covers final MUWE only. The SciPy 1.12.0 scalar result CSV matched the native CSV byte for byte. Use the pinned native build for strict regression. The checker deliberately reports and fails on discrepancies. Verify results on the deployment hardware before adopting a different build. macOS and ARM remain untested.

**When comparing builds, check the retained CCDs and MUWE first.** For each of the three builds that differed, 39 of 40 final MUWE values agreed within 10⁻⁶. The largest difference was 3.49 × 10⁻⁵. Keep the strict regression thresholds unchanged and inspect parameter differences separately. For source `2047317043493139200` the fitted |u0| changed from 17.18 to 13.73 with SciPy 1.15.3 and scalar C++, while MUWE changed by only 6.46 × 10⁻⁷. At large separations the data can constrain the lens parameters weakly, so agreement in MUWE alone does not establish that the parameters are reproducible.

## Simulated G = 14 sample

The `lens_G14_N281_DR4` experiment has 50,000 simulated events and 281 visits per event. The original paper workflow differs from the later public DR4 v1.2.2 baseline. The table separates two choices that affect recovery in simulations.

| Solver and assumptions | P20 | P10 |
| --- | ---: | ---: |
| Original paper workflow | 54.99% | 38.93% |
| New solver, broad DR4 bounds, fitted offsets | 47.27% | 31.14% |
| New solver, original lens bounds, fitted offsets | 51.93% | 33.13% |
| New solver, broad DR4 bounds, zero offsets | 54.74% | 38.94% |
| New solver, original lens bounds, zero offsets | 61.43% | 42.26% |

P20 and P10 count all 50,000 simulations. All six lens parameters and the source parallax must fall within 20% or 10% of the injected values. The historical convention measures the relative peak-time error against the absolute Julian year. The old run supplied 47,353 finite fits. Missing fits count as failures.

The mocks were generated with zero position offsets. The original lens bounds closely followed the simulated ranges, including `|u0| ≤ 5`, parallax components within ±1 and `thetaE` between 0.1 and 10 mas. The broad DR4 model allows more solutions, including ones with lower MUWE and less accurate parameters. The 47.27% and 61.43% rates describe different assumptions on the same simulated sample. Neither estimates recovery in public DR4.

The candidate repeated the broad-bound, free-offset test in 90.98 s using the mock adapter. All 50,000 winners and 1,600,000 refinements matched the earlier unaccelerated implementation of the same search in starting IDs, fitted quantities, χ², MUWE, termination flags and iteration and evaluation counts. This comparison checks the CPU optimizations. The mock timer covers pool creation, mock input, fitting and diagnostic shards. Nine identical design rows per mock visit allow an exact reduction specific to that experiment. The public DR4 runner uses individual CCDs.
