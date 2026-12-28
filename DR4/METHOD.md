# How GAME fits a source

The inputs are the retained observations of one source. The search uses their times, along-scan positions, formal errors, scan angles and both parallax factors. The catalogue supplies the reference epoch. CU7 lens parameters and simulated truth never enter the search.

## Five nonlinear variables and six linear parameters

For a fixed peak time `t0`, timescale `tE`, signed impact parameter `u0`, microlensing parallax magnitude `p` and direction `φ`, the astrometric model is linear in the two position offsets, two proper motions, signed source parallax and Einstein radius `thetaE`. Krzysztof Nienartowicz suggested solving these six parameters by least squares within each evaluation of the nonlinear fit.

For each CCD, add the barycentric correction to the observation time once. Let `t` be the resulting TCB JD minus 2450000, `dt` the interval from the reference epoch in Julian years, and `s,c` the sine and cosine of the scan angle. Use the epoch tangent point as the origin. The five source columns before weighting are `[s, c, dt s, dt c, AL]`. Here `AL` and `AC` are the supplied along- and across-scan parallax factors. The following formula uses their stored signs. The direction angle runs from north toward east.

```text
piEE = p sin(φ)                  piEN = p cos(φ)
a    = c cos(φ) + s sin(φ)       b    = s cos(φ) − c sin(φ)
τ    = (t − t0)/tE + p (a AL + b AC)
β    = u0 + p (b AL − a AC)
h    = −(a τ + b β) / (τ² + β² + 2)
```

The lens adds `thetaE × h` to the along-scan position. Divide every design row, the observed position and the lens column by the corresponding CCD uncertainty. Fit individual CCDs with these formal weights. The public-data path neither averages transits nor changes the errors.

1. Compute the thin QR decomposition of the five weighted source columns once per source. Remove their projection from the data to obtain residual vector `r`.
2. At each geometry remove the same projection from the weighted lens column to obtain `q`. The best `thetaE` is `max(0, (r·q)/(q·q))`, or zero when `q` has zero norm. Score the change in χ² relative to the refitted single-star model.
3. For each final geometry solve the triangular system for the five source parameters after subtracting the lens shift. Recompute χ² from the full weighted CCD residuals. The smallest value wins, with the first retained in an exact tie. Report `MUWE = sqrt(χ²/(n_ccd − 11))`. The highest-ranked fit can have a non-converged solver status.

## Baseline search

[baseline.json](configs/baseline.json) defines the scientific settings. Each source gets two independent scrambled Sobol sequences seeded with its exact integer ID and that ID plus 20261223. Each sequence supplies 16,384 cheap scores. Only 16 of those geometries are passed to L-BFGS-B.

- Start `u0` at −1 or +1. Fit its magnitude within the chosen branch. Vary the direction over a full circle.
- Half of the trials cover the full `t0` interval, with logarithmic `tE` and maximum absolute parallax component from 0.001 to 100. A quarter place `t0` within two trial timescales of a sampled CCD time and clip it to the allowed window. The last quarter cover the observing span with logarithmic `tE` of 10–800 days and parallax magnitude 0.002–2.
- For each sign divide durations at 10, 60 and 300 days. In each band take the best score and the next best sufficiently separated point. The peak times must differ by more than 0.4 times the shorter duration, the absolute log-duration ratio must exceed 0.65, **or** the cosine of the direction difference must be below 0.3.
- Refine all 32 starts with analytic gradients and no early stop between starts. The first guess and all other unrefined trials serve only to initialize the fit.

## Bounds and diagnostics

The peak-time window extends 1.5 Julian years beyond each end of the observation span. The allowed timescales are 1–3,000 days, `|u0|` ranges from 0.005 to 50, each parallax component lies in [−100, 100], and `thetaE` is nonnegative. Both position offsets, both proper motions and source parallax are free.

The optimizer uses the peak-time displacement divided by the starting timescale clipped to 2–400 days, `log(tE)`, `log(|u0|)`, `log(max(|piEE|, |piEN|))` and `φ`. A log floor of −30 avoids an undefined direction at exactly zero parallax. This permits either component to vanish individually. Treat very small parallax and its direction with care.

The baseline uses `gtol=1e-6`, `ftol=1e-11`, a 500-iteration limit, a 15,000-evaluation budget and up to 40 line-search steps. `L2_error` is the Euclidean norm of the **unprojected** MUWE gradient in those five coordinates. A bound can leave this norm nonzero at a constrained minimum. `status` comes from L-BFGS-B termination.

The native path batches calls to SciPy 1.12.0's compiled routine, accelerates Sobol generation and selection, and scores four geometries at once with AVX2/FMA. The portable path calls the public optimizer and uses the same objective and search design. Roundoff, ties and changes in the optimizer can lead to different fitted parameters. See [the comparison](BENCHMARKS.md).

A small MUWE alone does not identify a microlensing event. Sparse observations can admit short-duration, large-radius solutions or very different parameters with similar scores. Inspect active limits and alternate starts before interpreting a fit.
