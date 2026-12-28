# GAME Filter changes

## dr4-pilot-v2.0.0 · local release candidate

This CPU release changes the search, optimization and interpretation of several fields. Use [the v2 instructions](DR4/README.md) for a new run. Keep the software version and configuration hash alongside each batch.

### Breaking changes from dr4-pilot-v1.2.2

- `DR4/run.sh` now calls `cpu_filter`. Use `configs/baseline.json` and `requirements.txt`. v1 configuration files and runner-specific memory, retry, timeout and resume options belong to `run_public_filter.py`. Use a fresh output directory for each v2 invocation.
- The direct v2 function is `cpu_filter.public.fit_source(source_id, ref_epoch, table)`. It accepts prepared Arrow rows and returns a dictionary by default. The separate v1 JAX API remains available in `DR4/Minimizer_code/`.
- The 21 column names and order stay the same. **Reinterpret the diagnostics before combining versions.**

| Field | v1.2.2 baseline | v2 baseline |
| --- | --- | --- |
| `MUWE_0` | Residual-based initial model | First selected trial with six linear parameters already solved |
| `MUWE` | Lowest value including the unoptimized model | Lowest value among the 32 refined fits, same normalization |
| `L2_error` | Gradient norm in the original active coordinates | Unprojected MUWE gradient norm in five transformed variables |
| `status` | A projected-gradient test determined convergence | The winning L-BFGS-B call determines convergence. Skips are reported separately. Unexpected errors stop the batch |
| `iterations` | Winning optimization, or zero if the initial model won | Winning refinement only. A call may converge at iteration zero |
| `restarts` | Up to 30 retries, with early stopping | 31 calls after the first. No early stop between starts |
| `selected_start` | Initial or winning v1 seed | Winning trial before refinement with source terms and Einstein radius profiled, same 11-value order and units |

The diagnostic Parquet schema has changed. v2 writes one row per completed refinement and no extra row for an unoptimized model. `--diagnostics` also enables `source_diagnostics.csv`. Fit results remain compact. See [fields and statuses](DR4/README.md#fit-outputs).

### Search and performance

- v1.2.2 estimated peak time, duration and Einstein radius from residuals and drew retries from a 10 × 5 × 5 grid in signed impact parameter and parallax components. v2 screens two independent sets of 16,384 geometries. It varies peak time, duration, parallax scale and direction, starts on both impact-parameter branches and refines 16 starts per search.
- Solve the five source terms and nonnegative Einstein radius by weighted least squares. Refine the remaining five variables using L-BFGS-B. Keep the public CCD selection, both fitted position offsets and the broad lens bounds. The transformed parallax scale has a small positive numerical floor.
- Use compiled double-precision scoring, Sobol generation, start selection and optimization on supported CPUs. Fall back to the public SciPy optimizer with scalar C++ or NumPy elsewhere. See [method](DR4/METHOD.md) and [benchmarks](DR4/BENCHMARKS.md).

### Existing materials

The [40-source example](DR4/examples/cu7_reference_40/) retains the source list, prepared inputs and exact CCD keys. It replaces the fitted results, source diagnostics, attempt records and reference manifest. Use the original tag for v1 references.

The original `DR4/configs/v14_*.json`, `requirements-real-data.txt`, `pilot_config.py`, `run_public_filter.py`, `tests/test_pilot.py` and `DR4/Minimizer_code/` remain available for independent checks. The root-level mock workflow stays separate. The unused MIT badge and licence template were removed. The software licence decision remains open.
