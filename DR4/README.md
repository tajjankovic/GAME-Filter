# GAME Filter for public Gaia DR4

The v2 CPU fitter searches for point-lens microlensing signals in along-scan CCD astrometry. Start with the **[40-source example](examples/cu7_reference_40/)**. It includes the data, so you can test the installation offline after installing dependencies.

[How the fit works](METHOD.md) · [Measured performance and recovery](BENCHMARKS.md) · [Changes from v1.2.2](../CHANGELOG.md)

## Install and check

Run these commands from `DR4/` in a clean environment. The reference build uses CPython 3.11 on Linux x86-64, a C++17 compiler, Make, AVX2 and FMA. Build on the target CPU. Never copy a compiled library between machines.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
make
make test PYTHON=python
./run.sh examples/cu7_reference_40/input check-40 --mode validate
./run.sh examples/cu7_reference_40/input fit-40 --diagnostics
python -m cpu_filter.check_example fit-40
```

For the **portable installation**, use `requirements-portable.txt` instead, omit `make` and run `python -m unittest cpu_filter.test_cpu cpu_filter.test_release`. No compiler is required. Optionally run `make portable` to accelerate the model with scalar C++. Use `python -m cpu_filter` in place of `./run.sh` if Bash is unavailable. Use fresh output directories every time.

The default `--backend auto` chooses the native library only when its CPU and SciPy checks pass. The native optimizer calls a private SciPy 1.12.0 interface. For a different SciPy build, missing binary or unsupported CPU, auto uses public SciPy and either the scalar library or NumPy. `--backend native` fails explicitly if unavailable. `--backend portable` forces the public interface. Check `backend` in the run manifest. Floating-point differences can change which local minimum wins. See the [comparison instructions](examples/cu7_reference_40/#compare-results).

## Where to start in the code

| File | Purpose |
| --- | --- |
| [run.sh](run.sh), [cpu_filter/runner.py](cpu_filter/runner.py) | Command line, integrity checks, worker pool and output files |
| [cpu_filter/public.py](cpu_filter/public.py) | Fit one source directly from a table in memory |
| [configs/baseline.json](configs/baseline.json), [cpu_filter/config.py](cpu_filter/config.py) | Default search, bounds, tolerances and their validation |
| [cpu_filter/solver.py](cpu_filter/solver.py) | Build trial geometries, rank starts, solve the linear parameters and select the best fit |
| [native.py](cpu_filter/native.py), [portable.py](cpu_filter/portable.py) | Compiled optimizer interface and public SciPy alternative |
| [trials.cpp](cpu_filter/trials.cpp), [screen.cpp](cpu_filter/screen.cpp) | Sobol points, start selection and vectorized trial scoring |
| [profile.cpp](cpu_filter/profile.cpp), [refine.cpp](cpu_filter/refine.cpp) | Model, gradient and compiled L-BFGS-B loop |
| [prepare_public_epochs.py](prepare_public_epochs.py), [conversion/add_catalogue_residuals.py](conversion/add_catalogue_residuals.py) | Prepare the observations and calculate the catalogue prediction with `predict_al` |
| [result_schema.py](result_schema.py) | `RESULT_COLUMNS` defines the 21 production fields |
| [test_cpu.py](cpu_filter/test_cpu.py), [test_release.py](cpu_filter/test_release.py) | Numerical, configuration, file and interface tests |

## Prepare inputs

Place the catalogue, epoch astrometry FITS files and a `raw_inventory.json` in an input directory. Use these inventory fields.

- Set `schema_version` to `1`, `release` to `public Gaia DR4` and `epoch_solution_id` to `2888461026632663040`.
- Give `catalogue` the file's `path` and `sha256`. For CSV, include `source_id, ra, dec, pmra, pmdec, parallax, ref_epoch`. The converter also accepts a Gaia catalogue FITS table.
- Give `sources` one entry per source, with an exact decimal string `source_id`, epoch FITS `path` and `sha256`. Paths can be relative to the input directory.

```bash
python prepare_public_epochs.py INPUT_DIR PREPARED_DIR --max-output-bytes 1073741824
```

Use a fresh output directory and set the byte limit for the input set. The converter writes `params.csv`, `source_index.csv`, `raw_inventory.json`, `dataset_manifest.json`, and Parquet shards under `epochs/` with one row group per prepared source.

- Catalogue positions (`ra`, `dec`) and epoch tangent points (`ra0`, `dec0`) are in ICRS degrees. Use the tangent point from the epoch data. The fitter keeps that point fixed and fits the unlensed source position relative to it. Proper motions are in mas per Julian year, with `pmra` already including the cosine of declination. Source parallax is signed and measured in mas. The reference epoch is a TCB Julian year.
- The CCD rows are keyed by integer `sourceId`, `transitId` and `ccd_index`. Times are nanoseconds at Gaia since JD 2455197.5 TCB, with the barycentric correction stored separately and added once for the model. Scan angles are degrees, parallax factors are dimensionless, and along-scan measurements, uncertainties, predictions and residuals are in mas.
- The converter retains CCDs with `used_by_agis_al`, valid times, finite model inputs and positive formal along-scan uncertainties. It computes `w_5p` by propagating the catalogue position with proper motion to the corrected CCD time, projecting along the scan, and adding the catalogue parallax times the along-scan parallax factor. The residual is `wDiff = w - w_5p`.

## Run your own sample

```bash
./run.sh PREPARED_DIR VALIDATION_DIR --mode validate --workers 1
./run.sh PREPARED_DIR FIT_DIR --mode fit --config configs/baseline.json --workers 1
```

Validation checks input hashes, IDs, retained measurements and catalogue predictions to `1e-8` mas. It writes `sourceId,status,n_ccd`. Fit mode uses the observed `w` directly. The default runs one worker with one numerical thread. Set `--workers` to your allocation. `--chunksize` controls work distribution. `--preload` holds the complete sample in RAM and is intended for small checks. `--max-output-bytes` checks the output budget periodically and before the manifest is written. Set memory and job limits in your scheduler if required.

The baseline runs two searches of 16,384 trial geometries each. It refines 16 starts per search and retains the lowest χ² across 32 fits. The bounds are `0.005 ≤ |u0| ≤ 50`, `1 ≤ tE ≤ 3000` days, `t0` within the observations plus 1.5 Julian years on each side, each parallax component within ±100 and `thetaE ≥ 0`. See [the method](METHOD.md) for the numerical floor near zero parallax.

## Direct in-memory call

```python
from cpu_filter.public import fit_source

row = fit_source(source_id, ref_epoch, table)
```

Pass a single source ID as an integer or decimal string, its catalogue epoch in TCB Julian years, and a PyArrow table of retained CCDs. Required columns are `sourceId` and `transitId` (integers), `theta` (degrees), `elapsedNanoSecs` and `obs_time_bary_corr` (ns), `w` and `wError` (mas), `varpiFactorAl` and `varpiFactorAc` (dimensionless), and `used_by_agis_al` (Boolean, all true). Keep the original row order. Pass uncorrected times and the separate correction. Apply the same validity cuts as the converter. The fitter requires at least 12 rows and a full-rank source model.

This call returns a dictionary with the same fields as the CSV. Use `row, attempts = fit_source(source_id, ref_epoch, table, diagnostics=True)` to inspect each start. The projected catalogue residuals are optional for the direct fit. To audit them separately, use `predict_al` with the catalogue astrometry and epoch tangent point.

## Fit outputs

`results.csv` has one row per input source in index order. Preserve IDs as integers or decimal strings. The column order is fixed.

| Columns in order | Meaning and units |
| --- | --- |
| `sourceId` | Exact Gaia DR4 ID |
| `drac`, `ddec` | Fitted unlensed position at the reference epoch, mas east and north of the epoch tangent point |
| `pmrac_source`, `pmdec_source`, `parallax` | East and north proper motion in mas per Julian year, including cos(Dec) in the east component, and signed source parallax in mas |
| `u0`, `t0`, `tE`, `piEE`, `piEN`, `thetaE` | Signed impact parameter, JD − 2450000 TCB, days, east and north microlensing parallax, Einstein radius in mas. Impact parameter and parallax components are dimensionless |
| `MUWE_0`, `MUWE` | First selected start after solving its linear parameters, then winning fit. Both use √(χ² / (n_ccd − 11)) |
| `L2_error` | Euclidean norm of the MUWE gradient in five transformed coordinates at the winner. Empty if MUWE is zero |
| `iterations`, `restarts` | Winning L-BFGS-B iteration count and total calls after the first (31 in the baseline) |
| `n_transits_used`, `n_ccd` | Distinct retained transit IDs and number of fitted CCDs |
| `selected_start` | JSON array of 11 pre-refinement values for the winning start in the parameter order and units above, from `drac` through `thetaE` |
| `status` | `converged` or `not_converged` according to the winning L-BFGS-B call. Skipped rows retain `skipped_missing_parameters`, `insufficient_ccd` or `no_usable_ccd` with empty fit fields |

`run_manifest.json` records input, code and configuration hashes, package versions, backend, counts and timings. Treat a directory without a completed manifest as incomplete. Unexpected input, numerical or worker errors stop the run. Validation uses `validated` for accepted rows.

Add `--diagnostics` to write `source_diagnostics.csv` (fit seconds, winning zero-based attempt, active bounds and termination summary) and, when fits exist, `attempts.parquet` (one row per refinement). The 21-column CSV stays unchanged. Solver termination and a low MUWE alone do not establish a lensing event.

## Legacy implementation and independent check

The repository-root `Minimizer_code/` belongs to the original mocks. Here in `DR4/`, `Minimizer_code/` contains the v1 JAX model. Its runner `run_public_filter.py`, `pilot_config.py`, `configs/v14_baseline.json` and `configs/v14_all_starts.json` remain for reproduction. The latter disables v1 early stopping. Use v2 configurations with the new launcher.

For an optional independent prediction check, install `requirements-real-data.txt` in a **separate** v1 environment. From `DR4/` run the following against the v2 output.

```bash
python -m unittest discover -s tests -p 'test_*.py'
python -m tests.check_v1_model examples/cu7_reference_40/input fit-40/results.csv
```

The second command recomputes MUWE with the older model at the new parameters. It does not rerun the v1 search. Both commands work in the DR4 review archive.

**Full repository only.** One additional legacy test compares the DR4 model with the paper's original `../Minimizer_code/minimize_one_example.py`. The standalone archive omits that file. From `DR4/` in a full checkout, run the complete legacy model suite with

```bash
python -m unittest discover -s Minimizer_code -p 'test_*.py'
```

See the [Gaia acknowledgement](examples/cu7_reference_40/#gaia-acknowledgement).
