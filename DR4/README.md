# GAME Filter for Gaia DR4

This pilot fits point-lens microlensing models to public Gaia DR4 along-scan CCD astrometry. The baseline uses the AGIS along-scan usage flag, formal CCD uncertainties, both Gaia parallax factors and the barycentric time correction. Start with the [40-source CU7 reference example](examples/cu7_reference_40/) to run the fitter on prepared data.

## Main files

The paths below are relative to `DR4/`. The [`Minimizer_code/` at the repository root](../Minimizer_code/) contains the original mock-data scripts. For public DR4 fits, use [`DR4/Minimizer_code/`](Minimizer_code/).

| File | What it does |
| --- | --- |
| [`prepare_public_epochs.py`](prepare_public_epochs.py) | Converts a Gaia catalogue and epoch-astrometry FITS files into inputs for the batch runner. |
| [`run.sh`](run.sh) and [`run_public_filter.py`](run_public_filter.py) | Launch and manage batch validation or fitting. |
| [`Minimizer_code/minimize_one_example.py`](Minimizer_code/minimize_one_example.py) | Contains `make_observations` and `fit_source` for direct, in-memory fitting. |
| [`conversion/add_catalogue_residuals.py`](conversion/add_catalogue_residuals.py) | Its `predict_al` function computes the catalogue prediction `w_5p`. The residual is the observed position minus this prediction. |
| [`result_schema.py`](result_schema.py) | Defines the 21 columns in the fit results table. |
| [`pilot_config.py`](pilot_config.py) | Loads and validates the run configuration. |
| [`configs/v14_baseline.json`](configs/v14_baseline.json) | Sets the bounds, starting points, and early stopping used in the CU7 reference fits. |
| [`configs/v14_all_starts.json`](configs/v14_all_starts.json) | Uses the same fit settings with early stopping disabled. |
| [`examples/cu7_reference_40/`](examples/cu7_reference_40/) | Provides prepared data, reference results, and instructions to reproduce the 40 fits. |
| [`tests/`](tests/), [`Minimizer_code/test_*.py`](Minimizer_code/), and [`requirements-real-data.txt`](requirements-real-data.txt) | Provide the test suites and installation dependencies. |

## Setup and tests

Use Linux and Python 3.11. From this directory, create an isolated environment and run both test suites. Keep the repository layout when running the tests so the legacy-model comparison can read the original minimizer at the repository root.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-real-data.txt
python -m unittest discover -s Minimizer_code -p 'test_*.py'
python -m unittest discover -s tests -p 'test_*.py'
```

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

## Run the pilot

Audit the prepared measurements and catalogue prediction with `--mode validate`, then use `--mode fit` for the fit. Use separate output directories and set the worker, memory and storage limits for the run.

```bash
./run.sh PREPARED_DIR VALIDATION_DIR --config configs/v14_baseline.json --mode validate \
  --workers 1 --worker-memory-mib 4096 --max-output-bytes 33554432
./run.sh PREPARED_DIR FIT_DIR --config configs/v14_baseline.json --mode fit \
  --workers 1 --worker-memory-mib 4096 --max-output-bytes 1073741824
```

The baseline uses the CPU and runs one fit from the initial guesses and up to 30 more fits from different starting points. The additional starts vary `u0`, `piEE`, and `piEN` and are shuffled reproducibly using the source ID. Each fit reuses the residual-derived starting guesses for `t0`, `tE`, and `thetaE`, which can change during optimization. All five source astrometric parameters are free, including signed parallax. The search stops early if it has a solution with MUWE below 1.1 and a projected gradient at or below the configured tolerance. It reports the lowest-MUWE solution among the unoptimized starting model and the attempted fits.

The baseline uses these lens-parameter bounds:

| Parameter | Allowed range |
| --- | --- |
| `u0` | `0.005 ≤ abs(u0) ≤ 50`. Each fit stays on the sign of its starting value. |
| `t0` | From 1.5 Julian years before the first corrected CCD time to 1.5 Julian years after the last. |
| `tE` | 1–3,000 days. |
| `piEE`, `piEN` | −100 to +100 for each component. |
| `thetaE` | At least 0 mas, with no upper bound. |

The run manifest records the configuration, input identity, Git commit when available, code file checksums, software versions, and timing. For comparisons, use separate run directories and keep the input data and configuration versions with the results.

## In-memory inputs

Use `make_observations(source_id, parameters, ccds, transit_ids=...)` from
`Minimizer_code.minimize_one_example`. In `parameters`, supply `ra`, `dec`,
`pmra`, `pmdec`, `parallax`, `refEpoch`, `ra0`, and `dec0`. Use the catalogue
reference epoch for `refEpoch` and the epoch data for `ra0` and `dec0`. Pass aligned
arrays for the retained CCDs using
`elapsedNanoSecs`, `obs_time_bary_corr`, `theta`, `varpiFactorAl`,
`varpiFactorAc`, `w` and `wError` in the units above. Pass one exact integer
transit ID per retained CCD to report the number of transits used. Supply both
`w_5p` and `wDiff` to reuse a prepared prediction, or omit both to compute
them using the catalogue predictor. This function uses the CCDs selected by the
caller. The Parquet reader calls the same function for its prepared measurements.
Pass the two parallax factors with their published Gaia signs. The fitter handles
the across-scan sign convention internally.

```python
from Minimizer_code.minimize_one_example import Settings, fit_source, make_observations
from pilot_config import load_config

policy = load_config("configs/v14_baseline.json")
data = make_observations(source_id, parameters, ccds, transit_ids=transit_ids)
result, diagnostics, prediction = fit_source(
    data, Settings.from_config(policy), policy=policy
)
```

`result` is the 21-field dictionary in the table below. `diagnostics` includes the
attempts and fit details, and `prediction` is the selected model's along-scan
prediction for the supplied CCDs, in mas.

## Outputs

The fit-mode `results.csv` and the result returned by `fit_source` cover the same
21 fields, one row per attempted source.

| Columns | Meaning |
| --- | --- |
| `sourceId` | Exact Gaia DR4 source ID. |
| `drac`, `ddec` | Fitted unlensed position at the catalogue reference epoch, in mas east and north of the epoch tangent point. |
| `pmrac_source`, `pmdec_source`, `parallax` | Fitted proper motion in mas per Julian year, including cos(Dec) in the east component, and signed parallax in mas. |
| `u0`, `t0`, `tE`, `piEE`, `piEN`, `thetaE` | Fitted microlensing parameters. The epoch is TCB JD minus 2450000, the timescale is in days, and the Einstein radius is in mas. The impact parameter and parallax components are dimensionless. |
| `MUWE_0`, `MUWE`, `L2_error` | MUWE of the unoptimized starting model, MUWE of the selected solution, and the L2 gradient norm for that solution in internal coordinates. For the lens model, MUWE is the square root of the weighted residual sum of squares divided by `n_ccd - 11`. |
| `iterations`, `restarts` | Iterations of the selected optimizer call and calls after the first fit. Iterations are zero when the unoptimized starting model is selected. |
| `n_transits_used`, `n_ccd` | Distinct transits and retained CCD measurements. The transit count is blank when transit IDs are unavailable. |
| `selected_start` | The 11 starting values of the selected fit, in the same order and units as the fitted columns above. A list in memory and a JSON array in CSV. |
| `status` | Outcome for the source. Unavailable fit values are blank. |

Fit results use the following status values:

| Status | Meaning |
| --- | --- |
| `converged` | The selected solution meets the configured projected-gradient tolerance. |
| `not_converged` | The selected solution exceeds that tolerance. Fit values are still reported. |
| `skipped_missing_parameters` | The worker skipped the source because required catalogue astrometry or tangent-point values were missing or non-finite. |
| `error` | An exception prevented the worker from returning a fit. |
| `source_timeout` | The worker reached the optional per-source wall-time limit. |
| `worker_error` | The worker process exited with an error. |
| `missing_parameters` | Input preparation found missing required astrometry. No fit was run. |
| `insufficient_ccd` | Input preparation retained 1 to 11 CCD measurements. No fit was run. |
| `no_usable_ccd` | Input preparation retained zero CCD measurements. No fit was run. |

Run IDs, code and environment information, settings and aggregate timings are recorded
in the run manifest. With `record_attempts` enabled, `diagnostics/source_diagnostics.csv`
stores per-source fit runtime, which fitted parameters reached a limit, the
selected attempt number, and the solver message. `diagnostics/attempts.parquet`
stores the starting and final fit values, scores and solver diagnostics. Rows
for starts skipped by early stopping have status `not_run` and no fit values.
The per-start vectors use the internal parameter order shown in
`identity.attempt_parameter_order`, with position coefficients in degrees,
`t0` in TCB Julian years, and `tE` in Julian years. The 40-source baseline keeps these
diagnostics enabled. For bulk output, a production configuration can use
`record_attempts: false`.

Validation runs write their audit status and message to a separate CSV. The
single-source CLI can append to a recognized older CSV using its original
columns and units. Use a fresh output directory for the 21-column schema.

[Gaia DR4 epoch astrometry data model](https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_astrometry/ssec_dm_epoch_astrometry.html)
