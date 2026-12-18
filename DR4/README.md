# GAME Filter for Gaia DR4

This pilot fits point-lens microlensing models to public Gaia DR4 along-scan CCD astrometry. The baseline uses the AGIS along-scan usage flag, formal CCD uncertainties, both Gaia parallax factors and the barycentric time correction.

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

Use a fresh output directory and set the byte limit for the input set. The converter writes the source catalogue and index, the inventory and dataset manifest, and Parquet shards with one row group per source.

- Catalogue positions and epoch tangent points are ICRS degrees. Proper motions are in mas per Julian year, with `pmra` already including the cosine of declination. Source parallax is signed and measured in mas. The reference epoch is a TCB Julian year.
- The CCD rows are keyed by integer `sourceId`, `transitId` and `ccd_index`. Times are nanoseconds at Gaia since JD 2455197.5 TCB, with the barycentric correction stored separately and added once for the model. Scan angles are degrees, parallax factors are dimensionless, and along-scan measurements, uncertainties, predictions and residuals are in mas.
- The converter retains CCDs with `used_by_agis_al`, valid times, finite model inputs and positive formal along-scan uncertainties. It computes the catalogue prediction `w_5p` and signed residual `wDiff = w - w_5p`.

## Run the pilot

Audit the prepared measurements and catalogue prediction with `--mode validate`, then use `--mode fit` for the fit. Use separate output directories and set the worker, memory and storage limits for the run.

```bash
./run.sh PREPARED_DIR VALIDATION_DIR --config configs/v14_baseline.json --mode validate \
  --workers 1 --worker-memory-mib 4096 --max-output-bytes 33554432
./run.sh PREPARED_DIR FIT_DIR --config configs/v14_baseline.json --mode fit \
  --workers 1 --worker-memory-mib 4096 --max-output-bytes 1073741824
```

The baseline uses CPU, one initial optimization and up to 30 additional starts. The run manifest records the configuration, input identity, software versions and timing. For comparisons, use separate run directories and keep the input data and configuration versions with the results.

## In-memory inputs

Use `make_observations(source_id, parameters, ccds, transit_ids=...)` from
`Minimizer_code.minimize_one_example`. Supply the catalogue solution and the epoch
tangent point in `parameters`. Pass aligned arrays for the retained CCDs using
`elapsedNanoSecs`, `obs_time_bary_corr`, `theta`, `varpiFactorAl`,
`varpiFactorAc`, `w` and `wError` in the units above. Pass one exact integer
transit ID per retained CCD to report the number of transits used. Supply both
`w_5p` and `wDiff` to reuse a prepared prediction, or omit both to compute
them using the catalogue predictor. This function uses the CCDs selected by the
caller. The Parquet reader calls the same function for its prepared measurements.

## Outputs

The fit-mode `results.csv` and the result returned by `fit_source` cover the same
21 fields, one row per attempted source.

| Columns | Meaning |
| --- | --- |
| `sourceId` | Exact Gaia DR4 source ID. |
| `drac`, `ddec` | Fitted unlensed position at the catalogue reference epoch, in mas east and north of the epoch tangent point. |
| `pmrac_source`, `pmdec_source`, `parallax` | Fitted proper motion in mas per Julian year, including cos(Dec) in the east component, and signed parallax in mas. |
| `u0`, `t0`, `tE`, `piEE`, `piEN`, `thetaE` | Fitted microlensing parameters. The epoch is TCB JD minus 2450000, the timescale is in days, and the Einstein radius is in mas. The impact parameter and parallax components are dimensionless. |
| `MUWE_0`, `MUWE`, `L2_error` | Initial and selected MUWE, and L2 gradient norm for the selected solution in the fit's internal coordinates. |
| `iterations`, `restarts` | Iterations of the selected optimizer call and calls after the first fit. Iterations are zero when the unoptimized starting model is selected. |
| `n_transits_used`, `n_ccd` | Distinct transits and retained CCD measurements. The transit count is blank when transit IDs are unavailable. |
| `selected_start` | The 11 starting values of the selected fit, in the same order and units as the fitted columns above. A list in memory and a JSON array in CSV. |
| `status` | Fit, skip, or failure status. Unavailable fit values are blank. |

Run IDs, code and environment information, settings and aggregate timings are recorded
in the run manifest. With `record_attempts` enabled, `diagnostics/source_diagnostics.csv`
stores per-source elapsed time, bound flags, the selected attempt number and the
solver message. `diagnostics/attempts.parquet` keeps the per-start records and
continues to use the native parameter order and units shown in
`identity.attempt_parameter_order`. The 40-source baseline keeps these
diagnostics enabled. For bulk output, a production configuration can use
`record_attempts: false`.

Validation runs write their audit status and message to a separate CSV. The
single-source CLI can append to a recognized older CSV using its original
columns and units. Use a fresh output directory for the 21-column schema.

[Gaia DR4 epoch astrometry data model](https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_astrometry/ssec_dm_epoch_astrometry.html)
