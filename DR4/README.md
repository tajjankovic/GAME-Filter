# GAME Filter for Gaia DR4

This pilot fits point-lens microlensing models to public Gaia DR4 along-scan CCD astrometry. The baseline uses the AGIS along-scan usage flag, formal CCD uncertainties, both Gaia parallax factors and the barycentric time correction.

Anyone working on Gaia is welcome to copy, run and adapt this pilot for Gaia DR4 processing.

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

## Outputs

`results.csv` records one row per source. It includes the selected fit parameters, initial and final MUWE, the selected fit's L2 gradient norm, status, elapsed time (`elapsed_seconds`) and bound flags (`boundary_flags`). A direct call to `fit_source` returns the same source summary in its result dictionary. For in-memory fits, pass one exact integer `transit_ids` value per retained CCD in the `Observation`. The Parquet reader supplies these values from `transitId`. The summary is available even when full restart diagnostics are disabled.

| Column | Meaning |
| --- | --- |
| `n_ccd` | Number of CCD measurements used in the fit. |
| `n_transits_used` | Number of distinct `transitId` values among those CCDs. This field is blank for inputs without complete integer transit IDs. |
| `attempts`, `restarts` | Optimizer calls and calls after the first fit. Attempt 0 is the unoptimized starting model and is excluded from both counts. |
| `iterations` | Solver iteration count for the selected attempt. It is zero when attempt 0 is selected and blank if the selected attempt has no available iteration count. |
| `selected_start` | Starting vector for the selected fit, as a list in memory and a JSON array in CSV. It contains the original starting vector when attempt 0 is selected. |

`selected_start` uses the fitter's parameter order and units, also recorded in `identity.attempt_parameter_order`.

1. `ra_deg`, `dec_deg` in affine-equivalent degrees relative to the tangent-plane basis.
2. `u0` in Einstein-radius units (dimensionless).
3. `t0_jyear_tcb` in TCB Julian years.
4. `tE_year` in Julian years.
5. `piEN`, `piEE` (dimensionless).
6. `pmra`, `pmdec` in mas per Julian year, with `pmra` including the cosine of declination.
7. `parallax_mas`, `thetaE_mas` in mas.

The main fitted `t0` is in TCB JD minus 2450000, and the main fitted `tE` is in days. New single-source CSVs use the current header, and appending to an older single-source CSV preserves its original columns.

For skipped sources or failures with no fit result, the fit summary fields are blank. With restart diagnostics enabled, `diagnostics/attempts.parquet` records the individual starts, fitted vectors and diagnostics in a separate table.

[Gaia DR4 epoch astrometry data model](https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_astrometry/ssec_dm_epoch_astrometry.html)
