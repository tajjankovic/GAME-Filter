# Public Gaia DR4 reference example

This example contains the prepared inputs and reference GAME Filter fits for 40 public Gaia DR4 sources. The reference fits use the 21-column output and the [baseline configuration](../../configs/v14_baseline.json) shipped with this example. Use the fits to check that your setup reproduces the same results on the same CCD measurements.

## Sources and files

`sources.csv` lists the exact Gaia source IDs and their groups. The 20 priority sources comprise four cases from Kaczmarek et al. (Izanamisia, Anubysia, Velysia and Acherysia) and 16 sources ranked by CU7 astrometric Einstein-radius signal-to-noise. For the 16 ranked sources we required baseline `G < 19`, a positive Einstein radius of at most 7 mas with a finite positive uncertainty, and a positive CU7 astrometric reduced chi-square of at most 3. We drew the other 20 without replacement from the remaining CU7 sources with complete catalogue astrometry, using Python's random seed `20261218`. [Kaczmarek et al., Appendix A](https://arxiv.org/html/2612.06217v1#A1) · [Gaia CU7 catalogue](https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_variability/ssec_dm_vari_microlensing.html)

| File | Contents |
| --- | --- |
| `input/params.csv` | Gaia catalogue astrometric parameters and the epoch tangent point for each source |
| `input/source_index.csv` | Source IDs, retained-measurement counts and Parquet row-group locations |
| `input/epochs/part-00001.parquet` | The 24,448 retained along-scan CCD measurements with errors, geometry, catalogue prediction and residual |
| `input/dataset_manifest.json` | File checksums, epoch solution, units, timing and CCD selection |
| `reference/results.csv` | 21-column fit table, one row per source |
| `reference/source_diagnostics.csv` | Fit runtime, winning attempt, parameters that reached a limit, and solver message |
| `reference/attempts.parquet` | Planned and completed starts, fitted vectors, scores and optimizer diagnostics |
| `reference/retained_ccds.parquet` | Exact integer source and transit IDs and zero-based CCD slots for comparing input selection |
| `reference/reference_manifest.json` | Code and configuration checksums, software versions, original epoch-file provenance and checksums for this example |

Read `source_id` and `sourceId` as decimal text or 64-bit integers. The epoch solution is `2888461026632663040`. The time scale is TCB with the published barycentric correction applied once. The tangent point comes from the epoch FITS. For six sources it differs from the catalogue position, by up to about 12 mas. The converter kept valid along-scan CCD measurements marked `used_by_agis_al`, with finite model inputs and positive formal uncertainties.

## Run the example

From `DR4/` with the [pilot environment](../../README.md#setup-and-tests), run:

```bash
example=examples/cu7_reference_40
output=$(mktemp -d)
./run.sh "$example/input" "$output/validation" --mode validate \
  --config configs/v14_baseline.json --workers 1 \
  --worker-memory-mib 4096 --max-output-bytes 67108864
./run.sh "$example/input" "$output/fit" --mode fit \
  --config configs/v14_baseline.json --workers 1 \
  --worker-memory-mib 4096 --max-output-bytes 67108864
```

Compare by exact source ID. For a database run, start by matching the retained CCD keys and the per-source CCD and transit counts. Then compare MUWE and the fitted parameters. The `selected_attempt` field in `reference/source_diagnostics.csv` identifies the winning row in `reference/attempts.parquet`. Attempt 0 is the evaluated initial model, and attempt 1 is the first optimization. The saved start sequence is seeded by source ID. The main table reports `drac` and `ddec` in mas east and north of the epoch tangent point. Its `selected_start` uses the main table’s parameter order and units. The per-start Parquet file retains the solver’s internal order and units for debugging. See the [output schema and parameter units](../../README.md#outputs).

With the recorded software versions, all deterministic results matched exactly. Run IDs and wall-clock measurements vary. For a different CPU or JAX version, use these initial checks for small numerical differences:

- Require exact source and retained CCD keys and exact CCD and transit counts.
- Compare MUWE with absolute tolerance `1e-6` and zero relative tolerance.
- For fitted lens parameters, use `abs(actual - reference) <= atol + 1e-5 × abs(reference)`. Use absolute tolerances of `1e-3` day for the difference in `t0` (with zero relative tolerance for that epoch), `1e-4` day for `tE`, `1e-5` mas for `thetaE`, and `1e-5` for `u0`, `piEE` and `piEN`.

These tolerances are comparison targets. The reference was verified on the recorded CPU environment. If a column falls outside tolerance, check the package versions, start vectors and per-attempt MUWE. A changed winning start or convergence flag merits inspection, especially when two attempts have similar MUWE.

## Gaia acknowledgement

This work has made use of data from the European Space Agency (ESA) mission [Gaia](https://www.cosmos.esa.int/gaia), processed by the Gaia Data Processing and Analysis Consortium ([DPAC](https://www.cosmos.esa.int/web/gaia/dpac/consortium)). Funding for the DPAC has been provided by national institutions, in particular the institutions participating in the Gaia Multilateral Agreement. [Gaia DR4 credit instructions](https://gea.esac.esa.int/archive/documentation/GDR4/Miscellaneous/sec_credit_and_citation_instructions/) · [Gaia@AIP credit instructions](https://gaia.aip.de/cms/credit/)
