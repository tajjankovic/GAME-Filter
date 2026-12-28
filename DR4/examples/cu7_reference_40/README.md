# Public Gaia DR4 reference example

This example contains the prepared inputs and reference GAME Filter fits for 40 public Gaia DR4 sources. The reference fits use the 21-column output and the [baseline configuration](../../configs/baseline.json) shipped with this example. Use the fits to check that your setup reproduces the same results on the same CCD measurements.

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
| `reference/attempts.parquet` | 1,280 completed optimizations with trial IDs, starting geometries, fitted parameters, χ², MUWE and optimizer counters |
| `reference/retained_ccds.parquet` | Exact integer source and transit IDs and zero-based CCD slots for comparing input selection |
| `reference/reference_manifest.json` | Input provenance, source selection, v2 configuration, software versions, code and file hashes |

Read `source_id` and `sourceId` as decimal text or 64-bit integers. The epoch solution is `2888461026632663040`. The time scale is TCB with the published barycentric correction applied once. The historical `v14` label in the input manifest identifies the original preparation convention. The tangent point comes from the epoch FITS. For six sources it differs from the catalogue position, by up to about 12 mas. The converter kept valid along-scan CCD measurements marked `used_by_agis_al`, with finite model inputs and positive formal uncertainties.

## Run the example

Follow [the installation instructions](../../README.md#install-and-check). Run from `DR4/` using fresh destinations.

```bash
./run.sh examples/cu7_reference_40/input check-40 --mode validate
./run.sh examples/cu7_reference_40/input fit-40 --config configs/baseline.json --diagnostics
python -m cpu_filter.check_example fit-40
```

The reference uses the native CPU implementation, one worker and the v2 baseline. All 40 sources have 32 completed refinements. The two groups describe source selection. A reference fit establishes what this implementation returned on these CCDs. It makes no claim that the event or the fitted parameters have been confirmed.

## Compare results

1. Check `sourceId`, `transitId` and `ccd_index` against `reference/retained_ccds.parquet`. The checker verifies every bundled file listed in the reference manifest, matches CCD keys to input row groups, and checks the new run's dataset manifest, baseline configuration and output hashes.
2. Compare the source list, counts, fitted parameters and MUWE values by exact integer ID. Check `status` separately. `identical_results` reports byte equality of the main CSV. Timing differences in the diagnostics are expected.
3. With `--diagnostics`, match `(sourceId, search, attempt)`. Search and attempt numbers are zero-based. `trial` is the Sobol row within a search. `selected` identifies the winning refinement. The checker reports changes of the selected trial or winning start. For a strict local comparison also compare both `attempts.parquet` files byte for byte.

The checker exits nonzero for an integrity error, mismatched counts, changed status, changed starts or winners, or a numerical difference above tolerance. MUWE and `MUWE_0` use an absolute tolerance of `1e-6`. The epoch `t0` uses `1e-3` day absolute tolerance. The remaining fitted parameters use `|difference| ≤ atol + 1e-5 × |reference|` with `atol` of `1e-4` day for `tE` and `1e-5` in the reported units otherwise. The program does not use a tolerance on runtime, iteration count or gradient norm.

The pinned native and scalar builds reproduced the files on the test CPU. The NumPy-only backend and newer SciPy can select a different minimum, including when MUWE is nearly identical. Compare per-start scores before interpreting those cases. See [the measured differences](../../BENCHMARKS.md#portable-implementations).

## Gaia acknowledgement

This work has made use of data from the European Space Agency (ESA) mission [Gaia](https://www.cosmos.esa.int/gaia), processed by the Gaia Data Processing and Analysis Consortium ([DPAC](https://www.cosmos.esa.int/web/gaia/dpac/consortium)). Funding for the DPAC has been provided by national institutions, in particular the institutions participating in the Gaia Multilateral Agreement. [Gaia DR4 credit instructions](https://gea.esac.esa.int/archive/documentation/GDR4/Miscellaneous/sec_credit_and_citation_instructions/) · [Gaia@AIP credit instructions](https://gaia.aip.de/cms/credit/)
