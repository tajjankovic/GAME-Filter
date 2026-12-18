#!/usr/bin/env python3
"""Add noise-free catalogue 5p predictions and signed AL residuals to Parquet.

No astrometric fitting, random noise, distance inversion, or error rescaling.
Uses the linear local-plane model documented in GAIA-C3-TN-LU-LL-061,
equations (4)-(6), and Gaia's supplied AL parallax factors.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


TIME_ORIGIN_JD = 2455197.5
J2000_JD = 2451545.0
NS_PER_YEAR = 365.25 * 86400 * 1e9
MODEL_PARAMETERS = ("ra", "dec", "pmra", "pmdec", "parallax", "refEpoch", "ra0", "dec0")
MODEL_REFERENCE = "https://dms.cosmos.esa.int/COSMOS/doc_fetch.php?id=504573"
IMPLEMENTATION_REFERENCE = "https://esa.github.io/gaia-supdate/_modules/gaiasupdate/epoch_astrometry.html"


def load_parameters(path: Path) -> dict[int, dict]:
    parameters = {}
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        missing = {"sourceId", *MODEL_PARAMETERS} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing parameter columns: {sorted(missing)}")
        for row in reader:
            if not row["sourceId"].isdigit():
                raise ValueError("sourceId must be an exact integer, not floating point")
            sid = int(row["sourceId"])
            if sid in parameters:
                raise ValueError(f"Duplicate parameter sourceId {sid}")
            values = {}
            for key in MODEL_PARAMETERS:
                value = float(row[key]) if row[key].strip() else np.nan
                values[key] = value if np.isfinite(value) else None
            parameters[sid] = values
    return parameters


def predict_al(params: dict, time_ns, barycorr_ns, theta_deg, parallax_factor_al):
    """Evaluate linear 5p local-plane AL positions in mas, without fitting.

    pmra is mu_alpha* (already includes cos Dec). Wrapped RA position offsets
    are multiplied by cos(dec0); this is the small-angle local-plane model.
    Add obs_time_bary_corr once to obtain the time argument for proper motion.
    refEpoch is a TCB Julian year, not a calendar decimal year.
    """
    dra_deg = params["ra"] - params["ra0"]
    # Conditional wrap avoids unnecessary cancellation for tiny RA offsets.
    if dra_deg > 180:
        dra_deg -= 360
    elif dra_deg < -180:
        dra_deg += 360
    east_mas = dra_deg * np.cos(np.deg2rad(params["dec0"])) * 3_600_000
    north_mas = (params["dec"] - params["dec0"]) * 3_600_000
    epoch0 = 2000 + (TIME_ORIGIN_JD - J2000_JD) / 365.25
    dt_years = ((epoch0 - params["refEpoch"])
                + np.asarray(time_ns, dtype=float) / NS_PER_YEAR
                + np.asarray(barycorr_ns, dtype=float) / NS_PER_YEAR)
    angle = np.deg2rad(np.asarray(theta_deg, dtype=float))
    return ((east_mas + params["pmra"] * dt_years) * np.sin(angle)
            + (north_mas + params["pmdec"] * dt_years) * np.cos(angle)
            + params["parallax"] * np.asarray(parallax_factor_al, dtype=float))


def add_residuals(path: Path, output_dir: Path, parameters: dict, provenance: dict) -> dict:
    output = output_dir / path.name
    if output.resolve() == path.resolve():
        raise ValueError("Use separate output files to preserve observations")
    if output.exists():
        raise FileExistsError(output)
    table = pq.read_table(path)
    required = {"sourceId", "elapsedNanoSecs", "obs_time_bary_corr", "theta", "varpiFactorAl", "w", "wError"}
    if not required <= set(table.column_names) or table.num_rows == 0:
        raise ValueError(f"{path}: missing observation columns or empty input")
    if {"w_5p", "wDiff"} & set(table.column_names):
        raise ValueError(f"{path}: residual columns already exist")
    if not pa.types.is_integer(table["sourceId"].type):
        raise ValueError("Observation sourceId must have integer storage")
    ids = table["sourceId"].unique().to_pylist()
    if len(ids) != 1 or ids[0] is None or ids[0] not in parameters:
        raise ValueError(f"{path}: missing, mixed, or unmatched sourceId")
    sid = ids[0]
    metadata = dict(table.schema.metadata or {})
    convention = json.loads(metadata.get(b"game_dataset", b"{}"))
    if (convention.get("time_scale") != "TCB"
            or convention.get("time_origin_jd") != TIME_ORIGIN_JD
            or convention.get("angle_unit") != "deg"
            or convention.get("position_unit") != "mas"):
        raise ValueError("Missing or unsupported game_dataset time/angle/position conventions")
    params = parameters[sid]
    missing = [key for key in MODEL_PARAMETERS if params[key] is None]
    prediction = np.full(table.num_rows, np.nan)
    observed = table["w"].to_numpy()
    error = table["wError"].to_numpy()
    if not missing:
        if not (-90 <= params["dec"] <= 90 and -90 <= params["dec0"] <= 90
                and 0 <= params["ra"] < 360 and 0 <= params["ra0"] < 360):
            raise ValueError("Invalid catalogue or reference-point coordinates")
        prediction = predict_al(params, table["elapsedNanoSecs"].to_numpy(),
                                table["obs_time_bary_corr"].to_numpy(),
                                table["theta"].to_numpy(), table["varpiFactorAl"].to_numpy())
    residual = observed - prediction
    good = np.isfinite(prediction) & np.isfinite(residual)
    for name, array in (("w_5p", prediction), ("wDiff", residual)):
        table = table.append_column(name, pa.array(array, mask=~good, type=pa.float64()))
    valid_errors = good & np.isfinite(error) & (error > 0)
    chi2 = float(np.sum((residual[valid_errors] / error[valid_errors]) ** 2))
    dof = int(valid_errors.sum()) - 5
    result = {
        "sourceId": str(sid), "parquet_file": path.name,
        "status": ("missing_parameters" if missing else "ok" if good.all() else "invalid_observations"),
        "missing_parameters": missing, "n_ccd": table.num_rows,
        "n_residuals": int(good.sum()), "n_null_residuals": int((~good).sum()),
        "rms_residual_mas": float(np.sqrt(np.mean(residual[good] ** 2))) if good.any() else None,
        "chi2_formal": chi2 if valid_errors.any() else None,
        "uwe_formal": float(np.sqrt(chi2 / dof)) if dof > 0 else None,
    }
    metadata[b"game_catalogue_residuals"] = json.dumps({
        **provenance, "model": "linear_local_plane_5p", "model_reference": MODEL_REFERENCE,
        "formula": "w_5p=(dalpha_star+pmra*dt)*sin(theta)+(ddelta+pmdec*dt)*cos(theta)+parallax*varpiFactorAl",
        "residual": "wDiff=w-w_5p", "units": "mas",
        "barycentric_correction": "obs_time_bary_corr added once for proper motion; no double application",
        "fitted": False, "noise_added": False, "error_rescaling": False,
        "parameter_key": "sourceId", "diagnostics": result,
    }).encode()
    table = table.replace_schema_metadata(metadata)
    with output.open("xb") as handle:
        try:
            pq.write_table(table, handle, compression="zstd")
        except Exception:
            output.unlink(missing_ok=True)
            raise
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path, help="Dataset with params.csv and gaia_lpc_*.parquet")
    parser.add_argument("--params", type=Path, help="Defaults to input_dir/params.csv")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("Choose an empty output directory; existing inputs and outputs are preserved")
    params_path = args.params or args.input_dir / "params.csv"
    parameters = load_parameters(params_path)
    paths = sorted(args.input_dir.glob("gaia_lpc_*.parquet"))
    if not paths:
        parser.error("No gaia_lpc_*.parquet files found")
    provenance = {"params_file": str(params_path.resolve()),
                  "params_sha256": hashlib.sha256(params_path.read_bytes()).hexdigest(),
                  "input_dir": str(args.input_dir.resolve())}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for path in paths:
        try:
            results.append(add_residuals(path, args.output_dir, parameters, provenance))
        except Exception as exc:
            results.append({"parquet_file": path.name, "status": "error", "error": str(exc)})
    shutil.copy2(params_path, args.output_dir / "params.csv")
    if (args.input_dir / "source_index.csv").exists():
        shutil.copy2(args.input_dir / "source_index.csv", args.output_dir / "source_index.csv")
    manifest_path = args.input_dir / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest.update(residuals={"summary_file": "residual_summary.json", "model": "linear_local_plane_5p",
                               "parameter_origin": "existing params.csv", "refitted": False},
                    pending=["real-data minimizer loader and fixes"])
    (args.output_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    summary = {
        "schema_version": 1, **provenance, "n_sources": len(paths),
        "n_sources_complete": sum(r["status"] == "ok" for r in results),
        "n_errors": sum(r["status"] == "error" for r in results),
        "missing_parameter_source_ids": [r["sourceId"] for r in results if r["status"] == "missing_parameters"],
        "n_invalid_observation_sources": sum(r["status"] == "invalid_observations" for r in results),
        "n_ccd": sum(r.get("n_ccd", 0) for r in results),
        "n_residuals": sum(r.get("n_residuals", 0) for r in results),
        "n_null_residuals": sum(r.get("n_null_residuals", 0) for r in results),
        "files": results,
    }
    (args.output_dir / "residual_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.output_dir / "README.md").write_text(
        "# GAME catalogue residuals\n\n"
        "Observation Parquet files retain the input columns and add w_5p and wDiff, both in mas. "
        "w_5p is the noise-free linear five-parameter prediction from the existing params.csv; "
        "wDiff = w - w_5p. No parameters were fitted or changed. Source values stay in params.csv.\n\n"
        "Proper motion uses TCB Julian years relative to refEpoch, including the supplied "
        "obs_time_bary_corr exactly once. The AL projection uses sin(theta) for RA*, cos(theta) "
        "for Dec, and the provided varpiFactorAl. Small RA/Dec offsets are relative to ra0/dec0. "
        "Negative parallaxes are used directly. No perspective acceleration, colour term, noise, "
        "clipping, jitter, or uncertainty rescaling is added. This is a linear 5p prediction, "
        "not a complete reconstruction of every Gaia processing term.\n\n"
        "Source IDs must be read as integers or strings. Missing catalogue parameters leave "
        "w_5p and wDiff null; residual_summary.json identifies those sources and reports "
        "per-source RMS, formal chi2, and UWE diagnostics (with N-5 normalization). These "
        "diagnostics do not certify that the adopted catalogue model was fitted to these rows.\n\n"
        "The CSV files are copied unchanged. No params_fit.csv is fabricated. The legacy "
        "minimizer still requires its real-data loader and numerical fixes.\n"
    )
    print(json.dumps({key: value for key, value in summary.items() if key != "files"}, indent=2))
    print(f"Output: {args.output_dir}")
    return int(summary["n_errors"] > 0 or summary["n_invalid_observation_sources"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
