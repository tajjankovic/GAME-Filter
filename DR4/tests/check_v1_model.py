"""Optional independent check. Run from DR4 with python -m tests.check_v1_model."""
import argparse
import csv
from pathlib import Path
import numpy as np
from Minimizer_code.minimize_one_example import (
    load_parameters, read_observations, model_arguments, model_prediction)
from cpu_filter.runner import inventory


def check(folder, results):
    idx, _ = inventory(folder)
    parameters = load_parameters(folder/'params.csv')
    errors = []
    seen = set()
    with results.open(newline="") as stream:
        for row in csv.DictReader(stream):
            sid = int(row['sourceId'])
            if sid in seen:
                raise ValueError(f"Duplicate source {sid}")
            seen.add(sid)
            r = idx[sid]
            if r['status'] != 'ready':
                if row['status'] != ('skipped_missing_parameters' if r['status']=='missing_parameters' else r['status']):
                    raise ValueError("Unexpected status for missing astrometry")
                continue
            data = read_observations(folder/r['parquet_file'], parameters, int(r['row_group']), sid)
            t, w, phi, err, bs, photo, external = model_arguments(data)
            # Add the fitted offsets directly in mas to avoid rounding them to degrees.
            photo.update(ra=photo['ra0'], dec=photo['dec0'], catalogue_ra=photo['ra0'],
                         t0=2000.+(float(row['t0'])-1545.)/365.25,
                         tE=float(row['tE'])/365.25,
                         **{k:float(row[k]) for k in ('u0','piEE','piEN','thetaE',
                                                       'pmrac_source','pmdec_source','parallax')})
            pred = np.asarray(model_prediction(t, phi, bs, photo, external))
            angle = np.deg2rad(np.asarray(phi))
            pred = pred+float(row['drac'])*np.sin(angle)+float(row['ddec'])*np.cos(angle)
            value = np.linalg.norm((np.asarray(w)-pred)/np.asarray(err))/np.sqrt(len(w)-11)
            errors.append(abs(value-float(row['MUWE'])))
    if seen != set(idx) or not errors or not np.isfinite(errors).all() or max(errors)>1.e-7:
        raise ValueError(f"Independent JAX check failed, max |MUWE difference| = {max(errors,default=None)}")
    print(f"{len(errors)} independent JAX evaluations, max |MUWE difference| = {max(errors):.3g}")


if __name__ == '__main__':
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('prepared',type=Path)
    args.add_argument('results',type=Path)
    opts=args.parse_args()
    check(opts.prepared,opts.results)
