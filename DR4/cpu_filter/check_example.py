"""Verify the bundled reference and compare a v2 run by exact source ID."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

from result_schema import FIT_PARAMETER_COLUMNS, RESULT_COLUMNS
from .runner import inventory, sha, shard

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT/'examples/cu7_reference_40'


def table(path):
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames) != RESULT_COLUMNS:
            raise ValueError(f"Unexpected columns in {path.name}")
        rows = list(reader)
    out = {r['sourceId']:r for r in rows}
    if len(out) != len(rows):
        raise ValueError("Duplicate source ID")
    return out


def verify_files():
    ref = EXAMPLE/'reference'
    manifest = json.loads((ref/'reference_manifest.json').read_text())
    for name, digest in manifest['files_sha256'].items():
        if sha(EXAMPLE/name) != digest:
            raise ValueError(f"Reference file mismatch: {name}")
    idx, _ = inventory(EXAMPLE/'input')
    ccds = []
    for i, r in idx.items():
        t = shard(EXAMPLE/'input'/r['parquet_file']).read_row_group(
            int(r['row_group']), columns=['sourceId','transitId','ccd_index'],use_threads=False)
        if t.num_rows != int(r['n_ccd']) or set(t['sourceId'].to_pylist()) != {i}:
            raise ValueError(f"CCD index mismatch for {i}")
        ccds.extend(zip(*(col.to_pylist() for col in t.columns)))
    keys = pq.read_table(ref/'retained_ccds.parquet')
    original = list(zip(*(col.to_pylist() for col in keys.columns)))
    if sorted(ccds) != sorted(original) or len(set(ccds)) != len(ccds):
        raise ValueError("Retained CCD keys differ")
    return ref


def compare(run):
    ref = verify_files()
    expected, actual = table(ref/'results.csv'), table(run/'results.csv')
    if actual.keys() != expected.keys():
        raise ValueError("Source lists differ")
    manifest = json.loads((run/'run_manifest.json').read_text())
    for name, digest in manifest['outputs'].items():
        if sha(run/name) != digest:
            raise ValueError(f"Output checksum mismatch: {name}")
    if (manifest['dataset_manifest_sha256'] != sha(EXAMPLE/'input/dataset_manifest.json')
            or manifest['config_sha256'] != sha(ROOT/'configs/baseline.json')):
        raise ValueError("Use the example input and original v2 baseline")
    mismatches = {}
    changed_status = []
    for i, a in expected.items():
        b = actual[i]
        for k in ('n_transits_used','n_ccd','restarts'):
            if a[k] != b[k]:
                raise ValueError(f"{i}: different {k}")
        if a['status'] != b['status']:
            changed_status.append(i)
        for k in (*FIT_PARAMETER_COLUMNS, 'MUWE', 'MUWE_0'):
            atol = {'t0':1e-3,'tE':1e-4,'MUWE':1e-6,'MUWE_0':1e-6}.get(k,1e-5)
            rtol = 0. if k in ('t0','MUWE','MUWE_0') else 1e-5
            if not np.isclose(float(b[k]), float(a[k]), atol=atol, rtol=rtol):
                mismatches.setdefault(i,[]).append(k)
    report = dict(sources=len(actual), status_changes=changed_status, outside_tolerance=mismatches,
                  identical_results=sha(run/'results.csv') == sha(ref/'results.csv'))
    attempts = run/'attempts.parquet'
    if attempts.is_file():
        def index(p):
            t = pq.read_table(p,columns=['sourceId','search','attempt','trial','selected'])
            return sorted(zip(*(c.to_pylist() for c in t.columns)))
        a,b = index(ref/'attempts.parquet'), index(attempts)
        if [r[:3] for r in a] != [r[:3] for r in b]:
            raise ValueError("Different optimization records")
        report.update(changed_starts=sum(x[3]!=y[3] for x,y in zip(a,b)),
                      changed_winners=sum(x[-1] and not y[-1] for x,y in zip(a,b)))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    report = compare(parser.parse_args().run)
    print(json.dumps(report,indent=2))
    if any(report.get(k) for k in ('outside_tolerance','status_changes','changed_starts','changed_winners')):
        raise SystemExit(1)
