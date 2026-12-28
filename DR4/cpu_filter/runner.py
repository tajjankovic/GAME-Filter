"""Run the v2 CPU solver on a prepared DR4 pilot directory."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'BLIS_NUM_THREADS',
            'NUMEXPR_NUM_THREADS', 'ARROW_NUM_THREADS'):
    os.environ[key] = '1'

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import platform
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import scipy
from . import native, config, portable
from conversion.add_catalogue_residuals import predict_al
from .public import CCDS, COLUMNS, exact_id, fit_source, from_ccds


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as src:
        for chunk in iter(lambda: src.read(1048576), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path):
    rows = {}
    with path.open(newline='') as src:
        for r in csv.DictReader(src):
            i = exact_id(r['sourceId'])
            if i in rows:
                raise ValueError(f"Duplicate ID {i}")
            rows[i] = r
    return rows


def inventory(folder):
    meta = json.loads((folder/'dataset_manifest.json').read_text())
    for k, expected in dict(time_scale='TCB', time_origin_jd=2455197.5, time_unit='ns',
                            angle_unit='deg', position_unit='mas', layout='shards',
                            obs_time_tcb_location='Gaia', schema_version=1).items():
        if meta[k] != expected:
            raise ValueError(f"Unsupported {k}")
    files = {**meta['parquet_sha256'], 'params.csv': meta['params_sha256'],
             'source_index.csv': meta['index_sha256']}
    for name, digest in files.items():
        path = (folder/name).resolve()
        if folder.resolve() not in path.parents or sha(path) != digest:
            raise ValueError(f"Input checksum or path mismatch for {name}")
    idx, params = read_csv(folder/'source_index.csv'), read_csv(folder/'params.csv')
    if idx.keys() != params.keys() or len(idx) != meta['n_sources']:
        raise ValueError("Source lists disagree")
    locations = set()
    for i, row in idx.items():
        n = int(row['n_ccd'])
        complete = params[i]['astrometry_complete']
        if complete not in ('True', 'False') or n < 0:
            raise ValueError(f"Invalid source metadata for {i}")
        expected = ('no_usable_ccd' if n == 0 else
                    'missing_parameters' if complete == 'False' else
                    'insufficient_ccd' if n <= 11 else 'ready')
        if row['status'] != expected:
            raise ValueError(f"Inconsistent input index for source {i}")
        if n == 0:
            if row['parquet_file'] or row['row_group'] or row['parquet_sha256']:
                raise ValueError(f"Unexpected data for empty source {i}")
            continue
        key = row['parquet_file'], int(row['row_group'])
        if (key in locations or key[1] < 0 or key[0] not in meta['parquet_sha256']
                or files[key[0]] != row['parquet_sha256']):
            raise ValueError(f"Invalid or duplicate row group for {i}")
        locations.add(key)
    if not idx:
        raise ValueError("Empty index")
    return idx, params


@lru_cache(maxsize=3)
def shard(path):
    return pq.ParquetFile(path)


def load_table(folder, row, validate=False):
    t = shard(folder/row['parquet_file']).read_row_group(int(row['row_group']),
                                                        columns=list(CCDS) + (["w_5p","wDiff"] if validate else []), use_threads=False)
    if len(t) != int(row['n_ccd']):
        raise ValueError("Inconsistent CCD count")
    return t



def initialize(folder, idx, params, memory, diagnostics, mode, cfg, backend):
    global state
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    state = folder, idx, params, memory, diagnostics, mode, cfg, backend


def worker(i):
    folder, idx, params, memory, diagnostics, mode, cfg, backend = state
    r = idx[i]
    if r['status'] != 'ready':
        status = r['status']
        if status == 'missing_parameters':
            status = 'skipped_missing_parameters'
        return dict(sourceId=i, status=status), [], dict(
            sourceId=i, message=r['status'].replace('_',' '), elapsed_seconds=0.)
    table = load_table(folder, r, mode == 'validate') if memory is None else memory[i]
    epoch = params[i]['refEpoch']
    if mode == 'validate':
        fit = from_ccds(i, epoch, table, cfg=cfg, backend=backend)
        p = {k:float(params[i][k]) for k in ('ra','dec','ra0','dec0','pmra','pmdec','refEpoch','parallax')}
        pred = predict_al(p, *(table[k].to_numpy() for k in
            ('elapsedNanoSecs','obs_time_bary_corr','theta','varpiFactorAl')))
        for col, expected in [('w_5p', pred), ('wDiff', table['w'].to_numpy()-pred)]:
            if not np.allclose(table[col].to_numpy(),expected,rtol=0.,atol=1.e-8):
                raise ValueError(f"{i}: catalogue prediction mismatch in {col}")
        return dict(sourceId=i, status="validated", n_ccd=fit.n), [], {}
    summary = {}
    result = fit_source(i, epoch, table, diagnostics=diagnostics, cfg=cfg,
                        backend=backend, summary=summary)
    row, records = result if diagnostics else (result, [])
    return row, records, summary


def run(folder, dest, workers, chunksize=1, diagnostics=False, preload=False,
        mode='fit', config_path=config.BASELINE, backend="auto", max_output_bytes=None):
    if workers < 1 or chunksize < 1:
        raise ValueError("Workers and chunksize must be positive")
    if mode == "validate" and diagnostics:
        raise ValueError("Per-start diagnostics apply only to fits")
    start = perf_counter()
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    cfg = config.load_config(config_path)
    requested = backend
    backend = native.resolve(backend)
    idx, params = inventory(folder)
    dest.mkdir(parents=True, exist_ok=False)
    memory = None
    if preload:
        memory = {i: load_table(folder, r, mode == 'validate')
                  for i, r in idx.items() if r['status']=='ready'}
        shard.cache_clear()
    prepared = perf_counter()
    counts = Counter()
    args = folder, idx, params, memory, diagnostics, mode, cfg, backend
    buf = []
    output = None
    fit_seconds = 0.
    columns = COLUMNS if mode == 'fit' else ('sourceId','status','n_ccd')

    def check_bytes():
        if max_output_bytes is not None and sum(p.stat().st_size for p in dest.iterdir()) > max_output_bytes:
            raise RuntimeError("Output exceeds the requested byte budget")

    with ExitStack() as stack:
        f = stack.enter_context((dest/'results.csv').open('x', newline=''))
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        if diagnostics:
            file = stack.enter_context((dest/'source_diagnostics.csv').open('x', newline=''))
            details = csv.DictWriter(file, fieldnames=('sourceId','selected_attempt','elapsed_seconds',
                                                        'boundary_flags','message'))
            details.writeheader()
        if workers == 1:
            initialize(*args)
            results = map(worker, idx)
        else:
            ctx = mp.get_context('fork' if platform.system() == 'Linux' else 'spawn')
            pool = stack.enter_context(ctx.Pool(workers, initialize, args))
            results = pool.imap(worker, idx, chunksize)
        for n, (row, attempts, summary) in enumerate(results, 1):
            if 'selected_start' in row:
                row['selected_start'] = json.dumps(row['selected_start'], allow_nan=False)
            counts[row['status']] += 1
            writer.writerow(row)
            fit_seconds += summary.get("elapsed_seconds", 0.)
            if diagnostics:
                details.writerow(summary)
            buf.extend(attempts)
            if buf and (len(buf) >= 4096 or n == len(idx)):
                table = pa.Table.from_pylist(buf)
                if output is None:
                    output = stack.enter_context(pq.ParquetWriter(dest/'attempts.parquet', table.schema))
                output.write_table(table)
                buf.clear()
            if max_output_bytes and n % 128 == 0:
                check_bytes()
    shard.cache_clear()
    finish = perf_counter()
    check_bytes()
    code = Path(__file__).parent
    sources = [*code.glob('*.py'), *code.glob('*.cpp'), code/'Makefile',
               code.parent/'result_schema.py', code.parent/'conversion/add_catalogue_residuals.py']
    if backend=='native':
        sources.append(code/'libgame_cpu.so')
    elif portable.kernel() is not None:
        sources.append(code/'libgame_profile.so')
    info = dict(completed_utc=datetime.now(timezone.utc).isoformat(), mode=mode,
                dataset_manifest_sha256=sha(folder/'dataset_manifest.json'),
                versions=dict(python=platform.python_version(), numpy=np.__version__,
                              scipy=scipy.__version__, pyarrow=pa.__version__),
                architecture=platform.machine(), platform=platform.system(),
                requested_backend=requested, backend=backend,
                config_sha256=sha(config_path), config=cfg,
                code_sha256={str(p.relative_to(code.parent)): sha(p) for p in sorted(sources)},
                workers=workers, chunksize=chunksize, preload=preload, diagnostics=diagnostics,
                status_counts=counts, setup_s=prepared-start, fit_and_write_s=finish-prepared,
                cumulative_fit_seconds=fit_seconds, wall_s=finish-start,
                outputs={p.name: sha(p) for p in dest.iterdir()})
    payload = (json.dumps(info, indent=2, allow_nan=False)+'\n').encode()
    if max_output_bytes is not None and sum(p.stat().st_size for p in dest.iterdir())+len(payload)>max_output_bytes:
        raise RuntimeError("Output exceeds the requested byte budget")
    tmp = dest/'manifest.tmp'
    tmp.write_bytes(payload)
    tmp.replace(dest/'run_manifest.json')
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prepared', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--config', type=Path, default=config.BASELINE)
    parser.add_argument('--backend', choices=['auto','native','portable'],default='auto')
    parser.add_argument('--mode', choices=['validate','fit'],default='fit')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--chunksize', type=int, default=1)
    parser.add_argument('--max-output-bytes', type=int)
    parser.add_argument('--diagnostics', action='store_true')
    parser.add_argument('--preload', action='store_true', help="Small samples only. Hold all CCDs in RAM.")
    a = parser.parse_args()
    info = run(a.prepared, a.output, a.workers, a.chunksize, a.diagnostics, a.preload,
               a.mode, a.config, a.backend, a.max_output_bytes)
    print(json.dumps({k:info[k] for k in ("backend","status_counts","wall_s","cumulative_fit_seconds")}))

