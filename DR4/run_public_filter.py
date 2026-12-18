"""Run GAME Filter on a versioned public DR4 dataset, with resumable results."""

import argparse
from collections import Counter, deque
from contextlib import ExitStack, redirect_stdout
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import resource
import sqlite3
import subprocess
import sys
import tempfile
import time
import zlib

from pilot_config import load_config
from result_schema import FIT_PARAMETER_COLUMNS, RESULT_COLUMNS, VALIDATION_COLUMNS, csv_result

ROOT = Path(__file__).resolve().parent
MIB = 1024**2
SOURCE_FILE_LIMIT = 4*MIB
SOURCE_DIAGNOSTIC_COLUMNS = ('sourceId', 'selected_attempt', 'elapsed_seconds', 'boundary_flags', 'message')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    scratch = path.with_suffix(path.suffix + '.tmp')
    scratch.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    scratch.replace(path)


def code_state():
    def git(*args):
        return subprocess.check_output(('git', '-C', str(ROOT), *args), text=True, stderr=subprocess.DEVNULL)
    try:
        checkout = Path(git('rev-parse', '--show-toplevel').strip())
        if checkout != ROOT:
            if checkout / 'DR4' != ROOT:
                raise ValueError('Pilot is outside its original Git repository')
            # The public repository tracks the runner under DR4/.
            git('ls-files', '--error-unmatch', '--', 'run_public_filter.py')
        revision = git('rev-parse', 'HEAD').strip()
        paths = git('ls-files', '--cached', '--others', '--exclude-standard', '-z').split('\0')
        dirty = bool(git('status', '--porcelain'))
    except (OSError, ValueError, subprocess.CalledProcessError):
        revision, dirty = None, None
        paths = [str(path.relative_to(ROOT)) for path in ROOT.rglob('*')
                 if path.suffix in ('.py', '.sh', '.json', '.txt') and not
                 {'.git', '.venv', '__pycache__'}.intersection(path.relative_to(ROOT).parts)]
    return dict(commit=revision, dirty=dirty,
                sha256={name: sha(ROOT/name) for name in sorted(set(paths)-{''}) if (ROOT/name).is_file()})


def environment():
    packages = {}
    for package in ('numpy', 'scipy', 'astropy', 'pyarrow', 'jax', 'jaxlib', 'jaxopt', 'jaxtromet'):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    return dict(python=sys.version.split()[0], platform=platform.platform(),
                node=platform.node(), packages=packages)


def rss_bytes(pid):
    try:
        with Path(f'/proc/{pid}/status').open() as stream:
            for line in stream:
                if line.startswith('VmRSS:'):
                    return int(line.split()[1])*1024
    except FileNotFoundError:
        pass
    return 0


def read_rows(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def worker():
    """Execute one source in an isolated process."""
    request = json.load(sys.stdin)
    resource.setrlimit(resource.RLIMIT_FSIZE, (SOURCE_FILE_LIMIT, SOURCE_FILE_LIMIT))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    as_limit = request['memory_bytes']
    resource.setrlimit(resource.RLIMIT_AS, (as_limit, as_limit))
    os.sched_setaffinity(0, {request['cpu']})
    started = time.monotonic()
    diagnostics = None
    fit_seconds = 0.
    with redirect_stdout(sys.stderr):
        from Minimizer_code import minimize_one_example as model
        from astropy.utils import iers
        iers.conf.auto_download = False
        policy = request['policy']
        sid = int(request['sourceId'])
        try:
            data = model.read_observations(request['path'], {sid: request['params']},
                                           request['row_group'], sid)
            if request['mode'] == 'validate':
                difference = model.validate_observations(data)
                result = dict(status='validated', lc_id=data.lc_id, n_ccd=len(data.w),
                              parallax=data.params['parallax'], message=f'maximum AL difference {difference:.8g} mas')
                detail = None
            else:
                settings = model.Settings.from_config(policy)
                result, detail, _ = model.fit_source(data, settings, policy=policy)
                legacy = detail['result']
                fit_seconds = legacy['elapsed_seconds']
                if policy['record_attempts']:
                    diagnostics = {name: legacy[name] for name in SOURCE_DIAGNOSTIC_COLUMNS}
                else:
                    detail = None
        except model.MissingParameters as exc:
            result = dict(status='skipped_missing_parameters', message=str(exc))
            detail = None
        except Exception as exc:
            result = dict(status='error', message=f'{type(exc).__name__}: {exc}')
            detail = None
        devices = [str(device) for device in model.jax.devices()]
    payload = dict(result=result, peak_worker_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                   worker_seconds=time.monotonic()-started, fit_seconds=fit_seconds, devices=devices)
    if diagnostics is not None:
        payload['diagnostics'] = diagnostics
    if detail is not None:
        payload['detail'] = {key: detail[key] for key in ('attempts', 'initial_diagnostics', 'planned_starts',
                                                         'search_envelope', 'stop_reason', 'retry_seed')}
        payload['detail']['initial_chi2'] = detail['result']['chi2_initial']
    print(json.dumps(model.json_safe(payload), allow_nan=False))


def rows_for_attempts(run_id, sid, detail, u0_min):
    from math import isfinite

    def finite_vector(values):
        return [v if isinstance(v, (int, float)) and isfinite(v) else None for v in values]

    initial = detail['initial_diagnostics']
    first = detail['planned_starts'][0]
    by_number = {row['number']: row for row in detail['attempts']}
    for number, start in enumerate([first, *detail['planned_starts']]):
        row = by_number.get(number, {})
        low = finite_vector(detail['search_envelope']['lower'])
        high = finite_vector(detail['search_envelope']['upper'])
        branch = -1 if start[2] < 0 else 1
        if branch < 0:
            high[2] = -u0_min
        else:
            low[2] = u0_min
        yield dict(run_id=run_id, sourceId=sid, attempt=number,
                   status='initial_model' if number == 0 else row.get('status', 'not_run'),
                   stop_reason=detail['stop_reason'], retry_seed=str(detail['retry_seed']),
                   initial_parameters=start, final_parameters=initial['x'] if number == 0 else row.get('final_parameters'),
                   lower_bounds=low, upper_bounds=high, u0_branch=branch,
                   MUWE=initial['MUWE'] if number == 0 else row.get('MUWE'),
                   chi2=detail['initial_chi2'] if number == 0 else row.get('chi2'),
                   raw_gradient_l2=initial['L2_error'] if number == 0 else row.get('L2_error'),
                   projected_gradient_inf=(initial if number == 0 else row).get('projected_gradient_inf'),
                   optimizer_success=row.get('optimizer_success'), solver_status=row.get('solver_status'),
                   iterations=row.get('iterations'), function_evaluations=row.get('function_evaluations'),
                   elapsed_seconds=row.get('elapsed_seconds'), message=row.get('message'))


def export(db, output, policy, mode, budget):
    import pyarrow as pa
    import pyarrow.parquet as pq

    table_path = output/'results.csv'
    scratch = table_path.with_suffix('.csv.tmp')
    attempts = mode == 'fit' and policy['record_attempts']
    diag = output/'diagnostics'
    if attempts:
        diag.mkdir(exist_ok=True)
    attempt_path = diag/'attempts.parquet'
    attempt_tmp = attempt_path.with_suffix('.parquet.tmp')
    source_path = diag/'source_diagnostics.csv'
    source_tmp = source_path.with_suffix('.csv.tmp')
    schema = pa.schema([
        ('run_id', pa.string()), ('sourceId', pa.int64()), ('attempt', pa.int32()), ('status', pa.string()),
        ('stop_reason', pa.string()), ('retry_seed', pa.string()), ('initial_parameters', pa.list_(pa.float64())),
        ('final_parameters', pa.list_(pa.float64())), ('lower_bounds', pa.list_(pa.float64())),
        ('upper_bounds', pa.list_(pa.float64())), ('u0_branch', pa.int8()), ('MUWE', pa.float64()),
        ('chi2', pa.float64()), ('raw_gradient_l2', pa.float64()), ('projected_gradient_inf', pa.float64()),
        ('optimizer_success', pa.bool_()), ('solver_status', pa.int32()), ('iterations', pa.int32()),
        ('function_evaluations', pa.int32()), ('elapsed_seconds', pa.float64()), ('message', pa.string()),
    ])
    counts = Counter()
    peak = 0
    worker_seconds = 0.
    fit_seconds = 0.
    devices = set()
    batched = []
    parquet = pq.ParquetWriter(attempt_tmp, schema, compression='zstd') if attempts else None
    try:
        with scratch.open('w', newline='') as stream, ExitStack() as stack:
            fields = RESULT_COLUMNS if mode == 'fit' else ('run_id', *VALIDATION_COLUMNS)
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
            writer.writeheader()
            source_writer = None
            if attempts:
                source_stream = stack.enter_context(source_tmp.open('w', newline=''))
                source_writer = csv.DictWriter(source_stream, SOURCE_DIAGNOSTIC_COLUMNS, extrasaction='ignore')
                source_writer.writeheader()
            for sid, raw in db.execute('SELECT source_id, payload FROM results ORDER BY source_id'):
                payload = json.loads(zlib.decompress(raw) if isinstance(raw, bytes) else raw)
                result = payload['result']
                writer.writerow(dict(csv_result(result), run_id=output.name, sourceId=sid))
                counts[result['status']] += 1
                peak = max(peak, payload.get('peak_worker_rss_bytes', 0))
                worker_seconds += payload.get('worker_seconds', 0.)
                fit_seconds += payload.get('fit_seconds', 0.)
                devices.update(payload.get('devices', []))
                if source_writer is not None:
                    source_writer.writerow(dict(payload.get('diagnostics', result), sourceId=sid))
                if parquet is not None and payload.get('detail') is not None:
                    batched.extend(rows_for_attempts(output.name, sid, payload['detail'], policy['bounds']['u0_min_abs']))
                    if len(batched) >= 4096:
                        parquet.write_table(pa.Table.from_pylist(batched, schema=schema))
                        batched.clear()
                        stream.flush()
                        source_stream.flush()
                        if scratch.stat().st_size + attempt_tmp.stat().st_size + source_tmp.stat().st_size > budget:
                            raise ValueError('Result export exceeds the output byte limit')
        if parquet is not None:
            if batched:
                parquet.write_table(pa.Table.from_pylist(batched, schema=schema))
            parquet.close()
            parquet = None
        if scratch.stat().st_size + (attempt_tmp.stat().st_size + source_tmp.stat().st_size if attempts else 0) > budget:
            raise ValueError('Result export exceeds the output byte limit')
        scratch.replace(table_path)
        if attempts:
            attempt_tmp.replace(attempt_path)
            source_tmp.replace(source_path)
    finally:
        if parquet is not None:
            parquet.close()
        scratch.unlink(missing_ok=True)
        attempt_tmp.unlink(missing_ok=True)
        source_tmp.unlink(missing_ok=True)
    return dict(counts=dict(counts), peak_worker_rss_bytes=peak, devices=sorted(devices),
                cumulative_worker_seconds=worker_seconds, cumulative_fit_seconds=fit_seconds)


def run(args):
    input_dir, output, config_path = (value.resolve() for value in (args.input, args.output, args.config))
    config_hash = sha(config_path)
    policy = load_config(config_path)
    dataset_path = input_dir/'dataset_manifest.json'
    dataset = json.loads(dataset_path.read_text())
    if dataset['provenance'] != 'public Gaia DR4':
        raise ValueError('Expected public Gaia DR4 inputs')
    index_path, params_path = input_dir/'source_index.csv', input_dir/'params.csv'
    for path, key in [(index_path, 'index_sha256'), (params_path, 'params_sha256')]:
        if sha(path) != dataset[key]:
            raise ValueError(f'Input checksum mismatch: {path}')
    index_rows = read_rows(index_path)
    index = {int(row['sourceId']): row for row in index_rows}
    if not len(index_rows) == len(index) == dataset['n_sources']:
        raise ValueError('Expected one index entry per source')
    fields = ('ra', 'dec', 'pmra', 'pmdec', 'parallax', 'refEpoch', 'ra0', 'dec0')
    params_rows = read_rows(params_path)
    catalogue = {int(row['sourceId']): dict(**{k: float(row[k]) if row[k] else None for k in fields},
                                            lc_id=int(row['lc_id'])) for row in params_rows}
    if len(catalogue) != len(params_rows) or catalogue.keys() != index.keys():
        raise ValueError('Catalogue and source index disagree')
    selected = list(index)
    if args.source_list:
        from prepare_public_epochs import source_list
        selected = source_list(args.source_list)
        if set(selected) - index.keys():
            raise ValueError('Source list includes IDs absent from the prepared dataset')
    source_hash = hashlib.sha256('\n'.join(map(str, selected)).encode()).hexdigest()
    cpus = sorted(os.sched_getaffinity(0))[:args.workers]
    rlimits = dict(workers=args.workers, worker_cpus=cpus, math_threads_per_worker=1,
                   memory_mib_per_worker=args.worker_memory_mib, combined_memory_mib=args.combined_memory_mib,
                   source_seconds=args.source_seconds, niceness=os.getpriority(os.PRIO_PROCESS, 0))
    run_identity = dict(run_id=output.name, input=str(input_dir), config=str(config_path),
                        config_sha256=config_hash, effective_config=policy, setup=rlimits,
                        dataset_manifest_sha256=sha(dataset_path), source_ids_sha256=source_hash,
                        provenance='public Gaia DR4', epoch_solution_id=dataset['epoch_solution_id'],
                        code=code_state(), environment=environment(), mode=args.mode,
                        result_columns=list(RESULT_COLUMNS if args.mode == 'fit' else ('run_id', *VALIDATION_COLUMNS)),
                        selected_start_parameter_order=list(FIT_PARAMETER_COLUMNS),
                        attempt_parameter_order=['ra_deg', 'dec_deg', 'u0', 't0_jyear_tcb', 'tE_year',
                                                 'piEN', 'piEE', 'pmra', 'pmdec', 'parallax_mas', 'thetaE_mas'],
                        output_units=dict(drac='mas east of the epoch tangent point',
                                          ddec='mas north of the epoch tangent point',
                                          parallax='mas', pmrac_source='mas/Julian year', pmdec_source='mas/Julian year',
                                          t0='JD - 2450000 TCB',
                                          tE='days', thetaE='mas', u0='dimensionless', piEN='dimensionless',
                                          piEE='dimensionless', elapsed_seconds='s'))
    output.mkdir(parents=True, exist_ok=True)
    with (output/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest_path = output/'run_manifest.json'
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            if manifest['identity'] != run_identity:
                raise ValueError('Existing run differs in input, config, code or execution settings')
        else:
            if any(path.name != 'run.lock' for path in output.iterdir()):
                raise ValueError('Use a fresh run directory')
            manifest = dict(identity=run_identity, invocations=[])
            write_json(manifest_path, manifest)
        checkpoint = output/'checkpoint.sqlite'
        with sqlite3.connect(checkpoint) as db, tempfile.TemporaryDirectory(prefix='.workers-', dir=output) as temp:
            db.execute('CREATE TABLE IF NOT EXISTS results (source_id INTEGER PRIMARY KEY, payload TEXT NOT NULL)')
            pending = deque(sid for sid in selected if not db.execute(
                'SELECT 1 FROM results WHERE source_id=?', (sid,)).fetchone())
            begin, t0 = utc(), time.monotonic()
            deadline = t0 + args.seconds if args.seconds is not None else float('inf')
            verified_paths = {}
            cpu_slots, active = deque(cpus), {}
            env = dict(os.environ, OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                       OMP_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
                       JAX_PLATFORMS='cpu' if policy['backend'] == 'cpu' else 'cuda')
            reason = 'all_sources_accounted'
            peak_sampled_rss = 0
            progress_path = output/'progress.json'
            next_progress = t0

            def progress(status):
                write_json(progress_path, dict(status=status, updated_utc=utc(), total_sources=len(selected),
                                               accounted_sources=db.execute('SELECT COUNT(*) FROM results').fetchone()[0],
                                               active_workers=len(active) if status == 'running' else 0,
                                               peak_sampled_rss_bytes=peak_sampled_rss))

            try:
                while pending or active:
                    now = time.monotonic()
                    sampled_rss = rss_bytes(os.getpid()) + sum(rss_bytes(proc.pid) for proc, *_ in active.values())
                    peak_sampled_rss = max(peak_sampled_rss, sampled_rss)
                    for sid, (proc, cpu, out, err, expires) in tuple(active.items()):
                        code = proc.poll()
                        if code is None and now < expires:
                            continue
                        if code is None:
                            proc.kill()
                            proc.wait()
                            payload = dict(result=dict(status='source_timeout', message='Hard source wall-time cap'))
                        elif code:
                            with err.open('rb') as log:
                                log.seek(max(0, err.stat().st_size-4096))
                                message = log.read().decode(errors='replace').strip()
                            payload = dict(result=dict(status='worker_error', message=message or str(code)))
                        else:
                            payload = json.loads(out.read_text())
                        payload_bytes = zlib.compress(json.dumps(payload, allow_nan=False).encode(), level=3)
                        db.execute('INSERT INTO results VALUES (?,?)', (sid, payload_bytes))
                        db.commit()
                        out.unlink(missing_ok=True)
                        err.unlink(missing_ok=True)
                        del active[sid]
                        cpu_slots.append(cpu)
                    if now >= next_progress:
                        progress('running')
                        next_progress = now + 5
                    if args.combined_memory_mib is not None and sampled_rss >= args.combined_memory_mib*MIB:
                        reason = 'memory_limit' if pending or active else reason
                        break
                    if now >= deadline:
                        reason = 'wall_time_limit' if pending or active else reason
                        break
                    if checkpoint.stat().st_size + 2*len(active)*SOURCE_FILE_LIMIT > args.max_output_bytes:
                        reason = 'output_limit'
                        break
                    while pending and cpu_slots and time.monotonic() < deadline:
                        if checkpoint.stat().st_size + 2*(len(active)+1)*SOURCE_FILE_LIMIT > args.max_output_bytes:
                            if not active:
                                reason = 'output_limit'
                            break
                        sid = pending.popleft()
                        entry = index[sid]
                        if entry['status'] != 'ready':
                            result = dict(status=entry['status'], lc_id=int(entry['lc_id']), n_ccd=int(entry['n_ccd']))
                            db.execute('INSERT INTO results VALUES (?, ?)', (sid, json.dumps(dict(result=result))))
                            db.commit()
                            continue
                        path = (input_dir/entry['parquet_file']).resolve()
                        if not path.is_relative_to(input_dir):
                            raise ValueError(f'Shard escapes prepared dataset: {path}')
                        if path not in verified_paths:
                            verified_paths[path] = sha(path)
                        if verified_paths[path] != entry['parquet_sha256']:
                            raise ValueError(f'Shard checksum mismatch: {path}')
                        cpu = cpu_slots.popleft()
                        request = dict(cpu=cpu, sourceId=str(sid), mode=args.mode, path=str(path), params=catalogue[sid],
                                       row_group=int(entry['row_group']) if entry.get('row_group') else None,
                                       policy=policy, memory_bytes=args.worker_memory_mib*MIB)
                        out, err = (Path(temp)/f'{cpu}.{suffix}' for suffix in ('json', 'log'))
                        with out.open('wb') as stdout, err.open('wb') as stderr:
                            proc = subprocess.Popen((sys.executable, '-B', str(Path(__file__)), '--worker'),
                                                    stdin=subprocess.PIPE, stdout=stdout, stderr=stderr, env=env)
                        expires = time.monotonic() + args.source_seconds if args.source_seconds else float('inf')
                        active[sid] = (proc, cpu, out, err, expires)
                        try:
                            with proc.stdin:
                                proc.stdin.write(json.dumps(request, allow_nan=False).encode())
                        except BrokenPipeError:
                            pass
                    if reason == 'output_limit' and not active:
                        break
                    if active:
                        time.sleep(min(.05, max(0, deadline-time.monotonic())))
            finally:
                for proc, *_ in active.values():
                    if proc.poll() is None:
                        proc.kill()
                    proc.wait()
            progress(reason)
            summary = export(db, output, policy, args.mode, args.max_output_bytes-checkpoint.stat().st_size)
            manifest['invocations'].append(dict(started_utc=begin, ended_utc=utc(), wall_seconds=time.monotonic()-t0,
                                                 wall_limit_seconds=args.seconds, output_limit_bytes=args.max_output_bytes,
                                                 peak_sampled_rss_bytes=peak_sampled_rss, stop_reason=reason, **summary))
            write_json(manifest_path, manifest)
            print(json.dumps(dict(stop_reason=reason, **summary)))
            return int(reason != 'all_sources_accounted' or any(
                summary['counts'].get(key) for key in ('error', 'worker_error', 'source_timeout')))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--source-list', type=Path)
    parser.add_argument('--mode', choices=('fit', 'validate'), default='fit')
    parser.add_argument('--workers', required=True, type=int)
    parser.add_argument('--worker-memory-mib', required=True, type=int)
    parser.add_argument('--combined-memory-mib', type=int, help='Stop at a sampled combined RSS cap')
    parser.add_argument('--seconds', type=float, help='Optional overall wall-time limit in seconds')
    parser.add_argument('--source-seconds', type=float, help='Optional per-source wall-time limit in seconds')
    parser.add_argument('--max-output-bytes', required=True, type=int)
    args = parser.parse_args()
    from math import isfinite
    if (not 1 <= args.workers <= len(os.sched_getaffinity(0))
            or args.worker_memory_mib <= 0 or args.max_output_bytes <= 0
            or (args.combined_memory_mib is not None and args.combined_memory_mib <= 0)
            or (args.seconds is not None and (not isfinite(args.seconds) or args.seconds <= 0))
            or (args.source_seconds is not None and
                (not isfinite(args.source_seconds) or args.source_seconds <= 0))):
        parser.error('Positive explicit limits and a worker count within assigned CPUs are required')
    return run(args)


if __name__ == '__main__':
    if sys.argv[1:] == ['--worker']:
        worker()
    else:
        sys.exit(main())
