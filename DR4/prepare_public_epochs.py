"""Convert a frozen public DR4 inventory to GAME Filter inputs."""
import argparse
from collections import Counter
import csv
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sqlite3
from datetime import datetime, timezone
from tempfile import TemporaryDirectory

from astropy.io import fits
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from conversion.add_catalogue_residuals import predict_al, MODEL_PARAMETERS
from conversion.zipstream08 import read_member

EPOCH_SOLUTION = '2888461026632663040'
MEMBER_LIMIT = 64 * 1024**2
FORMAT = {
    'provenance': 'public Gaia DR4', 'frame': 'ICRS local tangent plane',
    'time_scale': 'TCB', 'time_origin_jd': 2455197.5,
    'angle_unit': 'deg', 'position_unit': 'mas',
    'obs_time_tcb_location': 'Gaia', 'time_unit': 'ns',
    'barycentric_correction': 'stored separately; add once in the v14 model time',
}
UNITS = {'obs_time_tcb': 'ns', 'obs_time_bary_corr': 'ns',
         'scan_pos_angle': 'deg', 'centroid_pos_al': 'mas', 'centroid_pos_error_al': 'mas'}
SOURCE_COLUMNS = {'ra': 'ra', 'dec': 'dec', 'pmra': 'pmra', 'pmdec': 'pmdec',
                  'parallax': 'parallax', 'refEpoch': 'ref_epoch',
                  'GMag': 'phot_g_mean_mag', 'ruwe': 'ruwe',
                  'visibility_periods_used': 'visibility_periods_used',
                  'non_single_star': 'non_single_star', 'catalogue_solution_id': 'solution_id'}


def json_file(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def write_rows(path, rows):
    with path.open('x', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_catalogue_rows(path, ids):
    if path.suffix.lower() == '.csv':
        return read_catalogue_csv(path, ids)
    with fits.open(path, memmap=True) as hdus:
        table = hdus[1].data
        if table['source_id'].dtype.kind not in 'iu':
            raise ValueError('The catalogue must store exact integer source IDs')
        indices = np.flatnonzero(np.isin(table['source_id'], np.asarray(ids, dtype=np.int64)))
        matched = table['source_id'][indices]
        if len(indices) != len(ids) or set(map(int, matched)) != set(ids):
            raise ValueError('Public catalogue must contain exactly one row per requested source')
        return {
            int(table['source_id'][index]): {
                name: table[column][index].item() for name, column in SOURCE_COLUMNS.items()
            }
            for index in indices
        }


def read_catalogue_csv(path, ids):
    required = ('ra', 'dec', 'pmra', 'pmdec', 'parallax', 'refEpoch')
    matches, requested = {}, set(ids)
    with path.open(newline='') as stream:
        reader = csv.DictReader(stream)
        if not {'source_id', *[SOURCE_COLUMNS[key] for key in required]} <= set(reader.fieldnames or ()):
            raise ValueError('Catalogue CSV lacks required Gaia columns')
        for row in reader:
            sid = exact_id(row['source_id'])
            if sid not in requested:
                continue
            if sid in matches:
                raise ValueError(f'Duplicate catalogue source ID {sid}')
            record = {key: float(row[SOURCE_COLUMNS[key]] or 'nan') for key in required}
            record.update({key: row.get(column) or None for key, column in SOURCE_COLUMNS.items()
                           if key not in required})
            matches[sid] = record
    if matches.keys() != requested:
        raise ValueError('Catalogue CSV must contain one row per requested source')
    return matches


def ccd_array(hdu, field, kind):
    values = hdu.data[field]
    if not len(values):
        return np.empty((0, 10), dtype=np.float64 if kind == 'f' else np.int64)
    if any(len(row) != 10 or np.asarray(row).dtype.kind not in kind for row in values):
        raise ValueError(f'Unexpected shape or type for {field}')
    array = np.stack(values)
    return array.astype(array.dtype.newbyteorder('='), copy=False)


def logical_ccd(hdu, field):
    flags = ccd_array(hdu, field, 'biu')
    if flags.dtype.kind == 'b':
        return flags, np.zeros(flags.shape, dtype=bool)
    # Astropy 6 exposes the raw FITS logical bytes for variable-length arrays.
    # F is a nonzero byte, so conversion via astype(bool) would accept it.
    if not np.isin(flags, (0, ord('T'), ord('F'))).all():
        raise ValueError(f'Unexpected FITS logical encoding in {field}')
    return flags == ord('T'), flags == 0


def prepare_member(payload, sid, lc_id, catalogue, provenance):
    with fits.open(BytesIO(payload), memmap=False) as hdus:
        hdu, = [hdu for hdu in hdus if isinstance(hdu, fits.BinTableHDU)]
        header = hdu.header
        if (str(header['SOURCEID']) != str(sid) or header['COLLECT'] != 'Gaia DR4'
                or str(header['SOLUTION']) != EPOCH_SOLUTION
                or header['TIMESYS'] != 'TCB' or header['TIMEREF'] != 'BARYCENTER'
                or header['JDREF'] != FORMAT['time_origin_jd']):
            raise ValueError('Unexpected public epoch source, release, solution or time system')
        if any(hdu.columns[field].unit != unit for field, unit in UNITS.items()):
            raise ValueError('Unexpected public epoch units')
        raw = hdu.data
        if raw['transit_id'].dtype.kind not in 'iu':
            raise ValueError('Expected exact integer transit IDs')
        transits = np.asarray(raw['transit_id'], dtype=np.int64)
        if len(np.unique(transits)) != len(transits) or np.any(transits <= 0):
            raise ValueError('Invalid or duplicate transit IDs')
        time = ccd_array(hdu, 'obs_time_tcb', 'iu')
        used, used_missing = logical_ccd(hdu, 'used_by_agis_al')
        errors = ccd_array(hdu, 'centroid_pos_error_al', 'f')
        observed = ccd_array(hdu, 'centroid_pos_al', 'f')
        angles = ccd_array(hdu, 'scan_pos_angle', 'f')
        transit_fields = {'obs_time_bary_corr': 'obs_time_bary_corr',
                          'varpiFactorAl': 'parallax_factor_al',
                          'varpiFactorAc': 'parallax_factor_ac'}
        expanded = {name: np.broadcast_to(np.asarray(raw[field], dtype=np.float64)[:, None], time.shape)
                    for name, field in transit_fields.items()}
        finite = (time > 0) & np.isfinite(observed) & np.isfinite(errors) & np.isfinite(angles)
        for field in expanded.values():
            finite &= np.isfinite(field)
        keep = used & finite & (errors > 0)
        transit_index, ccd_index = np.nonzero(keep)
        counts = dict(n_transits=len(transits), n_ccd_total=keep.size, n_ccd=len(ccd_index),
                      n_rejected_agis=np.count_nonzero(~used & ~used_missing),
                      n_rejected_missing_agis_flag=np.count_nonzero(used_missing),
                      n_rejected_missing_or_nonfinite=np.count_nonzero(used & ~finite),
                      n_rejected_nonpositive_error=np.count_nonzero(used & finite & (errors <= 0)))
        params = dict(sourceId=sid, lc_id=lc_id, **catalogue, UWE=None,
                      ra0=float(header['RA0']), dec0=float(header['DEC0']),
                      agis_source_excess_noise=float(raw['agis_source_excess_noise'][0]) if len(raw) else None,
                      epoch_solution_id=EPOCH_SOLUTION)
        missing = [name for name in MODEL_PARAMETERS if not np.isfinite(params[name])]
        params.update(astrometry_complete=not missing, missing_astrometry_columns=';'.join(missing),
                      parameter_origin='public DR4 gaia_source and epoch-astrometry FITS reference point')
        if not len(ccd_index):
            return params, counts, None, 'no_usable_ccd'
        values = {name: array[keep] for name, array in expanded.items()}
        used_ac, used_ac_missing = logical_ccd(hdu, 'used_by_agis_ac')
        values.update(sourceId=np.full(len(ccd_index), sid, dtype=np.int64),
                      transitId=transits[transit_index], ccd_index=ccd_index.astype(np.int8),
                      elapsedNanoSecs=time[keep], theta=angles[keep], w=observed[keep],
                      wError=errors[keep], used_by_agis_al=used[keep],
                      used_by_agis_ac=pa.array(used_ac[keep], mask=used_ac_missing[keep]),
                      ccdProcFlags=ccd_array(hdu, 'ccd_proc_flags', 'iu')[keep],
                      gate=ccd_array(hdu, 'gates', 'iu')[keep])
        for name, field in {'transitProcFlags': 'transit_proc_flags',
                            'transit_acq_flags': 'transit_acq_flags', 'gclass': 'g_class',
                            'multipeak': 'multipeak', 'blended': 'blended',
                            'GMag': 'g_mag'}.items():
            array = np.asarray(raw[field])[transit_index]
            values[name] = array.astype(array.dtype.newbyteorder('='), copy=False)
        status = 'missing_parameters' if missing else 'insufficient_ccd' if len(ccd_index) <= 11 else 'ready'
        if missing:
            values.update(w_5p=pa.nulls(len(ccd_index), pa.float64()),
                          wDiff=pa.nulls(len(ccd_index), pa.float64()))
        else:
            baseline = predict_al(params, values['elapsedNanoSecs'], values['obs_time_bary_corr'],
                                  values['theta'], values['varpiFactorAl'])
            if not np.all(np.isfinite(baseline)):
                raise ValueError('Nonfinite catalogue prediction')
            values.update(w_5p=baseline, wDiff=values['w']-baseline)
        table = pa.table(values).replace_schema_metadata({
            b'game_dataset': json.dumps({**FORMAT, **provenance, 'lc_id': lc_id,
                                         'sourceId': str(sid), 'epoch_solution_id': EPOCH_SOLUTION}).encode()
        })
    return params, counts, table, status


def exact_id(value):
    if type(value) not in (str, int) or not str(value).isascii() or not str(value).isdigit():
        raise ValueError(f'Expected an exact integer source ID, received {value!r}')
    sid = int(value)
    if not 0 < sid <= np.iinfo(np.int64).max:
        raise ValueError(f'Source ID out of range: {sid}')
    return sid


def source_list(path):
    ids = [exact_id(line.strip()) for line in path.read_text().splitlines() if line.strip()]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('Source list must be nonempty and contain unique exact decimal IDs')
    return ids


def freeze_download(input_dir, ids):
    """Snapshot only explicitly requested rows from the downloader's validated queue."""
    config = json_file(input_dir/'configuration.json')
    master = json_file(input_dir/'selection/master.json')
    if config['release'] != 'public Gaia DR4':
        raise ValueError('Expected public Gaia DR4')
    sources = []
    with sqlite3.connect((input_dir/'queue.sqlite').as_uri()+'?mode=ro', uri=True) as db:
        db.execute('BEGIN')
        for sid in ids:
            row = db.execute("SELECT product FROM sources WHERE source_id=? AND state='validated'", (sid,)).fetchone()
            if row is None:
                raise ValueError(f'Source {sid} has no validated epoch product')
            member = json.loads(row[0])
            if exact_id(member['source_id']) != sid:
                raise ValueError('Epoch member and queue ID disagree')
            member['bundle'] = str((input_dir/member['bundle']).resolve())
            sources.append({'source_id': str(sid), 'member': member})
    catalogue = input_dir/'selection'/master['catalogue_file']
    return {
        'schema_version': 1, 'release': 'public Gaia DR4', 'epoch_solution_id': EPOCH_SOLUTION,
        'query': master.get('query', config.get('query')),
        'selection': master.get('selection', config.get('selection')),
        'epoch_endpoint': 'https://gea.esac.esa.int/data-server/data',
        'catalogue': {'path': str(catalogue.resolve()), 'sha256': master['sha256'],
                      'retrieved_utc': master.get('retrieved_utc'), 'solution_ids': master.get('solution_ids')},
        'sources': sources,
    }


def read_payload(input_dir, source):
    if 'member' in source:
        member = source['member']
        if exact_id(member['source_id']) != exact_id(source['source_id']):
            raise ValueError('Indexed epoch member/source mismatch')
        return read_member(input_dir/member['bundle'], member, limit=MEMBER_LIMIT), member['sha256']
    path = input_dir/source['path']
    with path.open('rb') as stream:
        payload = stream.read(MEMBER_LIMIT + 1)
    digest = hashlib.sha256(payload).hexdigest()
    if len(payload) > MEMBER_LIMIT or digest != source['sha256']:
        raise ValueError(f'Invalid FITS size or checksum for {path}')
    return payload, digest


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def prepare(input_dir, output, inventory, *, layout, max_sources_per_shard, max_rows_per_shard,
            max_bytes_per_shard, max_output_bytes):
    if output.exists():
        raise FileExistsError(output)
    if (inventory['schema_version'] != 1 or inventory['release'] != 'public Gaia DR4'
            or str(inventory['epoch_solution_id']) != EPOCH_SOLUTION):
        raise ValueError('Expected the supported public DR4 epoch solution')
    sources = inventory['sources']
    ids = [exact_id(source['source_id']) for source in sources]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError('Provide a nonempty inventory with unique source IDs')
    catalogue = input_dir/inventory['catalogue']['path']
    if sha(catalogue) != inventory['catalogue']['sha256']:
        raise ValueError('Catalogue checksum mismatch')
    matched = read_catalogue_rows(catalogue, ids)
    sources = sorted(sources, key=lambda source: exact_id(source['source_id']))
    metadata = {**FORMAT, 'epoch_solution_id': EPOCH_SOLUTION}
    common_schema_metadata = {b'game_dataset': json.dumps(metadata).encode()}
    parameters, index = [], []
    counts, statuses = Counter(), Counter()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.prepare-', dir=output.parent) as temp:
        staging = Path(temp)/'dataset'
        staging.mkdir()
        (staging/'epochs').mkdir()
        shard_name = None
        writer = None
        shard_groups = shard_rows = shard_bytes = used_bytes = shard_number = 0
        shard_hashes = {}

        def finish_shard():
            nonlocal writer, used_bytes
            if writer is not None:
                writer.close()
                writer = None
                path = staging/shard_name
                used_bytes += path.stat().st_size
                shard_hashes[shard_name] = sha(path)
                if used_bytes > max_output_bytes:
                    raise ValueError('Prepared dataset exceeds the output byte limit')

        try:
            for lc_id, source in enumerate(sources, 1):
                sid = exact_id(source['source_id'])
                payload, digest = read_payload(input_dir, source)
                params, audit, table, status = prepare_member(payload, sid, lc_id, matched[sid], {})
                params = {name: None if isinstance(value, float) and not np.isfinite(value) else value
                          for name, value in params.items()}
                filename, row_group = '', ''
                if table is not None:
                    if layout == 'legacy':
                        filename = f'gaia_lpc_{lc_id:04d}.parquet'
                        pq.write_table(table, staging/filename, compression='zstd')
                        used_bytes += (staging/filename).stat().st_size
                        shard_hashes[filename] = sha(staging/filename)
                    else:
                        if table.num_rows > max_rows_per_shard or table.nbytes > max_bytes_per_shard:
                            raise ValueError(f'Source {sid} exceeds a shard bound')
                        if (writer is None or shard_groups >= max_sources_per_shard
                                or shard_rows + table.num_rows > max_rows_per_shard
                                or shard_bytes + table.nbytes > max_bytes_per_shard):
                            finish_shard()
                            shard_number += 1
                            shard_name = f'epochs/part-{shard_number:05d}.parquet'
                            table = table.replace_schema_metadata(common_schema_metadata)
                            writer = pq.ParquetWriter(staging/shard_name, table.schema, compression='zstd')
                            shard_groups = shard_rows = shard_bytes = 0
                        writer.write_table(table.replace_schema_metadata(common_schema_metadata),
                                           row_group_size=table.num_rows)
                        filename, row_group = shard_name, shard_groups
                        shard_groups += 1
                        shard_rows += table.num_rows
                        shard_bytes += table.nbytes
                parameters.append(params)
                statuses[status] += 1
                counts.update(audit)
                index.append(dict(sourceId=sid, lc_id=lc_id, status=status, parquet_file=filename,
                                  row_group=row_group, member_sha256=digest, **audit))
                if used_bytes > max_output_bytes or (writer is not None
                        and used_bytes+(staging/shard_name).stat().st_size > max_output_bytes):
                    raise ValueError('Prepared dataset exceeds the output byte limit')
                if lc_id % 1000 == 0:
                    print(f'Prepared {lc_id}/{len(sources)} sources', flush=True)
        except BaseException:
            if writer is not None:
                writer.close()
            raise
        finish_shard()
        if sum(counts[k] for k in counts if k.startswith('n_rejected_')) + counts['n_ccd'] != counts['n_ccd_total']:
            raise ValueError('CCD accounting mismatch')
        for row in index:
            row['parquet_sha256'] = shard_hashes.get(row['parquet_file'], '')
        write_rows(staging/'params.csv', parameters)
        write_rows(staging/'source_index.csv', index)
        write_json(staging/'raw_inventory.json', {'inventory_directory': str(input_dir), **inventory})
        manifest = dict(**metadata, schema_version=1, layout=layout,
                        created_utc=datetime.now(timezone.utc).isoformat(),
                        dataset_id=output.name, n_sources=len(sources), counts=dict(counts),
                        source_statuses=dict(statuses), parquet_bytes=used_bytes, parquet_sha256=shard_hashes,
                        units={'elapsedNanoSecs': 'ns', 'obs_time_bary_corr': 'ns', 'theta': 'deg',
                               'w': 'mas', 'wError': 'mas', 'w_5p': 'mas', 'wDiff': 'mas',
                               'refEpoch': 'TCB Julian year', 'pmra': 'mas/Julian year', 'pmdec': 'mas/Julian year'},
                        observed_mask='used_by_agis_al and valid time, finite model inputs and positive formal AL error',
                        limits={'output_bytes': max_output_bytes, 'sources_per_shard': max_sources_per_shard,
                                'rows_per_shard': max_rows_per_shard, 'bytes_before_compression_per_shard': max_bytes_per_shard},
                        params_sha256=sha(staging/'params.csv'), index_sha256=sha(staging/'source_index.csv'),
                        raw_inventory_sha256=sha(staging/'raw_inventory.json'),
                        catalogue_sha256=inventory['catalogue']['sha256'],
                        converter_sha256=sha(Path(__file__)),
                        baseline_sha256=sha(Path(__file__).parent/'conversion/add_catalogue_residuals.py'),
                        archive_reader_sha256=sha(Path(__file__).parent/'conversion/zipstream08.py'))
        write_json(staging/'dataset_manifest.json', manifest)
        if sum(path.stat().st_size for path in staging.rglob('*') if path.is_file()) > max_output_bytes:
            raise ValueError('Prepared dataset exceeds the output byte limit')
        staging.rename(output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input_dir', type=Path)
    parser.add_argument('output_dir', type=Path)
    parser.add_argument('--source-list', type=Path,
                        help='Snapshot these exact IDs from a saved download queue instead of reading raw_inventory.json')
    parser.add_argument('--layout', choices=('legacy', 'shards'), default='shards')
    parser.add_argument('--max-sources-per-shard', type=int, default=1000)
    parser.add_argument('--max-rows-per-shard', type=int, default=500_000)
    parser.add_argument('--max-bytes-per-shard', type=int, default=128*1024**2)
    parser.add_argument('--max-output-bytes', required=True, type=int)
    args = parser.parse_args()
    if (min(args.max_sources_per_shard, args.max_rows_per_shard, args.max_bytes_per_shard,
            args.max_output_bytes) < 1 or args.max_rows_per_shard > 64*1024**2):
        parser.error('Positive limits are required, with at most 64 Mi rows per shard')
    input_dir = args.input_dir.resolve()
    inventory = (freeze_download(input_dir, source_list(args.source_list)) if args.source_list
                 else json_file(input_dir/'raw_inventory.json'))
    manifest = prepare(input_dir, args.output_dir.resolve(), inventory, layout=args.layout,
                       max_sources_per_shard=args.max_sources_per_shard, max_rows_per_shard=args.max_rows_per_shard,
                       max_bytes_per_shard=args.max_bytes_per_shard, max_output_bytes=args.max_output_bytes)
    print(json.dumps({key: manifest[key] for key in ('dataset_id', 'n_sources', 'source_statuses', 'parquet_bytes')}))


if __name__ == '__main__':
    main()
