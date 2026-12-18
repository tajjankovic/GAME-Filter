import copy
import csv
import json
from pathlib import Path
import sqlite3
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import zlib

import numpy as np
import pyarrow.parquet as pq

from pilot_config import BASELINE, load_config
from prepare_public_epochs import exact_id, read_catalogue_csv
from Minimizer_code.minimize_one_example import append_results, fit_summary
from result_schema import LEGACY_RESULT_COLUMNS, PILOT_RESULT_COLUMNS, RESULT_COLUMNS, VALIDATION_COLUMNS
from run_public_filter import code_state, export, main


class ConfigTests(unittest.TestCase):
    def test_batch_cli_defaults_to_no_wall_time_limits(self):
        argv = ['run_public_filter.py', 'input', 'output', '--config', 'baseline.json',
                '--workers', '1', '--worker-memory-mib', '4096', '--max-output-bytes', '16777216']
        with patch('sys.argv', argv), patch('run_public_filter.run') as run:
            main()
        args = run.call_args.args[0]
        self.assertIsNone(args.seconds)
        self.assertIsNone(args.source_seconds)

    def load(self, config):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'test.json'
            path.write_text(json.dumps(config))
            return load_config(path)

    def test_reference_requires_trace_and_all_starts(self):
        config = copy.deepcopy(BASELINE)
        config['purpose'] = 'reference'
        with self.assertRaisesRegex(ValueError, 'early stopping disabled'):
            self.load(config)
        config['stopping']['mode'] = 'disabled'
        config['record_attempts'] = False
        with self.assertRaisesRegex(ValueError, 'require attempt recording'):
            self.load(config)
        config['record_attempts'] = True
        self.assertEqual(self.load(config), config)

    def test_ordered_start_list_is_independent_of_bounds(self):
        from Minimizer_code.minimize_one_example import distributed_retry_seeds, make_bounds

        class Observations:
            t_obs = np.array([2014., 2020.])

        config = copy.deepcopy(BASELINE)
        config['purpose'] = 'tuning'
        starts = config['starts']
        del starts['axes']
        ordered = [dict(u0=-.01, piEN=0., piEE=.01), dict(u0=.1, piEN=.1, piEE=0.)]
        starts.update(scheme='ordered', max_retries=2, ordered=ordered)
        config['bounds']['u0'] = [-60., 60.]
        config = self.load(config)
        bounds = make_bounds(Observations(), config)
        self.assertEqual(distributed_retry_seeds(bounds, 1, 123, config), ordered[:1])
        self.assertEqual(distributed_retry_seeds(bounds, 2, 456, config), ordered)
        self.assertEqual(float(bounds[1][2]), 60.)


class CodeStateTests(unittest.TestCase):
    def test_records_revision_for_a_tracked_dr4_subdirectory(self):
        with tempfile.TemporaryDirectory() as directory:
            checkout = Path(directory).resolve()

            def git(*args):
                return subprocess.check_output(
                    ['git', '-C', str(checkout), *args], text=True, stderr=subprocess.PIPE
                ).strip()

            git('init', '-q')
            pilot = checkout / 'DR4'
            pilot.mkdir()
            runner = pilot / 'run_public_filter.py'
            runner.write_text('# runner\n')
            git('add', 'DR4/run_public_filter.py')
            git('-c', 'user.name=Test', '-c', 'user.email=test@example.com',
                '-c', 'commit.gpgsign=false', 'commit', '-qm', 'Track the DR4 runner')
            with patch('run_public_filter.ROOT', pilot):
                state = code_state()
                self.assertEqual(state['commit'], git('rev-parse', 'HEAD'))
                self.assertFalse(state['dirty'])
                self.assertEqual(set(state['sha256']), {'run_public_filter.py'})
                runner.write_text('# edited runner\n')
                self.assertTrue(code_state()['dirty'])
                git('rm', '-q', '--cached', 'DR4/run_public_filter.py')
                fallback = code_state()
                self.assertIsNone(fallback['commit'])
                self.assertEqual(set(fallback['sha256']), {'run_public_filter.py'})


class FormatTests(unittest.TestCase):
    def test_catalogue_csv_preserves_exact_id_and_signed_parallax(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'catalogue.csv'
            path.write_text('source_id,ra,dec,pmra,pmdec,parallax,ref_epoch\n'
                            '3001365756817616640,14,24,2,4,-1,2017.5\n')
            sid = exact_id('3001365756817616640')
            catalogue = read_catalogue_csv(path, [sid])
            self.assertEqual(catalogue[sid]['parallax'], -1.)
            with self.assertRaises(ValueError):
                exact_id(float(sid))

    def test_export_keeps_source_results_and_attempt_trace_separate(self):
        sid = 3001365756817616640
        start = [2., 4., .005, 2017.5, 1., .01, 0., 0., 0., -.2, 1.]
        payload = dict(result=dict(status='converged', u0=.3, chi2=5., elapsed_seconds=1.,
                                   attempts=1, selected_attempt=1, n_ccd=15),
                       detail=dict(initial_diagnostics=dict(x=start, MUWE=2., L2_error=.2, projected_gradient_inf=.1),
                                   initial_chi2=20., retry_seed=sid, stop_reason='early_stop_muwe_gradient',
                                   planned_starts=[start, start],
                                   search_envelope={'lower': ['-Infinity']*11, 'upper': ['Infinity']*11},
                                   attempts=[dict(number=1, initial_parameters=start, final_parameters=start,
                                                  status='completed', chi2=5., iterations=12,
                                                  function_evaluations=3)]))
        transit_ids = [2**53 + 1 + i for i in range(14)]
        payload['result'].update(fit_summary(payload['result'], payload['detail'], transit_ids + [transit_ids[0]]))
        with tempfile.TemporaryDirectory() as directory, sqlite3.connect(':memory:') as db:
            root = Path(directory)
            db.execute('CREATE TABLE results (source_id INTEGER, payload TEXT)')
            db.execute('INSERT INTO results VALUES (?,?)', (sid, zlib.compress(json.dumps(payload).encode())))
            result = export(db, root, BASELINE, 'fit', 2**20)
            self.assertEqual(result['counts'], {'converged': 1})
            with (root/'results.csv').open() as stream:
                row, = csv.DictReader(stream)
            self.assertEqual(tuple(row), RESULT_COLUMNS)
            self.assertEqual(row['sourceId'], str(sid))
            self.assertNotIn('final_parameters', row)
            self.assertEqual(row['n_transits_used'], '14')
            self.assertEqual(row['restarts'], '0')
            self.assertEqual(row['iterations'], '12')
            self.assertEqual(json.loads(row['selected_start']), start)
            with (root/'diagnostics/source_diagnostics.csv').open() as stream:
                diagnostic, = csv.DictReader(stream)
            self.assertEqual(diagnostic['selected_attempt'], '1')
            self.assertEqual(diagnostic['elapsed_seconds'], '1.0')
            table = pq.read_table(root/'diagnostics/attempts.parquet')
            self.assertEqual(table['sourceId'].to_pylist(), [sid]*3)
            self.assertEqual(table['status'].to_pylist(), ['initial_model', 'completed', 'not_run'])
            self.assertEqual(table['chi2'].to_pylist(), [20., 5., None])
            self.assertEqual(table['final_parameters'].to_pylist(), [start, start, None])

    def test_selected_start_and_iteration_count_follow_selected_attempt(self):
        first = [float(i) for i in range(11)]
        second = first.copy()
        second[2] = .2
        detail = dict(planned_starts=[first, second], initial_diagnostics={'x': first},
                      attempts=[{'number': 1, 'iterations': 9}, {'number': 2, 'iterations': 15}])
        selected = fit_summary({'attempts': 2, 'selected_attempt': 2, 'n_ccd': 18}, detail, list(range(18)))
        self.assertEqual(selected['restarts'], 1)
        self.assertEqual(selected['iterations'], 15)
        self.assertEqual(selected['selected_start'], second)

        initial = fit_summary({'attempts': 2, 'selected_attempt': 0, 'n_ccd': 18}, detail, None)
        self.assertEqual(initial['iterations'], 0)
        self.assertEqual(initial['selected_start'], first)

    def test_interrupted_selected_attempt_has_no_iteration_count(self):
        start = [float(i) for i in range(11)]
        detail = dict(planned_starts=[start], attempts=[{'number': 1, 'status': 'timeout'}])
        summary = fit_summary({'attempts': 1, 'selected_attempt': 1}, detail, None)
        self.assertEqual(summary['restarts'], 0)
        self.assertIsNone(summary['iterations'])
        self.assertIsNone(summary['n_transits_used'])
        self.assertEqual(summary['selected_start'], start)

    def test_single_source_csv_preserves_existing_header_and_uses_compact_new_files(self):
        row = dict(sourceId='3001365756817616640', status='converged', drac=2., selected_start=[1.] * 11)
        pilot = dict(sourceId=row['sourceId'], status=row['status'], ra=10., selected_start=[2.] * 11)
        with tempfile.TemporaryDirectory() as directory:
            old_path = Path(directory) / 'old.csv'
            pilot_path = Path(directory) / 'pilot.csv'
            new_path = Path(directory) / 'new.csv'
            validation = Path(directory) / 'validation.csv'
            old_path.write_text(','.join(LEGACY_RESULT_COLUMNS) + '\n')
            pilot_path.write_text(','.join(PILOT_RESULT_COLUMNS) + '\n')
            for path in (old_path, pilot_path, new_path):
                append_results(path, [row], [pilot])
            append_results(validation, [dict(sourceId=row['sourceId'], status='validated', message='verified')],
                           columns=VALIDATION_COLUMNS)
            for path, fields in ((old_path, LEGACY_RESULT_COLUMNS), (pilot_path, PILOT_RESULT_COLUMNS),
                                 (new_path, RESULT_COLUMNS), (validation, VALIDATION_COLUMNS)):
                with path.open(newline='') as stream:
                    reader = csv.DictReader(stream)
                    result, = reader
                    self.assertEqual(tuple(reader.fieldnames), fields)
                    self.assertNotIn(None, result)
                if path == validation:
                    self.assertEqual(result['message'], 'verified')
                elif path == new_path:
                    self.assertEqual(json.loads(result['selected_start']), row['selected_start'])
                else:
                    self.assertEqual(float(result['ra']), pilot['ra'])
                    if path == pilot_path:
                        self.assertEqual(json.loads(result['selected_start']), pilot['selected_start'])
