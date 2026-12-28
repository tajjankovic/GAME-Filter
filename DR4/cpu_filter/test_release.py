"""Short offline checks on the bundled public CCDs and both v2 solvers."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from . import config, native, portable
from .public import fit_source, from_ccds
from .runner import inventory, load_table, run


class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = config.BASELINE.parents[1]/'examples/cu7_reference_40/input'
        idx, params = inventory(cls.folder)
        cls.i = next(iter(idx))
        cls.table = load_table(cls.folder, idx[cls.i])
        cls.epoch = params[cls.i]['refEpoch']

    def test_auto_fallback(self):
        with patch.object(native, '_load', side_effect=OSError('no binary')):
            self.assertEqual(native.resolve('auto'), 'portable')
            with self.assertRaises(RuntimeError):
                native.resolve('native')

    def test_invalid_config(self):
        for section,key,value in [('solver','ftol',0),('bounds','abs_u0',[0,1]),
                                   ('search','seed_offsets',[1,1]),('search','trials_per_search',923)]:
            cfg = copy.deepcopy(config.default())
            cfg[section][key] = value
            with self.assertRaises(ValueError):
                config.validate(cfg)

    def test_settings_and_native_portable_agreement(self):
        cfg = config.load_config()
        cfg['search'].update(seed_offsets=[27],trials_per_search=1024,abs_u0_start=.75)
        cfg['bounds']['tE_days'] = [3.65,1200.]
        cfg['solver']['maxiter'] = 1
        for backend in set(['portable', native.resolve()]):
            r, rows = fit_source(self.i,self.epoch,self.table,diagnostics=True,cfg=cfg,backend=backend)
            self.assertEqual(len(rows),16)
            self.assertEqual(r['restarts'],15)
            self.assertTrue(all(x['seed']==self.i+27 and abs(x['start_u0'])==.75
                              and 3.65-1e-10 <= x['tE'] <= 1200.+1e-10 and x['nit']<=1 for x in rows))
            self.assertEqual(sum(x['selected'] for x in rows),1)

    def test_no_binary_profile_and_derivatives(self):
        f = from_ccds(self.i,self.epoch,self.table,backend='portable')
        v = f.trials(1., self.i)[:128]
        score = portable.numpy_score(f.data,v,True)
        np.testing.assert_allclose(f.score(v,grad=True), score, rtol=2e-6, atol=1e-6)
        z = v[score[:,0].argmin()].copy()
        self.assertLess(float(score[:,0].min()),0.)
        with patch.object(portable, 'kernel', return_value=None):
            grad = f.score(z,grad=True)[0,2:]
            numerical = []
            for j in range(5):
                h = 1e-4 if j==0 else 1e-6
                hi, lo = z.copy(), z.copy()
                if j in (0,4):
                    hi[j] += h
                    lo[j] -= h
                else:
                    hi[j] *= np.exp(h)
                    lo[j] *= np.exp(-h)
                numerical.append((f.score(hi)[0,0]-f.score(lo)[0,0])/(2*h))
            np.testing.assert_allclose(grad,numerical,rtol=2e-4,atol=1e-5)

    def test_validation_and_fresh_destination(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)/'out'
            m = run(self.folder,dest,workers=1,mode='validate')
            self.assertEqual(m['status_counts'],{'validated':40})
            with self.assertRaises(FileExistsError):
                run(self.folder,dest,workers=1,mode='validate')

    def test_batch_keeps_nonfittable_sources(self):
        import csv
        import json
        import shutil
        from .runner import sha
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)/'input'
            shutil.copytree(self.folder, src)
            index = src/'source_index.csv'
            with index.open() as f:
                rows = list(csv.DictReader(f))
            rows[0].update(n_ccd='0', status='no_usable_ccd', parquet_file='',
                           row_group='', parquet_sha256='')
            rows[1].update(n_ccd='11', status='insufficient_ccd')
            with index.open('w',newline='') as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            manifest = src/'dataset_manifest.json'
            meta = json.loads(manifest.read_text())
            meta['index_sha256'] = sha(index)
            manifest.write_text(json.dumps(meta))
            report = run(src,Path(tmp)/'run',workers=1,mode='validate')
            self.assertEqual(report['status_counts'],{
                'no_usable_ccd':1, 'insufficient_ccd':1, 'validated':38})

