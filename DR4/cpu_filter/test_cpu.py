"""Small synthetic checks, independent of both archived datasets."""
import math
import unittest

import numpy as np
import pyarrow as pa
from scipy.optimize import minimize
from scipy.stats import qmc

from . import native
from .public import COLUMNS, fit_source, from_ccds


class CPUChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.i = 4511290951726598657  # deliberately not representable as float64
        rng = np.random.default_rng(42)
        n = 120
        a = rng.uniform(-180, 180, n)
        ns = np.linspace(1.5e17, 3.e17, n).astype(np.int64)
        cls.tab = pa.table(dict(sourceId=[cls.i]*n,
            transitId=np.repeat(np.arange(60, dtype=np.int64) + 2**55, 2),
            w=rng.normal(size=n), wError=rng.uniform(.25, .6, n),
            theta=a, elapsedNanoSecs=ns, obs_time_bary_corr=np.full(n, -1.25e11),
            varpiFactorAl=rng.normal(size=n), varpiFactorAc=rng.normal(size=n),
            used_by_agis_al=[True]*n))
        cls.fit = from_ccds(cls.i, 2017.5, cls.tab)
        cls.trials = cls.fit.trials(1., cls.i)

    def test_bad_rows(self):
        for k, value in [('sourceId', float(self.i)), ('transitId', 1.0),
                         ('used_by_agis_al', False), ('wError', 0.), ('w', np.nan)]:
            tab = self.tab.set_column(self.tab.column_names.index(k), k, pa.array([value]*120))
            with self.assertRaises(ValueError):
                from_ccds(self.i, 2017.5, tab)
        for i in [self.i+1, float(self.i)]:
            with self.assertRaises(ValueError):
                from_ccds(i, 2017.5, self.tab)

    def test_time_and_angle(self):
        expected = 5197.5 + (1.5e17-1.25e11)/86400e9
        self.assertAlmostEqual(self.fit.t[0], expected, places=9)
        self.assertAlmostEqual(self.fit.s[0], math.sin(math.radians(self.tab['theta'][0].as_py())))

    @unittest.skipUnless(native.resolve()=="native", "native CPU library unavailable")
    def test_screen(self):
        # Include the scalar tail and a near-collinear, distant geometry.
        v = self.trials[:259].copy()
        v[0] = [5900., 1e9, 40., 1e-10, .45]
        np.testing.assert_allclose(native.screen(self.fit.data, v), self.fit.score(v)[:,0],
                                   rtol=1e-10, atol=1e-10)

    @unittest.skipUnless(native.resolve()=="native", "native CPU library unavailable")
    def test_sobol(self):
        for seed in [1, self.i, self.i+20261223]:
            engine = qmc.Sobol(7, scramble=True, seed=seed)
            np.testing.assert_array_equal(native.draw(engine), engine.random_base2(14))

    @unittest.skipUnless(native.resolve()=="native", "native CPU library unavailable")
    def test_selection(self):
        from unittest.mock import patch
        scores = native.screen(self.fit.data, self.trials)
        for costs in (scores, np.zeros(len(scores)), np.arange(len(scores)) % 3.):
            with patch.object(native, "choose", return_value=None):
                ref = self.fit.select(self.trials, costs)
            self.assertEqual(self.fit.select(self.trials, costs), ref)
        self.assertIsNone(native.choose(self.trials, np.zeros(len(scores))))

    @unittest.skipUnless(native.resolve()=="native", "native CPU library unavailable")
    def test_refine(self):
        fit = self.fit
        v = self.trials[:64]
        v = v[fit.score(v)[:,0].argmin()]
        t, te, u, p, phi = map(float, v)
        fac = lambda a: max(abs(math.sin(a)), abs(math.cos(a)))
        scale = np.clip(te, 2., 400.)
        x = [0., math.log(te), math.log(abs(u)), math.log(p*fac(phi)), phi]
        bounds = [((fit.lo-t)/scale, (fit.hi-t)/scale), (0., math.log(3000.)),
                  (math.log(.005), math.log(50.)), (-30., math.log(100.)), (None, None)]
        def unwrap(z):
            return np.array([t+scale*z[0], math.exp(z[1]), math.copysign(math.exp(z[2]),u),
                             math.exp(z[3])/fac(z[4]), z[4]])
        def objective(z):
            f, _, a, b, d, e, g = fit.score(unwrap(z), grad=True)[0]
            c, s = math.cos(z[4]), math.sin(z[4])
            return f, np.array([a*scale, b, d, e, g+e*(s/c if abs(c)>=abs(s) else -c/s)])
        ref = minimize(objective, x, method='L-BFGS-B', bounds=bounds, jac=True,
                       options=dict(maxiter=500, ftol=1e-11, gtol=1e-6, maxls=40))
        row = native.refine(fit.data, v[None,:], fit.lo, fit.hi)[0]
        np.testing.assert_allclose(row[:5], unwrap(ref.x), rtol=1e-10, atol=1e-10)
        np.testing.assert_array_equal(row[5:8], [ref.nit, ref.nfev, ref.success])
        self.assertAlmostEqual(row[10], np.linalg.norm(objective(ref.x)[1]), places=9)

    def test_output(self):
        r, attempts = fit_source(str(self.i), 2017.5, self.tab, diagnostics=True)
        self.assertEqual(list(r), list(COLUMNS))
        self.assertEqual((r['sourceId'], r['n_transits_used'], r['n_ccd']), (self.i, 60, 120))
        self.assertEqual((r['restarts'], len(attempts), len(r['selected_start'])), (31, 32, 11))
        self.assertEqual(r['MUWE'], min(a['MUWE'] for a in attempts))
        self.assertEqual([a['MUWE'] for a in attempts if a['selected']], [r['MUWE']])
        self.assertEqual(r, fit_source(self.i, 2017.5, self.tab))
