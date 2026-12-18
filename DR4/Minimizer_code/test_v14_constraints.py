"""Independent recovery and regressions for unbounded source coefficients."""
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

import minimize_one_example as m
from test_real_minimizer import synthetic, predict


class V14ConstraintTests(unittest.TestCase):
    def test_unbounded_source_fit_matches_independent_linear_solution(self):
        data = synthetic()
        scan = np.deg2rad(data.phi_obs)
        dt = data.t_obs-data.params['refEpoch']
        pf = (np.sin(2*np.pi*data.t_obs)*np.sin(scan)
              + .6*np.cos(2*np.pi*data.t_obs)*np.cos(scan))
        design = np.column_stack((np.sin(scan), np.cos(scan),
                                  dt*np.sin(scan), dt*np.cos(scan), pf))
        truth = np.array([250000., -210000., 75., -65., -7.])
        data.w = design @ truth
        data.residual = data.w-data.w_5p
        row, detail, prediction = m.fit_source(
            data, m.Settings(maxiter=5000, max_retries=0), microlensing=False)
        expected = np.linalg.lstsq(design/data.error[:, None], data.w/data.error, rcond=None)[0]
        x = detail['fitted_internal_parameters']
        recovered = np.array([(x[0]-data.params['ra0'])*np.cos(np.deg2rad(data.params['dec0']))*3600000,
                              (x[1]-data.params['dec0'])*3600000, x[7], x[8], x[9]])
        np.testing.assert_allclose(recovered, expected, atol=2e-4, rtol=0.)
        np.testing.assert_allclose(prediction, data.w, atol=2e-4, rtol=0.)
        self.assertEqual(detail['result']['boundary_flags'], '')

    def test_starting_sign_selects_branch_without_requiring_both(self):
        data = synthetic()
        bounds = m.make_bounds(data)
        for sign in (-1, 1):
            start = data.catalogue_x.copy()
            start[2] = sign*.5
            low, high = m.attempt_bounds(bounds, start)
            self.assertEqual(float(low[2]), -50. if sign < 0 else m.U0_MIN)
            self.assertEqual(float(high[2]), -m.U0_MIN if sign < 0 else 50.)
        x0 = jnp.asarray(data.catalogue_x)
        objective = lambda x, *args: .9+jnp.sum((x-x0)**2)
        calls = []
        class Stationary:
            def __init__(self, **kwargs): pass
            def run(self, start, bounds, *args):
                calls.append(start)
                return SimpleNamespace(params=start, state=SimpleNamespace(
                    success=True, status=0, iter_num=1))
        with patch.object(m, 'f_muwe_jaxopt', objective), patch.object(
                m, 'jit_compute_gradient', jax.grad(objective)):
            result = m.optimize_('l-bfgs-b', 9, None, x0, bounds,
                *m.model_arguments(data), max_attempts=30, solver_factory=Stationary)
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(result['attempts']), 1)

    def test_unbounded_json_and_finite_sided_boundary_flags(self):
        data = synthetic()
        bounds = m.make_bounds(data)
        saved = json.loads(json.dumps(m.json_safe({'lower':bounds[0], 'upper':bounds[1]}),
                                      allow_nan=False))
        low, high = np.asarray(saved['lower'], float), np.asarray(saved['upper'], float)
        self.assertTrue(np.isneginf(low[[0,1,7,8,9]]).all())
        self.assertTrue(np.isposinf(high[[0,1,7,8,9,10]]).all())
        x = data.catalogue_x.copy()
        self.assertEqual(m.boundary_flags(x, bounds), [])
        x[10] = 0.
        self.assertEqual(m.boundary_flags(x, bounds), ['thetaE_mas'])
        self.assertEqual(m.boundary_flags(x, bounds, False), [])
        x[10] = 3.
        for sign in (-1, 1):
            x[2] = sign*m.U0_MIN
            self.assertEqual(m.boundary_flags(x, bounds), ['u0'])

    def test_source_position_is_affine_across_ra_wrap(self):
        data = synthetic()
        data.params.update(ra=359.9999, ra0=.0001)
        x = data.catalogue_x.copy()
        x[0] = data.params['ra']
        first = predict(x, data)
        x[0] += 1/(3600000*np.cos(np.deg2rad(data.params['dec0'])))
        np.testing.assert_allclose(predict(x, data)-first,
                                   np.sin(np.deg2rad(data.phi_obs)), atol=2e-7)

    def test_output_reports_continuous_offset_and_diagnostics_preserve_ra_coefficient(self):
        data = synthetic()
        data.params.update(ra=359.9999, ra0=.0001)
        data.catalogue_x[0], data.catalogue_x[10] = 359.9999, 0.
        first = jnp.asarray(data.catalogue_x)
        target = first.at[0].set(360.0001)
        active = np.array([0,1,7,8,9])
        scales = m.optimizer_scales(m.model_arguments(data)[-2])
        objective = lambda x, *args: .9+jnp.sum((x-target)**2)
        class CrossWrap:
            def __init__(self, **kwargs): pass
            def run(self, start, bounds, *args):
                return SimpleNamespace(params=((target-first)/scales)[active],
                    state=SimpleNamespace(success=True, status=0, iter_num=1))
        with patch.object(m, 'f_muwe_jaxopt', objective), patch.object(
                m, 'jit_compute_gradient', jax.grad(objective)), patch.object(
                m, 'ScipyBoundedMinimize', CrossWrap):
            row, detail, prediction = m.fit_source(data, m.Settings(), microlensing=False)
        self.assertAlmostEqual(row['drac'], 0., places=6)
        self.assertAlmostEqual(detail['result']['ra'], 360.0001)
        self.assertEqual(detail['result']['ra'], detail['fitted_internal_parameters'][0])
        self.assertTrue(np.isfinite(prediction).all())


if __name__ == '__main__':
    unittest.main()
