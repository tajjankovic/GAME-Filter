"""Check residual-derived starts, unchanged other retries and free optimisation."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from astropy.time import Time
import jax
import jax.numpy as jnp
import numpy as np
import minimize_one_example as m
from test_real_minimizer import synthetic

class FailedSolver:
    def __init__(self, **kwargs): pass
    def run(self, start, bounds, *args):
        raise ValueError('Controlled failure to inspect every starting vector')

class ResidualStartTests(unittest.TestCase):
    def test_every_retry_retains_residual_starts_and_v5_other_coordinates(self):
        data=synthetic(); original=data.catalogue_x.copy(); bounds=m.make_bounds(data)
        for count in [0,2,30]:
            best=m.optimize_('l-bfgs-b',data.lc_id,None,jnp.asarray(original),bounds,
                *m.model_arguments(data),max_attempts=count,solver_factory=FailedSolver,seed=data.source_id)
            self.assertEqual(len(best['attempts']),count+1)
            np.testing.assert_array_equal(best['attempts'][0]['initial_parameters'],original)
            seeds=m.distributed_retry_seeds(bounds,count,data.source_id)
            for attempt,seed in zip(best['attempts'][1:],seeds):
                expected=original.copy()
                for i,key in [(2,'u0'),(5,'piEN'),(6,'piEE')]: expected[i]=seed[key]
                np.testing.assert_array_equal(attempt['initial_parameters'],expected)
                self.assertNotIn('thetaE_initialisation',attempt)
            np.testing.assert_array_equal(best['x'],original)
        np.testing.assert_array_equal(data.catalogue_x,original)

    def test_zero_and_boundary_starts_are_not_perturbed(self):
        data=synthetic(); low,high=m.make_bounds(data)
        for values in [(0.,float(low[3]),float(low[4])),(2e6,float(high[3]),float(high[4]))]:
            x0=data.catalogue_x.copy(); x0[10],x0[3],x0[4]=values
            with patch.object(m,'jit_compute_gradient',return_value=jnp.ones(11)):
                best=m.optimize_('l-bfgs-b',data.lc_id,None,jnp.asarray(x0),(low,high),
                    *m.model_arguments(data),max_attempts=2,solver_factory=FailedSolver,seed=data.source_id)
            self.assertEqual(len(best['attempts']),3)
            for attempt in best['attempts']:
                np.testing.assert_array_equal(attempt['initial_parameters'][[10,3,4]],x0[[10,3,4]])

    def test_theta_and_times_remain_free_fit_parameters(self):
        data=synthetic(); x0=jnp.asarray(data.catalogue_x)
        target=x0.at[3].set(2017.5).at[4].set(.3).at[10].set(4.)
        objective=lambda x,*args:1+jnp.sum((x-target)**2)
        scales=m.optimizer_scales(m.model_arguments(data)[-2])
        class MovingSolver:
            def __init__(self,**kwargs): pass
            def run(self,start,bounds,*args):
                if len(start)!=11: raise AssertionError('Parameters removed from active fit')
                return SimpleNamespace(params=(target-x0)/scales,
                    state=SimpleNamespace(success=True,status=0,iter_num=1))
        with patch.object(m,'f_muwe_jaxopt',objective),patch.object(m,'jit_compute_gradient',jax.grad(objective)):
            best=m.optimize_('l-bfgs-b',data.lc_id,None,x0,m.make_bounds(data),
                *m.model_arguments(data),max_attempts=0,solver_factory=MovingSolver)
        np.testing.assert_allclose(best['x'],target)
        self.assertLess(best['MUWE'],best['MUWE_0']); self.assertEqual(best['n_parameters'],11)

    def test_gaussian_units_clipping_and_policy_end_to_end(self):
        data=synthetic(); t0=Time(2017.2,format='jyear',scale='tcb').jd-2450000
        cases=[((15.,t0,25.),(15.,2017.2,25.)),
               ((2e6,Time(2010.,format='jyear',scale='tcb').jd-2450000,5000.),(2e6,float(m.make_bounds(data)[0][3]),3000.))]
        for estimate,expected in cases:
            with patch.object(m,'estimate_lensing_gauss',return_value=estimate),patch.object(m,'ScipyBoundedMinimize',FailedSolver):
                row,detail,prediction=m.fit_source(data,m.Settings(max_retries=2))
            first=np.asarray(detail['initial_internal_parameters'])
            np.testing.assert_allclose(first[[10,3,4]],[expected[0],expected[1],expected[2]/365.25],atol=1e-12)
            self.assertEqual(len(detail['attempts']),3)
            for attempt in detail['attempts']:
                np.testing.assert_array_equal(attempt['initial_parameters'][[10,3,4]],first[[10,3,4]])
            self.assertEqual(detail['gaussian_initialisation']['thetaE_mas'],estimate[0])
            self.assertTrue(detail['residual_start_policy']['freely_optimised'])
            self.assertEqual(detail['result']['implementation'],m.IMPLEMENTATION)
            self.assertTrue(np.isfinite(prediction).all())

if __name__=='__main__': unittest.main()
