"""Engine equivalence, DR4 conventions and v2 optimiser regressions."""
import ast
import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from astropy.time import Time
import jax
import jax.numpy as jnp
import jaxtromet

import minimize_one_example as m


def synthetic():
    rng=np.random.default_rng(185)
    n=100
    t=np.linspace(2014.8,2019.9,n)
    angle=rng.uniform(-180,180,n)
    sin,cos=np.sin(np.deg2rad(angle)),np.cos(np.deg2rad(angle))
    e,north=np.sin(2*np.pi*t),.6*np.cos(2*np.pi*t)
    p=dict(ra=123.,dec=-20.,ra0=123.,dec0=-20.,pmra=3.,pmdec=-1.,parallax=-.2,refEpoch=2017.5,lc_id=9)
    r,d=np.deg2rad([p['ra0'],p['dec0']])
    p0=np.array([-np.sin(r),np.cos(r),0.])
    q0=np.array([-np.cos(r)*np.sin(d),-np.sin(r)*np.sin(d),np.cos(d)])
    bs=-e[:,None]*p0-north[:,None]*q0
    pf=e*sin+north*cos
    baseline=p['pmra']*(t-p['refEpoch'])*sin+p['pmdec']*(t-p['refEpoch'])*cos+p['parallax']*pf
    error=np.full(len(t),.3)
    observed=baseline+rng.normal(0,.3,len(t))
    x=np.array([p['ra'],p['dec'],.5,2017.2,.2,.1,.15,p['pmra'],p['pmdec'],p['parallax'],3.])
    return m.Observation(4065545437579047424,9,Path('synthetic.parquet'),p,t,angle,observed,error,
                         observed-baseline,baseline,bs,x)


def predict(x,data):
    args=m.model_arguments(data)
    photo=dict(args[-2],ra=x[0],dec=x[1],u0=x[2],t0=x[3],tE=x[4],piEN=x[5],piEE=x[6],
               pmrac_source=x[7],pmdec_source=x[8],parallax=x[9],thetaE=x[10])
    return np.asarray(m.model_prediction(args[0],args[2],args[4],photo,args[-1]))


class OriginalEngineTests(unittest.TestCase):
    def test_matches_unmodified_original_muwe_for_positive_parallax(self):
        data=synthetic();x=data.catalogue_x.copy();x[9]=.5
        original = Path(__file__).resolve().parents[2] / "Minimizer_code/minimize_one_example.py"
        source=original.read_text();tree=ast.parse(source)
        ns=dict(jnp=jnp,jaxtromet=jaxtromet,mock_obs_key=m.mock_obs_key)
        for node in tree.body:
            if isinstance(node,ast.FunctionDef) and node.name in ['get_muwe_jaxopt','f_muwe_jaxopt']:
                exec(ast.get_source_segment(source,node),ns)
        legacy=x.copy();legacy[9]=1/x[9]
        args=m.model_arguments(data)
        photo={'epoch':data.params['refEpoch'],'fbl':1.}
        expected=float(ns['f_muwe_jaxopt'](jnp.asarray(legacy),*args[:5],photo,args[-1]))
        actual=float(m.f_muwe_jaxopt(jnp.asarray(x),*args))
        self.assertAlmostEqual(actual,expected,delta=1e-10)

    def test_signed_and_zero_parallax_without_distance_inversion(self):
        data=synthetic();x=data.catalogue_x.copy();x[9]=.5
        positive=predict(x,data)
        for p in [-.2,0.]:
            y=x.copy();y[9]=p
            expected=positive+(p-.5)*(np.sin(2*np.pi*data.t_obs)*np.sin(np.deg2rad(data.phi_obs))
                                       +.6*np.cos(2*np.pi*data.t_obs)*np.cos(np.deg2rad(data.phi_obs)))
            np.testing.assert_allclose(predict(y,data),expected,atol=1e-11)

    def test_jax_derivatives_match_finite_differences(self):
        data=synthetic();x=data.catalogue_x.copy();args=m.model_arguments(data)
        gradient=np.asarray(m.jit_compute_gradient(jnp.asarray(x),*args))
        self.assertTrue(np.isfinite(gradient).all())
        for i in range(11):
            h=1e-8 if i<2 else 1e-5 if i==3 else 1e-6
            a,b=x.copy(),x.copy();a[i]+=h;b[i]-=h
            difference=(float(m.f_muwe_jaxopt(jnp.asarray(a),*args))-float(m.f_muwe_jaxopt(jnp.asarray(b),*args)))/(2*h)
            np.testing.assert_allclose(gradient[i],difference,rtol=2e-3,atol=1e-5)

    def test_v14_bounds_and_unbounded_source_coefficients(self):
        data = synthetic()
        low, high = map(np.asarray, m.make_bounds(data))
        np.testing.assert_array_equal(np.isneginf(low[[0,1,7,8,9]]), True)
        np.testing.assert_array_equal(np.isposinf(high[[0,1,7,8,9,10]]), True)
        self.assertEqual(low[10], 0.)
        self.assertAlmostEqual(low[4]*365.25, 1.)
        self.assertAlmostEqual(high[4]*365.25, 3000.)
        self.assertAlmostEqual(low[3], data.t_obs.min()-1.5)
        self.assertAlmostEqual(high[3], data.t_obs.max()+1.5)
        data.t_obs += 3.
        shifted = m.make_bounds(data)
        self.assertAlmostEqual(float(shifted[0][3]), low[3]+3.)
        self.assertAlmostEqual(float(shifted[1][3]), high[3]+3.)
        self.assertIsNone(m.Settings().max_seconds)
        self.assertEqual(m.Settings().maxiter, 5000)
        self.assertEqual(m.Settings().max_retries, 30)
        self.assertEqual(len(m.retry_grid((low,high))), 31250)
        self.assertTrue(all(np.isfinite(v).all() for v in m.retry_grid((low,high)).param_grid[0].values()))


class GaussianTests(unittest.TestCase):
    def test_original_gaussian_fit_and_correct_year_day_roundtrip(self):
        t=np.linspace(2015.,2019.,500)
        resid=np.exp(-.5*((t-2017.2)/.25)**2)
        with redirect_stdout(StringIO()):
            theta,t0,te=m.estimate_lensing_gauss(1,t,t*0,resid,t*0,resid,1,
                                                t0_bounds=(2015.,2019.),reference_epoch=2017.5)
        self.assertAlmostEqual(Time(t0+2450000,format='jd',scale='tcb').jyear,2017.2,delta=.01)
        self.assertAlmostEqual(te/365.25,.25,delta=.02)
        self.assertAlmostEqual(theta,.75,delta=.1)

    def test_valueerror_retry_and_positive_single_bin_width(self):
        t=np.linspace(2015,2019,100);resid=np.zeros(100);resid[50]=1.
        with patch.object(m,'curve_fit',side_effect=[ValueError('test'),(np.array([1.,2017.2,.25]),np.eye(3))]) as fit:
            with redirect_stdout(StringIO()):
                _,t0,te=m.estimate_lensing_gauss(1,t,t*0,resid,t*0,resid,1,t0_bounds=(2015,2019))
        self.assertEqual(fit.call_count,2)
        self.assertAlmostEqual(te,.25*365.25)


class LoaderTests(unittest.TestCase):
    def test_gaia_observer_projection_offsets_and_explicit_audit(self):
        data=synthetic();data.params['ra']+=2/(3600000*np.cos(np.deg2rad(data.params['dec0'])))
        data.params['dec']+=3/3600000
        angle=np.deg2rad(data.phi_obs);east=np.sin(2*np.pi*data.t_obs);north=.6*np.cos(2*np.pi*data.t_obs)
        al=east*np.sin(angle)+north*np.cos(angle);ac=-east*np.cos(angle)+north*np.sin(angle)
        ns=((data.t_obs-2010)*m.NS_PER_YEAR).astype(np.int64);corr=np.full(len(ns),300e9)
        dt=2010-data.params['refEpoch']+ns/m.NS_PER_YEAR+corr/m.NS_PER_YEAR
        east0=(data.params['ra']-data.params['ra0'])*np.cos(np.deg2rad(data.params['dec0']))*3600000
        north0=(data.params['dec']-data.params['dec0'])*3600000
        baseline=(east0+3*dt)*np.sin(angle)+(north0-dt)*np.cos(angle)-.2*al
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);path=root/'gaia_lpc_99.parquet'
            transit_ids = 2**53 + 1 + np.arange(len(ns)) // 4
            table=pa.table({'sourceId':[data.source_id]*len(ns),'transitId':transit_ids,
                            'elapsedNanoSecs':ns,'obs_time_bary_corr':corr,
                            'theta':data.phi_obs,'varpiFactorAl':al,'varpiFactorAc':ac,'w':data.w,
                            'wError':data.error,'w_5p':baseline,'wDiff':data.w-baseline})
            table=table.replace_schema_metadata({b'game_dataset':b'{"time_scale":"TCB","time_origin_jd":2455197.5,"angle_unit":"deg","position_unit":"mas"}'})
            pq.write_table(table,path)
            params={data.source_id+1:dict(data.params,parallax=90),data.source_id:data.params.copy()}
            loaded=m.read_observations(path,params)
            np.testing.assert_array_equal(loaded.transit_ids, transit_ids)
            arrays = {name: table[name].to_numpy() for name in m.CCD_COLUMNS}
            in_memory = m.make_observations(str(data.source_id), params[data.source_id],
                                           arrays, transit_ids=transit_ids)
            np.testing.assert_array_equal(in_memory.transit_ids, loaded.transit_ids)
            np.testing.assert_array_equal(in_memory.t_obs, loaded.t_obs)
            np.testing.assert_array_equal(in_memory.bs_fit, loaded.bs_fit)
            np.testing.assert_allclose(in_memory.w_5p, loaded.w_5p, atol=1e-12, rtol=0)
            np.testing.assert_allclose(in_memory.residual, loaded.residual, atol=1e-12, rtol=0)
            self.assertLess(m.validate_observations(in_memory), 1e-7)
            with self.assertRaisesRegex(ValueError, 'exact integer transit ID'):
                m.make_observations(data.source_id, data.params, arrays, transit_ids=transit_ids.astype(float))
            pq.write_table(table.drop(['transitId']), path)
            self.assertIsNone(m.read_observations(path, params).transit_ids)
            np.testing.assert_allclose(loaded.t_obs,dt+data.params['refEpoch'],atol=1e-13)
            self.assertEqual(loaded.catalogue_x[9],-.2)
            self.assertLess(m.validate_observations(loaded),1e-7)
            loaded.residual=loaded.residual+1
            with self.assertRaisesRegex(ValueError,'wDiff'):m.validate_observations(loaded)
            params[data.source_id]['ra']=None
            with self.assertRaises(m.MissingParameters):m.read_observations(path,params)


class RetryTests(unittest.TestCase):
    def test_direct_fit_returns_selected_start_and_counts_input_transits(self):
        data = synthetic()
        data.transit_ids = 2**53 + 1 + np.arange(len(data.w)) // 4
        row, detail, _ = m.fit_source(data, m.Settings(max_retries=0, maxiter=2))
        self.assertEqual(tuple(row), m.RESULT_COLUMNS)
        self.assertEqual(row['n_transits_used'], 25)
        self.assertEqual(row['restarts'], 0)
        selected = detail['result']['selected_attempt']
        expected_iterations = detail['attempts'][selected - 1]['iterations'] if selected else 0
        self.assertEqual(row['iterations'], expected_iterations)
        self.assertIsInstance(row['selected_start'], list)
        selected_start = detail['planned_starts'][0]
        self.assertEqual(row['selected_start'][6], float(m.Time(selected_start[3], format='jyear', scale='tcb').jd - 2450000.))
        self.assertEqual(row['selected_start'][7], selected_start[4] * 365.25)
        self.assertEqual(row['selected_start'][8:10], [selected_start[6], selected_start[5]])

    def test_failed_retries_keep_finite_initial_model_and_obey_limit(self):
        data=synthetic();x=data.catalogue_x.copy();bounds=m.make_bounds(data);calls=[]
        class Failed:
            def __init__(self,**kwargs):pass
            def run(self,start,bounds,*args):
                calls.append(np.asarray(start));return SimpleNamespace(params=jnp.full_like(start,jnp.nan))
        best=m.optimize_('l-bfgs-b',9,None,jnp.asarray(x),bounds,*m.model_arguments(data),
                         max_attempts=2,solver_factory=Failed)
        self.assertEqual(len(calls),3);self.assertEqual(len(best['attempts']),3)
        self.assertTrue(np.isfinite(best['MUWE']))
        np.testing.assert_array_equal(best['x'],x)
        self.assertFalse(best['optimizer_success'])

    def test_component_seed_indices_and_solver_execution(self):
        data=synthetic();calls=[]
        class Failed:
            def __init__(self,**kwargs):pass
            def run(self,start,bounds,*args):
                calls.append(np.asarray(start));raise ValueError('controlled failure')
        seed=dict(u0=.5,piEN=.6,piEE=-.4,t0=2017.2,tE=.8,thetaE=3.)
        with patch.object(m,'distributed_retry_seeds',return_value=[seed]):
            m.optimize_('l-bfgs-b',9,None,jnp.asarray(data.catalogue_x),m.make_bounds(data),
                        *m.model_arguments(data),max_attempts=1,solver_factory=Failed)
        physical=data.catalogue_x+calls[1]*np.asarray(m.optimizer_scales(m.model_arguments(data)[-2]))
        self.assertAlmostEqual(physical[5],.6)
        self.assertAlmostEqual(physical[6],-.4)

    def test_real_jaxopt_solver_produces_finite_source_fit(self):
        data=synthetic()
        with redirect_stdout(StringIO()):
            row,detail,prediction=m.fit_source(data,m.Settings(max_retries=0,maxiter=10),microlensing=False)
        self.assertEqual(detail['result']['attempts'],1)
        self.assertTrue(np.isfinite(row['MUWE']))
        self.assertTrue(np.isfinite(prediction).all())
        self.assertLessEqual(row['MUWE'],row['MUWE_0']+1e-8)
        self.assertLess(row['parallax'],0)
        json.dumps(m.json_safe(detail),allow_nan=False)

    def test_source_only_projected_gradient_stopping_criteria(self):
        data=synthetic();x=data.catalogue_x.copy();x[10]=0
        # Explicit five-parameter mode: source-only baseline has MUWE near one.
        class Unchanged:
            def __init__(self,**kwargs):pass
            def run(self,start,bounds,*args):
                return SimpleNamespace(params=start,state=SimpleNamespace(success=True,status=0,iter_num=1))
        with patch.object(m,'jit_compute_gradient',return_value=jnp.zeros(11)):
            result=m.optimize_('l-bfgs-b',9,None,jnp.asarray(x),m.make_bounds(data),
                               *m.model_arguments(data,False),max_attempts=10,
                               microlensing=False,solver_factory=Unchanged)
        self.assertEqual(len(result['attempts']),1)
        self.assertEqual(result['L2_error'],0)




class V2NumericalTests(unittest.TestCase):
    def test_affine_position_units_preserve_model_and_chain_rule(self):
        data=synthetic();x0=jnp.asarray(data.catalogue_x);args=m.model_arguments(data)
        scales=m.optimizer_scales(args[-2]);q=jnp.array([2.,-3.,.1,.1,.1,.1,.1,.1,.1,.1,.1])
        x=x0+q*scales
        east=float((x[0]-x0[0])*np.cos(np.deg2rad(data.params['dec0']))*3600000)
        north=float((x[1]-x0[1])*3600000)
        self.assertAlmostEqual(east,2.,delta=1e-7)
        self.assertAlmostEqual(north,-3.,delta=1e-7)
        fun=lambda q:m.f_muwe_jaxopt(x0+q*scales,*args)
        self.assertAlmostEqual(float(fun(q)),float(m.f_muwe_jaxopt(x,*args)),delta=1e-12)
        np.testing.assert_allclose(jax.grad(fun)(q),m.jit_compute_gradient(x,*args)*scales,rtol=1e-10)
        low,high=m.make_bounds(data)
        np.testing.assert_allclose(x0+((low-x0)/scales)*scales,low,atol=1e-12)
        np.testing.assert_allclose(x0+((high-x0)/scales)*scales,high,atol=1e-12)

    def test_retries_cover_every_original_grid_axis_reproducibly(self):
        bounds=m.make_bounds(synthetic())
        seeds=m.distributed_retry_seeds(bounds,10,1234)
        self.assertEqual(seeds,m.distributed_retry_seeds(bounds,10,1234))
        self.assertNotEqual(seeds,m.distributed_retry_seeds(bounds,10,5678))
        axes=m.retry_grid(bounds).param_grid[0]
        for key,levels in axes.items():
            np.testing.assert_array_equal(sorted(set(s[key] for s in seeds)),levels)
        self.assertTrue(all(s['piEN'] != 0 or s['piEE'] != 0 for s in seeds))
        self.assertEqual(m.distributed_retry_seeds(bounds,0,1234),[])
        for count in [1,2,3,11,30]:
            few=m.distributed_retry_seeds(bounds,count,1234)
            self.assertEqual(len(few),count)
            self.assertTrue(all(s['piEN'] != 0 or s['piEE'] != 0 for s in few))

    def test_projected_gradient_respects_bounds_and_interior(self):
        q=np.array([0.,1.,.5,0.,1.]);g=np.array([2.,-3.,4.,-5.,6.])
        np.testing.assert_array_equal(m.projected_gradient(q,g,np.zeros(5),np.ones(5)),[0.,0.,4.,-5.,6.])

    def controlled_fit(self, values, timeout=False):
        data=synthetic();x0=jnp.asarray(data.catalogue_x);calls=[]
        # u=1 is a stationary point with HIGHER MUWE than u=0.2: smaller L2
        # must not select it. The objective and its derivative agree exactly.
        fun=lambda x,*args:1+x[2]**2*(2-x[2])**2
        class Controlled:
            def __init__(self,**kwargs):self.callback=kwargs['callback']
            def run(self,start,bounds,*args):
                q=start.at[2].set(values[len(calls)]-x0[2]);calls.append(q)
                if timeout:
                    self.callback(q)
                    raise m.BudgetExceeded('controlled interruption')
                return SimpleNamespace(params=q,state=SimpleNamespace(success=True,status=0,iter_num=1))
        with patch.object(m,'f_muwe_jaxopt',fun), patch.object(m,'jit_compute_gradient',jax.grad(fun)):
            return m.optimize_('l-bfgs-b',9,None,x0,m.make_bounds(data),*m.model_arguments(data),
                max_attempts=len(values)-1,solver_factory=Controlled,max_seconds=60 if timeout else None)

    def test_lower_gradient_cannot_replace_lower_muwe(self):
        best=self.controlled_fit([.2,1.])
        self.assertAlmostEqual(float(best['x'][2]),.2)
        self.assertEqual(best['selected_attempt'],1)
        self.assertLess(best['MUWE'],best['attempts'][1]['MUWE'])
        self.assertGreater(best['L2_error'],best['attempts'][1]['L2_error'])

    def test_worse_first_attempt_cannot_replace_initial_model(self):
        best=self.controlled_fit([1.])
        self.assertAlmostEqual(float(best['x'][2]),.5)
        self.assertEqual(best['selected_attempt'],0)
        self.assertEqual(best['MUWE'],best['MUWE_0'])

    def test_optional_timeout_preserves_best_finite_iterate(self):
        best=self.controlled_fit([.2],timeout=True)
        self.assertTrue(best['budget_exhausted'])
        self.assertAlmostEqual(float(best['x'][2]),.2)
        self.assertLess(best['MUWE'],best['MUWE_0'])
        self.assertFalse(best['optimizer_success'])

if __name__=='__main__':unittest.main()
