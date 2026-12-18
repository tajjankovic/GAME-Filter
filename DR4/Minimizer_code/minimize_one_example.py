#!/usr/bin/env python3
"""GAME Filter DR4 v14: Lukasz bounds with the original residual-start policy.

JAX/jaxtromet + JAXopt L-BFGS-B; direct MUWE objective; original Gaussian
initialisation and piEN/piEE components; broad bounds guided by Lukasz. See README.md.
Source parallax is fitted as a signed astrometric coefficient, not a distance.
"""
import argparse
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pilot_config import BASELINE, BASELINE_PATH, load_config
from result_schema import (FIT_PARAMETER_COLUMNS, LEGACY_RESULT_COLUMNS, PILOT_RESULT_COLUMNS,
                           RESULT_COLUMNS, VALIDATION_COLUMNS, csv_result)
from conversion.add_catalogue_residuals import predict_al

os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import numpy as np
import astropy.units as u
from astropy.time import Time
import pyarrow as pa
import pyarrow.parquet as pq
import jax
import jax.numpy as jnp
from jax import grad, jit, random
import jaxtromet
from jaxopt import ScipyBoundedMinimize
from scipy.optimize import curve_fit
from sklearn.model_selection import ParameterGrid

jax.config.update("jax_enable_x64", True)

IMPLEMENTATION = "original_jax_dr4_v14_lukasz_bounds_original_search"
NS_PER_YEAR = 365.25 * 86400 * 1e9
from astropy.constants import c
AU_LIGHT_TIME_NS = (u.au / c).to_value(u.s) * 1e9
TE_MIN_YEARS, TE_MAX_YEARS = (value / 365.25 for value in BASELINE['bounds']['tE_days'])
U0_MIN = BASELINE['bounds']['u0_min_abs']
PIE_MIN, PIE_MAX = 1e-5, 100.
l2_error_lim, muwe_lim = 0.01, BASELINE['stopping']['muwe_below']
choose_minimizer_global = "l-bfgs-b"
use_resid_parq = True
mock_obs_key, _ = random.split(random.PRNGKey(10), 2)
PARAM_NAMES = ("ra_deg", "dec_deg", "u0", "t0_jyear_tcb", "tE_year",
               "piEN", "piEE", "pmra", "pmdec", "parallax_mas", "thetaE_mas")
# Source coordinates are affine tangent-plane coefficients stored in degree units.
# All five source coefficients are unbounded; thetaE is nonnegative with no cap.
# make_bounds supplies each source's observation span extended by 1.5 Julian yr.
# u0 uses the negative/positive branch containing each start, without requiring
# both branches before the unchanged early-stopping rule can fire.
# At the user's request piEN/piEE stay direct box-constrained components. Their
# +/-100 box is an intentional exception to Lukasz's amplitude interval.
REQUIRED_PARAMS = ("ra", "dec", "pmra", "pmdec", "parallax", "refEpoch", "ra0", "dec0")
CCD_COLUMNS = ("elapsedNanoSecs", "obs_time_bary_corr", "theta", "varpiFactorAl",
               "varpiFactorAc", "w", "wError")

@dataclass
class Settings:
    max_retries: int = BASELINE['starts']['max_retries']
    maxiter: int = BASELINE['solver']['maxiter']
    tol: float = BASELINE['solver']['tol']
    gtol: float = BASELINE['stopping']['projected_gtol']
    max_seconds: float | None = None  # Optional; original has no wall-time cutoff.

    @classmethod
    def from_config(cls, policy, max_seconds=None):
        return cls(policy['starts']['max_retries'], policy['solver']['maxiter'],
                   policy['solver']['tol'], policy['stopping']['projected_gtol'], max_seconds)

    def validate(self):
        if (self.max_retries < 0 or self.maxiter < 1
                or not np.isfinite(self.tol) or self.tol <= 0
                or not np.isfinite(self.gtol) or self.gtol <= 0):
            raise ValueError("Invalid retry, iteration or tolerance setting")
        if self.max_seconds is not None and (not np.isfinite(self.max_seconds) or self.max_seconds <= 0):
            raise ValueError("max_seconds must be positive or omitted")

@dataclass
class Observation:
    source_id: int
    lc_id: int
    path: Path | None
    params: dict
    t_obs: np.ndarray
    phi_obs: np.ndarray
    w: np.ndarray
    error: np.ndarray
    residual: np.ndarray
    w_5p: np.ndarray
    bs_fit: np.ndarray
    catalogue_x: np.ndarray
    transit_ids: np.ndarray | None = None

class MissingParameters(ValueError):
    pass

class BudgetExceeded(RuntimeError):
    pass


def load_parameters(path):
    rows = {}
    with Path(path).open(newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"sourceId", *REQUIRED_PARAMS} <= set(reader.fieldnames or []):
            raise ValueError("params.csv is missing sourceId or required astrometric columns")
        for row in reader:
            if not row["sourceId"].isdigit():
                raise ValueError("Source IDs must be exact integers, never floating point")
            sid = int(row["sourceId"])
            if sid in rows:
                raise ValueError(f"Duplicate sourceId {sid}")
            values = {}
            for key in REQUIRED_PARAMS:
                value = float(row[key]) if row[key].strip() else np.nan
                values[key] = value if np.isfinite(value) else None
            values["lc_id"] = int(row.get("lc_id") or 0)
            rows[sid] = values
    return rows


def read_observations(path, parameters, row_group=None, source_id=None):
    path = Path(path)
    if row_group is None:
        table = pq.read_table(path)
    else:
        with pq.ParquetFile(path) as parquet:
            table = parquet.read_row_group(row_group)
    required = {"sourceId", *CCD_COLUMNS, "wDiff", "w_5p"}
    if not required <= set(table.column_names):
        raise ValueError(f"Missing observation columns: {sorted(required - set(table.column_names))}")
    if not pa.types.is_integer(table["sourceId"].type):
        raise ValueError("sourceId must use integer storage")
    ids = table["sourceId"].unique().to_pylist()
    if len(ids) != 1 or ids[0] is None or ids[0] not in parameters:
        raise ValueError("Missing, mixed or unmatched sourceId")
    sid = ids[0]
    if source_id is not None and sid != source_id:
        raise ValueError(f"Observation index expected {source_id}, found {sid}")
    convention = json.loads((table.schema.metadata or {}).get(b"game_dataset", b"{}"))
    if (convention.get("angle_unit") != "deg" or convention.get("position_unit") != "mas"
            or convention.get("time_scale") != "TCB" or convention.get("time_origin_jd") != 2455197.5):
        raise ValueError("Expected declared degrees, mas and TCB ns since JD 2455197.5")
    a = {name: table[name].to_numpy() for name in (*CCD_COLUMNS, "wDiff", "w_5p")}
    transit_ids = None
    if "transitId" in table.column_names:
        column = table["transitId"]
        if pa.types.is_integer(column.type) and column.null_count == 0:
            transit_ids = column.to_numpy()
    return make_observations(sid, parameters[sid], a, transit_ids=transit_ids, path=path)


def make_observations(source_id, parameters, ccds, *, transit_ids=None, path=None):
    """Build a fit input from retained, aligned CCD arrays in the DR4 input units."""
    identifier = str(source_id)
    if (not identifier.isascii() or not identifier.isdecimal()
            or not 0 < int(identifier) < 2**63):
        raise ValueError("source_id must be an exact positive 64-bit integer")
    sid = int(identifier)
    p = parameters
    missing = [key for key in REQUIRED_PARAMS if p.get(key) is None or not np.isfinite(p[key])]
    if missing:
        raise MissingParameters(f"sourceId={sid}: missing catalogue parameters {missing}")
    if not (-90 < p["dec0"] < 90 and -90 <= p["dec"] <= 90
            and 0 <= p["ra"] < 360 and 0 <= p["ra0"] < 360):
        raise ValueError("Invalid source/reference coordinates")
    if not set(CCD_COLUMNS) <= set(ccds):
        raise ValueError(f"Missing observation columns: {sorted(set(CCD_COLUMNS) - set(ccds))}")
    a = {name: np.asarray(ccds[name]) for name in CCD_COLUMNS}
    shape = a["w"].shape
    if (len(shape) != 1 or shape[0] <= 11
            or any(v.shape != shape or not np.all(np.isfinite(v)) for v in a.values())
            or np.any(a["wError"] <= 0)):
        raise ValueError("Need >11 finite observations and positive errors")
    if transit_ids is not None:
        transit_ids = np.asarray(transit_ids)
        if transit_ids.shape != shape or transit_ids.dtype.kind not in "iu":
            raise ValueError("Provide one exact integer transit ID per retained CCD")
    if "w_5p" in ccds or "wDiff" in ccds:
        if not {"w_5p", "wDiff"} <= set(ccds):
            raise ValueError("Provide both w_5p and wDiff, or omit both to compute them")
        for name in ("w_5p", "wDiff"):
            a[name] = np.asarray(ccds[name])
            if a[name].shape != shape or not np.all(np.isfinite(a[name])):
                raise ValueError(f"{name} must be finite and aligned with the retained CCDs")
    else:
        a["w_5p"] = predict_al(p, a["elapsedNanoSecs"], a["obs_time_bary_corr"],
                              a["theta"], a["varpiFactorAl"])
        a["wDiff"] = a["w"] - a["w_5p"]

    t_obs = 2010. + a["elapsedNanoSecs"] / NS_PER_YEAR + a["obs_time_bary_corr"] / NS_PER_YEAR
    theta = np.deg2rad(a["theta"])
    east = a["varpiFactorAl"] * np.sin(theta) - a["varpiFactorAc"] * np.cos(theta)
    north = a["varpiFactorAl"] * np.cos(theta) + a["varpiFactorAc"] * np.sin(theta)
    ra, dec = np.deg2rad([p["ra0"], p["dec0"]])
    p0 = np.array([-np.sin(ra), np.cos(ra), 0.])
    q0 = np.array([-np.cos(ra)*np.sin(dec), -np.sin(ra)*np.sin(dec), np.cos(dec)])
    r0 = np.array([np.cos(ra)*np.cos(dec), np.sin(ra)*np.cos(dec), np.sin(dec)])
    # jaxtromet expects observer vectors. Reconstruct them from the supplied
    # Gaia projections (-p0.b, -q0.b) and Roemer delay (r0.b/c).
    bs = -east[:, None]*p0 - north[:, None]*q0 + (a["obs_time_bary_corr"]/AU_LIGHT_TIME_NS)[:, None]*r0
    x = np.array([p["ra"], p["dec"], .001, p["refEpoch"], 1., .001, .001,
                  p["pmra"], p["pmdec"], p["parallax"], 0.])
    return Observation(sid, p.get("lc_id", 0), path, p, t_obs, a["theta"], a["w"], a["wError"],
                       a["wDiff"], a["w_5p"], bs, x, transit_ids)


def model_prediction(tobs, phi, bsfit, photo, external):
    # The only distance used here is a harmless API initializer: both source
    # and lens parallaxes are immediately overwritten with signed coefficients.
    # For thetaE=0, finite dummy lens geometry avoids define_lens's 0/0 offset.
    lens_enabled = photo["thetaE"] > 0
    ps = jaxtromet.define_lens(
        ra=photo["ra0"], dec=photo["dec0"], u0=photo["u0"], t0=photo["t0"], tE=photo["tE"],
        piEN=jnp.where(lens_enabled, photo["piEN"], 1.),
        piEE=jnp.where(lens_enabled, photo["piEE"], 0.),
        fbl=1., pmrac_source=photo["pmrac_source"], pmdec_source=photo["pmdec_source"],
        d_source=1., thetaE=jnp.where(lens_enabled, photo["thetaE"], 1.), epoch=photo["epoch"])
    ps.update(external)
    ps["parallax"] = photo["parallax"]
    ps["blendparallax"] = photo["parallax"] + photo["thetaE"]*jnp.hypot(photo["piEN"], photo["piEE"])
    ps["thetaE"] = photo["thetaE"]
    dra = photo["ra"] - photo["ra0"]
    # Wrap the catalogue/reference difference once, but let the fitted offset
    # remain a genuinely unbounded affine coefficient (no wrap discontinuity).
    reference_dra = photo.get("catalogue_ra", photo["ra0"]) - photo["ra0"]
    wrap = jnp.floor((reference_dra + 180.) / 360.) * 360.
    dra = dra - wrap
    east = dra*jnp.cos(jnp.deg2rad(photo["dec0"]))*3_600_000
    north = (photo["dec"] - photo["dec0"])*3_600_000
    ps["drac"], ps["ddec"] = east, north
    ps["blenddrac"] += east
    ps["blendddec"] += north
    # The epoch data's local basis is fixed at ra0/dec0, not at the trial source position.
    ps["ra"], ps["dec"] = photo["ra0"], photo["dec0"]
    rac, dec, _ = jaxtromet.track(tobs, bsfit, dict(ps))
    _, prediction, _, _, _ = jaxtromet.mock_obs(tobs, phi, rac, dec, 0, mock_obs_key, nmeasure=1)
    return prediction


def get_muwe_jaxopt(tobs, xobs, phi, err, bsfit, param_photo, param_ext):
    prediction = model_prediction(tobs, phi, bsfit, param_photo, param_ext)
    return jnp.sqrt(jnp.sum(((xobs-prediction)/err)**2)/(jnp.size(xobs)-param_photo.get("n_parameters", 11)))


def f_muwe_jaxopt(x, tobs, xobs, phi_obs, err, bsfit, params_photo_fit, params_ext_fit):
    # Copy instead of mutating a dictionary shared across JAX traces.
    photo = dict(params_photo_fit, ra=x[0], dec=x[1], u0=x[2], t0=x[3], tE=x[4],
                 piEN=x[5], piEE=x[6], pmrac_source=x[7], pmdec_source=x[8],
                 parallax=x[9], thetaE=x[10])
    return get_muwe_jaxopt(tobs, xobs, phi_obs, err, bsfit, photo, params_ext_fit)


def compute_gradient(params, tobs, xobs, phi_obs, err, bsfit, params_photo_fit, params_ext_fit):
    return grad(f_muwe_jaxopt)(params, tobs, xobs, phi_obs, err, bsfit, params_photo_fit, params_ext_fit)

jit_compute_gradient = jit(compute_gradient)


def model_arguments(data, microlensing=True):
    photo = {"epoch": data.params["refEpoch"], "fbl": 1., "ra0": data.params["ra0"],
             "catalogue_ra": data.params["ra"],
             "dec0": data.params["dec0"], "n_parameters": 11 if microlensing else 5}
    external = {"period": 1., "a": 0., "e": .1, "q": 0., "l": 0.,
                "vtheta": jnp.pi/4, "vphi": jnp.pi/4, "vomega": 0., "tperi": 0.}
    return (jnp.asarray(data.t_obs), jnp.asarray(data.w), jnp.asarray(data.phi_obs),
            jnp.asarray(data.error), jnp.asarray(data.bs_fit), photo, external)


def validate_observations(data):
    # Explicit audit only; ordinary fits do not reconstruct and compare w_5p.
    args = model_arguments(data)
    photo = dict(args[-2], ra=data.params["ra"], dec=data.params["dec"], u0=.001,
                 t0=data.params["refEpoch"], tE=1., piEN=.001, piEE=.001,
                 pmrac_source=data.params["pmra"], pmdec_source=data.params["pmdec"],
                 parallax=data.params["parallax"], thetaE=0.)
    baseline = np.asarray(model_prediction(args[0], args[2], args[4], photo, args[-1]))
    if not np.allclose(baseline, data.w_5p, rtol=1e-9, atol=1e-7):
        raise ValueError("jaxtromet 5p prediction disagrees with stored w_5p")
    if not np.allclose(data.w-baseline, data.residual, rtol=1e-9, atol=1e-7):
        raise ValueError("wDiff disagrees with w - jaxtromet 5p prediction")
    return float(np.max(np.abs(baseline-data.w_5p)))


def update_bounds(ra_fit5, dec_fit5, lower_bounds, upper_bounds):
    # Compatibility entry point: source positions no longer have catalogue boxes.
    return lower_bounds, upper_bounds


def make_bounds(data, policy=BASELINE):
    config = policy['bounds']
    padding = config['t0_padding_years']
    intervals = [config['ra_deg'], config['dec_deg'], config['u0'],
                 (float(data.t_obs.min()) - padding, float(data.t_obs.max()) + padding),
                 [value / 365.25 for value in config['tE_days']], config['piEN'], config['piEE'],
                 config['pmra'], config['pmdec'], config['parallax_mas'], config['thetaE_mas']]
    return (jnp.asarray([low if low is not None else -np.inf for low, _ in intervals]),
            jnp.asarray([high if high is not None else np.inf for _, high in intervals]))


def retry_grid(bounds, policy=BASELINE):
    low, high = (np.asarray(b) for b in bounds)
    # Preserve legacy grid/RNG ordering. thetaE/t0/tE entries are unused starts.
    # A finite placeholder axis avoids linspace(0, infinity) for uncapped thetaE.
    return ParameterGrid({**{name: np.linspace(*interval)
                             for name, interval in policy['starts']['axes'].items()},
                          "thetaE": np.linspace(0., 1., 5),
                          "t0": np.linspace(low[3], high[3], 5),
                          "tE": np.linspace(low[4], high[4], 5)})


def distributed_retry_seeds(bounds, count, seed, policy=BASELINE):
    """Stratify each original grid axis instead of taking its first corner.

    With ten retries every level of each five-level axis is visited twice and
    every u0 level once. Shuffling each axis separately avoids correlated starts.
    The source ID supplies the reproducible seed, without narrowing any bounds.
    """
    if count < 1:
        return []
    if policy['starts']['scheme'] == 'ordered':
        return policy['starts']['ordered'][:count]
    axes = retry_grid(bounds, policy).param_grid[0]
    rng = np.random.default_rng(seed)
    columns = {}
    for name, values in sorted(axes.items()):
        indices = np.floor((np.arange(count) + rng.random(count)) * len(values) / count).astype(int)
        rng.shuffle(indices)
        columns[name] = np.asarray(values)[indices].copy()
    # Exchange E components to retain grid coverage when a row has no direction.
    for i in np.flatnonzero((columns['piEN'] == 0) & (columns['piEE'] == 0)):
        partners = np.flatnonzero((columns['piEN'] != 0) & (columns['piEE'] != 0))
        if len(partners):
            j = int(rng.choice(partners))
            columns['piEE'][i], columns['piEE'][j] = columns['piEE'][j], columns['piEE'][i]
        else:
            nonzero = np.asarray(axes['piEE'])[np.asarray(axes['piEE']) != 0]
            columns['piEE'][i] = rng.choice(nonzero)
    return [{name: float(values[i]) for name, values in columns.items()} for i in range(count)]


def optimizer_scales(params_photo):
    """One optimiser step is one mas for each source-position coordinate.

    All other coordinates retain their physical units. This affine unit change
    leaves the model, physical bounds, component parameters and MUWE unchanged.
    """
    cos_dec = np.cos(np.deg2rad(float(params_photo['dec0'])))
    return jnp.array([1/(3_600_000*cos_dec), 1/3_600_000, 1., 1., 1.,
                      1., 1., 1., 1., 1., 1.])


def projected_gradient(q, gradient, low, high):
    """KKT projected gradient in the actual optimiser coordinates."""
    tolerance = 1e-8 * np.maximum(1., np.abs(q))
    result = np.asarray(gradient).copy()
    result[((q <= low+tolerance) & (result > 0))
           | ((q >= high-tolerance) & (result < 0))] = 0.
    return result


def attempt_bounds(bounds, start, u0_min=U0_MIN):
    """Keep an attempt in its starting u0 branch; early stopping is unchanged."""
    low, high = bounds
    if float(start[2]) < 0:
        high = high.at[2].set(-u0_min)
    else:
        low = low.at[2].set(u0_min)
    return low, high


def boundary_flags(x, bounds, microlensing=True, u0_min=U0_MIN):
    """Flag finite sides only; infinite intervals have no relative width."""
    if microlensing:
        bounds = attempt_bounds(tuple(jnp.asarray(v) for v in bounds), x, u0_min)
    low, high = (np.asarray(v) for v in bounds)
    flags = []
    for i in (range(11) if microlensing else [0, 1, 7, 8, 9]):
        width = high[i] - low[i]
        tolerance = 1e-4 * width if np.isfinite(width) else 1e-4
        at_low = np.isfinite(low[i]) and abs(x[i] - low[i]) <= tolerance
        at_high = np.isfinite(high[i]) and abs(high[i] - x[i]) <= tolerance
        if at_low or at_high:
            flags.append(PARAM_NAMES[i])
    return flags


def gaussian(x, a, x0, sigma):
    return a * np.exp(-(x - x0)**2 / (2 * sigma**2))

def estimate_lensing_gauss(id, t, phi_obs,x_obs, x_obs_est,resid, sigma_threshold, save_residual=False,num_bins=50,max_attempts=100,
                           t0_bounds=None, reference_epoch=2017.5, duration_bounds=(TE_MIN_YEARS, TE_MAX_YEARS),
                           rng=None):
    event_low, event_high = t0_bounds or (float(np.min(t)) - 1.5, float(np.max(t)) + 1.5)
    # Calculate residuals
    residuals = np.abs(x_obs - x_obs_est)

    # use residuals from .parquet files
    if use_resid_parq:
        residuals = np.abs(resid)
    max_all = np.max(residuals)

    # Histogram the time to create bins, then calculate averaged residuals per bin
    counts, bin_edges = np.histogram(t, bins=num_bins)
    #indices_non_zero=np.where(counts > 0.)[0] # exclude bins with 0 counts
    sums, _ = np.histogram(t, bins=bin_edges, weights=residuals)
    np.seterr(invalid='ignore') # Suppress division warnings
    averages = np.where(counts > 0, sums / counts, 0) # If a bin has no counts, the average is set to 0 to avoid division by zero.
    np.seterr(invalid='warn')# Restore numpy error settings
    #averages = sums[indices_non_zero] / counts[indices_non_zero]
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    # use maximum of mean residuals as an initial guess for the amplitude and time of maximum
    max_all = np.max(averages)
    t0_guess=bin_centers[np.where(averages==np.max(averages))[0][0]]

    # for the initial guess for sigma
    # Calculate mean and standard deviation of residuals
    #mean_residuals = np.mean(residuals)
    #std_residuals = np.std(residuals)
    mean_residuals = np.mean(averages)
    std_residuals = np.std(averages)

    # Find where residuals exceed the mean by the threshold of sigma
    #significant_indices = np.where(residuals > mean_residuals + sigma_threshold * std_residuals)[0]
    significant_indices = np.where(averages > mean_residuals + sigma_threshold * std_residuals)[0]

    if len(significant_indices) == 0:
        print("No significant microlensing event found")
        tE_guess = (bin_centers[-1] - bin_centers[0])
        start_index = 0
        end_index = -1
        t0_guess=float(np.clip(reference_epoch, event_low, event_high))
    else:
        start_index = significant_indices[0]
        end_index = significant_indices[-1]
        tE_guess = (bin_centers[end_index] - bin_centers[start_index])

    # A single elevated bin has zero span: retain a strictly positive width.
    tE_guess = max(float(tE_guess), float(bin_edges[1] - bin_edges[0]), duration_bounds[0])
    # Initial guesses for Gaussian fit
    initial_guess = [max_all,t0_guess, tE_guess*0.5]
    param_lim = ([0.8*max_all, event_low, 0.2*tE_guess], [1.2*max_all+0.01, event_high+0.01, 2*tE_guess+0.01]) # duration of an event can be much longer than tE

    initial_guess = np.clip(initial_guess, param_lim[0], param_lim[1])
    # Fit Gaussian to significant residuals
    success = False
    attempts = 0
    while not success and attempts < max_attempts:
        try:
            popt, pcov = curve_fit(gaussian, bin_centers, averages,p0=initial_guess, bounds=param_lim)
            perr = np.sqrt(np.diag(pcov))
            success = True
        except (RuntimeError, ValueError, FloatingPointError) as e:
            print(f"Attempt {attempts+1} failed: {e}")
            if rng is None:
                rng = np.random.default_rng(id)
            random_max = rng.uniform(0.5 * max_all, 1.5 * max_all)
            random_t0 = rng.uniform(event_low, event_high)
            random_sigma = rng.uniform(duration_bounds[0], 10*duration_bounds[1])
            initial_guess = np.clip([random_max, random_t0, random_sigma], param_lim[0], param_lim[1])
            attempts += 1

    if not success:
        print("Failed to fit data after maximum attempts - setting estimates to initial guesses.")
        popt = initial_guess
        pcov = np.zeros((3, 3))
        perr = np.array([np.inf, np.inf, np.inf])

    thetaE, t0, tE = np.abs(popt[0]*3-2.25),popt[1],popt[2]
    error_thetaE, error_t0, error_sigma = perr
    # Optionally save residuals to file
    if save_residual:
        print('saving residuals to a .txt file')
        filename = f'Residual/estimate_params_{id}.txt'
        with open(filename, 'w') as f:
            header = "t,phi_obs,x_obs,x_fit5,residuals"
            f.write(header + '\n')
            for time, phi,obs, est, res in zip(t,phi_obs, x_obs, x_obs_est, residuals):
                f.write(f"{time},{phi},{obs},{est},{res}\n")

    return thetaE, Time(t0, format='jyear', scale='tcb').jd -2450000, tE*365.25


def optimize_(minimizer, lc, muwe_true, x0, bounds, t_obs, x_obs, phi_obs,
              x_err, bs_fit, params_photo_fit, params_ext_fit, max_attempts=Settings.max_retries,
              tol=Settings.tol, maxiter=Settings.maxiter, max_seconds=None, microlensing=True,
              solver_factory=None, gtol=Settings.gtol, seed=None, policy=BASELINE):
    """Fit unchanged MUWE in well-scaled units and retain its lowest value.

    Every attempt keeps the Gaussian thetaE/t0/tE starts; vary only u0/piEN/piEE.
    Raw physical-coordinate L2 is diagnostic only; convergence uses the
    projected gradient in the coordinates actually passed to L-BFGS-B.
    """
    if minimizer != 'l-bfgs-b':
        raise ValueError("This DR4 entry point retains the original default L-BFGS-B solver")
    active = np.arange(11) if microlensing else np.array([0, 1, 7, 8, 9])
    x0 = jnp.asarray(x0)
    if not microlensing:
        x0 = x0.at[10].set(0.)
    scales = optimizer_scales(params_photo_fit)
    args = (t_obs, x_obs, phi_obs, x_err, bs_fit, params_photo_fit, params_ext_fit)
    objective = jit(f_muwe_jaxopt)
    deadline = None if max_seconds is None else time.monotonic()+max_seconds
    attempts, timed_out = [], False
    u0_min = policy['bounds']['u0_min_abs']
    stopping = policy['stopping']
    first_bounds = attempt_bounds(bounds, x0, u0_min) if microlensing else bounds
    qlow, qhigh = ((first_bounds[0]-x0)/scales)[active], ((first_bounds[1]-x0)/scales)[active]

    def physical(q):
        return x0.at[active].set(x0[active] + q*scales[active])

    def reduced(q, *arguments):
        return f_muwe_jaxopt(physical(q), *arguments)

    def assess(x):
        value = float(objective(x, *args))
        gradient = np.asarray(jit_compute_gradient(x, *args))
        q = np.asarray(((x-x0)/scales)[active])
        pg = projected_gradient(q, gradient[active]*np.asarray(scales[active]),
                                np.asarray(qlow), np.asarray(qhigh))
        l2, pg_inf = float(np.linalg.norm(gradient[active])), float(np.max(np.abs(pg)))
        if not np.isfinite(value) or not np.isfinite(l2) or not np.isfinite(pg_inf):
            raise ValueError("Nonfinite MUWE or gradient")
        return dict(x=x, MUWE=value, L2_error=l2, projected_gradient_inf=pg_inf)

    initial = assess(x0)
    best = dict(initial, optimizer_success=False, selected_attempt=0,
                message="Finite initial model retained")
    current_number = 0

    def consider(candidate, number, success=False, message="Finite iterate retained"):
        nonlocal best
        # MUWE is the objective. A smaller gradient must never win over a lower MUWE.
        if (candidate['MUWE'] < best['MUWE']
                or (candidate['MUWE'] == best['MUWE']
                    and candidate['projected_gradient_inf'] <= best['projected_gradient_inf'])):
            best = dict(candidate, optimizer_success=success, selected_attempt=number, message=message)

    def callback(q):
        if deadline is not None:
            try:
                consider(assess(physical(q)), current_number)
            except ValueError:
                pass
            if time.monotonic() >= deadline:
                raise BudgetExceeded("Optional per-source time limit exhausted")

    factory = solver_factory or ScipyBoundedMinimize
    optimizer = factory(fun=reduced, method="l-bfgs-b", tol=tol, maxiter=maxiter,
                        callback=callback if deadline is not None else None,
                        **({'options': policy['solver']['options'].copy()} if policy['solver']['options'] else {}))
    starts = [x0]
    if microlensing:
        retry_seed = lc if seed is None else seed
        for values in distributed_retry_seeds(bounds, max_attempts, retry_seed, policy):
            start = x0
            # Keep the bounded Gaussian thetaE, t0 and tE estimates at every start.
            # All eleven parameters remain free during optimisation.
            for index, name in [(2,'u0'), (5,'piEN'), (6,'piEE')]:
                start = start.at[index].set(values[name])
            low, high = attempt_bounds(bounds, start, u0_min)
            start = jnp.clip(start, low, high)
            starts.append(start)

    stop_reason = 'all_starts'
    signs = set()
    since_improvement = 0
    for number, start in enumerate(starts, 1):
        if deadline is not None and time.monotonic() >= deadline:
            timed_out = True
            break
        if number > 1 and (not microlensing or not stopping['require_both_signs'] or signs == {-1, 1}):
            if (stopping['mode'] == 'legacy' and best['projected_gradient_inf'] <= gtol
                    and best['MUWE'] < stopping['muwe_below']):
                stop_reason = 'early_stop_muwe_gradient'
                break
            if stopping['mode'] == 'patience' and since_improvement >= stopping['patience']:
                stop_reason = 'early_stop_patience'
                break
        current_number = number
        local_bounds = attempt_bounds(bounds, start, u0_min) if microlensing else bounds
        qlow, qhigh = ((local_bounds[0]-x0)/scales)[active], ((local_bounds[1]-x0)/scales)[active]
        attempt = {"number": number, "initial_parameters": np.asarray(start),
                   "u0_branch": int(np.sign(start[2])) if microlensing else None,
                   "u0_bounds": [float(local_bounds[0][2]), float(local_bounds[1][2])]
                       if microlensing else None}
        if microlensing:
            signs.add(attempt['u0_branch'])
        previous_muwe = best['MUWE']
        attempt_started = time.monotonic()
        try:
            result = optimizer.run(((start-x0)/scales)[active], (qlow, qhigh), *args)
            x = physical(result.params)
            if (not np.all(np.isfinite(x))
                    or np.any(np.asarray(x[active]) < np.asarray(local_bounds[0][active])-1e-8)
                    or np.any(np.asarray(x[active]) > np.asarray(local_bounds[1][active])+1e-8)):
                raise ValueError("Solver returned out-of-bounds parameters")
            candidate = assess(x)
            success = bool(result.state.success)
            attempt.update(MUWE=candidate['MUWE'], L2_error=candidate['L2_error'],
                           final_parameters=np.asarray(x),
                           chi2=candidate['MUWE']**2*(len(t_obs)-len(active)),
                           projected_gradient_inf=candidate['projected_gradient_inf'],
                           optimizer_success=success, iterations=int(result.state.iter_num),
                           solver_status=int(result.state.status),
                           function_evaluations=getattr(result.state, 'num_fun_eval', None),
                           status='completed')
            consider(candidate, number, success, f"SciPy status {int(result.state.status)}; minimum MUWE selected")
        except BudgetExceeded as exc:
            timed_out = True
            attempt.update(message=str(exc), timed_out=True, optimizer_success=False, status='timeout')
        except Exception as exc:
            attempt.update(message=f"{type(exc).__name__}: {exc}", optimizer_success=False, status='error')
        attempt['elapsed_seconds'] = time.monotonic() - attempt_started
        attempts.append(attempt)
        since_improvement = (0 if previous_muwe - best['MUWE'] > stopping['min_improvement']
                             else since_improvement + 1)
        if timed_out:
            break
    best.update(attempts=attempts, budget_exhausted=timed_out, initial=x0,
                MUWE_0=initial['MUWE'], bounds=bounds, n_parameters=len(active),
                optimizer_center=np.asarray(x0), optimizer_scales=np.asarray(scales),
                retry_seed=lc if seed is None else seed,
                initial_diagnostics=initial, planned_starts=starts,
                stop_reason='source_timeout' if timed_out else stop_reason)
    return best



def fit_summary(result, detail, transit_ids):
    selected = result['selected_attempt']
    if selected == 0:
        start = detail['initial_diagnostics']['x']
        iterations = 0
    else:
        start = detail['planned_starts'][selected - 1]
        attempt = next(row for row in detail['attempts'] if row['number'] == selected)
        iterations = attempt.get('iterations')

    n_transits_used = None
    if transit_ids is not None:
        ids = np.asarray(transit_ids)
        if ids.shape == (result['n_ccd'],) and ids.dtype.kind in 'iu':
            n_transits_used = len(np.unique(ids))
    return dict(n_transits_used=n_transits_used, restarts=max(result['attempts'] - 1, 0),
                iterations=iterations, selected_start=list(map(float, start)))


def output_parameters(coefficients, params):
    """Convert the solver's native vector to the units in the result table."""
    ra, dec, u0, t0, te, pi_n, pi_e, pmra, pmdec, parallax, theta_e = coefficients
    ra0, dec0 = params["ra0"], params["dec0"]
    wrap = np.floor((params["ra"] - ra0 + 180.) / 360.) * 360.
    east_mas = (ra - ra0 - wrap) * np.cos(np.deg2rad(dec0)) * 3_600_000
    north_mas = (dec - dec0) * 3_600_000
    return dict(drac=float(east_mas), ddec=float(north_mas), pmrac_source=float(pmra),
                pmdec_source=float(pmdec), parallax=float(parallax), u0=float(u0),
                t0=float(Time(t0, format='jyear', scale='tcb').jd - 2450000.),
                tE=float(te * 365.25), piEE=float(pi_e), piEN=float(pi_n), thetaE=float(theta_e))


def fit_source(data, settings, microlensing=True, policy=BASELINE):
    settings.validate()
    started = time.monotonic()
    bounds = make_bounds(data, policy)
    u0_min = policy['bounds']['u0_min_abs']
    seed = data.source_id + policy['starts']['seed_offset']
    x0 = data.catalogue_x.copy()
    gaussian_details = None
    if microlensing:
        initial = policy['starts']['initial']
        x0[2], x0[5], x0[6] = initial['u0'], initial['piEN'], initial['piEE']
        gaussian = policy['starts']['gaussian']
        theta, t0_jd, te_days = estimate_lensing_gauss(
            data.lc_id, data.t_obs, data.phi_obs, data.w, data.w_5p, data.residual, gaussian['sigma_threshold'],
            num_bins=gaussian['bins'], max_attempts=gaussian['max_attempts'],
            t0_bounds=(float(bounds[0][3]), float(bounds[1][3])), reference_epoch=data.params['refEpoch'],
            duration_bounds=(float(bounds[0][4]), float(bounds[1][4])), rng=np.random.default_rng(seed))
        x0[3] = Time(t0_jd+2450000., format='jd', scale='tcb').jyear
        x0[4], x0[10] = te_days/365.25, theta
        gaussian_details = dict(thetaE_mas=float(theta), t0_jd_minus_2450000=float(t0_jd), tE_days=float(te_days))
        x0 = np.clip(x0, np.asarray(bounds[0]), np.asarray(bounds[1]))
        if abs(x0[2]) < u0_min:
            x0[2] = -u0_min if x0[2] < 0 else u0_min
    else:
        x0[10] = 0.
        active = [0, 1, 7, 8, 9]
        x0[active] = np.clip(x0[active], np.asarray(bounds[0])[active], np.asarray(bounds[1])[active])
    best = optimize_(choose_minimizer_global, data.lc_id, None, x0, bounds, *model_arguments(data, microlensing),
                     max_attempts=settings.max_retries, tol=settings.tol, maxiter=settings.maxiter,
                     max_seconds=settings.max_seconds, microlensing=microlensing, gtol=settings.gtol,
                     seed=seed, policy=policy)
    x = np.asarray(best['x'])
    n, k = len(data.w), best['n_parameters']
    fitted = output_parameters(x, data.params)
    if not microlensing:
        fitted.update(dict.fromkeys(('u0', 't0', 'tE', 'piEE', 'piEN', 'thetaE')))
    boundary = boundary_flags(x, bounds, microlensing, u0_min)
    converged = best['projected_gradient_inf'] <= settings.gtol
    row = dict(sourceId=str(data.source_id), lc_id=data.lc_id, status='converged' if converged else 'not_converged',
               message=best['message'], n_ccd=n, ra=x[0], dec=x[1],
               t0_jyear_tcb=x[3] if microlensing else None,
               **{name: value for name, value in fitted.items() if name not in ("drac", "ddec")},
               MUWE=best['MUWE'], MUWE_0=best['MUWE_0'], catalogue_UWE=np.sqrt(np.sum((data.residual/data.error)**2)/(n-5)),
               chi2=best['MUWE']**2*(n-k), chi2_initial=best['MUWE_0']**2*(n-k), n_parameters=k,
               converged=converged, optimizer_success=best['optimizer_success'],
               projected_gradient_inf=best['projected_gradient_inf'], raw_gradient_l2=best['L2_error'], L2_error=best['L2_error'],
               boundary_flags=';'.join(boundary), attempts=len(best['attempts']), max_retries=settings.max_retries,
               budget_exhausted=best['budget_exhausted'], elapsed_seconds=time.monotonic()-started,
               implementation=IMPLEMENTATION, legacy_l2_pass=best['L2_error'] < l2_error_lim,
               gtol=settings.gtol, selected_attempt=best['selected_attempt'])
    args = model_arguments(data, microlensing)
    photo = dict(args[-2], ra=x[0], dec=x[1], u0=x[2], t0=x[3], tE=x[4], piEN=x[5], piEE=x[6],
                 pmrac_source=x[7], pmdec_source=x[8], parallax=x[9], thetaE=x[10])
    prediction = np.asarray(model_prediction(args[0], args[2], args[4], photo, args[-1]))
    reported_bounds = attempt_bounds(bounds, x, u0_min) if microlensing else bounds
    detail = dict(result=row, settings=asdict(settings), attempts=best['attempts'],
                  parameter_names=PARAM_NAMES, fitted_internal_parameters=x, initial_internal_parameters=x0,
                  gaussian_initialisation=gaussian_details, stop_reason=best['stop_reason'],
                  initial_diagnostics=best['initial_diagnostics'], planned_starts=best['planned_starts'],
                  bounds={'lower':np.asarray(reported_bounds[0]),'upper':np.asarray(reported_bounds[1])},
                  search_envelope={'lower':np.asarray(bounds[0]),'upper':np.asarray(bounds[1])},
                  constraint_policy=dict(
                      source_astrometry='five unbounded tangent-plane coefficients; catalogue used only for starts',
                      thetaE=policy['bounds']['thetaE_mas'],
                      u0_intervals=[[policy['bounds']['u0'][0], -u0_min], [u0_min, policy['bounds']['u0'][1]]],
                      u0_search='each attempt stays in its starting branch; early stopping may skip other branches',
                      t0_padding_julian_years=policy['bounds']['t0_padding_years'],
                      parallax={'piEN': policy['bounds']['piEN'], 'piEE': policy['bounds']['piEE']},
                      lukasz_parallax_amplitude_bounds=[PIE_MIN, PIE_MAX],
                      exact_lukasz_parameter_domain=False,
                      event_frame='original heliocentric convention retained; numeric ranges do not equate frames'),
                  implementation=IMPLEMENTATION, lens_frame='heliocentric (original jaxtromet convention)',
                  time_frame='TCB Julian year', uncertainty_model='supplied CCD uncertainties; no jitter/rescaling',
                  model='original jaxtromet dark unblended point lens with DR4 observer/reference adapter',
                  negative_parallax_policy='Signed astrometric coefficient; no physical distance inferred',
                  source_position_representation='unbounded affine coefficients internally; east and north mas in the result',
                  retry_selection='minimum finite MUWE, including initial model; residual-derived thetaE/t0/tE starts retained; only u0/piEN/piEE retry starts vary',
                  residual_start_policy=dict(retained_parameters=['thetaE_mas', 't0_jyear_tcb', 'tE_year'],
                                             starting_values='same bounded Gaussian estimates as first attempt',
                                             freely_optimised=True,
                                             varied_retry_parameters=['u0', 'piEN', 'piEE']),
                  retry_seed=best['retry_seed'], optimizer_center=best['optimizer_center'],
                  optimizer_scales=best['optimizer_scales'],
                  optimizer_coordinates='source-position offsets in mas; other units unchanged',
                  convergence_rule='projected-gradient infinity norm in optimiser coordinates <= gtol',
                  legacy_l2_threshold=l2_error_lim)
    row.update(fit_summary(row, detail, getattr(data, 'transit_ids', None)))
    start = output_parameters(row['selected_start'], data.params)
    result = dict(row, **fitted, selected_start=[start[name] for name in FIT_PARAMETER_COLUMNS])
    return {name: result[name] for name in RESULT_COLUMNS}, detail, prediction


def json_safe(value):
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (np.ndarray, jax.Array)):
        return json_safe(np.asarray(value).tolist())
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        # Explicit strings preserve truly unbounded intervals in standard JSON.
        # NumPy float conversion in the shared analysis helpers accepts them.
        return None if math.isnan(value) else ("Infinity" if value > 0 else "-Infinity")
    return value

def append_results(path, results, pilot_results=None, *, columns=RESULT_COLUMNS):
    # run.sh reuses slot CSVs between jobs. Lock and append; never truncate
    # another source's results, including legacy mode='w'. Use a new run dir.
    import fcntl
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", newline="") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        handle.seek(0)
        fields = tuple(next(csv.reader(handle), columns))
        if fields in (PILOT_RESULT_COLUMNS, LEGACY_RESULT_COLUMNS):
            if pilot_results is not None:
                results = pilot_results
            elif any("drac" in row or "ddec" in row for row in results):
                raise ValueError("Use a new CSV for the point 11 result schema")
        elif fields != columns:
            raise ValueError(f"Unrecognized results header in {path}")
        handle.seek(0, os.SEEK_END)
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        if handle.tell() == 0:
            writer.writeheader()
        writer.writerows(csv_result(json_safe(row)) for row in results)
        handle.flush()
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("legacy", nargs="*", help="Optional: input_file input_dir output_csv mode cpu_id microlensing")
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--source-id", action="append")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument("--five-parameter-only", action="store_true")
    parser.add_argument("--config", default=BASELINE_PATH, type=Path)
    for key, default in asdict(Settings()).items():
        parser.add_argument("--" + key.replace("_", "-"), type=float if default is None else type(default))
    args = parser.parse_args(argv)
    policy = load_config(args.config)
    jax.config.update('jax_platforms', policy['backend'].replace('gpu', 'cuda'))
    settings = Settings.from_config(policy)
    for key, default in asdict(settings).items():
        override = getattr(args, key)
        environment = os.environ.get("GAME_" + key.upper())
        if override is not None:
            setattr(settings, key, override)
        elif environment is not None:
            setattr(settings, key, (float if default is None else type(default))(environment))
    settings.validate()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    legacy_csv = None
    if args.legacy:
        if len(args.legacy) != 6 or args.input_dir or args.output_dir:
            parser.error("Expected six legacy arguments or native --input-dir/--output-dir")
        file, directory, csv_file, mode, cpu_id, micro = args.legacy
        if mode not in ("a", "w") or cpu_id != "0" or micro not in ("True", "False"):
            parser.error("Legacy arguments require a/w, CPU ID 0, and True/False")
        args.input_dir, legacy_csv = Path(directory), Path(csv_file)
        args.output_dir = legacy_csv.parent
        microlensing = micro == "True"
        paths = [Path(file)]
    else:
        if not args.input_dir or not args.output_dir:
            parser.error("--input-dir and --output-dir are required")
        if args.output_dir.exists() and any(args.output_dir.iterdir()):
            parser.error("Choose an empty output directory to preserve earlier runs")
        microlensing = not args.five_parameter_only
        paths = sorted(args.input_dir.glob("gaia_lpc_*.parquet"))
    if not paths:
        parser.error("No input Parquet files found")
    parameter_path = args.input_dir / "params.csv"
    parameters = load_parameters(parameter_path)
    requested = set()
    for item in args.source_id or []:
        if not item.isdigit():
            parser.error("--source-id must be an exact integer")
        requested.add(int(item))
    selected, found = [], set()
    for path in paths:
        ids = pq.read_table(path, columns=["sourceId"])["sourceId"].unique().to_pylist()
        if not requested or any(sid in requested for sid in ids):
            selected.append(path)
            found.update(ids)
    if requested - found:
        parser.error(f"Source IDs absent from input dataset: {sorted(requested - found)}")
    if args.limit:
        selected = selected[:args.limit]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results, pilot_results = [], []
    for index, path in enumerate(selected, 1):
        sid = pq.read_table(path, columns=["sourceId"])["sourceId"][0].as_py()
        try:
            data = read_observations(path, parameters)
            if args.validate_only:
                difference = validate_observations(data)
                row = {"sourceId": str(sid), "lc_id": data.lc_id, "status": "validated",
                       "n_ccd": len(data.w), "parallax": data.params["parallax"],
                       "message": f"jaxtromet catalogue prediction verified; max difference {difference:.3g} mas", "implementation": IMPLEMENTATION}
                detail, prediction = {"result": row, "settings": asdict(settings)}, None
            else:
                row, detail, prediction = fit_source(data, settings, microlensing, policy)
            if args.save_predictions and prediction is not None:
                original = pq.read_table(path)
                original = original.append_column("w_model", pa.array(prediction))
                original = original.append_column("fitResidual", pa.array(data.w - prediction))
                pq.write_table(original, args.output_dir / f"{sid}_prediction.parquet")
        except MissingParameters as exc:
            row = {"sourceId": str(sid), "status": "skipped_missing_parameters", "message": str(exc)}
            detail = {"result": row}
        except Exception as exc:
            row = {"sourceId": str(sid), "status": "error", "message": f"{type(exc).__name__}: {exc}"}
            detail = {"result": row}
        detail.update(implementation=IMPLEMENTATION, params_sha256=hashlib.sha256(parameter_path.read_bytes()).hexdigest(),
                      minimizer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        (args.output_dir / f"{sid}_fit.json").write_text(json.dumps(json_safe(detail), indent=2, allow_nan=False) + "\n")
        results.append(row)
        pilot_results.append(detail["result"])
        print(f"[{index}/{len(selected)}] {sid}: {row['status']} "
              f"MUWE={row.get('MUWE', '')} attempts={detail['result'].get('attempts', 0)}", flush=True)
    append_results(legacy_csv or args.output_dir / "results.csv", results, pilot_results,
                   columns=VALIDATION_COLUMNS if args.validate_only else RESULT_COLUMNS)
    return int(any(row["status"] == "error" for row in results))

if __name__ == "__main__":
    sys.exit(main())
