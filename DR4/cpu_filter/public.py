"""Fit one source from the pilot's prepared public DR4 CCDs."""
import numpy as np
from time import perf_counter
from result_schema import FIT_PARAMETER_COLUMNS as PARAMS, RESULT_COLUMNS as COLUMNS
from .solver import Fit, geometry

CCDS = ('sourceId', 'transitId', 'theta', 'elapsedNanoSecs', 'obs_time_bary_corr',
        'w', 'wError', 'varpiFactorAl', 'varpiFactorAc', 'used_by_agis_al')
def boundaries(fit, row):
    """Report each active box edge. Flags never alter fit selection."""
    b = fit.b
    p = b["max_abs_pi_component"]
    edges = {"abs_u0": b["abs_u0"], "tE": b["tE_days"], "t0": (fit.lo, fit.hi),
             "piEE": (-p, p), "piEN": (-p, p), "thetaE": (0., None),
             "max_abs_pi": (np.exp(b["log_pi_floor"]), None)}
    values = dict(row, abs_u0=abs(row["u0"]), max_abs_pi=max(abs(row["piEE"]), abs(row["piEN"])))
    return "|".join(f"{key}_{side}" for key, limits in edges.items()
                    for side, value in zip(("lower", "upper"), limits)
                    if value is not None and np.isclose(values[key], value, rtol=1e-8,
                        atol=0 if key == "max_abs_pi" else 1e-10))


def exact_id(value):
    text = str(value)
    if not (text.isascii() and text.isdecimal() and 0 < int(text) < 2**63):
        raise ValueError("Expected a positive signed 64-bit decimal source ID")
    return int(text)


def from_ccds(source_id, ref_epoch, table, *, cfg=None, backend="auto"):
    """Use every prepared row. Times are ns from JD 2455197.5 TCB at Gaia."""
    i = exact_id(source_id)
    if any(table[k].null_count for k in CCDS) or len(table) <= 11:
        raise ValueError("Missing or insufficient CCDs")
    sid, tr, theta, ns, corr, w, err, al, ac, agis = [table[k].to_numpy() for k in CCDS]
    if (sid.dtype.kind not in 'iu' or tr.dtype.kind not in 'iu' or
            not (sid == i).all() or agis.dtype.kind != 'b' or not agis.all()):
        raise ValueError("Expected exact IDs for one source and only AGIS-selected rows")
    theta, ns, corr, w, err, al, ac = arrays = [
        np.asarray(a, dtype='d') for a in (theta, ns, corr, w, err, al, ac)]
    epoch = float(ref_epoch)
    if not (np.isfinite(epoch) and np.isfinite(arrays).all() and (err > 0).all()):
        raise ValueError("Invalid reference epoch, CCD value or uncertainty")
    year = 2010. + ns / 31557600e9 + corr / 31557600e9
    t = 1545 + (year - 2000.) * 365.25
    dt = year - epoch
    c, s = np.cos(np.deg2rad(theta)), np.sin(np.deg2rad(theta))
    design = np.column_stack([s, c, dt*s, dt*c, al]) / err[:, None]
    return Fit(i, (tr, t, c, s, w/err, err, al, ac, design), cfg=cfg, backend=backend)


def fit_source(source_id, ref_epoch, table, *, diagnostics=False, cfg=None, backend="auto", summary=None):
    """Return one 21-field dict, or (dict, attempt records) for testing."""
    fit = from_ccds(source_id, ref_epoch, table, cfg=cfg, backend=backend)
    started = perf_counter()
    best, (indices, starts, opt, reports), _ = fit.run()
    selected = best['best_attempt']
    first = fit.report(starts[0])
    start = fit.report(starts[selected]) if selected else first
    denom = 2 * (fit.n-11) * best['MUWE']
    row = dict(sourceId=fit.i, **{k: float(best[k]) for k in PARAMS},
               MUWE_0=float(first['MUWE']), MUWE=float(best['MUWE']),
               L2_error=float(opt[selected, 10]/denom) if denom else None,
               iterations=best['iterations'], restarts=len(indices)-1,
               n_transits_used=int(np.unique(fit.tr).size), n_ccd=fit.n,
               selected_start=[float(start[k]) for k in PARAMS],
               status='converged' if best['success'] else 'not_converged')
    if summary is not None:
        summary.update(sourceId=fit.i, selected_attempt=selected, elapsed_seconds=perf_counter()-started,
                       boundary_flags=boundaries(fit, row),
                       message="L-BFGS-B termination successful" if best["success"] else "L-BFGS-B did not converge")
    if not diagnostics:
        return row
    records = []
    for j, r in enumerate(reports):
        records.append(dict(sourceId=fit.i, search=j//16, attempt=j%16, trial=int(indices[j]),
                            seed=fit.i+fit.search["seed_offsets"][j//16], selected=j == selected,
                            nit=int(opt[j, 5]), neval=int(opt[j, 6]), success=bool(opt[j, 7]),
                            **{'start_'+k: v for k, v in geometry(starts[j]).items()},
                            **{k: float(r[k]) for k in (*PARAMS, 'chi2', 'MUWE')}))
    return row, records
