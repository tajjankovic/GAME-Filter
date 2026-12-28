"""Public SciPy API. Optional scalar C++ kernel or NumPy with bounded blocks."""
import ctypes as ct
from functools import lru_cache
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from .native import D


@lru_cache(maxsize=1)
def kernel():
    try:
        lib = ct.CDLL(str(Path(__file__).with_name("libgame_profile.so")))
        lib.compute.argtypes = [ct.c_int, ct.c_int, D, D, ct.c_double, ct.c_int, D]
        lib.compute.restype = None
        return lib
    except (OSError, AttributeError):
        return None


def numpy_score(data, v, grad=False):
    """Project the lens template off the five weighted astrometric columns."""
    t, c, s, al, ac, inv, null = data[:, :7].T
    q = data[:, 7:]
    out = np.zeros((len(v), 7))
    size = max(1, min(256, 200000 // len(t)))
    for k in range(0, len(v), size):
        block = v[k:k+size]
        dst = out[k:k+size]
        t0, te, u, p, phi = block.T[:, :, None]
        cs, sn = np.cos(phi), np.sin(phi)
        a, b = c*cs+s*sn, s*cs-c*sn
        x, y, z = (t-t0)/te, p*(a*al+b*ac), p*(b*al-a*ac)
        tau, beta = x+y, u+z
        den = tau*tau + beta*beta + 2.
        lens = (-a*tau-b*beta)*inv/den
        proj = lens - (lens @ q) @ q.T
        norm = np.einsum("ij,ij->i", proj, proj)
        dot = proj @ null
        th = np.maximum(0., np.divide(dot, norm, out=np.zeros_like(dot), where=norm>0))
        dst[:,0], dst[:,1] = th*(th*norm-2*dot), th
        if grad:
            h = th[:,None]
            m = 2*h*(null-h*proj)/den
            gt = m*(a*inv+2*tau*lens)
            gb = m*(b*inv+2*beta*lens)
            dst[:,2:] = np.stack([r.sum(axis=1) for r in (
                -gt/te, -x*gt, u*gb, y*gt+z*gb, z*gt-y*gb+m*inv*(b*tau-a*beta))], axis=1)
    return out


def refine(fit, starts):
    """Same five coordinates and box constraints as the compiled loop."""
    b = fit.cfg["bounds"]
    result = []
    for v in starts:
        center, te, u, p, phi = map(float,v)
        sign = math.copysign(1.,u)
        scale = min(max(te,2.),400.)

        def factor(angle):
            return max(abs(math.sin(angle)), abs(math.cos(angle)))

        x0 = [0., math.log(te), math.log(abs(u)), math.log(p*factor(phi)), phi]
        bounds = [((fit.lo-center)/scale, (fit.hi-center)/scale),
                  tuple(map(math.log,b["tE_days"])), tuple(map(math.log,b["abs_u0"])),
                  (b["log_pi_floor"], math.log(b["max_abs_pi_component"])), (None,None)]

        def unpack(x):
            return np.array([center+x[0]*scale, math.exp(x[1]), sign*math.exp(x[2]),
                             math.exp(x[3])/factor(x[4]), x[4]])

        def objective(x):
            val, _, g0, g1, g2, g3, g4 = fit.score(unpack(x),grad=True)[0]
            c, s = math.cos(x[4]), math.sin(x[4])
            g4 += g3*(s/c if abs(c)>=abs(s) else -c/s)
            return val, np.array([scale*g0,g1,g2,g3,g4])

        ans = minimize(objective,x0,jac=True,bounds=bounds,method="L-BFGS-B",
                       options=dict(fit.cfg["solver"]))
        point = unpack(ans.x)
        val, grad = objective(ans.x)
        th = fit.score(point,grad=True)[0,1]
        result.append([*point, ans.nit, ans.nfev, ans.success, val, th, np.linalg.norm(grad)])
    out = np.array(result)
    if not np.isfinite(out).all():
        raise FloatingPointError("Nonfinite portable optimizer result")
    return out
