"""SciPy 1.12 / Linux x86-64 bridge for the v2 CPU path."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import platform
import sys
import numpy as np
import scipy
from . import config

D = np.ctypeslib.ndpointer(np.float64, ndim=2, flags=('C_CONTIGUOUS','ALIGNED'))

@lru_cache(maxsize=1)
def _load():
    if (scipy.__version__ != '1.12.0' or sys.platform != 'linux' or
        platform.machine() != 'x86_64' or sys.implementation.name != 'cpython'):
        raise RuntimeError("The native backend requires CPython, Linux x86-64 and scipy==1.12.0")
    flags = np.core._multiarray_umath.__cpu_features__
    if not (flags.get("AVX2") and flags.get("FMA3")):
        raise RuntimeError("The CPU backend needs AVX2 and FMA3. Rebuild locally on a supported CPU.")
    from scipy.optimize import _lbfgsb
    if _lbfgsb.types.intvar.dtype != np.dtype('int32') or not hasattr(_lbfgsb.setulb, '_cpointer'):
        raise RuntimeError("Unsupported setulb ABI. Expected SciPy f2py with 32-bit integers.")
    # Keep both the module and its capsule alive for as long as the pointer is used.
    capsule = _lbfgsb.setulb._cpointer
    get_pointer = ct.pythonapi.PyCapsule_GetPointer
    get_pointer.argtypes = [ct.py_object,ct.c_char_p]
    get_pointer.restype = ct.c_void_p
    step = get_pointer(capsule,None)
    lib = ct.CDLL(str(Path(__file__).with_name('libgame_cpu.so')))
    lib.batch_refine_v2.argtypes = [ct.c_void_p,ct.c_int,D,ct.c_int,D,ct.c_double,ct.c_double,D,D]
    lib.batch_refine_v2.restype = ct.c_int
    lib.compute.argtypes = [ct.c_int,ct.c_int,D,D,ct.c_double,ct.c_int,D]
    lib.compute.restype = None
    lib.screen4.argtypes = [ct.c_int,ct.c_int,D,D,D]
    lib.screen4.restype = None
    lib.draw14.argtypes = [np.ctypeslib.ndpointer(np.uint32, shape=shape, flags=('C_CONTIGUOUS','ALIGNED'))
                           for shape in ((7,), (7,30))] + [D]
    lib.draw14.restype = None
    lib.choose16.argtypes = [D, D, np.ctypeslib.ndpointer(np.int32, shape=(16,), flags=('C_CONTIGUOUS','ALIGNED'))]
    lib.choose16.restype = ct.c_int
    return lib,step,capsule

def draw(engine):
    z = np.empty((7, 16384))
    _load()[0].draw14(engine._shift, engine._sv, z)
    return z.T

def choose(trials, scores):
    if trials.shape != (16384, 5) or scores.shape != (16384,):
        return None
    scores = np.ascontiguousarray(scores, dtype=np.float64)
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite trial scores")
    out = np.empty(16, dtype=np.int32)
    if _load()[0].choose16(trials, scores[:,None], out):
        return out.tolist()
    return None

def screen(data, trials):
    if data.shape[1:]!=(12,) or trials.shape[1:]!=(5,):
        raise ValueError('Invalid data or trial shape')
    result=np.empty((len(trials),1))
    _load()[0].screen4(len(data),len(trials),data,trials,result)
    return result[:,0]

def refine(data, starts, lo, hi, cfg=None):
    data = np.require(data, dtype=np.float64, requirements=['A','C'])
    starts = np.require(starts, dtype=np.float64, requirements=['A','C'])
    if (data.ndim != 2 or data.shape[1]!=12 or not len(data) or starts.ndim!=2 or
        starts.shape[1]!=5 or not len(starts) or not np.isfinite(starts).all() or
        not np.isfinite(data).all() or not (np.isfinite([lo,hi]).all() and lo<hi) or
        np.any(starts[:,1]<=0) or np.any(starts[:,2]==0) or np.any(starts[:,3]<=0)):
        raise ValueError('Invalid weighted CCD matrix or initial geometry')
    out = np.empty((len(starts),11))
    lib,step,_ = _load()
    opts = np.array([config.options(config.default() if cfg is None else cfg)], dtype=float)
    status = lib.batch_refine_v2(step,len(data),data,len(starts),starts,lo,hi,opts,out)
    if status or not np.isfinite(out).all():
        raise FloatingPointError(f'Native minimization failed at start {status}')
    return out

def resolve(name="auto"):
    if name not in ("auto", "native", "portable"):
        raise ValueError(f"Unknown backend {name}")
    if name != "portable":
        try:
            _load()
            return "native"
        except (RuntimeError, OSError, AttributeError, ImportError) as exc:
            if name == "native":
                raise RuntimeError(f"Native backend unavailable: {exc}") from exc
    return "portable"
