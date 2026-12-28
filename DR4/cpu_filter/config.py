"""Validated v2 settings, separate from the optional v1 JAX configuration."""
from functools import lru_cache
import json
import math
from pathlib import Path

BASELINE = Path(__file__).resolve().parents[1] / "configs" / "baseline.json"


def _keys(data, expected):
    if not isinstance(data, dict) or set(data) != set(expected.split()):
        raise ValueError(f"Expected exactly these configuration keys: {expected}")


def _number(value):
    return type(value) in (float, int) and math.isfinite(value)


def validate(cfg):
    _keys(cfg, "schema_version bounds search solver")
    if cfg["schema_version"] != 2:
        raise ValueError("Expected v2 configuration")
    b, s, q = (cfg[k] for k in ("bounds", "search", "solver"))
    _keys(b, "t0_padding_years tE_days abs_u0 max_abs_pi_component log_pi_floor")
    _keys(s, "seed_offsets trials_per_search abs_u0_start duration_breaks_days "
             "min_parallax_start focused_tE_days focused_pi_magnitude t0_visit_radius_tE separation")
    _keys(q, "maxiter maxfun maxls gtol ftol")
    for group in (b, s, q):
        for key, v in group.items():
            if not all(_number(x) for x in (v if isinstance(v, list) else [v])):
                raise ValueError(f"Nonfinite or nonnumeric {key}")
    for key in ("maxiter", "maxfun", "maxls"):
        if type(q[key]) != int or not 1 <= q[key] < 2**31:
            raise ValueError(f"Invalid {key}")
    n, seeds = s["trials_per_search"], s["seed_offsets"]
    if type(n) != int or not 256 <= n <= 2**20 or n & (n-1):
        raise ValueError("Trials must be a power of two in [256, 1048576]")
    if (not isinstance(seeds, list) or not seeds or len(set(seeds)) != len(seeds)
            or any(type(x) != int or not 0 <= x < 2**31 for x in seeds)):
        raise ValueError("Use distinct nonnegative integer seed offsets")
    for pair in (b["tE_days"], b["abs_u0"], s["focused_tE_days"], s["focused_pi_magnitude"]):
        if not isinstance(pair, list) or len(pair) != 2 or not 0 < pair[0] < pair[1]:
            raise ValueError("Invalid range")
    breaks = s["duration_breaks_days"]
    if not isinstance(breaks, list) or len(breaks) != 3:
        raise ValueError("Three duration breaks required")
    lo, hi = b["tE_days"]
    edges = [lo, *breaks, hi]
    pmax = b["max_abs_pi_component"]
    sep = s["separation"]
    if (not all(x < y for x,y in zip(edges, edges[1:]))
            or not lo <= s["focused_tE_days"][0] < s["focused_tE_days"][1] <= hi
            or not b["abs_u0"][0] <= s["abs_u0_start"] <= b["abs_u0"][1]
            or not -700 < b["log_pi_floor"] < math.log(pmax)
            or not math.exp(b["log_pi_floor"]) <= s["min_parallax_start"] < pmax
            or not math.sqrt(2)*math.exp(b["log_pi_floor"]) <= s["focused_pi_magnitude"][0]
            or s["focused_pi_magnitude"][1] > pmax
            or b["t0_padding_years"] < 0 or s["t0_visit_radius_tE"] < 0
            or len(sep) != 3 or min(sep[:2]) < 0 or not -1 <= sep[2] <= 1
            or min(q["ftol"], q["gtol"]) <= 0):
        raise ValueError("Inconsistent bounds, starts, separation or tolerances")
    return cfg


def load_config(path=BASELINE):
    try:
        return validate(json.loads(Path(path).read_text()))
    except (TypeError, OverflowError) as exc:
        raise ValueError("Malformed numeric configuration") from exc


@lru_cache(maxsize=1)
def default():
    return load_config()


def options(cfg):
    b, q = cfg["bounds"], cfg["solver"]
    return (*b["tE_days"], *b["abs_u0"], b["log_pi_floor"], b["max_abs_pi_component"],
            q["maxiter"], q["maxfun"], q["maxls"], q["ftol"], q["gtol"])
