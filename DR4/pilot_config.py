"""Load and validate the run settings independently of the JAX backend."""
import json
import math
from pathlib import Path

BASELINE_PATH = Path(__file__).resolve().parent / "configs" / "v14_baseline.json"
COMPONENTS = ("u0", "piEN", "piEE")
BOUND_NAMES = ("ra_deg", "dec_deg", "u0", "tE_days", "piEN", "piEE",
               "pmra", "pmdec", "parallax_mas", "thetaE_mas")


def number(value, name, minimum=None):
    if (type(value) not in (int, float) or not math.isfinite(value)
            or (minimum is not None and value < minimum)):
        raise ValueError(f"Invalid {name}: {value!r}")


def integer(value, name, minimum):
    if type(value) is not int or value < minimum:
        raise ValueError(f"Invalid {name}: {value!r}")


def keys(obj, expected, name):
    if not isinstance(obj, dict) or set(obj) != set(expected):
        raise ValueError(f"{name} must contain {', '.join(expected)}")


def component_start(values, bounds):
    keys(values, COMPONENTS, "Start")
    for name in COMPONENTS:
        number(values[name], name)
        low, high = bounds[name]
        if not low <= values[name] <= high:
            raise ValueError(f"{name} start outside bounds")
    if values["piEN"] == values["piEE"] == 0:
        raise ValueError("Both parallax components are zero in a start")


def load_config(path):
    cfg = json.loads(Path(path).read_bytes())
    keys(cfg, ("schema_version", "purpose", "record_attempts", "backend",
               "bounds", "starts", "solver", "stopping"), "Config")
    if cfg["schema_version"] != 1 or cfg["backend"] not in ("cpu", "gpu"):
        raise ValueError("Expected config schema 1 and cpu or gpu backend")
    if cfg["purpose"] not in ("baseline", "reference", "tuning", "production"):
        raise ValueError("Unknown run purpose")
    if type(cfg["record_attempts"]) is not bool or (
            cfg["purpose"] != "production" and not cfg["record_attempts"]):
        raise ValueError("Baseline, reference and tuning runs require attempt recording")

    bounds = cfg["bounds"]
    keys(bounds, (*BOUND_NAMES, "u0_min_abs", "t0_padding_years"), "bounds")
    for name in BOUND_NAMES:
        interval = bounds[name]
        if not isinstance(interval, list) or len(interval) != 2:
            raise ValueError(f"Expected a pair for {name}")
        low, high = interval
        if low is not None:
            number(low, f"{name} lower bound")
        if high is not None:
            number(high, f"{name} upper bound")
        if low is not None and high is not None and low >= high:
            raise ValueError(f"Empty interval for {name}")
    for name in (*COMPONENTS, "tE_days"):
        if None in bounds[name]:
            raise ValueError(f"{name} requires finite bounds")
    number(bounds["u0_min_abs"], "u0_min_abs", 1e-15)
    number(bounds["t0_padding_years"], "t0_padding_years", 0)
    if (not bounds["u0"][0] < -bounds["u0_min_abs"] < bounds["u0_min_abs"] < bounds["u0"][1]
            or bounds["tE_days"][0] <= 0 or bounds["thetaE_mas"][0] is None
            or bounds["thetaE_mas"][0] < 0):
        raise ValueError("Invalid impact-parameter branches, duration or Einstein radius bounds")

    starts = cfg["starts"]
    kind = starts.get("scheme")
    if kind not in ("v14_stratified", "ordered"):
        raise ValueError("Unknown starting scheme")
    keys(starts, ("scheme", "max_retries", "seed_offset", "initial", "gaussian",
                  "axes" if kind == "v14_stratified" else "ordered"), "starts")
    integer(starts["max_retries"], "max_retries", 0)
    integer(starts["seed_offset"], "seed_offset", 0)
    component_start(starts["initial"], bounds)
    gaussian = starts["gaussian"]
    keys(gaussian, ("bins", "max_attempts", "sigma_threshold"), "Gaussian starts")
    integer(gaussian["bins"], "Gaussian bins", 2)
    integer(gaussian["max_attempts"], "Gaussian attempts", 1)
    number(gaussian["sigma_threshold"], "sigma_threshold", 0)
    if kind == "ordered":
        if len(starts["ordered"]) < starts["max_retries"]:
            raise ValueError("Ordered start list shorter than max_retries")
        for values in starts["ordered"]:
            component_start(values, bounds)
    else:
        keys(starts["axes"], COMPONENTS, "Retry axes")
        for name, (low, high, count) in starts["axes"].items():
            number(low, f"{name} start minimum")
            number(high, f"{name} start maximum")
            integer(count, f"{name} axis length", 2)
            if not bounds[name][0] <= low < high <= bounds[name][1]:
                raise ValueError(f"{name} start axis outside bounds")

    solver = cfg["solver"]
    keys(solver, ("maxiter", "tol", "options"), "solver")
    integer(solver["maxiter"], "maxiter", 1)
    number(solver["tol"], "solver tol", 1e-30)
    for name, value in solver["options"].items():
        if name in ("maxfun", "maxls", "maxcor"):
            integer(value, name, 1)
        elif name in ("ftol", "gtol"):
            number(value, name, 0)
        else:
            raise ValueError(f"Unsupported SciPy option {name}")

    stop = cfg["stopping"]
    keys(stop, ("mode", "muwe_below", "projected_gtol", "require_both_signs",
                "patience", "min_improvement"), "stopping")
    if (stop["mode"] not in ("legacy", "disabled", "patience")
            or type(stop["require_both_signs"]) is not bool):
        raise ValueError("Invalid stopping policy")
    if cfg["purpose"] == "reference" and stop["mode"] != "disabled":
        raise ValueError("Reference runs require across-start early stopping disabled")
    number(stop["muwe_below"], "early-stop MUWE", 1e-30)
    number(stop["projected_gtol"], "GAME gtol", 1e-30)
    number(stop["min_improvement"], "minimum MUWE improvement", 0)
    integer(stop["patience"], "patience", 1)
    return cfg


BASELINE = load_config(BASELINE_PATH)
