"""CSV schema shared by the batch and single-source entry points."""

import json


LEGACY_RESULT_COLUMNS = (
    "sourceId", "lc_id", "status", "message", "n_ccd", "ra", "dec", "u0", "t0", "tE",
    "t0_jyear_tcb", "piEN", "piEE", "pmrac_source", "pmdec_source", "parallax", "thetaE",
    "MUWE", "MUWE_0", "catalogue_UWE", "chi2", "chi2_initial", "n_parameters",
    "converged", "optimizer_success", "projected_gradient_inf", "raw_gradient_l2",
    "boundary_flags", "attempts", "max_retries", "budget_exhausted", "elapsed_seconds",
    "L2_error", "implementation", "legacy_l2_pass", "gtol", "selected_attempt",
)

RESULT_COLUMNS = (*LEGACY_RESULT_COLUMNS, 'n_transits_used', 'restarts', 'iterations', 'selected_start')


def csv_result(row):
    start = row.get('selected_start')
    if start is None:
        return row
    return dict(row, selected_start=json.dumps(start, allow_nan=False))
