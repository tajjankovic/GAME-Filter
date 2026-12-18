"""Column order shared by the batch export and the legacy v14 entry point."""

RESULT_COLUMNS = (
    "sourceId", "lc_id", "status", "message", "n_ccd", "ra", "dec", "u0", "t0", "tE",
    "t0_jyear_tcb", "piEN", "piEE", "pmrac_source", "pmdec_source", "parallax", "thetaE",
    "MUWE", "MUWE_0", "catalogue_UWE", "chi2", "chi2_initial", "n_parameters",
    "converged", "optimizer_success", "projected_gradient_inf", "raw_gradient_l2",
    "boundary_flags", "attempts", "max_retries", "budget_exhausted", "elapsed_seconds",
    "L2_error", "implementation", "legacy_l2_pass", "gtol", "selected_attempt",
)
