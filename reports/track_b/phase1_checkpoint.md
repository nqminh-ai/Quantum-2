# Track B Phase 1 checkpoint

**Engineering status:** ENGINEERING_PASS  
**Claim level:** EXPLORATORY_RESEARCH  
**Predictive validation:** False  
**HMM backend:** `native`  
**HMM convergence:** True after 30 iterations  
**Fresh source rows:** 37,440  
**QRW observations:** 37,208  
**HMM fit rows:** 37,208 (stride 1 minutes)  
**Mean posterior confidence:** 0.9683

## Checks

| Check | Result |
|---|---|
| fresh_data_loaded | PASS |
| hmm_converged | PASS |
| three_regimes_present | PASS |
| posterior_sums_to_one | PASS |
| finite_features | PASS |
| causal_forward_filter | PASS |
| feature_cache_provenance | PASS |
| expected_hmm_backend | PASS |
| fit_resolution_matches_inference | PASS |

## Regime distribution

| Regime | Rows |
|---|---:|
| NORMAL | 16,930 |
| PRE_CRISIS | 11,987 |
| CRISIS | 8,291 |

Welch test for QRW variance, NORMAL vs CRISIS:
`t=-110.703202, p=<2.23e-308`. This is a descriptive
cluster diagnostic and is not part of the engineering or validation gate.

The HMM is fitted with independent sequence lengths per historical event, so
no transition is learned across unrelated crisis windows.

This checkpoint verifies engineering behavior on the fitted sample. It does not
establish prospective regime-classification accuracy.
