# Track B Phase 1 checkpoint

**Engineering status:** ENGINEERING_PASS  
**Claim level:** EXPLORATORY_RESEARCH  
**Predictive validation:** False  
**HMM backend:** `native`  
**HMM convergence:** True after 28 iterations  
**Fresh source rows:** 73,440  
**QRW observations:** 72,744  
**HMM fit rows:** 72,744 (stride 1 minutes)  
**Mean posterior confidence:** 0.9669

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
| NORMAL | 32,804 |
| PRE_CRISIS | 23,969 |
| CRISIS | 15,971 |

Welch test for QRW variance, NORMAL vs CRISIS:
`t=-142.754009, p=<2.23e-308`. This is a descriptive
cluster diagnostic and is not part of the engineering or validation gate.

The HMM is fitted with independent sequence lengths per historical event, so
no transition is learned across unrelated crisis windows.

This checkpoint verifies engineering behavior on the fitted sample. It does not
establish prospective regime-classification accuracy.
