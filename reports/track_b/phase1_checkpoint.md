# Track B Phase 1 checkpoint

**Engineering status:** ENGINEERING_PASS  
**Claim level:** EXPLORATORY_RESEARCH  
**Predictive validation:** False  
**HMM backend:** `native`  
**HMM convergence:** True after 31 iterations  
**Fresh source rows:** 99,360  
**QRW observations:** 98,026  
**HMM fit rows:** 55,406 (stride 1 minutes)  
**Mean posterior confidence:** 0.9691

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
| regime_fit_excludes_holdout | PASS |

## Regime distribution

| Regime | Rows |
|---|---:|
| NORMAL | 46,140 |
| PRE_CRISIS | 29,555 |
| CRISIS | 22,331 |

Welch test for QRW variance, NORMAL vs CRISIS:
`t=-140.916531, p=<2.23e-308`. This is a descriptive
cluster diagnostic and is not part of the engineering or validation gate.

The HMM is fitted with independent sequence lengths per historical event, so
no transition is learned across unrelated crisis windows.

This checkpoint verifies engineering behavior on the fitted sample. It does not
establish prospective regime-classification accuracy.
