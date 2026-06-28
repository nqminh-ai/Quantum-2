# Track B Phase 1 checkpoint

**Engineering status:** ENGINEERING_PASS  
**Claim level:** EXPLORATORY_RESEARCH  
**Predictive validation:** False  
**HMM backend:** `native`  
**HMM convergence:** True after 59 iterations  
**Fresh source rows:** 37,440  
**QRW observations:** 37,208  
**HMM fit rows:** 7,448 (stride 5 minutes)  
**Mean posterior confidence:** 0.9559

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

## Regime distribution

| Regime | Rows |
|---|---:|
| NORMAL | 17,569 |
| PRE_CRISIS | 11,719 |
| CRISIS | 7,920 |

Welch test for QRW variance, NORMAL vs CRISIS:
`t=-110.678831, p=<2.23e-308`. This is a descriptive
cluster diagnostic and is not part of the engineering or validation gate.

The HMM is fitted with independent sequence lengths per historical event, so
no transition is learned across unrelated crisis windows.

This checkpoint verifies engineering behavior on the fitted sample. It does not
establish prospective regime-classification accuracy.
