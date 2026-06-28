# Track B Phase 1 checkpoint

**Engineering status:** ENGINEERING_PASS  
**Claim level:** EXPLORATORY_RESEARCH  
**Predictive validation:** False  
**HMM backend:** `native`  
**HMM convergence:** True after 25 iterations  
**Fresh source rows:** 37,440  
**QRW observations:** 37,208  
**HMM fit rows:** 7,448 (stride 5 minutes)  
**Mean posterior confidence:** 0.9681

## Checks

| Check | Result |
|---|---|
| fresh_data_loaded | PASS |
| hmm_converged | PASS |
| three_regimes_present | PASS |
| posterior_sums_to_one | PASS |
| variance_separation_p_lt_0_05 | PASS |
| finite_features | PASS |

## Regime distribution

| Regime | Rows |
|---|---:|
| NORMAL | 17,537 |
| PRE_CRISIS | 12,839 |
| CRISIS | 6,832 |

Welch test for QRW variance, NORMAL vs CRISIS:
`t=-92.128350, p=0`.

The HMM is fitted with independent sequence lengths per historical event, so
no transition is learned across unrelated crisis windows.

This checkpoint verifies engineering behavior on the fitted sample. It does not
establish prospective regime-classification accuracy.
