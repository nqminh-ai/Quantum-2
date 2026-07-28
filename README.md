# Quantum Crisis-Scenario Simulation

Simulating financial crisis scenarios with a discrete-time quantum random walk
(DTQRW).

A crisis window is compressed into a **QRW signature**; a unitary coin
`C(θ, φ)` and a heavy-tailed activity count are fitted against the event's
realized return distribution; the fitted walk then generates scenario paths and
risk metrics. Classical baselines (GARCH, GBM, correlated random walk) are kept
so every quantum result has something to be measured against.

Why the activity count is random: a constant-duration QRW has skew bounded near
±1 and kurtosis near 4, while real crisis returns here reach skew −2.1 and
kurtosis 7.7. Three of the four events lie outside the joint region a
constant-duration walk can reach at all. Subordinating the walk to a
heavy-tailed event count opens that region, and it says something plausible
about markets: activity is bursty, so most sub-periods carry few price-moving
events and a minority carry many.

---

## Status — read this before quoting any number

| Claim level | `EXPLORATORY_RESEARCH` |
|---|---|
| Predictive validation | **No** |
| Validation scope | In-sample, 4 crisis events, BTCUSDT 1-minute bars |

This repository is an **engineering prototype with a working scientific core,
not a validated forecasting system**. The distinction is enforced in code:
[`src/governance/claim_policy.py`](src/governance/claim_policy.py) raises if any
checkpoint tries to promote itself to `VALIDATED_RESEARCH` without predictive
evidence.

**What currently works.** The scenario coin calibration fits real crisis
position distributions with normalized Wasserstein error 0.069–0.093 across all
four events, under the 0.1 target
(`reports/track_b/phase5_checkpoint.json`).

**Scenario risk metrics.** VaR and ES are fitted per event, not set by
constants. The scenario model is a **subordinated QRW**: a unitary walk whose
number of effective market events is itself heavy-tailed, mixed over a truncated
discrete Pareto. Three shape parameters (θ, φ, tail index) plus a two-parameter
affine position-to-return map must reproduce a whole return distribution, so a
bad fit cannot be hidden by the map. In-sample reproduction, ±20% tolerance:

| event | VaR95 gap | ES95 gap | |
|---|---:|---:|---|
| china_ban_2021 | 9.8% | 9.4% | pass |
| ftx_collapse_2022 | 12.0% | 7.3% | pass |
| luna_collapse_2022 | 14.8% | 13.4% | pass |
| covid_dump_2020 | 18.8% | **21.3%** | ES misses |

`risk_metrics_within_tolerance` is therefore **false**. The threshold was not
relaxed. covid_dump_2020 is the most extreme event in the set (realized kurtosis
7.66, skew −2.10) and remains the hardest to represent.

**What does not work yet.** Two limitations remain, documented and scheduled:

1. **Four crisis events cannot support a statistical claim.** The replay is
   in-sample throughout: regime labels come from an HMM fitted on all events, and
   each scenario is scored on the event it was fitted to. → W5 expands the event
   set, W6 adds an out-of-sample holdout.
2. **One event fails the risk-metric gate** (above).

**Fixed in W2 — look-ahead leakage in the early-warning replay.** Each
fingerprint now carries two signatures over two windows: `crisis_signature`
(`[onset−3h, onset+1h]`, used to fit scenario coins, where the crash belongs)
and `precursor_signature` (strictly before onset, used for early-warning
matching). Matching also holds out the event under evaluation. Effect on the
replay:

| | before | after |
|---|---:|---:|
| average lead | 130.0 min | **67.0 min** |
| recall | 0.25 | 0.25 |
| control false-positive rate | 0.0311 | **0.0072** |
| `ftx_collapse_2022` peak CPS | 97.3 | **32.8** |

Lead time was inflated roughly 2× by the leak, and one event's score was almost
entirely self-matching. Scenario-coin calibration error is unchanged
(0.069–0.093), confirming the split did not degrade scenario generation.

Full findings: [`AUDIT_REPORT.md`](AUDIT_REPORT.md). Plan:
[`IMPLEMENTATION_PLAN.md`](IMPLEMENTATION_PLAN.md).

---

## Quick start

```bash
pip install -r requirements.txt
make all          # import -> regimes -> fingerprints -> calibrate -> backtest -> finalize
make dashboard    # Streamlit crisis monitor (or: start.bat on Windows)
make test
```

`make all` downloads its own data from Binance Vision. Nothing under `data/` or
`results/` is tracked in git.

---

## Pipeline

| Stage | Script | Produces |
|---|---|---|
| `import` | `track_b_import_data.py` | crisis-window 1-minute bars + import manifest |
| `regimes` | `track_b_phase1.py` | QRW features per minute, HMM regime labels (causal forward filter) |
| `fingerprints` | `build_crisis_library.py` | one QRW signature per crisis event |
| `calibrate` | `calibrate_crisis_library.py` | scenario coin `(θ, φ)` per fingerprint |
| `backtest` | `backtest_early_warning.py` | early-warning replay + control false-positive rate |
| `finalize` | `track_b_finalize.py` | gate audit, demo state, final checkpoint |

Every stage writes a checkpoint under `reports/track_b/` carrying an explicit
`claim_level` and `validation_scope`. A failed gate exits non-zero.

---

## Layout

```
src/models/
  qrw_core.py            statevector + density-matrix DTQRW (verified unitary)
  coin_operators.py      coin operators; phase encoding and dephasing channel
  crisis_simulator.py    subordinated QRW, joint calibration, scenario paths
  crisis_fingerprinter.py QRW signature extraction from a crisis window
  regime_classifier.py   QRW features -> HMM regimes (causal filter)
  gaussian_hmm.py        in-repo diagonal-Gaussian HMM (Baum-Welch, Viterbi)
  event_split.py         purged matched controls, chronological event split
  classical_rw.py garch_model.py gbm_model.py   baselines
src/governance/          claim-level policy enforced at runtime
src/data/                artifact provenance (content-addressed feature cache)
src/dashboard/           Streamlit crisis monitor
notebooks/               numerical verification of the DTQRW formalism
docs/theory/             formalism, variance scaling, market mapping
```

## Data

BTCUSDT 1-minute klines from [Binance Vision](https://data.binance.vision)
(public, no licence constraint). Crisis windows are declared in
[`config/track_b_data.yaml`](config/track_b_data.yaml): COVID 2020-03,
China ban 2021-05, Luna 2022-05, FTX 2022-11 — plus negative-control windows
derived from the lowest-volatility day of each event.

## History

Two branches were removed on 2026-07-27 and preserved under the git tag
`legacy-tick-and-vn`: a Vietnam market data lane (reached `decision: NO_GO` on
licensing) and a tick-direction prediction lane. Recover with
`git show legacy-tick-and-vn:<path>`.
