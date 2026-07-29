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
| Validation scope | 23 crisis events, BTCUSDT 1-minute bars; final test unscored |

This repository is an **engineering prototype with a working scientific core,
not a validated forecasting system**. The distinction is enforced in code:
[`src/governance/claim_policy.py`](src/governance/claim_policy.py) raises if any
checkpoint tries to promote itself to `VALIDATED_RESEARCH` without predictive
evidence.

**Scenario model.** A **subordinated QRW**: a unitary walk whose number of
effective market events is itself heavy-tailed, mixed over a truncated discrete
Pareto. Three shape parameters (θ, φ, tail index) plus a two-parameter affine
position-to-return map must reproduce a whole return distribution, so a bad fit
cannot be hidden by the map. VaR and ES are fitted from data, never set by
constants.

A constant-duration QRW cannot do this job: its skew saturates near ±1 and its
kurtosis near 4, while these crisis returns reach skew −2.1 and kurtosis 7.7.
Subordinating the walk opens that region, and says something plausible about
markets: activity is bursty, so most sub-periods carry few price-moving events
and a minority carry many.

**In-sample reproduction** across the 17 train and validation events, ±20% on
both VaR95 and ES95: **10 of 17**. The threshold was never relaxed.

**Out-of-sample forecast**, on the 4 validation events, using only data
observable before each onset — analog shape borrowed from the training library,
magnitude sized from the target's own precursor window:

| variant | median VaR gap | median ES gap | within 20% |
|---|---:|---:|---:|
| raw | 76.5% | 81.3% | 0/4 |
| amplified | 60.8% | 68.7% | 0/4 |
| **amplified_median** | **19.6%** | **36.0%** | **1/4** |

`amplified_median` is clearly the best variant and is selected, but **it does
not meet tolerance**. Predicting crisis magnitude from pre-crisis data remains
unsolved here: the crisis-to-precursor amplification ranges from 1.0 to 11.1
across training events, and a single median cannot capture that spread.

**Early-warning replay.** Recall 0.435 (10/23), average lead 94 minutes, control
false-positive rate 0.0072, with leave-one-event-out matching. The declared
exploratory target (recall ≥ 0.75) is not met.

**Every honest expansion has moved the numbers down.** Each time the sample grew,
the earlier figure proved optimistic:

| | 4 events | 12 events | 23 events |
|---|---:|---:|---:|
| in-sample within 20% | 3/4 | 7/12 | 10/17 |
| early-warning recall | 0.25 | 0.583 | 0.435 |
| out-of-sample median VaR gap | — | 15.4% (n=2) | 19.6% (n=4) |
| out-of-sample median ES gap | — | 5.9% (n=2) | 36.0% (n=4) |

**What does not work yet.**

1. **Out-of-sample scenario forecasting does not meet tolerance** (1 of 4).
2. **The early-warning replay is still in-sample** for regime labels: the HMM is
   fitted on all events, though the analog library is restricted to train.
3. **final_test has never been scored.** Validation says the protocol is not
   ready, and a holdout is a single-use resource.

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
(public, no licence constraint). 99,360 bars across 23 crisis windows spanning
2017-08 to 2025-10, complete coverage with no zero-volume bars.

**Events are discovered, not remembered.** `scripts/discover_crisis_events.py`
screens all 3,240 days BTCUSDT has traded on daily bars, then measures every
resulting cluster on one-minute bars using worst forward-30m, the same statistic
`detect_crisis_onset` uses. A cluster is accepted at or below -7.76 percent, the
weakest of the four events this project started with. Windows are a uniform
three days centred on the worst 30-minute move.

The scan rediscovered all twelve hand-picked events with matching measurements,
and found eleven more that were not on the list, including one in 2025 the
author had no knowledge of. Two hand-written entries had already turned out not
to be crashes at all. A remembered name is not evidence.

| split | n | span |
|---|---:|---|
| train | 13 | 2017-08 to 2021-02 |
| validation | 4 | 2021-04 to 2021-12 |
| final test | 6 | 2022-05 to 2025-10 |

**The split is frozen and hash-verified.** `load_frozen_split` checks the
manifest against its own hash on every read, so an edited manifest cannot move
an event out of the holdout. At 23 events the manifest reports
`claim_level: VALIDATION_ELIGIBLE` and
`reporting_mode: aggregate_metrics_with_event_intervals`. Both are permissions,
not results.

**Holdout hygiene.** Four of the six final-test events were computed and seen
during earlier in-sample runs, before the split filter existed; two
(`crisis_2024_01_03`, `crisis_2025_10_10`) have never been touched. The split
was not adjusted to avoid this, since choosing a holdout to suit the author is
what freezing exists to prevent. Any final-test report must separate the two
clean events.

Each event also yields a negative control: the lowest-volatility non-onset day
inside its window. These are adjacent days rather than embargo-separated
periods, so the control false-positive rate is optimistic.

## History

Two branches were removed on 2026-07-27 and preserved under the git tag
`legacy-tick-and-vn`: a Vietnam market data lane (reached `decision: NO_GO` on
licensing) and a tick-direction prediction lane. Recover with
`git show legacy-tick-and-vn:<path>`.
