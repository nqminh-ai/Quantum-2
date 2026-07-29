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
bad fit cannot be hidden by the map.

In-sample reproduction across all twelve events, ±20% tolerance on both metrics:
**7 of 12 pass**. Three more miss on ES alone by under 3 points (20.2%, 21.3%,
22.9%); two miss clearly (`sept_selloff_2019` at 29.7/37.0%, `august_slide_2023`
at 27.4/38.6%). `risk_metrics_within_tolerance` is therefore **false**, and the
threshold was not relaxed.

Expanding from four events to twelve is what made this number trustworthy. On
the original four the rate was 3 of 4, which was optimistic; the honest figure
is 7 of 12.

**Early-warning replay.** Recall 0.583 (7/12), average lead 80 minutes, control
false-positive rate 0.0076, with leave-one-event-out matching. Growing the
analog library from 3 usable references to 11 moved recall from 0.25 to 0.583,
which says the earlier result was limited by library size rather than by method.
The declared exploratory target (recall ≥ 0.75) is still not met.

**What does not work yet.**

1. **Everything above is in-sample.** The HMM is fitted on all events and each
   scenario is scored on the event it was fitted to. The frozen split exists but
   the pipeline does not yet respect it. → W6.
2. **Five of twelve events fail the risk-metric gate**, two of them clearly.
3. **Twelve events still cannot support an aggregate claim.** The split manifest
   enforces this itself: `claim_level: EXPLORATORY`,
   `reporting_mode: event_by_event_only`.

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
(public, no licence constraint). 73,440 bars over 2019-09 to 2024-04, complete
coverage with no zero-volume bars.

**Twelve crisis windows**, declared in
[`config/track_b_data.yaml`](config/track_b_data.yaml). Selection was made on
measured data, not on recollection: a candidate is included when the worst
forward 30-minute return inside its window is at or below **−7.76%**, the
weakest of the four events this project started with.

| event | window | worst fwd-30m | split |
|---|---|---:|---|
| sept_selloff_2019 | 2019-09-23 → 26 | −9.83% | train |
| covid_dump_2020 | 2020-03-09 → 20 | −23.06% | train |
| pre_halving_dump_2020 | 2020-05-09 → 11 | −13.98% | train |
| feb_correction_2021 | 2021-02-21 → 23 | −10.02% | train |
| hashrate_crash_2021 | 2021-04-17 → 19 | −12.03% | train |
| china_ban_2021 | 2021-05-18 → 20 | −20.22% | train |
| el_salvador_2021 | 2021-09-06 → 08 | −13.95% | train |
| omicron_flash_2021 | 2021-12-03 → 05 | −15.36% | validation |
| luna_collapse_2022 | 2022-05-08 → 13 | −7.81% | validation |
| ftx_collapse_2022 | 2022-11-07 → 11 | −7.76% | **final test** |
| august_slide_2023 | 2023-08-16 → 18 | −8.73% | **final test** |
| iran_weekend_2024 | 2024-04-12 → 14 | −8.66% | **final test** |

Seven candidates were dropped by the same rule and recorded in the config so the
choice is auditable. The measurements corrected two guesses: BTC rallied through
the March 2023 SVB/USDC depeg (−1.84%, not a crypto crash), and the June 2022
Celsius freeze has the second-largest window drawdown in the whole candidate set
(−29.1%) but its fastest 30-minute move is only −3.72%. Celsius is a gradual
selloff, a different regime from the fast crash this onset definition is built
for; covering it needs a second onset definition.

Each event also yields a negative control: the lowest-volatility non-onset day
inside its window. These are adjacent days rather than embargo-separated
periods, so the control false-positive rate is optimistic.

**The split is frozen.** `scripts/build_event_split.py` writes
`data/track_b/splits/split_manifest.json` once, with a SHA-256 over the event
catalog; rebuilding it with different data or fractions raises rather than
overwriting, so the holdout cannot be redrawn after seeing a result. The
manifest reports `claim_level: EXPLORATORY` (12 events, below its own threshold
of 15) and `reporting_mode: event_by_event_only` (3 final-test events, below its
threshold of 5 for aggregate reporting).

## History

Two branches were removed on 2026-07-27 and preserved under the git tag
`legacy-tick-and-vn`: a Vietnam market data lane (reached `decision: NO_GO` on
licensing) and a tick-direction prediction lane. Recover with
`git show legacy-tick-and-vn:<path>`.
