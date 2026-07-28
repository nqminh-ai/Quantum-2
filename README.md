# Quantum Crisis-Scenario Simulation

Simulating financial crisis scenarios with a discrete-time quantum random walk
(DTQRW).

A crisis window is compressed into a **QRW signature**; a unitary coin
`C(θ, φ)` is fitted to that signature; the fitted walk then generates scenario
paths and risk metrics. Classical baselines (GARCH, GBM, correlated random
walk) are kept so every quantum result has something to be measured against.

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

**What does not.** Three limitations are known, documented, and scheduled:

1. **The crisis fingerprint leaks the future into the early-warning replay.**
   It averages a window spanning `[onset−3h, onset+1h]` and is then compared
   against pre-onset data. Early-warning numbers (`recall_rate: 0.25`) are not
   evidence of forecasting ability. → fixed in W2.
2. **VaR/ES are not model-derived.** The QRW supplies only a lattice position
   distribution; the return magnitude comes from four hard-coded constants in
   `crisis_simulator.py`. → fixed in W3.
3. **Four crisis events cannot support a statistical claim.** → expanded in W5,
   with an out-of-sample event holdout added in W6.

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
  crisis_simulator.py    crisis coin, Wasserstein calibration, scenario paths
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
