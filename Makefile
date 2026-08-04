.PHONY: all import split regimes fingerprints calibrate backtest finalize audit validate drift
.PHONY: scan crossasset mldata ewsdata ladder ews baselines intervals holdout robustness learned
.PHONY: figures test dashboard clean

# Quantum crisis-scenario simulation — single pipeline.
#
#   import      download crisis-window minute bars
#   split       freeze the chronological train/validation/final-test assignment
#   regimes     build QRW features and fit the regime classifier
#   fingerprints extract a QRW signature per crisis event
#   calibrate   fit the scenario coin and return scale per fingerprint
#   backtest    replay the early-warning system over each event
#   finalize    audit every gate and build the demo state
#   audit       choose the forecast protocol by leave-one-out on train events
#   validate    score that protocol out of sample on the validation events
#   drift       test whether crisis severity is stationary across the history
#
# Learned conditioning (a separate lane; `make learned` runs it end to end):
#   scan        discover crisis events on every asset, not just BTCUSDT
#   crossasset  apply the BTCUSDT-trained forecast unchanged to another asset
#   mldata      per-event windows: pre-onset input, strictly post-onset target
#   ewsdata     per-minute windows for the early-warning task
#   ladder      the four-rung ablation, plus conformal intervals
#   ews         deep early warning against classical baselines
#   baselines   GARCH, RiskMetrics, GBM and a climatology control on the
#               identical scenario task, so the quantum numbers have a
#               standard risk model beside them
#   intervals   the deliverable: which arm gives the narrowest interval that
#               actually holds its coverage
#   holdout     score the 57-event test split. Once. Not part of `learned`.
#   robustness  does the headline survive moving the tail level, and moving to
#               a proper scoring rule for a quantile
#   figures     render docs/figures from the report artifacts, never by hand
all: validate drift

import:
	python scripts/track_b_import_data.py

# Write-once. Rebuilding with different data or fractions raises rather than
# overwriting, so the holdout cannot be redrawn after seeing a result.
split: import
	python scripts/build_event_split.py

regimes: split
	python scripts/track_b_phase1.py

fingerprints: regimes
	python scripts/build_crisis_library.py

calibrate: fingerprints
	python scripts/calibrate_crisis_library.py

backtest: calibrate
	python scripts/backtest_early_warning.py

finalize: backtest
	python scripts/track_b_finalize.py

# Selection runs before scoring and touches only training events, so the
# validation numbers below are a confirmation rather than the thing that picked
# the protocol.
audit: finalize
	python scripts/analog_selection_audit.py

validate: audit
	python scripts/scenario_validation.py

# Diagnostic behind the held-out failure: the constant is fitted on an era
# whose crises were 23 percent more severe than the holdout era's.
drift: calibrate
	python scripts/severity_drift.py

test:
	python -m pytest -q -p no:cacheprovider --basetemp=.test-tmp-full

dashboard:
	python -m streamlit run src/dashboard/crisis_monitor.py

# Remove generated artifacts. Raw and processed data are kept.
clean:
	rm -rf results/track_b/demo
	rm -f results/track_b/ews_backtest.json results/track_b/regime_classifier.pkl
	rm -rf .test-tmp-*

# --- learned conditioning -----------------------------------------------------
# Assets beyond BTCUSDT. Each scan caches under its own symbol; a shared cache
# key silently replayed BTCUSDT's archives for every other asset once already.
ASSETS = ETHUSDT BNBUSDT XRPUSDT ADAUSDT LTCUSDT SOLUSDT

scan:
	python scripts/discover_crisis_events.py
	@for symbol in $(ASSETS); do python scripts/discover_crisis_events.py --symbol $$symbol --output reports/track_b/event_discovery_`echo $$symbol | tr A-Z a-z`.json || exit 1; done

# The BTCUSDT holdout is spent, so generalization evidence has to come from
# events this analysis has never seen.
crossasset: calibrate
	python scripts/cross_asset_test.py

mldata:
	python scripts/build_ml_dataset.py

ewsdata:
	python scripts/build_ews_dataset.py

ladder: mldata
	python scripts/train_dsqw.py

ews: ewsdata
	python scripts/train_ews.py

# climatology is the control that keeps this table honest: a lookup table
# with the same crisis prior and no walk at all.
baselines: mldata
	python scripts/classical_baselines.py

# Split conformal assumes exchangeability, which crisis severity drift
# violates, so this also runs the adaptive variant and reports both.
intervals: mldata
	python scripts/calibrated_intervals.py

# Single use. The script refuses a second run without an explicit override,
# because a holdout re-run after seeing the first answer is a validation set.
holdout: mldata
	python scripts/calibrated_intervals.py --split test

# The headline was measured at VaR95 alone, under one scoring rule. A result
# that holds only at the point it was measured is a result about that point, so
# this moves both the tail level and the rule, and reports the pair.
robustness: mldata
	python scripts/robustness_sweep.py

learned: ladder baselines intervals robustness ews

# Every number in every figure is read from reports/track_b/*.json or recomputed
# from the model, so a figure cannot drift away from the result it illustrates.
figures:
	python scripts/build_figures.py
