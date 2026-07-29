.PHONY: all import split regimes fingerprints calibrate backtest finalize audit validate drift test dashboard clean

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
