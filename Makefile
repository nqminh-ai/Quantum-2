.PHONY: all import regimes fingerprints calibrate backtest finalize test dashboard clean

# Quantum crisis-scenario simulation — single pipeline.
#
#   import      download crisis-window minute bars
#   regimes     build QRW features and fit the regime classifier
#   fingerprints extract a QRW signature per crisis event
#   calibrate   fit the scenario coin (theta, phi) per fingerprint
#   backtest    replay the early-warning system over each event
#   finalize    audit every gate and build the demo state
all: finalize

import:
	python scripts/track_b_import_data.py

regimes: import
	python scripts/track_b_phase1.py

fingerprints: regimes
	python scripts/build_crisis_library.py

calibrate: fingerprints
	python scripts/calibrate_crisis_library.py

backtest: calibrate
	python scripts/backtest_early_warning.py

finalize: backtest
	python scripts/track_b_finalize.py

test:
	python -m pytest -q -p no:cacheprovider --basetemp=.test-tmp-full

dashboard:
	python -m streamlit run src/dashboard/crisis_monitor.py

# Remove generated artifacts. Raw and processed data are kept.
clean:
	rm -rf results/track_b/demo
	rm -f results/track_b/ews_backtest.json results/track_b/regime_classifier.pkl
	rm -rf .test-tmp-*
