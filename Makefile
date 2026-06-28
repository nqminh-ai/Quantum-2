.PHONY: all track_b_data track_b_phase1 track_b_fingerprints track_b_simulator track_b_backtest track_b_finalize data simulate test report clean rebuild_data

# Track B is the active pipeline.
all: track_b_finalize

track_b_data:
	python scripts/track_b_import_data.py

track_b_phase1: track_b_data
	python scripts/track_b_phase1.py

track_b_fingerprints: track_b_phase1
	python scripts/build_crisis_library.py

track_b_simulator: track_b_fingerprints
	python scripts/calibrate_crisis_library.py

track_b_backtest: track_b_simulator
	python scripts/backtest_early_warning.py

track_b_finalize: track_b_backtest
	python scripts/track_b_finalize.py

# Phase 2: Data processing and feature engineering
data:
	python scripts/phase2_pipeline.py process
	python scripts/phase2_pipeline.py features --obi-source trade_imbalance
	python scripts/phase2_pipeline.py checkpoint

# Phase 4 & 5: Simulation, benchmarking and statistical testing
simulate:
	python scripts/phase4_pipeline.py
	python scripts/phase5_pipeline.py

# Run all automated tests
test:
	python -m pytest -q -p no:cacheprovider --basetemp=.test-tmp-full

# Phase 6: Visualization and reporting
report:
	python scripts/phase6_pipeline.py

# Clean up results and reports (caution)
clean:
	rm -rf results/*.csv
	rm -rf figures/*.png figures/*.gif
	rm -rf docs/final_report.pdf docs/presentation_slides.pdf

# Special target to rebuild invalidated historical data (June 1-7)
rebuild_data: data
