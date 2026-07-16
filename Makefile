.PHONY: all check test track_b_data data simulate report clean rebuild_data archive_pipeline

# Lane active là dự báo phân bố (xem docs/superpowers/specs/2026-07-15-distributional-forecasting-design.md).
# Mặc định là xác minh, không phải chạy pipeline nghiên cứu.
all: check

# Xác minh repo: archive vẫn bị cô lập + toàn bộ test xanh.
check:
	python scripts/check_archive_isolation.py
	python -m pytest -q -p no:cacheprovider --basetemp=.test-tmp-full

# Run all automated tests
test:
	python -m pytest -q -p no:cacheprovider --basetemp=.test-tmp-full

# Tải BTC/USDT 1m từ Binance Vision — nguồn dữ liệu cho lane dự báo phân bố.
track_b_data:
	python scripts/track_b_import_data.py

# Phase 2: Data processing and feature engineering
data:
	python scripts/phase2_pipeline.py process
	python scripts/phase2_pipeline.py features --obi-source trade_imbalance
	python scripts/phase2_pipeline.py checkpoint

# Phase 4 & 5: Simulation, benchmarking and statistical testing
simulate:
	python scripts/phase4_pipeline.py
	python scripts/phase5_pipeline.py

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

# Pipeline crisis/EWS cũ đã archive vào archive/crisis/scripts/.
archive_pipeline:
	@echo "Pipeline crisis/EWS da archive vao archive/crisis/scripts/."
	@echo "Chay truc tiep tu do neu can tai lap bang chung."
	@echo "Xem docs/superpowers/specs/2026-07-15-distributional-forecasting-design.md muc 1"
	@echo "de biet vi sao khung nay bi bo: ro ri in-sample 75%, metric bao hoa, N=4."
