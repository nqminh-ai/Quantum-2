# Track B data

Track B starts from a fresh, isolated dataset under `data/track_b/`; none of the
former Phase 2 tick artifacts are reused.

The import contains BTC/USDT one-minute Binance Vision bars for four independent
crisis windows: COVID (2020), the May 2021 sell-off, LUNA (2022), and FTX (2022).
The importer also derives four disjoint real control days by selecting the
lowest-volatility non-onset day from each event. This is explicitly a derived
control design, not prospective out-of-sample validation.
Order-flow imbalance is derived from public taker-buy volume:

```text
OBI proxy = (2 * taker_buy_base_volume - total_volume) / total_volume
```

This is a trade-flow imbalance proxy, not reconstructed limit-order-book depth.
Its definition and every downloaded archive SHA-256 are recorded in the manifest.

Rebuild from zero with:

```text
python scripts/track_b_import_data.py
python archive/crisis/scripts/track_b_phase1.py
```

Generated raw archives, Parquet files, and fitted models are intentionally ignored
by Git. The Phase 1 checkpoint is written to `reports/track_b/`.
