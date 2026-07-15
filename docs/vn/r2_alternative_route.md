# R2 alternative historical route

## Decision

SSI legacy authentication is now verified, but it is not accepted as the sole
historical core. The paced probe retrieved valid 1-minute VN30 futures bars for
2019, COVID 2020 and the 2022 selloff/expiry samples, while the complete
2018-current, 1,000-session route is still unproven. SSI's current documentation
limits v3 intraday OHLCV to the latest year.

The preferred unblock route is therefore a separately licensed
`VENDOR_CONTINUOUS_1M` archive using `VN30F1M` and `VN30`. FiinQuant is the first
adapter because its official API documents historical `from_date`/`to_date`,
the `1m` timeframe, OHLCV fields and the `VN30F1M` ticker. FireAnt/FiinTA export
or an HNX-licensed archive can use the same manifest contract.

As of 2026-07-09, the project-selected secondary data right is FiinQuant /
FiinGroup under the `VENDOR_CONTINUOUS_1M` profile. This is a selection decision,
not R2 acceptance evidence. The exact evidence checklist is tracked in
`docs/vn/r2_selected_data_right.md`.

Official evidence:

- SSI limits: <https://developers.ssi.com.vn/docs/getting-started/terms-and-environments>
- FiinQuant historical API: <https://docs.fiinquant.vn/fiinquant-en/function-and-formula/historical-data-function>
- FiinQuant VN30F1M example: <https://docs.fiinquant.vn/fiinquant-en/function-and-formula/feature-function>
- FiinGroup full historical intraday description: <https://fiingroup.vn/NewsInsights/Detail/6648968?lang=vi-vn>
- FireAnt MetaKit intraday/export alternative: <https://corporate.fireant.vn/Home/Metakit>

## Why this is not a gate bypass

- A licensed archive can satisfy the historical core without SSI auth or X+MI.
- Live X+MI remains closed until R8; it does not block historical R3 anymore.
- Vendor continuous futures disable reconstructed-roll and point-in-time breadth
  claims unless their separate evidence exists.
- `LIQUIDITY_STRESS` remains disabled for OHLCV-only history.
- R2 becomes `GO` only after coverage, five samples, timestamp semantics,
  continuous-roll methodology and all four data rights validate.

## Workflow

```text
# 1. Configure a FiinQuant account through hidden prompts
python scripts/configure_fiinquant.py configure

# 2. Optional small sample probe
python scripts/vn_probe_fiinquant.py

# 3. Collect full history after timestamp/rights/methodology confirmation
python scripts/vn_collect_fiinquant.py --start 2018-01-01 --end 2026-06-30 --timestamp-semantics bar_start --rights-reference <contract-reference> --confirm-rights --roll-methodology-reference <provider-reference> --confirm-causal-roll

# 4. Validate and promote the source-neutral route
python scripts/promote_vn_history_route.py --manifest data/vn/vendor/fiinquant/route_manifest.yaml

# 5. Generate real VN2/VN3 checkpoints and causal feature data
python scripts/vn_build_vendor_checkpoints.py --manifest data/vn/vendor/fiinquant/route_manifest.yaml --futures data/vn/vendor/fiinquant/vn30f1m_1m.parquet --index data/vn/vendor/fiinquant/vn30_1m.parquet
```

Do not pass the confirmation flags without provider evidence. They are explicit
user attestations, not automatically inferred from a successful login.
