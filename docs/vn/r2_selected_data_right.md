# R2 selected secondary data right

Status: **selected budget candidate, not yet accepted for R3**.

The selected secondary historical-core route beside SSI is:

```text
provider: FiinQuant / FiinGroup
core_profile: VENDOR_CONTINUOUS_1M
tickers: VN30F1M, VN30
intended_use: licensed historical 1-minute core for R2 -> R3
```

## Why this route was selected

FiinQuant is the lowest-friction second data right for this repo because the
implementation already contains:

- `src/data/fiinquant_adapter.py`;
- `src/data/fiinquant_credentials.py`;
- `config/vn_history_route.fiinquant.example.yaml`;
- `scripts/vn_collect_fiinquant.py`;
- `scripts/promote_vn_history_route.py`;
- `scripts/vn_build_vendor_checkpoints.py`.

The public FiinQuant documentation describes historical retrieval through
`Fetch_Trading_Data`, supports `from_date` / `to_date`, exposes OHLCV fields,
lists `1m` as a time unit, and includes `VN30F1M` in its examples. FiinGroup
also describes historical intraday coverage for stocks, indices and derivatives.

## What this does not prove

This selection does **not** make R2 pass. R2 remains `NO_GO` until the project
has provider evidence for:

- storage rights;
- retention rights;
- internal research / model-validation rights;
- derived-output rights;
- timestamp semantics (`bar_start` or `bar_end`);
- causal methodology for vendor-managed `VN30F1M`;
- at least five checksum-pinned sample days;
- at least five years or 1,000 usable historical sessions.

## Budget tier assessment

The currently affordable FiinQuant tier shown by the user has:

- 1 maximum connection;
- 100,000 requests per month;
- 90 requests per minute;
- 80 requests per second;
- 33 tickers;
- real-time timeframes: `1m`, `5m`, `15m`, `1h`, `4h`;
- visible real-time maximum history: one month;
- visible fields: OHLCV, in-session order count, active buy/sell and foreign
  trading.
- historical timeframe: `1D`;
- visible historical maximum depth: one year;
- visible historical fields: OHLCV, active buy/sell, foreign trading, index
  membership, free-float and market-cap limit.

The request quota is enough for a narrow VN30F1M + VN30 collection job, but the
data entitlement is not. This tier exposes only one year of daily historical
data, while Track B VN requires at least five years or 1,000 sessions of
1-minute historical core data. The project must classify this tier as:

```text
FIINQUANT_BUDGET_TIER = pilot/live-shadow capable,
R2 historical-core = NO_GO.
```

If the affordable tier cannot provide five years / 1,000 sessions, it may still
support:

- R2 connector smoke tests;
- recent-window parser validation;
- live/paper shadow evidence;
- a non-validated VN pilot dashboard.

It must not unlock R3/R4 model training.

## Required next data route

To open R2, the project now needs one of:

- a higher FiinQuant/FiinGroup plan or add-on that explicitly grants 1-minute
  VN30F1M and VN30 history for at least five years / 1,000 sessions;
- an HNX/VNX/HOSE licensed historical archive with the same 1-minute coverage;
- another licensed vendor export that can satisfy
  `config/vn_history_route.example.yaml`.

## Claim limits while using vendor continuous history

Until a full contract-level microstructure route exists, the project must keep
these limits:

- no reconstructed futures-roll claim;
- no point-in-time VN30 breadth claim;
- no historical order-book / depth claim;
- no `LIQUIDITY_STRESS` label from OHLCV-only data.

## Execution

```powershell
# Install in a dedicated virtual environment if possible. The provider package
# depends on an older SignalR stack, while SSI uses a newer websocket-client.
python -m pip install --extra-index-url https://fiinquant.github.io/fiinquantx/simple fiinquantx
python scripts/configure_fiinquant.py configure
python scripts/vn_probe_fiinquant.py
python scripts/vn_collect_fiinquant.py --start 2018-01-01 --end 2026-06-30 --timestamp-semantics bar_start --rights-reference <contract-reference> --confirm-rights --roll-methodology-reference <provider-reference> --confirm-causal-roll
python scripts/promote_vn_history_route.py --manifest data/vn/vendor/fiinquant/route_manifest.yaml
python scripts/vn_build_vendor_checkpoints.py --manifest data/vn/vendor/fiinquant/route_manifest.yaml --futures data/vn/vendor/fiinquant/vn30f1m_1m.parquet --index data/vn/vendor/fiinquant/vn30_1m.parquet
```

Do not pass confirmation flags without written provider evidence.
