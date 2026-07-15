# VN market data contract — R2 feasibility version

Status: **PROVISIONAL / NOT APPROVED FOR R3** until
`reports/vn/phase0_data_feasibility.json` returns `GO`.

## Scope and source

The active research universe is Vietnam only: VN30 index futures, VN30/VN-Index,
and point-in-time constituents where the selected profile supports them. SSI
FastConnect is the live/daily supplement; a licensed vendor archive may be the
historical core. The official SSI material describes both end-of-day and real-time market
data, while the installed SDK exposes the v2 market endpoints used by the R2
probe:

- <https://guide.ssi.com.vn/ssi-products/fastconnect-data>
- <https://developers.ssi.com.vn/>
- <https://ftp2.ssi.com.vn/Customers/GDDT/Document/SSI_FastConnectData_Specs.pdf>

SSI currently documents two generations. Legacy v2 uses
`ConsumerID/ConsumerSecret` at `fc-data.ssi.com.vn`; v3 uses a distinct
Client/API Key/API Secret profile at `api.ssi.com.vn` and the `ssi-sdk` package.
They are not auto-mapped. The v2 guide and SDK agree that `IntradayOhlc` is GET;
R2 records the actual method as evidence and retains a POST compatibility probe
for specification drift.

## Data tiers

| Tier | Intended use | R2 status |
|---|---|---|
| `HISTORICAL_1M_CORE` | Causal research/backtests using 1-minute OHLCV | Unverified |
| `VENDOR_CONTINUOUS_1M` | VN30F1M + VN30 history with vendor roll and reduced claims | Adapter ready; evidence pending |
| `VN30_INDEX_1M` | Index-only fallback with no futures/microstructure claims | Manifest supported; model path not active |
| `LIVE_DEPTH10_SHADOW` | Live audit and later shadow features | Unverified; never enters a historical score |
| `HISTORICAL_DEPTH_ENHANCED` | Depth features only if a real archive exists | Disabled |

Streaming success cannot substitute for historical 1-minute coverage.

SSI's current v3 documentation limits intraday OHLCV history to the most recent
one year. Therefore v3 is a current/live source, not a complete five-year crisis
archive. The paced legacy-v2 probe verifies the key and several 2019–2022
samples, but not the full route. The historical core therefore needs a
separately licensed HNX/vendor archive. HNX lists derivatives
live, end-of-day and historical data services, but contract scope, schema and
retention rights must be confirmed before that route can pass R2.

- <https://developers.ssi.com.vn/docs/getting-started/terms-and-environments>
- <https://hnx.vn/dich-vu-cctt/du-lieu-cung-cap-der.html>
- <https://docs.fiinquant.vn/fiinquant-en/function-and-formula/historical-data-function>

## Canonical timestamps and sessions

- Canonical timezone: `Asia/Ho_Chi_Minh`; UTC conversion must preserve the source
  timestamp and timezone assumption.
- A bar is available only at its close/receive timestamp. Rolling inputs use data
  available before the scored bar unless explicitly versioned otherwise.
- Raw contract code is mandatory for the full profile. The vendor-continuous
  profile may use `VN30F1M` only after timestamp and causal-roll methodology
  confirmation; reconstructed-roll and breadth claims are then disabled.
- Auction periods, lunch break, holidays, halts, expiry and exchange-rule eras
  require versioned calendar metadata before data can pass the R3 quality gate.

## Expected raw schemas

The exact SSI field names are discovered and persisted by the probe. Canonical
minimums are:

| Dataset | Required canonical fields |
|---|---|
| Futures 1m | source timestamp, receive timestamp, symbol, OHLC, volume, page/request metadata |
| Daily futures | trading date, symbol, OHLC, volume |
| Index | timestamp/trading date, index code, index level |
| Constituents | effective time/date, index code, member symbol, source |
| Live `X`/`MI` | source/receive timestamps, symbol, sequence identity where available, payload type |

Raw responses are append-only in R3. Each request artifact must have request
parameters, retrieval time, SHA-256, schema version and source endpoint. Bearer
tokens, consumer credentials and raw authentication/error bodies are forbidden
from artifacts and logs.

## Coverage and quality gates

- Historical route: at least 5 years / 1,000 sessions.
- Probe anchors: 2018, 2020, 2022 and current-era data.
- Sample parse: five point-in-time contract days spanning normal, stress and
  expiry conditions.
- R3 target: at least 98% of expected bars for included sessions.
- Duplicates, out-of-order rows, gaps, pagination limits, timezone semantics and
  point-in-time index membership must be verified automatically.

## Rights and unresolved obligations

License, retention, derived-data storage and internal model-training rights are
currently **not confirmed**. A successful API response does not establish those
rights. Written confirmation from the selected core provider is a blocking R2
gate.

The live `X + MI` capture remains required before R8 live shadow, but no longer
blocks historical-only R3.

The legacy Python SDK is not used by the audit collector because its installed
transport prints request headers during SignalR negotiation. The project uses a
bounded direct SignalR client that stores only counts, schema fields and hashes;
raw messages and bearer tokens are not persisted. Run:

```text
python scripts/ssi_live_audit.py --duration-per-channel 30
```
