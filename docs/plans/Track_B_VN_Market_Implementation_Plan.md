# Track B VN-Only — Implementation Plan

> **Trạng thái:** Kế hoạch triển khai chính thay cho pipeline BTC prototype  
> **Market scope:** Thị trường Việt Nam  
> **Signal instrument:** Hợp đồng tương lai VN30 front-month liên tục (`VN30F1M`)  
> **Market targets:** VN30 và VN-Index  
> **Primary source candidate:** SSI FastConnect Data (`ssi_fc_data 2.2.2`)  
> **Timezone chuẩn:** `Asia/Ho_Chi_Minh`  
> **Nguyên tắc:** Hoàn tất exit gate của phase hiện tại rồi mới bắt đầu phase kế tiếp

---

## 1. Quyết định kiến trúc

### 1.1 Phạm vi được chốt

- Model chỉ học dữ liệu thị trường Việt Nam.
- `VN30F1M` là nguồn tín hiệu intraday chính vì phản ứng nhanh, thanh khoản cao
  và gắn trực tiếp với VN30.
- VN30/VN-Index là target để xác định market-wide stress và crisis onset.
- Dữ liệu cổ phiếu thành phần VN30 được dùng để đo breadth, dispersion,
  limit-down breadth và thanh khoản thị trường cơ sở.
- BTC/USDT hiện tại chỉ còn là engineering prototype; không được trộn vào
  train, calibration, fingerprint hay backtest VN.

### 1.2 Giả thuyết sản phẩm

```text
VN30F microstructure + basis + cash-market breadth
                         ↓
                 QRW state/features
                         ↓
          NORMAL / PRE_CRISIS / CRISIS
                         ↓
         VN historical crisis fingerprints
                         ↓
             Crisis Proximity Score (CPS)
```

### 1.3 Những điều không được làm

- Không dùng crypto để bổ sung số lượng crisis cho model VN.
- Không gọi trade-flow imbalance là order-book imbalance nếu không có L2.
- Không chọn crisis dates thủ công rồi dùng chính chúng để chỉnh threshold.
- Không random-split từng phút; split phải theo event và chronology.
- Không dùng thành phần VN30 hiện tại để tái tạo breadth quá khứ.
- Không calibrate threshold/persistence trên final test.
- Không công bố “accuracy” nếu final test có ít hơn 5 event độc lập.

---

## 2. Data source strategy

### 2.1 Source hierarchy

| Priority | Nguồn | Mục đích | Điều kiện chấp nhận |
|---|---|---|---|
| A | SSI FastConnect Data — key và SDK đã có | Historical 1-minute, market/index metadata và live streaming | Entitlement, historical depth, rate limit và quyền lưu trữ phải PASS VN0 |
| B | HNX/VNX/HOSE licensed feed | Tick, L1/L2, index, EOD, OI hoặc phần SSI còn thiếu | Có data dictionary, lịch sử đủ dài và quyền dùng cho research/demo |
| C | Public official daily files | Calendar, contract metadata, EOD cross-check | Chỉ làm reference/audit; không giả thành intraday feed |
| D | 1-minute trade-only data | Fallback Phase VN1–VN5 | Dùng trade-flow proxy; tắt toàn bộ claim về true OBI/depth |

Tài liệu/source đã xác định:

- Local SSI Python SDK and Data Spec v2.2:
  `SSI Fast Connect API/fc-data.py/`

- HNX derivatives data packages:
  <https://hnx.vn/dich-vu-cctt/du-lieu-cung-cap-der.html>
- HNX VN30 futures contract specification:
  <https://hnx.vn/en-gb/chi-tiet-su-kien-60000956-0-hnx.html?_page=1>
- HOSE VN30 index factsheet/data methodology:
  <https://staticfile.hsx.vn/Uploads/UploadDocuments/2374581/Form_Factsheet_MCIndices_VN_T05.2025.pdf>
- HOSE market-data service information/price schedule:
  <https://staticfile.hsx.vn/Uploads/UploadDocuments/2404028/20240326_Bieu%20gia%20dich%20vu%20thong%20tin%20ap%20dung%20tai%20So%20GDCK%20TPHCM.pdf>

Giá, licensing và availability phải được xác minh lại tại thời điểm đăng ký;
không hard-code thông tin thương mại từ plan này.

### 2.2 SSI capability map và giới hạn thiết kế

Theo Data Spec v2.2 trong workspace, SSI FastConnect cung cấp:

| SSI interface | Dữ liệu dùng trong Track B VN |
|---|---|
| `IntradayOhlc` | Historical OHLCV 1 phút cho stock/index/derivatives theo symbol |
| `DailyOhlc`, `DailyIndex`, `DailyStockPrice` | EOD cross-check, foreign flow và audit |
| `Securities`, `SecuritiesDetails` | Danh sách instrument, market và security type |
| `IndexList`, `IndexComponents` | Danh sách index và constituent snapshot |
| Streaming `X` | Trade/quote; sample spec có tới 10 mức bid/ask cho derivatives |
| Streaming `MI` | VN30/VN-Index, advances, declines, ceiling/floor và turnover |
| Streaming `B` | Realtime OHLC bars cho stock, index và derivatives |
| Streaming `R` | Foreign-room/foreign-flow snapshot |

Thiết kế phải tôn trọng bốn giới hạn chưa được chứng minh:

1. `IntradayOhlc` là bar data, không phải historical order book.
2. Top-10 depth chỉ được coi là live feature sau khi tự capture và audit; không
   giả định SSI trả historical depth cho các crisis cũ.
3. `IndexComponents` không có tham số as-of trong spec hiện có, nên chưa đủ để
   tái tạo point-in-time VN30 membership.
4. Open interest, expiry calendar và historical session-rule versions chưa được
   xác nhận từ các endpoint hiện có.

Vì vậy model offline chính phải chạy được chỉ với historical 1-minute core.
Depth-10/OBI là module enhanced chạy shadow cho đến khi có đủ archive để
backtest cùng split với core model. Không so sánh live-only features với
historical baselines như thể chúng dùng cùng information set.

Credential policy:

- Không commit `consumerID`, `consumerSecret`, access token hoặc file key.
- Runtime lấy secret từ environment/local secret file nằm trong `.gitignore`.
- Không ghi credential vào logs, manifests, reports, exception text hoặc test
  fixtures; auth smoke test chỉ lưu status code và entitlement đã redact.

### 2.3 Dữ liệu bắt buộc

#### VN30 futures

- Tất cả contract codes đang niêm yết, không chỉ front-month.
- Timestamp với độ phân giải gốc.
- Trade price, volume, cumulative volume.
- Bid/ask L1; ưu tiên Top 3 hoặc Top 10 nếu mua được.
- Open interest theo contract.
- Reference/ceiling/floor, settlement price, expiry date.
- Trading status và auction/continuous session nếu feed có.

#### Cash market

- VN30 và VN-Index intraday.
- OHLCV/turnover của constituent stocks.
- Point-in-time VN30 membership và effective dates.
- Advancers/decliners/unchanged, limit-up/limit-down counts.
- Foreign net flow nếu source cho phép.

#### Reference data

- Trading calendar, holidays và special sessions.
- Session/rule versions theo effective date.
- Futures contract specification và expiry calendar.
- Corporate actions nếu raw constituent prices chưa adjusted.

### 2.4 Minimum viable coverage gate

Không bắt đầu model VN trước khi có:

- Ít nhất 5 năm dữ liệu liên tục; mục tiêu ưu tiên 2018 đến hiện tại.
- Bao phủ ít nhất các stress regimes lớn của 2018, COVID 2020 và selloff 2022.
- Tối thiểu 1,000 trading sessions sau cleaning.
- Coverage ít nhất 98% expected minute bars trong mỗi session dùng để train.
- Đủ contract metadata để dựng continuous futures không look-ahead.
- VN30/VN-Index timestamps align được với futures.
- Data license cho phép lưu, xử lý và trình diễn output dẫn xuất.

Nếu chỉ có daily data hoặc thiếu contract history, Track B VN dừng ở Phase VN0.

---

## 3. Target repository structure

```text
config/
└── vn_market.yaml

data/vn/
├── raw/
│   ├── hnx_derivatives/
│   ├── hose_indices/
│   ├── hose_components/
│   └── reference/
├── staged/
├── processed/
│   ├── vn30f_contracts.parquet
│   ├── vn30f_continuous.parquet
│   ├── vn30_index.parquet
│   └── market_breadth.parquet
├── features/
│   └── vn_minute_features.parquet
├── events/
│   ├── event_catalog.parquet
│   ├── event_catalog_review.csv
│   └── label_policy.json
├── splits/
│   └── split_manifest.json
└── crisis_fingerprints/

src/data/
├── vn_importer.py
├── vn_schema.py
├── vn_calendar.py
├── futures_roll.py
├── vn_cleaner.py
└── vn_feature_engineer.py

src/models/
├── vn_event_miner.py
├── regime_classifier.py
├── crisis_fingerprinter.py
├── crisis_simulator.py
└── early_warning.py

scripts/
├── vn_phase0_scope.py
├── vn_phase1_import.py
├── vn_phase2_process.py
├── vn_phase3_features.py
├── vn_phase4_events.py
├── vn_phase5_regime.py
├── vn_phase6_fingerprints.py
├── vn_phase7_backtest.py
├── vn_phase8_dashboard.py
└── vn_phase9_finalize.py

reports/vn/
├── phase0_data_feasibility.*
├── phase1_import_checkpoint.*
├── phase2_quality_checkpoint.*
├── phase3_feature_checkpoint.*
├── phase4_event_checkpoint.*
├── phase5_regime_checkpoint.*
├── phase6_fingerprint_checkpoint.*
├── phase7_ews_checkpoint.*
└── final_checkpoint.*
```

Raw/processed data và fitted models không commit vào Git. Schema, manifests,
event policy, split manifest và checkpoint reports phải được commit.

---

## 4. Phase dependency

```text
VN0 Scope + data feasibility
 ↓
VN1 Immutable import
 ↓
VN2 Session-aware processing + continuous futures
 ↓
VN3 Feature store
 ↓
VN4 Crisis mining + frozen event-level splits
 ↓
VN5 Regime classifier + classical baselines
 ↓
VN6 Fingerprints + VN crisis simulator
 ↓
VN7 EWS calibration + untouched backtest
 ↓
VN8 VN-only dashboard
 ↓
VN9 Final audit and release
```

---

# PHASE VN0 — Scope, sample data and feasibility gate

## Objective

Chứng minh rằng dữ liệu VN cần thiết thực sự tồn tại, có quyền sử dụng và có
schema đủ để triển khai trước khi sửa model.

## Work items

1. Bảo vệ credential SSI và chạy auth smoke test không lộ secret.
2. Lập entitlement matrix cho các interface:
   - `SecuritiesDetails` với market `DER`;
   - `IntradayOhlc` cho futures, VN30/VN-Index và constituent;
   - `IndexComponents`, `DailyOhlc`, `DailyIndex`, `DailyStockPrice`;
   - streaming `X`, `MI`, `B`, `R`.
3. Probe historical coverage tại các anchor dates của 2018, COVID 2020, 2022
   và hiện tại; ghi earliest retrievable date, pagination, rate limit và missing
   fields thay vì chỉ thử ngày gần nhất.
4. Tạo `config/vn_market.yaml` với:
   - timezone;
   - expected sessions;
   - price/volume units;
   - SSI source identifiers và endpoint classes;
   - paths;
   - coverage thresholds.
5. Thu historical sample tối thiểu 5 trading days, gồm:
   - một ngày bình thường;
   - một ngày biến động cao;
   - một expiry/roll day nếu có thể.
6. Capture ít nhất một live session SSI `X` + `MI` để audit Top-10 depth,
   sequence/timestamp semantics, reconnect và duplicate behavior.
7. Lập data dictionary và source-gap matrix cho expiry/OI/calendar,
   point-in-time membership và historical depth.
8. Xác minh license, retention và demo rights.
9. Quyết định chính thức data tier:
   - `HISTORICAL_1M_CORE`;
   - `LIVE_DEPTH10_SHADOW` nếu stream audit PASS;
   - `HISTORICAL_DEPTH_ENHANCED` chỉ khi có archive hợp lệ.
10. Freeze BTC artifacts dưới nhãn `crypto_prototype`; không xóa cho đến khi
   VN1 import checkpoint PASS.

## Deliverables

- `config/vn_market.yaml`
- `docs/vn/data_contract.md`
- `reports/vn/phase0_ssi_entitlements.json` đã redact
- `reports/vn/phase0_ssi_history_probe.csv`
- `reports/vn/phase0_data_feasibility.json`
- Sample manifest gồm source, checksum, timezone, fields và license note.

## Exit gate

- [ ] SSI auth/entitlement PASS mà không lộ credential trong output.
- [ ] Historical probes chứng minh được earliest date và coverage thực tế.
- [ ] Historical sample parse được bằng code, không chỉnh tay.
- [ ] Timestamp/session semantics rõ ràng.
- [ ] Có contract code và lộ trình lấy expiry/OI metadata.
- [ ] Có VN30/VN-Index để align.
- [ ] Historical core và live-shadow tier được ghi rõ, không trộn features.
- [ ] License/use case được xác nhận.
- [ ] Có lộ trình đạt minimum viable coverage.

**NO-GO:** Streaming chạy được nhưng historical 1-minute không bao phủ đủ các
regime cũ vẫn được tính là fail. Không đạt các điều kiện trên thì chưa sang VN1.

---

# PHASE VN1 — Immutable VN market import

## Objective

Tạo raw data layer reproducible, immutable và có provenance.

## Work items

1. Implement adapters theo source, không trộn source-specific parsing vào model.
2. Chuẩn hóa canonical schemas:

```text
futures_trade:
  timestamp, trading_date, contract, price, quantity, cumulative_volume,
  session, source_sequence

futures_book:
  timestamp, contract, bid_px_1..N, bid_qty_1..N,
  ask_px_1..N, ask_qty_1..N

index_bar:
  timestamp, symbol, open, high, low, close, volume, value

component_bar:
  timestamp, symbol, open, high, low, close, volume, value,
  ceiling, floor, reference
```

3. Lưu raw file nguyên trạng; normalized copies nằm ở `staged/`.
4. Manifest cho mỗi file:
   - SHA-256;
   - byte size;
   - record count;
   - timestamp min/max;
   - source/version;
   - ingest time.
5. Import point-in-time VN30 membership.
6. Reject file silently changing checksum dưới cùng source key.

## Tests

- Schema coercion and units.
- Millisecond/second timestamp detection.
- Duplicate sequence handling.
- Corrupt/truncated file rejection.
- Checksum determinism.
- Membership effective-date lookup.

## Exit gate

- [ ] Tối thiểu 1,000 sessions imported hoặc coverage plan được phê duyệt.
- [ ] Không duplicate business key ngoài rule được giải thích.
- [ ] 100% raw files có manifest/checksum.
- [ ] Point-in-time membership available.
- [ ] Import rerun idempotent.

---

# PHASE VN2 — Session-aware cleaning and continuous VN30F

## Objective

Tạo dữ liệu sạch mà không làm mất đặc thù microstructure của thị trường VN.

## Work items

### Session/calendar handling

- Convert toàn bộ timestamp về `Asia/Ho_Chi_Minh` nhưng lưu thêm UTC.
- Gắn `trading_date`, `session`, `minute_in_session`.
- Không forward-fill qua lunch break, overnight hoặc holiday.
- Auction/continuous sessions phải tách riêng nếu feed thể hiện.
- Rule/session changes phải version theo effective date, không hard-code một
  calendar cho toàn lịch sử.

### Cleaning

- Deduplicate theo source sequence/trade id.
- Validate price collar/reference khi fields tồn tại.
- Flag, không tự xóa, zero-volume bars và locked limit bars.
- Outlier cleaning chỉ dùng trailing information.
- Preserve gap flags và segment ids.

### Continuous futures

- Giữ toàn bộ contract-level series làm source of truth.
- Tạo `active_contract`, `roll_flag`, `days_to_expiry`.
- Roll decision dùng dữ liệu đã biết tại close ngày trước; áp dụng từ session sau.
- Default rule:
  - roll sang next-month nếu previous-day next volume vượt current volume;
  - hoặc bắt buộc roll theo expiry buffer đã cấu hình;
  - không dùng future volume để sửa lịch roll quá khứ.
- Dùng chained returns/back-adjustment cho price continuity.
- Basis luôn tính từ raw active-contract price, không dùng adjusted price.

## Quality checks

- Expected minute coverage theo session/day.
- Price monotonic timestamp and duplicate keys.
- Cross-check EOD OHLC/volume với official summary.
- Roll discontinuity report.
- Index/futures alignment tolerance.

## Exit gate

- [ ] Coverage ≥98% trên sessions dùng cho modeling.
- [ ] EOD volume reconciliation error nằm trong tolerance đã freeze.
- [ ] Không có future-aware roll decision.
- [ ] Không fill qua session boundaries.
- [ ] Roll days và expiry days có audit report.

---

# PHASE VN3 — VN feature store

## Objective

Tạo một feature matrix causally valid, có provenance cho mỗi feature.

## Feature groups

### Futures microstructure

- Log return, range, realized volatility.
- Trade intensity and signed trade-flow imbalance.
- True OBI/depth/spread chỉ khi data tier cho phép.
- Bid-ask spread, depth slope, depth depletion.
- Volume/OI change, volume-to-OI ratio.
- Days-to-expiry and roll flags.

### Cash–futures relationship

- Front-contract basis và standardized basis.
- Basis momentum/reversion.
- Futures lead-lag features computed with past lags only.
- VN30 and VN-Index returns/realized volatility.

### Market breadth

- Advancer/decliner ratio.
- Return dispersion across point-in-time VN30 members.
- Share of constituents at floor/ceiling.
- Cross-sectional downside breadth.
- Turnover and foreign-flow pressure where licensed.

### QRW observations

- Probability variance.
- Skewness.
- Kurtosis.
- Entropy.
- Directional pressure feature matching the actual data tier.

## Feature registry

Mỗi feature phải có:

```json
{
  "name": "vn30f_basis_z_60m",
  "source": ["vn30f_raw", "vn30_index"],
  "lookback": "60 trading minutes",
  "lag": 1,
  "available_at": "end_of_minute",
  "causal": true,
  "missing_policy": "no_cross_session_fill"
}
```

## Exit gate

- [ ] 100% model features có registry entry.
- [ ] No NaN/Inf ngoài explicit warm-up rows.
- [ ] Availability timestamp test PASS.
- [ ] Trade-flow proxy và true OBI không bị trộn.
- [ ] Point-in-time breadth không có survivorship leakage.
- [ ] Feature recomputation deterministic.

---

# PHASE VN4 — Crisis event mining and frozen splits

## Objective

Đào crisis/stress events bằng policy cố định, không cherry-pick theo model output.

## 4.1 Event definitions

Ngưỡng được estimate chỉ trên development period, sau đó freeze.

### Fast crash candidate

- Forward 30-minute return thuộc extreme left tail.
- Trailing realized volatility thuộc extreme upper tail.
- Breadth xác nhận market-wide move nếu component data tồn tại.

### Sustained selloff candidate

- Drawdown peak-to-trough trong 1–5 sessions vượt threshold train-only.
- Recovery chưa vượt predefined fraction trước khi event kết thúc.

### Liquidity stress candidate

- Spread/depth deterioration hoặc trade-flow pressure extreme.
- Basis dislocation và futures volume/OI shock.
- Không dùng liquidity label nếu source chỉ có OHLCV.

### Limit-pressure candidate

- Tỷ lệ VN30 constituents ở/near floor vượt train-only threshold.
- Breadth and turnover confirmation.

## 4.2 Event consolidation

- Merge candidate timestamps trong cùng stress cluster.
- `onset`: first causal threshold crossing.
- `peak`: worst drawdown/liquidity point.
- `end`: recovery or timeout rule.
- Minimum separation giữa independent events được freeze.
- Store pre-onset window, event window và post-event window.
- Event taxonomy:
  - `FAST_CRASH`;
  - `GRADUAL_SELLOFF`;
  - `LIQUIDITY_STRESS`;
  - `BASIS_DISLOCATION`;
  - `LIMIT_PRESSURE`;
  - multiple tags allowed.

## 4.3 Control construction

- Controls phải nằm ngoài event/embargo windows.
- Match theo time-of-day, month/market era và liquidity regime.
- Không chọn controls chỉ vì model score thấp.
- Control selection seed và candidate pool phải lưu trong manifest.

## 4.4 Split policy

Split theo event cluster và chronology:

```text
development train → threshold/model fitting
development validation → model/alert selection
untouched final test → một lần duy nhất sau freeze
```

- Không cho cùng event xuất hiện ở hai splits.
- Purge/embargo overlapping lookback windows.
- Final test chứa last 20% event clusters nếu có ít nhất 5 events.
- Nếu total independent stress clusters <15 hoặc severe crises <5:
  kết quả bắt buộc gắn nhãn `EXPLORATORY`.
- Nếu final test <5 events: không báo một con số “accuracy” duy nhất.

## Baseline event catalog review

Human review chỉ được:

- xác nhận data outage/corporate calendar artifact;
- gắn causal narrative/taxonomy;
- không xóa event vì model dự đoán sai.

Mọi override phải có `reason`, `reviewer`, `timestamp` và giữ original label.

## Exit gate

- [ ] Label policy versioned và hash trong catalog.
- [ ] Event miner deterministic.
- [ ] Không overlap giữa train/validation/test.
- [ ] Controls disjoint và matched.
- [ ] Event count đủ để xác định claim level.
- [ ] Final test manifest locked read-only.

---

# PHASE VN5 — Regime classifier and fair baselines

## Objective

Train regime classifier chuyên VN và chứng minh QRW features có incremental value.

## Models

### Required baselines

1. Realized-volatility threshold.
2. Logistic regression on non-QRW VN features.
3. Gaussian HMM on non-QRW VN features.
4. QRW + VN features HMM/classifier.

Không so QRW model phức tạp với baseline bị thiếu key market features.

## Training protocol

- StandardScaler fit trên train only.
- HMM semantic-state mapping fit trên train only.
- Sequence lengths tách theo trading day/event; không học transition qua gaps.
- Hyperparameters chọn trên validation only.
- Report results theo market era và event type.

## Required metrics

- Macro F1 và balanced accuracy cho regime state.
- Per-class precision/recall.
- Confusion matrix theo event, không chỉ per-minute.
- Brier score/calibration error cho posterior.
- State persistence and transition sanity.
- Incremental comparison: QRW model vs same baseline + no QRW features.

## Exit gate

- [ ] Model hội tụ ở tất cả approved seeds.
- [ ] QRW model không kém baseline chính trên validation AUCPR/F1 ngoài tolerance.
- [ ] Crisis recall đạt validation threshold đã freeze.
- [ ] Posterior calibration acceptable hoặc được recalibrate trên validation.
- [ ] Không đọc final test.

Nếu QRW không thêm value, giữ baseline làm production candidate và ghi kết quả
negative; không chỉnh event labels để cứu QRW.

---

# PHASE VN6 — VN crisis fingerprints and simulator

## Objective

Tạo fingerprint library hoàn toàn từ VN events và calibrate unitary crisis coins.

## Work items

1. Build fingerprint cho từng train/validation event:
   - probability mean/std;
   - variance/skew/kurtosis/entropy series;
   - basis, breadth, liquidity signature;
   - T−180/T−60/T−30/T−15/T−5 onset signature;
   - event taxonomy and source provenance.
2. Không build fingerprint từ final-test events trước final evaluation.
3. Similarity:
   - normalize theo train distribution;
   - compare within same feature availability tier;
   - use cosine + weighted Wasserstein/DTW;
   - calibration on validation only.
4. Simulator:
   - unitary coin property;
   - Hadamard recovery at normal parameters;
   - calibrate VN event coins;
   - report calibration error per event type;
   - scenario paths expressed in VN30/VN30F returns.

## Exit gate

- [ ] Mỗi fingerprint qua schema/provenance validation.
- [ ] No final-test fingerprint leakage.
- [ ] Coin unitary tests PASS.
- [ ] Calibration error target được freeze trước validation.
- [ ] Identical-event similarity and ranking tests PASS.
- [ ] Simulator severity produces monotonic risk metrics.

---

# PHASE VN7 — EWS calibration and event-level backtest

## Objective

Đánh giá early warning với threshold freeze trên validation và final test thật sự
untouched.

## CPS design

```text
raw risk = fingerprint similarity × regime weight × market confirmation

market confirmation:
  basis dislocation
  breadth deterioration
  volatility/liquidity stress

CPS = calibrated percentile of raw risk on validation controls
```

- Calibrate riêng theo regime nếu validation chứng minh distribution khác nhau.
- Persistence/min-duration chọn trên validation only.
- Freeze CPS mapping, threshold và persistence thành JSON có checksum.
- Final test chỉ load frozen policy.

## Metrics

Primary metrics phải tính theo event:

- Event recall.
- Median/mean lead time với confidence interval.
- False alert episodes per 20 sessions.
- Alert precision.
- Missed-event list.
- AUCPR (ưu tiên hơn ROC-AUC do class imbalance).
- Brier score and reliability curve.
- Performance by event type and market era.

Per-minute false-positive rate chỉ là secondary diagnostic.

## Statistical protocol

- Bootstrap theo event clusters, không bootstrap từng minute độc lập.
- Report sample size cạnh mọi metric.
- Không in `p=0`; dùng lower numerical bound.
- Compare EWS với:
  - volatility threshold;
  - breadth/basis rules;
  - non-QRW classifier.

## Validation gate before final test

Các con số cụ thể được freeze sau VN4 event audit. Default planning target:

- validation event recall ≥70%;
- median lead time ≥15 trading minutes;
- false alert episodes ≤1 per 20 sessions;
- QRW EWS không kém fair baseline ngoài predefined tolerance.

## Final-test reporting

- Nếu final test ≥5 events: report metrics + event-bootstrap intervals.
- Nếu final test <5 events: report event-by-event outcomes, không claim accuracy.
- Một missed severe crisis phải được phân tích riêng, không che bằng average.

## Exit gate

- [ ] Frozen policy hash trước test.
- [ ] Final test executed exactly once by default.
- [ ] All events and misses listed.
- [ ] False alert episodes reported.
- [ ] Baseline comparison complete.
- [ ] Claim level matches event count.

---

# PHASE VN8 — VN-only dashboard and replay

## Objective

Chuyển dashboard hiện tại từ BTC prototype sang VN market product.

## UI changes

### Top bar

- VN30/VN-Index latest values.
- VN30F active contract and days to expiry.
- CPS, regime, data timestamp and feed tier.

### Left panel

- VN regime gauge/history.
- Historical VN analogs only.
- Alert log and frozen policy version.
- Validation/final-test disclaimer.

### Center panel

- QRW distribution.
- Futures basis and cash breadth.
- L2 OBI only if data tier supports it; otherwise label `Trade-flow proxy`.
- VN crisis fingerprint overlays.

### Right panel

- Replay actual VN events.
- QRW calibrated scenario simulator.
- VaR/ES and path fan chart.
- Contract/roll context.

## Replay modes

- Historical event replay using precomputed states.
- Normal control replay.
- Live mode only after live feed entitlement and latency audit.
- Replay must never expose a future row to the current state.

## Exit gate

- [ ] Không còn BTC labels/analogs trong active UI.
- [ ] Feed tier visible.
- [ ] Roll/expiry visible.
- [ ] Replay is causally ordered.
- [ ] Streamlit AppTest and HTTP smoke PASS.
- [ ] Missing artifacts fail closed with actionable message.

---

# PHASE VN9 — Final audit, packaging and release

## Objective

Chứng minh toàn bộ claim bằng evidence reproducible và đóng gói VN-only pipeline.

## Completion audit

1. Rebuild từ immutable raw data trên clean workspace.
2. Verify checksums and manifests.
3. Run every phase gate in dependency order.
4. Run full test suite.
5. Verify final-test policy hash and one-shot run log.
6. Run dashboard HTTP smoke.
7. Generate final report with limitations and claim level.

## Required final artifacts

- `reports/vn/final_checkpoint.json`
- `reports/vn/final_checkpoint.md`
- `reports/vn/event_catalog_summary.md`
- `reports/vn/final_test_results.json`
- `reports/vn/model_card.md`
- `reports/vn/data_card.md`
- `results/vn/frozen_policy.json`
- VN-only dashboard demo state.

## Final release gate

- [ ] All prior phase gates PASS.
- [ ] Rebuild is deterministic.
- [ ] No final-test leakage audit finding.
- [ ] Data/license requirements satisfied.
- [ ] Claims match sample size and uncertainty.
- [ ] Dashboard displays limitations.
- [ ] BTC prototype is excluded from active VN outputs.

---

## 5. Test plan

### Unit tests

- Source adapters and schemas.
- Calendar/session segmentation.
- Futures roll causality.
- Feature availability timestamps.
- Event mining and consolidation.
- Split purge/embargo.
- HMM/fingerprint/simulator/EWS logic.
- Dashboard figure and AppTest.

### Property tests

- Probability sums to one.
- Coin matrices are unitary.
- No transition across sequence boundaries.
- Severity increases downside risk monotonically.
- Import and feature builds are deterministic.

### Leakage tests

- Mutating future rows cannot change past cleaned rows/features.
- Roll decision at day D cannot use D+1 data.
- Membership after date T cannot change breadth before T.
- Threshold/model fit cannot see validation/test.
- Final-test fingerprints do not exist before final evaluation.

### Integration tests

- Raw → staged → processed → features.
- Features → events → split manifest.
- Train → frozen policy → backtest.
- Artifacts → dashboard replay.
- Clean-workspace full rebuild.

---

## 6. Milestones and estimated effort

Thời gian bắt đầu tính sau khi Phase VN0 có sample data hợp lệ.

| Phase | Estimate | Main risk |
|---|---:|---|
| VN0 | 2–5 days | Data entitlement/schema |
| VN1 | 4–7 days | Multiple vendor formats |
| VN2 | 5–8 days | Session rules and futures rolls |
| VN3 | 5–7 days | Point-in-time breadth/L2 availability |
| VN4 | 5–8 days | Too few independent events |
| VN5 | 5–7 days | QRW adds no incremental value |
| VN6 | 4–6 days | Fingerprint calibration stability |
| VN7 | 5–8 days | Recall/FPR trade-off |
| VN8 | 3–5 days | Replay/live data integration |
| VN9 | 2–4 days | Rebuild and leakage audit |

Expected total: **8–12 weeks**, dominated by data availability and cleaning.

---

## 7. Execution order starting now

Operational remediation gates, test names and artifact order are maintained in
`Track_B_VN_Remediation_Pipeline.md`. That checklist is the execution source of
truth; this document remains the detailed target architecture.

Thứ tự mở work package:

1. R0 ổn định repository và claim semantics.
2. R1 sửa causal features, online HMM và cache provenance.
3. R2 thực thi **Phase VN0** với SSI FastConnect:
   - chạy redacted auth + entitlement smoke test;
   - probe historical coverage ở 2018, 2020, 2022 và hiện tại;
   - import sample 5 trading days và capture một live session `X` + `MI`;
   - viết `data_contract.md`, canonical schemas và source-gap matrix;
   - implement sample parser + coverage/schema audit;
   - trả `GO`, `CONDITIONAL_GO` hoặc `NO_GO` checkpoint.

Không port classifier/fingerprint/dashboard sang VN trước khi R1 và R2 cùng
PASS. Điều này tránh đưa leakage cũ sang model mới hoặc xây xong pipeline rồi
mới phát hiện data không đủ field, history hay quyền sử dụng.

---

## 8. Definition of success

Track B VN được coi là hoàn thiện khi:

- Toàn bộ active data/model/fingerprint là VN-only.
- Crisis labels được tạo bởi policy versioned, không cherry-pick.
- Evaluation split theo event và chronology.
- Final test untouched và có audit evidence.
- EWS beat hoặc ít nhất không kém fair non-QRW baseline ngoài tolerance.
- Lead time, recall và false alerts được report theo event với uncertainty.
- Dashboard replay causally correct.
- Claim level phù hợp số lượng crisis events thực tế.

Nếu dữ liệu hoặc kết quả không đủ để chứng minh predictive accuracy, output hợp
lệ vẫn là một **exploratory VN crisis intelligence prototype** với giới hạn được
ghi rõ; không biến nó thành production claim bằng cách nới label hay test gate.
