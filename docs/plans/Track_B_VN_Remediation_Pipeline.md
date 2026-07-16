# Track B VN — Remediation and Delivery Pipeline

> **Vai trò:** Checklist triển khai để đưa dự án từ BTC engineering prototype
> sang VN-only crisis intelligence system có evaluation causal.
> **Nguồn thiết kế chi tiết:** `Track_B_VN_Market_Implementation_Plan.md`
> **Quy tắc:** Phase sau không được dùng artifact của phase trước nếu exit gate
> chưa PASS. `CONDITIONAL GO` không được phép mở final test.

---

## 1. Baseline hiện tại

| Hạng mục | Trạng thái | Cách xử lý |
|---|---|---|
| BTC Track B pipeline | Engineering complete, research validation invalid | Freeze thành `crypto_prototype`; không trộn vào VN |
| Automated tests | Full suite PASS; count nằm trong R0 baseline report | Giữ làm regression baseline; bổ sung causal/leakage tests |
| Feature causality | FAIL prefix invariance | Sửa ở R1 trước khi port model |
| HMM inference | Dùng full-sequence smoothing/Viterbi | Tách online filter khỏi offline analysis |
| Fingerprint backtest | Có self-event/test leakage | Library phải train-only và exclude event đang test |
| Controls | Derived từ crisis windows | Thay bằng matched controls ngoài event/embargo |
| Event count | 4 crypto events | Không dùng cho claim VN |
| SSI credentials | Local loader PASS, live entitlement chưa xác minh | Probe ở R2, output redact |
| VN data | Chưa import | Chỉ bắt đầu sau R2 GO |
| Git/release state | Worktree nhiều deletion/untracked files | Stabilize ở R0 |

---

## 2. Dependency pipeline

```text
R0 Repository + claim stabilization
                ↓
R1 Causal engine remediation
                ↓
R2 SSI/VN data feasibility gate
                ↓
R3 Immutable import, cleaning, roll and feature store
                ↓
R4 Deterministic crisis mining + frozen event splits
                ↓
R5 Fair baselines + VN regime classifier
                ↓
R6 Train-only fingerprints + validated simulator
                ↓
R7 Frozen EWS calibration + event-level final backtest
                ↓
R8 Causal replay + SSI live shadow dashboard
                ↓
R9 Rebuild audit, documentation and release
```

R1 có thể dùng BTC/synthetic fixtures để test causal mechanics, nhưng mọi model
artifact tạo ra ở R1 chỉ là test artifact. Model VN thật chỉ được fit từ R5.

---

# R0 — Repository and claim stabilization

> **Execution status:** `PASS`. Claim migration, tests, secret audit, inventory
> và clean-worktree commit scope đã hoàn tất. BTC remains an explicitly frozen
> exploratory engineering prototype.

## Lỗi cần sửa

- Active Track B code, plans và tests còn untracked trong worktree có nhiều file
  bị xóa.
- `PASS` hiện tại dễ bị hiểu là predictive validation pass dù checkpoint tự ghi
  nhận replay in-sample.
- README test count đã stale.
- Private/trading key cũ vẫn là plaintext file trong workspace dù đã ignore.

## Implementation

1. Lập inventory ba nhóm:
   - active VN migration files;
   - frozen BTC prototype files;
   - legacy outputs đã quyết định xóa.
2. Không restore/xóa hàng loạt trước khi review diff theo nhóm.
3. Thêm `claim_level` vào mọi checkpoint:
   - `ENGINEERING_PASS`;
   - `EXPLORATORY_RESEARCH`;
   - `VALIDATED_RESEARCH`;
   - `PRODUCTION_CANDIDATE`.
4. Đổi final BTC status thành `ENGINEERING_PASS`; không dùng một field `PASS`
   cho cả engineering và predictive validity.
5. Sinh test count động trong finalizer; README không hard-code con số này.
6. Giữ `.secrets/` và legacy SSI key file ngoài Git. Sau khi auth mới PASS,
   chuyển private/trading key ra ngoài project hoặc rotate; thao tác xóa cần xác
   nhận riêng.
7. Tạo baseline audit JSON gồm commit, Python/dependency versions, test result,
   known leakage findings và active claim level.

## Deliverables

- `reports/vn/remediation_baseline.json`
- `docs/vn/claim_policy.md`
- Một Git revision sạch chứa source/config/tests cần thiết, không chứa data/key.

## Tests

- Secret value không xuất hiện trong tracked files hoặc logs.
- Finalizer không thể trả `VALIDATED_RESEARCH` nếu thiếu final-test evidence.
- README commands chạy được từ project root trên Windows.

## Exit gate R0

- [ ] Worktree/revision scope được xác định rõ.
- [ ] BTC được gắn nhãn engineering prototype.
- [ ] 118+ regression tests pass.
- [ ] Không có tracked secret.
- [ ] Không còn predictive claim dựa trên in-sample replay.

---

# R1 — Causal engine remediation

> **Execution status:** `PASS`. Causal feature and forward-filter prefix
> invariance, sequence reset, frozen scaler, offline-schema rejection and
> provenance-aware cache are verified in `reports/vn/r1_causal_engine.json`.

## Lỗi cần sửa

- Feature scale dùng median của toàn event nên thay đổi khi nối future rows.
- HMM `predict`/`predict_proba` dùng cả sequence; backtest dùng smoothed regime.
- Feature cache không invalidated khi config/code thay đổi.

## Implementation

1. Tách API thành:
   - `fit(train_sequences)`;
   - `transform_causal(frame, frozen_state)`;
   - `filter_step(x_t)` hoặc `filter_prefix(X_1:t)`;
   - `smooth_offline(sequence)` chỉ dùng cho descriptive analysis.
2. Thay full-event median bằng một trong hai policy được version:
   - scaler/reference statistics fit trên train rồi freeze; hoặc
   - trailing/expanding statistic dùng dữ liệu đến `t-1`.
3. EWS chỉ được dùng forward-filtered posterior. Viterbi/backward posterior phải
   có suffix `_offline` và không được có mặt trong backtest/live schemas.
4. Feature artifact key phải hash:
   - raw manifest checksum;
   - feature config;
   - source schema version;
   - feature code version.
5. Loại test Welch giữa feature và cluster label được tạo từ chính feature khỏi
   validation gate. Giữ nó tối đa như cluster-description diagnostic.

## Required tests

- `test_feature_prefix_invariance`
- `test_online_filter_prefix_invariance`
- `test_offline_smoothing_rejected_by_ews`
- `test_train_scaler_not_refit_on_validation`
- `test_feature_cache_invalidates_on_config_change`
- `test_sequence_boundary_resets_filter_state`

Prefix invariant contract:

```text
pipeline(X[0:t])[-1] == pipeline(X[0:T])[t-1]
```

cho mọi test prefix `t`, ngoại trừ fields được ghi rõ là offline descriptive.

## Exit gate R1

- [ ] 100% causal feature prefixes invariant trong tolerance đã định.
- [ ] 100% online posterior prefixes invariant.
- [ ] EWS schema không chứa smoothed/Viterbi label.
- [ ] Cache provenance hash PASS.
- [ ] Full regression suite PASS.

---

# R2 — SSI/VN data feasibility gate

> **Execution status:** evidence gate remains `NO_GO`, but SSI legacy auth is
> now verified. A rate-paced probe parses valid 1-minute samples for 2019,
> COVID 2020 and 2022; it still does not prove a complete 2018-current route.
> The gate is now source-neutral: a validated FiinQuant/HNX/FireAnt licensed
> archive can supply the historical core without SSI live streaming. FiinQuant
> collection, promotion and VN2/VN3 checkpoint builders are implemented. See
> `reports/vn/phase0_data_feasibility.json` and
> `docs/vn/r2_alternative_route.md`.

## Objective

Chứng minh SSI thực sự cung cấp historical coverage cần thiết trước khi xây model
VN. Streaming chạy được nhưng thiếu historical data vẫn là `NO-GO`.

## Implementation

1. Chạy redacted auth test bằng `scripts/ssi_phase0_smoke.py --auth`.
2. Probe entitlement cho:
   - `SecuritiesDetails` market `DER`;
   - `IntradayOhlc` futures, VN30/VN-Index và constituents;
   - `IndexComponents`, daily endpoints;
   - streaming `X`, `MI`, `B`, `R`.
3. Probe anchor dates ở 2018, 2020, 2022 và hiện tại.
4. Ghi earliest retrievable date, pagination, rate limit, timezone, missing
   fields và license/retention rights.
5. Import sample năm ngày: normal, high-volatility và expiry/roll day.
6. Capture một live session `X + MI` trước R8 để audit Top-10, reconnect,
   duplicate và timestamp behavior; live shadow không chặn historical R3.
7. Chốt data tiers:
   - `HISTORICAL_1M_CORE`;
   - `LIVE_DEPTH10_SHADOW`;
   - `HISTORICAL_DEPTH_ENHANCED` chỉ nếu archive thật tồn tại.

## Deliverables

- `config/vn_market.yaml`
- `docs/vn/data_contract.md`
- `reports/vn/phase0_ssi_entitlements.json`
- `reports/vn/phase0_ssi_history_probe.csv`
- `reports/vn/phase0_data_feasibility.json`

## Exit gate R2

- [x] SSI legacy auth PASS, output redact.
- [ ] Required core datasets PASS từ SSI hoặc một licensed archive hợp lệ.
- [ ] Có route tới tối thiểu 5 năm/1.000 sessions historical core.
- [ ] Contract, expiry và index alignment có source rõ.
- [ ] License/use case được xác nhận cho selected core provider.
- [ ] Sample parse tự động, không chỉnh tay.

Kết quả hợp lệ: `GO`, `CONDITIONAL_GO` hoặc `NO_GO`. Chỉ `GO` được sang R3;
`CONDITIONAL_GO` phải đóng toàn bộ blocking gaps trước khi model training.

## R2B — VN budget pilot lane

> **Scope status:** `ENGINEERING_ONLY`. The affordable FiinQuant tier has
> one-month real-time history and one-year daily history, so it cannot satisfy
> the R2 historical 1-minute research gate. The lane is documented in
> `docs/vn/budget_pilot.md`.

This lane exists so the project can keep building VN connector, parser,
dashboard and live-shadow ergonomics while R2 remains `NO_GO`.

Allowed:

- SSI/FiinQuant connector smoke tests and redacted probes;
- partial SSI 1-minute sample parsing;
- FiinQuant recent 1-minute pilot data if credentials allow it;
- one-year daily FiinQuant context/metadata;
- dashboard/demo outputs that display `ENGINEERING_ONLY`.

Forbidden:

- real VN2/VN3 quality checkpoints;
- frozen event catalog or split manifest;
- event-level backtest or validated research claim;
- any R3/R4 unlock.

Checkpoint:

```text
python scripts/vn_budget_pilot_checkpoint.py
```

Pilot run artifacts:

```text
python scripts/vn_budget_pilot_run.py
```

This writes only to `data/vn/pilot/` and `reports/vn/pilot/`; it is not a VN2
or VN3 checkpoint and cannot unlock R3/R4.

Competition integrity audit:

```text
python scripts/vn_competition_integrity_audit.py
```

This must return `ENGINEERING_DEMO_ONLY` before any VN pilot output is used in a
competition/demo setting.

Competition brief:

```text
python scripts/vn_competition_brief.py
```

This generates `reports/vn/pilot/competition_brief.md` and `.json` from audited
evidence only.

---

# R3 — Immutable VN import, cleaning and feature store

> **Readiness status:** `ENGINEERING_READY_WAITING_R2`. Canonical schemas,
> append-only content-addressed storage, versioned sessions, point-in-time
> membership, prior-session futures roll, causal core features and gate-lock
> tests are implemented. No real VN artifact has been imported and R3 is not
> marked PASS while R2 remains `NO_GO`. See `reports/vn/r3_readiness.json`.

## Implementation

1. Raw data append-only; mỗi request/file có source, request parameters,
   receive time, SHA-256 và schema version.
2. Chuẩn hóa timezone `Asia/Ho_Chi_Minh`, trading sessions, auctions, lunch
   break, holidays, halts và rule versions.
3. Dựng continuous VN30F từ từng contract:
   - roll policy freeze;
   - no back-adjustment using future information;
   - giữ raw contract code và roll flag.
4. Align VN30/VN-Index với futures bằng as-of policy có tolerance rõ.
5. Point-in-time membership bắt buộc cho constituent breadth.
6. Feature store tách:
   - historical 1-minute core;
   - basis/breadth;
   - live Depth-10 shadow.
7. Mọi rolling feature phải `shift(1)` khi current bar chưa đóng hoặc ghi rõ
   availability timestamp.

## Required tests

- Session/calendar boundary tests.
- Duplicate/gap/out-of-order property tests.
- `test_roll_policy_no_lookahead`
- `test_point_in_time_membership`
- `test_feature_availability_timestamp`
- Prefix invariance trên từng feature family.
- Raw checksum rebuild tạo output giống nhau.

## Exit gate R3

- [ ] Coverage ≥98% expected bars trên sessions được dùng.
- [ ] Raw → canonical → feature rebuild deterministic.
- [ ] Không dùng current VN30 membership cho lịch sử.
- [ ] Historical core không phụ thuộc live-only fields.
- [ ] Data quality report PASS hoặc exclusions được version.

---

# R4 — Deterministic event mining and frozen splits

> **Readiness status:** `ENGINEERING_READY_UPSTREAM_GATES_CLOSED`. The
> deterministic miner, OHLCV-safe taxonomy, matched controls, chronological
> whole-event splits, purge/embargo checks and write-once catalog/manifest are
> implemented. Actual mining is still forbidden because R2 is `NO_GO` and no
> real VN2/VN3 `PASS` checkpoints exist. See `reports/vn/r4_readiness.json`.

## Implementation

1. Estimate event thresholds chỉ trên explicit development-train interval.
2. Mine `FAST_CRASH`, `GRADUAL_SELLOFF`, `LIQUIDITY_STRESS`,
   `BASIS_DISLOCATION`, `LIMIT_PRESSURE` bằng policy versioned.
3. Onset phải là first causal threshold crossing; peak có thể là ex-post field
   nhưng không được đưa vào online inputs.
4. Merge timestamps thành independent event clusters.
   Khoảng cách được tính theo observed trading minutes, không tính giờ đóng cửa
   qua đêm như dữ liệu thị trường mới.
5. Controls nằm ngoài event plus purge/embargo windows và match theo time-of-day,
   market era, liquidity regime.
6. Split nguyên event cluster theo chronology:

```text
development train → development validation → untouched final test
```

7. Freeze event catalog, split manifest và policy hash trước R5.
8. Không gán `LIQUIDITY_STRESS` từ OHLCV/volume đơn thuần; tag này chỉ mở khi
   có trade-flow, spread hoặc depth feature hợp lệ cho data tier.

## Required tests

- `test_event_miner_deterministic`
- `test_event_clusters_do_not_cross_splits`
- `test_controls_outside_event_embargo`
- `test_no_overlapping_lookback_windows`
- `test_final_test_manifest_immutable`

## Exit gate R4

- [ ] Zero event/control overlap.
- [ ] Zero train/validation/test event overlap.
- [ ] Thresholds không đọc validation/test.
- [ ] Event count quyết định claim level.
- [ ] Nếu <15 stress clusters hoặc <5 severe crises: force `EXPLORATORY`.

---

# R5 — Fair baselines and VN regime classifier

## Models bắt buộc

1. Realized-volatility threshold.
2. Logistic regression trên non-QRW VN features.
3. Gaussian HMM trên cùng non-QRW information set.
4. QRW model trên baseline features + QRW features.

## Implementation

- Scaler/model/state mapping fit trên train only.
- Hyperparameters và probability calibration chọn trên validation only.
- Online forward filter dùng cho mọi sequential model.
- Chạy nhiều approved seeds và report stability.
- So sánh QRW incremental value bằng paired event-level evaluation.
- Không dùng per-minute Welch test làm evidence chính; bootstrap theo event
  clusters và không in `p=0`.

## Metrics

- Macro F1, balanced accuracy, per-class precision/recall.
- Event-level confusion matrix.
- AUCPR, Brier score, reliability curve.
- Performance theo event type và market era.
- Delta QRW versus non-QRW baseline với uncertainty.

## Exit gate R5

- [ ] Tất cả baselines dùng cùng split và information availability.
- [ ] Online predictions causal.
- [ ] Model calibration acceptable hoặc recalibrated trên validation.
- [ ] QRW không kém baseline ngoài tolerance đã freeze.
- [ ] Nếu QRW fail, baseline trở thành production candidate; không nới gate.

---

# R6 — Train-only fingerprints and simulator validation

## Lỗi cần sửa

- Không được dùng fingerprint của event đang test.
- Fingerprint dùng cho warning không được chứa post-onset rows.
- Current similarity chỉ so một feature vector với event mean và Wasserstein
  trên năm feature khác đơn vị.
- Simulator hiện là scenario generator, chưa phải calibrated market forecast.

## Implementation

1. Build fingerprint library chỉ từ train events.
2. Tách:
   - `pre_onset_signature` dùng cho EWS;
   - `full_event_signature` chỉ dùng descriptive replay/simulator.
3. Scale features bằng train statistics; similarity giữ feature identity.
4. Đánh giá sequence-aware distance trên pre-onset trajectories so với simple
   mean-vector baseline.
5. Trong development, chạy leave-one-event-out fingerprint audit.
6. Final test loader chỉ nhận frozen train library hash.
7. Simulator phải report đây là conditional scenario. VaR/ES chỉ được gọi là
   validated nếu coverage test trên held-out events PASS.

## Required tests

- `test_test_event_absent_from_fingerprint_library`
- `test_pre_onset_fingerprint_has_no_future_rows`
- `test_similarity_scaler_train_only`
- `test_leave_one_event_out_library`
- `test_fingerprint_hash_frozen`
- Simulator unitarity, seed and monotonic-severity tests.

## Exit gate R6

- [ ] Zero self/test fingerprint leakage.
- [ ] EWS fingerprints 100% pre-onset.
- [ ] Similarity baseline comparison complete.
- [ ] Simulator claims match empirical validation level.

---

# R7 — Frozen EWS calibration and final event backtest

## Implementation

1. Fit CPS mapping trên validation controls only.
2. Chọn threshold, persistence, cooldown và market confirmation trên validation.
3. Freeze policy JSON plus checksum trước khi đọc final test.
4. Final runner phải refuse nếu policy/library/split hashes không match.
5. Execute final test một lần mặc định; rerun phải tạo audit reason.
6. Report misses và false alerts, không chỉ averages trên recalled events.

## Primary metrics

- Event recall và alert precision.
- Lead time distribution conditional on recall, kèm missed-event count.
- False alert episodes per 20 sessions.
- AUCPR, Brier score và reliability.
- Event-cluster bootstrap confidence intervals.
- Comparison với RV, breadth/basis và non-QRW models.

## Exit gate R7

- [ ] Frozen policy existed before final-test access.
- [ ] Every final event listed exactly once.
- [ ] False alerts tính theo episode/session, không dùng row FPR làm headline.
- [ ] Baseline comparison và uncertainty complete.
- [ ] Claim level đúng với sample size và result.

---

# R8 — Causal dashboard and SSI live shadow

## Implementation

1. Replay phải chạy từng bar qua causal pipeline; không load smoothed labels để
   giả live inference.
2. Hiển thị rõ:
   - data tier;
   - model/policy version;
   - last data timestamp;
   - `EXPLORATORY`/`VALIDATED` claim badge.
3. SSI streaming collector có reconnect, heartbeat, deduplication, sequence-gap
   detection và raw append-only capture.
4. Depth-10 chạy shadow cho đến khi có đủ archive/backtest.
5. Dashboard degrade gracefully khi SSI hoặc model artifact unavailable.

## Required tests

- Replay prefix produces same output as offline causal transform.
- Stream reconnect/dedup/sequence-gap integration tests.
- Dashboard AppTest and HTTP smoke.
- No credential/token in UI, errors or logs.

## Exit gate R8

- [ ] Causal replay parity PASS.
- [ ] Live stream survives reconnect test.
- [ ] No live-only feature enters unvalidated production score.
- [ ] UI never overstates claim level.

---

# R9 — Rebuild audit and release

## Implementation

1. Rebuild from an empty generated-artifact directory using locked dependencies.
2. Add CI for Windows and one supported Linux/Python environment.
3. Add formatter/linter, type check and coverage threshold for active VN code.
4. Produce model card, data card, event catalog, feature registry and limitation
   report.
5. Verify all manifests, hashes, configs and commands from the release revision.
6. Archive BTC prototype separately from active VN artifacts.

## Final release gate

- [ ] Clean checkout rebuild PASS.
- [ ] CI, tests, causal/leakage suite and dashboard smoke PASS.
- [ ] No secrets or generated data in Git.
- [ ] Final report numbers trace to immutable artifacts.
- [ ] License and retention requirements documented.
- [ ] Release tag points to the exact evaluated revision.

---

## 3. Immediate execution order

Chỉ mở ba work packages đầu tiên:

1. **R0:** stabilize Git scope và claim semantics.
2. **R1:** sửa prefix causality, online HMM và cache provenance.
3. **R2:** xác minh SSI auth/entitlements/history rồi trả GO/NO-GO.

Không port classifier, fingerprint, simulator hoặc dashboard sang VN trước khi
R1 và R2 cùng PASS. Không mở final test trước khi R4–R7 đã freeze đầy đủ
split, model, fingerprint library và alert policy.

## 4. Definition of done

Hệ thống chỉ được coi là hoàn thiện khi:

- toàn bộ active training/evaluation data là VN-only;
- mọi online output pass prefix-invariance tests;
- event split theo cluster và chronology;
- test event không xuất hiện trong scaler/model/fingerprint/calibration;
- QRW được so với fair non-QRW baselines;
- metrics report theo event với uncertainty;
- dashboard replay causal và live-only features ở đúng data tier;
- clean checkout rebuild tạo đúng immutable evaluated artifacts.
