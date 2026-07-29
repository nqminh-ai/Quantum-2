# IMPLEMENTATION PLAN — Quantum: Mô phỏng kịch bản khủng hoảng tài chính

**Ngày lập:** 2026-07-27 · **Base commit:** `7badc93` · **Nguồn:** [AUDIT_REPORT.md](AUDIT_REPORT.md) (45/100)
**Chiến lược:** *amputate + rebuild* — giữ lõi QRW đã verify đúng, cắt bỏ hai nhánh phục vụ mục tiêu cũ.

---

## 0. Cơ sở của quyết định

Ba dữ kiện lấy từ artifact thật trong repo, không phải suy đoán:

| Dữ kiện | Nguồn | Hệ quả |
|---|---|---|
| Calibrate crisis coin **chạy được**: Wasserstein error 0.069 / 0.089 / 0.092 / 0.093, cả 4 event dưới ngưỡng 0.1 | `reports/track_b/phase5_checkpoint.json` | Lõi khoa học đúng → **không viết lại từ đầu** |
| Nhánh VN: `decision: NO_GO`, `r3_allowed: false`, blocking gồm `license_and_retention_confirmed` | `reports/vn/phase0_data_feasibility.json` | ~4.000 dòng chết vì không lấy được data → **xóa** |
| EWS: `recall_rate: 0.25`, `n_events: 4`, `exploratory_target_met: false` | `reports/track_b/phase7_checkpoint.json` | Không có con số ấn tượng nào để mất khi sửa leakage C1 → **sửa C1 rẻ về mặt chính trị** |

Keep-set đã được kiểm tra là **đồ thị import đóng**: không file nào giữ lại import sang phần bị xóa.

### Quyết định còn mở (chỉ chặn W5–W6, không chặn W1–W4)

**Phạm vi claim:** *crypto crash scenarios* hay *financial crisis đa lớp tài sản*?
Khuyến nghị: bắt đầu **crypto-only** (giữ 1-phút, đồng nhất, nguồn Binance Vision miễn phí đã hoạt động),
mở rộng multi-asset ở W6 nếu W5 đạt. Chốt muộn nhất trước khi bắt đầu W5.

---

## 1. Manifest giữ / xóa

### GIỮ — ~5.500 dòng src+scripts (≈20%)

| Nhóm | File | Dòng | Vì sao |
|---|---|---:|---|
| QRW engine | `src/models/qrw_core.py` | 281 | Unitarity + boundary guard + dephasing CPTP, đã verify |
| | `src/models/coin_operators.py` | 120 | Đã verify tay: phase encoding cho đúng `0.5 + 0.5·e^{−γ}·tanh(signal)` |
| Crisis core | `src/models/crisis_simulator.py` | 248 | `crisis_coin` + `calibrate_from_fingerprint` khớp 4 khủng hoảng thật |
| | `src/models/crisis_fingerprinter.py` | 374 | Cần tách window (W2), cấu trúc ổn |
| Regime | `src/models/regime_classifier.py` | 490 | Đã hội tụ, causal filter tách bạch smoother |
| | `src/models/gaussian_hmm.py` | 316 | Backend đang chạy thật (hmmlearn vắng mặt trên Py 3.14) |
| Baselines | `src/models/classical_rw.py` | 181 | Kịch bản cổ điển để so |
| | `src/models/garch_model.py` | 242 | **Chuẩn công nghiệp cho stress scenario / VaR** — baseline bắt buộc của W3 |
| | `src/models/gbm_model.py` | 117 | Baseline ngây thơ |
| Split/validation | `src/models/vn_event_split.py` → `event_split.py` | 393 | Viết cho VN nhưng dùng nguyên vẹn cho crisis event: purged matched control + embargo + chronological cluster split + frozen manifest. Đây chính là hạ tầng W5 cần. |
| Governance | `src/governance/claim_policy.py` | 65 | Raise khi promote claim không có bằng chứng |
| | `src/data/artifact_provenance.py` | 109 | Cache key băm cả bytes code sinh feature |
| | `src/data/common.py` | 115 | Helper schema/timestamp |
| Pipeline | `scripts/track_b_import_data.py` | 291 | |
| | `scripts/track_b_phase1.py` | 326 | |
| | `scripts/build_crisis_library.py` | 172 | |
| | `scripts/calibrate_crisis_library.py` | 79 | |
| | `scripts/backtest_early_warning.py` | 144 | |
| | `scripts/track_b_finalize.py` | 223 | |
| Demo | `src/dashboard/crisis_monitor.py` + `design_system.py` | 521+? | `start.bat` khởi động file này |
| Notebook | `notebooks/01_theory_verification.ipynb` | 317 | Sạch, exec count 1→6 liên tục |
| Tests | 14 file | ~1.500 | Xem §1.2 |
| Docs | `docs/theory/*` (3), `docs/theory_notes.pdf`, `config/track_b_data.yaml` | | Lý thuyết DTQRW — đúng mục tiêu |

### XÓA → tag `legacy-tick-and-vn`

| Nhóm | Nội dung | Lý do |
|---|---|---|
| **VN market lane** | `src/data/vn_*` (10), `ssi_*` (4), `fiinquant_*` (2), `futures_roll`, `src/models/vn_event_miner`, `src/governance/vn_competition_integrity`, `scripts/vn_*` (8), `scripts/r0-r4*` (4), `scripts/ssi_*` (3), `scripts/configure_*` (2), `scripts/promote_*`, `scripts/validate_vn_*`, `config/vn_*`, `config/ssi_*`, `config/fiinquant_*`, `reports/vn/`, `docs/vn/`, `data/vn/` | Verdict `NO_GO` — không lấy được data. |
| **Tick prediction lane** | `src/models/qrw_market_sim` (859), `adaptive_market_qrw` (500), `qrw_heavy_tail` (137), `src/evaluation/` (1.542), `src/reporting/` (1.116), `src/visualization/` (633), `src/data/{feature_engineer,tick_*,orderbook_collector,live_market_collector}` (~1.100), `scripts/phase2-6` + `phase7a/b` + `phase_c/e`, `scripts/audits/` (2.133), `config/data_config*.yaml` | Trả lời "QRW có thắng GARCH ở dự báo hướng tick không". Track B chạy trên **kline 1 phút**, không dùng tick. |
| **Dashboard cũ** | `src/dashboard/app.py` (501) | Explorer "market microstructure"; `start.bat` dùng `crisis_monitor.py`. |
| **Kế hoạch pivot cũ** | 4 file `Track_B_*_Plan*.md` ở root (158KB) | |
| **Tests** | 31 file theo nhánh trên | |

> ⚠️ `scripts/audits/phase3_overfitting_audit.py` và `phase3_multiday_edge_audit.py` là **methodology tốt nhất repo**
> (circular-shift permutation test, moving-block bootstrap, fair affine baseline). Chúng audit sai model nên bị xóa,
> nhưng **kỹ thuật phải port sang W6**. Đó là lý do dùng git tag chứ không `rm` vĩnh viễn.

### 1.2 Tests giữ lại (14)

`conftest`, `test_artifact_provenance`, `test_claim_policy`, `test_crisis_dashboard`, `test_crisis_fingerprinter`,
`test_crisis_simulator`, `test_early_warning`, `test_phase4_baselines`, `test_qrw_implementation`,
`test_regime_classifier`, `test_vn_event_split`

---

## 2. Workstream

### W1 — Cắt bỏ & phẳng hoá · **S (~1 ngày)** · *không phụ thuộc gì*

1. `git tag -a legacy-tick-and-vn` trên `7badc93`
2. `git checkout -b refocus/crisis-simulation`
3. `git rm` toàn bộ delete-set
4. Viết lại `src/data/__init__.py`, `src/models/__init__.py`, `src/governance/__init__.py`
5. Viết lại `Makefile` quanh **một** pipeline duy nhất; xóa target mồ côi
6. Viết lại `docs/README.md` (hiện trỏ tới file không tồn tại — audit L9)
7. `pytest` phải xanh

**Acceptance:** `pytest -q` pass; `make all` không tham chiếu file đã xóa; `grep -r "src.evaluation\|src.data.ssi\|qrw_market_sim" src/ scripts/ tests/` rỗng.

### W2 — Tách fingerprint (sửa **C1**) · ✅ **XONG**

**Kết quả thực đo** (rebuild library → calibrate → backtest):

| | trước | sau |
|---|---:|---:|
| avg lead | 130.0 phút | **67.0 phút** |
| recall | 0.25 | 0.25 |
| control FPR | 0.0311 | **0.0072** |
| `ftx_collapse_2022` peak CPS | 97.3 | **32.8** |
| calibration error | 0.069–0.093 | **0.069–0.093 (không đổi)** |

Leak thổi phồng lead time ~2×; `ftx_collapse_2022` gần như chỉ tự khớp với chính nó.
Calibration error không đổi → xác nhận việc tách **không** làm hỏng sinh kịch bản.
Test: 78 → 84 (+6).

**Lệch so với thiết kế ban đầu:** cửa sổ precursor được suy ra **bên trong**
`extract_fingerprint` thay vì để `event_window` trả tuple. Lý do: một nguồn sự thật duy nhất,
caller không thể truyền lệch hai cửa sổ. `onset_signature` (t−30/−15/−5) cũng chuyển sang
lấy mẫu từ precursor — trước đó `argmin |t − target|` quét cả cửa sổ nên về lý thuyết có thể
trả về một điểm sau onset.

<details><summary>Thiết kế gốc</summary>

Một artifact đang phục vụ hai mục đích xung khắc. Tách làm hai signature:

```
crisis_signature    ← [onset−3h, onset+1h]  → crisis_simulator.calibrate_from_fingerprint  (HỢP LỆ: kịch bản cần cú sập)
precursor_signature ← [onset−3h, onset)     → early_warning.get_top_similar_crisis          (HẾT LEAKAGE)
```

| File:dòng | Thay đổi |
|---|---|
| `crisis_fingerprinter.py:165-241` | sinh cả hai signature; bump `schema_version` 1→2 |
| `crisis_fingerprinter.py:243-262` | `validate_fingerprint` **raise** nếu `max(precursor.timestamps) >= onset` |
| `crisis_fingerprinter.py:294-374` | `_feature_vector` / `get_top_similar_crisis` nhận `which`, thêm `exclude: set[str]` |
| `early_warning.py:135,188` | `which="precursor"` |
| `early_warning.py:251-290` | `exclude={event["name"]}` → **leave-one-event-out** |
| `build_crisis_library.py:56-62` | `event_window` trả `(crisis_window, precursor_window)` |

**Acceptance:** test mới `test_precursor_signature_is_strictly_pre_onset`, `test_backtest_excludes_own_fingerprint`.
`recall_rate` sẽ tụt từ 0.25 — ghi lại số cũ/mới. Đây là kết quả đúng, không được nới ngưỡng để cứu.

</details>

### W3 — VaR/ES thành output của model (sửa **H8**) · ✅ **XONG** (kèm mở rộng model)

Hiện QRW chỉ cấp `terminal_position` trên lattice; biên độ return đến từ 4 hằng số cứng
(`crisis_simulator.py:180-184`). Cần ánh xạ lattice → return **calibrate từ chính event**:

```
calibrate_return_scale(fingerprint, event_frame) -> (a, b, fit_error)
    fit:  return = a · (position / radius) + b      # 2 tham số, quantile matching
```

- Bỏ `scale = 0.015 + 0.035·stress·severity` và `downside_drift = 0.025·stress·severity`
- `SCENARIOS` (8 magic constant) → `config/crisis_scenarios.yaml` có `schema_version`
- `calibrate_crisis_library.py:44` `n_steps=30, n_paths=500` hard-code → đọc config
- Ngưỡng `error < 0.1` (`:58-60`) → config, ghi rõ là Wasserstein chuẩn hoá theo radius

**Acceptance (gate khoa học chính của dự án):** `var_95` và `es_95` mô phỏng của mỗi event nằm trong ±20%
của giá trị realized của chính event đó. **Không đạt = kết quả âm hợp lệ, phải ghi vào checkpoint.**

### W4 — Determinism · ✅ **XONG**

Ngoài 7 mục đã lên kế hoạch, bước này phát hiện thêm 3 lỗi phụ thuộc môi trường trong
chính các gate — đúng loại lỗi mà W4 nhắm tới:

| Phát hiện | Triệu chứng | Nguyên nhân |
|---|---|---|
| `smoke_dashboard` fail dù dashboard chạy tốt | `urllib` timeout, server log `Invalid HTTP request` | `urllib` lấy proxy từ registry Windows kể cả khi không có biến môi trường; loopback health check bị đẩy qua proxy. Đã ép `ProxyHandler({})`. |
| `all_tests_pass` fail dù `pytest` xanh | 6 ERROR `PermissionError` | `--basetemp=.test-tmp-track-b-final` cố định trong repo; 36 thư mục cũ bị khoá quyền không xoá được. Đã chuyển sang `tempfile.TemporaryDirectory`. |
| timeout Streamlit 20s | boot thực tế ~25-40s | Đã nới lên 90s. |

**Sửa lại M18 của bản audit.** Audit coi "mọi scenario dùng chung một dãy ngẫu nhiên" là lỗi.
Sai: **common random numbers là kỹ thuật giảm phương sai chuẩn** khi so sánh scenario. Cái thật sự
thiếu là replication độc lập để ước lượng sai số Monte Carlo. Đã thêm tham số `replication`,
mặc định 0 giữ CRN.

**Ảnh hưởng của việc sửa stride 5→1:** nhãn regime đổi, nhưng EWS gần như không đổi
(FPR 0.0072→0.0083, `peak_cps` xê dịch <1 điểm). Kết luận: CPS bị chi phối bởi similarity
fingerprint chứ không phải regime weight.

<details><summary>Kế hoạch gốc</summary>

| Finding | File:dòng | Sửa |
|---|---|---|
| **H9** backend HMM đổi theo môi trường | `regime_classifier.py:19-25`, `requirements.txt:2` | Bỏ nhánh hmmlearn, giữ `DiagonalGaussianHMM`; gate `expected_backend` trong `checks` |
| **H1** HMM fit stride 5' → inference 1' | `track_b_phase1.py:121-133` | `fit_stride_minutes: 1`, hoặc `transmat_^(1/5)` |
| repro | `calibrate_crisis_library.py:52` | Bỏ `date.today()` khỏi fingerprint JSON |
| **M18** mọi scenario chung 1 seed | `crisis_simulator.py:47,175` | `SeedSequence(seed).spawn()` trong `__init__` |
| **MỚI** `--skip-tests` làm gate PASS | `track_b_finalize.py:121,143-145` | skip → `SKIPPED`, không tính là pass |
| **M19** mất precision dưới giây | `common.py:39` | `(numeric * multiplier).round().astype("int64")` |
| **M8** silent failure | `regime_classifier.py:461-462` | trả `NaN` + `insufficient_sample: true` |

</details>

### W5 — Mở rộng data + chronological event split · 🔄 **ĐANG CHẠY**

**Phạm vi đã chốt: A — crypto-only**, giữ Binance Vision 1 phút.

**Chọn event bằng đo đạc, không bằng trí nhớ.** Dò 24 ứng viên, đo worst forward-30m
trên đúng cửa sổ nhiều ngày mà `detect_crisis_onset` dùng. Ngưỡng khai báo: **≤ −7.76%**,
bằng đúng event yếu nhất trong 4 event gốc (`ftx`). Không hạ ngưỡng để đạt số lượng.

→ **12 event** (4 cũ + 8 mới), 73.440 dòng, 2019-09 → 2024-04, coverage 100%, 0 bar volume rỗng.

**Số liệu bác bỏ hai phỏng đoán của tôi:** `svb_usdc_depeg_2023` chỉ −1.84% (BTC *tăng* sau SVB,
không phải crash crypto); `celsius_freeze_2022` có drawdown cửa sổ lớn thứ nhì (−29.1%) nhưng
crash nhanh nhẹ nhất (−3.72%) — *sụt giảm từ từ*, khác chế độ, cần định nghĩa onset thứ hai.
Cả 7 event bị loại đều ghi vào config để audit được.

**Split đã đóng băng** (`scripts/build_event_split.py` → `data/track_b/splits/`):

| split | n | events |
|---|---:|---|
| train | 7 | sept_selloff_2019, covid_dump_2020, pre_halving_dump_2020, feb_correction_2021, hashrate_crash_2021, china_ban_2021, el_salvador_2021 |
| validation | 2 | omicron_flash_2021, luna_collapse_2022 |
| **final test** | 3 | ftx_collapse_2022, august_slide_2023, iran_weekend_2024 |

`claim_level: EXPLORATORY` (12 < ngưỡng 15 của chính module), `reporting_mode: event_by_event_only`
(3 < ngưỡng 5) — module tự từ chối cho claim gộp. Đã kiểm chứng: chạy lại y hệt thì idempotent,
đổi fraction thì `FrozenManifestError`.

**Còn lại của W5:** chạy lại pipeline trên 12 event.

`n_events: 4` không đỡ được kết luận thống kê nào (đó là lý do `recall_rate: 0.25` = 1/4 vô nghĩa).

1. Mở lên **≥12 crisis window** — giữ nguyên nguồn Binance Vision (miễn phí, không license).
   Ứng viên: 2020-03 COVID, 2020-05 halving dump, 2021-05 China ban, 2021-09 Evergrande, 2021-12 Omicron,
   2022-05 Luna, 2022-06 Celsius, 2022-11 FTX, 2023-03 USDC depeg, 2024-08 yen-carry unwind…
2. Chia **theo event, chronological** bằng `event_split.py` đã có + `write_frozen_manifest`
3. **Không chạm final-test cho tới W6.**

> Bài học phải giữ: nhánh VN chết vì đổi nguồn data sang thị trường có license. **Không lặp lại.**

### W6 — Validation out-of-sample · **L (~2-3 ngày)** · *sau W5* · ⭐ bước quyết định

Câu hỏi trung tâm chưa từng được hỏi: *kịch bản sinh ra có giống khủng hoảng **chưa từng thấy** không?*

**Nguyên tắc bất di bất dịch:** mọi thứ fit trên `development_train`; `final_test` chạm **đúng một lần**.

#### W6.1 — Bắt pipeline tôn trọng split

| Bước | Hiện tại | Phải thành |
|---|---|---|
| `track_b_phase1` fit HMM | trên **tất cả** event | chỉ `development_train`; filter thì trên tất cả |
| `build_crisis_library` | fingerprint cho tất cả | chỉ train (validation/test không vào library) |
| `calibrate_crisis_library` | calibrate tất cả | chỉ train |
| `backtest_early_warning` | chấm tất cả, LOEO | giữ LOEO, nhưng library chỉ có train |

Thêm `--splits` vào từng script, đọc từ `split_manifest.json` đã đóng băng.

#### W6.2 — Script mới `scripts/scenario_validation.py`

Với mỗi event trong `final_test`:
1. Lấy `(θ, φ, tail_index)` + `ReturnScale` **fit trên train** — không nhìn event đích
2. Sinh kịch bản, so `var_95 / es_95 / phân phối drawdown` với realized của event đó
3. Bootstrap CI bằng moving-block (port từ tag `legacy-tick-and-vn`)

**Vấn đề thiết kế phải giải trước khi code:** `ReturnScale` hiện fit *per-event* từ realized của
chính event đó. Out-of-sample thì không được phép. Ba lựa chọn:
- **(a)** dùng `ReturnScale` trung vị của train — đơn giản, nhưng bỏ qua việc mỗi khủng hoảng có
  biên độ riêng
- **(b)** fit `ReturnScale` từ dữ liệu **pre-onset** của event đích (hợp lệ: có sẵn tại thời điểm dự báo)
- **(c)** hồi quy `ReturnScale` theo một biến quan sát được trước onset (ví dụ realized vol 3h trước)

(b) và (c) mới thật sự là dự báo. **(b) là ứng viên tốt nhất** vì nó dùng đúng cửa sổ mà
`precursor_signature` đã có sẵn. Cần chốt trước khi chạm final_test.

#### W6.3 — Gate

Chỉ khi W6.2 đạt mới được `claim_fields(claim_level=VALIDATED_RESEARCH, predictive_validation=True)`.
Nhưng `split_manifest` đang ghi `claim_level: EXPLORATORY` và `reporting_mode: event_by_event_only`
(12 < 15 event, 3 < 5 final-test) — nên **kể cả W6 đạt, claim vẫn bị chặn ở mức event-by-event**.
Đó là hành vi đúng: 3 event không đỡ được một con số gộp.

<details><summary>Kế hoạch gốc</summary>

Câu hỏi trung tâm chưa từng được hỏi: *kịch bản sinh ra có giống khủng hoảng chưa từng thấy không?*

- Script mới `scripts/scenario_validation.py`: với mỗi event final-test, calibrate coin trên train,
  sinh kịch bản, so `var_95 / es_95 / drawdown distribution` với realized bằng Wasserstein + bootstrap CI
- **Port từ tag `legacy-tick-and-vn`**: moving-block bootstrap, circular-shift permutation test,
  `_tail_metrics`, `_benjamini_hochberg`
- So QRW scenario vs **GARCH scenario** vs realized (đây là lý do giữ `garch_model.py`)
- Chỉ khi pass mới được `claim_fields(claim_level=VALIDATED_RESEARCH, predictive_validation=True)`

</details>

### W7 — Perf & code quality · *nền, chen vào lúc chờ data*

1. **M9** 3 list comprehension `_one_step_right_probability` → closed form vectorized (S, +2.0)
2. `regime_classifier.extract_market_features` / `crisis_fingerprinter._sample_qrw_states`:
   batch nhiều window thành tensor thay vì dựng `QuantumRandomWalk` mỗi observation (M)
3. **M12** bỏ `.copy()` trong vòng lặp event + 3 chỗ `.iterrows()` (S)
4. **M11** magic risk weights `_map_states_to_risk` → config (S)

---

## 3. Thứ tự & phụ thuộc

```
W1 ─┬─> W2 ──> W3 ──┐
    └─> W4 ─────────┴─> W5 ──> W6
         W7 (chen bất kỳ lúc nào)
```

**Ràng buộc cứng:** không chạy W5/W6 trước khi W2–W4 xong. Final-test event chỉ dùng **một lần**;
chạy sớm trên code còn leakage là đốt mất holdout.

## 4. Rủi ro

| Rủi ro | Giảm thiểu |
|---|---|
| W2 làm `recall_rate` tụt dưới 0.25 | Đã biết trước `exploratory_target_met: false` — không có gì để mất. Ghi số cũ/mới. |
| W3 fail acceptance (VaR lệch >20%) | Kết quả âm hợp lệ; ghi checkpoint, **không nới ngưỡng** |
| W5 phụ thuộc Binance Vision còn phục vụ ngày cũ | Kiểm tra availability trước khi chốt danh sách event |
| Xóa nhầm ở W1 | `git tag legacy-tick-and-vn` giữ nguyên `7badc93`; làm trên branch riêng |
