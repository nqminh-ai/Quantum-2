# Đổi khung sang dự báo phân bố — Design Spec

**Ngày:** 2026-07-15
**Trạng thái:** Đã duyệt thiết kế, chờ implementation plan
**Nhánh:** `pivot/distributional-forecasting`
**Baseline:** commit trên `master` (repo nguyên trạng trước tái cấu trúc)

---

## 1. Bối cảnh và lý do đổi khung

Khung hiện tại đặt câu hỏi: *"QRW có báo trước khủng hoảng không?"* Câu hỏi này không trả lời được, vì ba lý do đã xác minh bằng số trên chính repo:

1. **Rò rỉ in-sample 75%.** Fingerprint dựng từ `[onset−180′, onset+60′]` (240 phút);
   backtest chấm trên `[onset−180′, onset)` (180 phút). 180/240 = 75% dữ liệu dựng
   fingerprint chính là dữ liệu đem đi chấm.
   Nguồn: `scripts/build_crisis_library.py:58` vs `src/models/early_warning.py:260`.

2. **Metric similarity bão hoà.** Bắn 20.000 vector nhiễu ngẫu nhiên vào
   `CrisisFingerprinter.compute_similarity()`: median cosine = 0.9592;
   100% vượt ngưỡng 0.70. Với method `combined` (đúng cái EWS dùng): 98.9% vượt ngưỡng.
   Nhiễu thuần tuý "giống khủng hoảng" 96%. Nguyên nhân: cosine giữa hai vector 5 chiều
   phần lớn thành phần dương thì luôn cao, và `0.5·(cos+1)` cho vector trực giao vẫn 0.5.

3. **N = 4.** Recall 1/4 có CI Wilson 95% ≈ [0.04, 0.70] — chứa cả "vô dụng" lẫn "khá tốt".
   "Lead trung bình 130 phút" đến từ đúng một sự kiện. Không engineering nào sửa được N.

**Khung mới:** thay vì phân loại sự kiện hiếm (N=4), dự báo **phân bố lợi suất** (N = hàng
triệu phút). Đây là nơi vật lý QRW thực sự có tuyên bố: lan truyền ballistic (σ ∝ t thay vì
√t) và giao thoa sinh ra đuôi dày một cách tự nhiên. Đó là tuyên bố về *phân bố*, không phải
về *phân loại*. Khung cũ ép một thế mạnh phân bố vào bài toán phân loại N=4.

**Câu hỏi nghiên cứu mới, phát biểu chính xác:**
> QRW có dự báo phân bố lợi suất — đặc biệt là đuôi — tốt hơn GARCH-t / EGARCH / HAR-RV
> trên cùng information set không, đo bằng proper scoring rule?

Câu hỏi này có power thống kê đủ để trả lời dứt khoát, không cần nhãn khủng hoảng, không cần
chọn sự kiện thủ công (nên không có chỗ cho thiên lệch lựa chọn), và **không phụ thuộc cổng R2**.

## 2. Mục tiêu và phi mục tiêu

**Mục tiêu:**
- Tái cấu trúc repo để cấu trúc mã hoá câu hỏi nghiên cứu mới.
- Dựng hạ tầng dự báo phân bố + proper scoring rules có thể kiểm chứng.
- Giữ nguyên toàn bộ công sức crisis/EWS và VN dưới dạng archive, không xoá.
- Trả lời dứt khoát câu hỏi ở §1 — kể cả khi câu trả lời là "không".

**Phi mục tiêu (YAGNI):**
- Không sửa nhánh crisis/EWS. Nó được archive nguyên trạng làm bằng chứng cho
  negative-result paper.
- Không mở khoá nhánh VN. R2 vẫn NO_GO; đó là vấn đề ngân sách/pháp lý, không phải kỹ thuật.
- Không refactor `benchmark_suite.py` cũ vào khung mới. Giữ nguyên làm bằng chứng lịch sử.
- Không xây dashboard mới cho khung phân bố ở giai đoạn này.

## 3. Cấu trúc đích

```
src/
  qrw/          qrw_core, coin_operators, qrw_market_sim,
                adaptive_market_qrw, qrw_heavy_tail          ← vật lý QRW
  baselines/    garch_model, gbm_model, classical_rw,
                egarch (mới), har_rv (mới)                   ← đối thủ
  forecast/     base.py, qrw.py, analytic.py                 ← MỚI
  scoring/      rules.py, dm.py                              ← MỚI
  evaluation/   rolling_origin.py (mới), statistical_tests,
                benchmark_suite (giữ nguyên), results_compiler
  data/         binance loader
  governance/   claim_policy
  visualization/, reporting/                                 ← giữ
archive/
  crisis/       models crisis_*/regime_classifier/gaussian_hmm,
                dashboard crisis_monitor, scripts + tests tương ứng
  vn/           modules vn_*/ssi_*/fiinquant_*, governance VN,
                reporting VN, scripts + tests tương ứng
```

**Nguyên tắc:** mỗi package một mục đích. Vật lý một chỗ, đối thủ một chỗ, thước đo một chỗ.
Đồ thị phụ thuộc cho phép: nhánh crisis là **lá** — không có gì trong đường forecasting phụ
thuộc vào `crisis_*` hay `regime_classifier`. Chỉ `src/models/__init__.py` re-export chúng.

## 4. Phân loại file: move / archive / delete

**Xoá đúng 3 file, tất cả đều là shim 10 dòng re-export từ `scripts/audits/`.**

Nhóm A — xoá ngay, đã xác minh **không có importer nào**:
- `scripts/phase3_adaptive_decoherence_audit.py`
- `scripts/phase3_multiday_edge_audit.py`

Nhóm B — xoá **sau** một sửa đổi nhỏ:
- `scripts/phase3_overfitting_audit.py` — có đúng một importer là
  `tests/test_phase3_overfitting_audit.py:9`. Trỏ import đó sang `scripts.audits.*` trước,
  rồi mới xoá shim.

Tổng: 3 file. Không file nào khác bị xoá.

**Tất cả phần còn lại là move, không delete.**

**Xác minh bằng máy, không bằng tay.** Sẽ viết `scripts/check_archive_isolation.py` khẳng
định: không module active nào import `archive.*`. Chạy trong CI. Nếu fail nghĩa là phân loại
sai → sửa. Đây là lý do không cần phân loại thủ công 146 file rồi hy vọng đúng.

4 file plan ở root (`Track_B_*.md`, ~158KB) chuyển vào `docs/plans/`, không xoá.

## 5. Thiết kế module mới

### 5.1 `src/forecast/base.py` — interface

```python
@dataclass(frozen=True)
class DistributionForecast:
    samples: np.ndarray                        # (n,) log-return tại horizon h
    def quantiles(self, levels) -> np.ndarray
    def log_density(self, x: float) -> float | None   # None nếu không có density giải tích

class DistributionForecaster(Protocol):
    def fit(self, train: pd.DataFrame) -> None
    def predict_distribution(self, history: pd.DataFrame, horizon: int) -> DistributionForecast
```

**Quyết định: nền sample-based.** QRW sinh phân bố trên lattice một cách tự nhiên;
GARCH-t/EGARCH/HAR-RV là giải tích nhưng lấy mẫu chính xác được. Sample là mẫu số chung →
so sánh công bằng, không thiên vị bên nào. Model giải tích được override `quantiles()` và
`log_density()` để dùng dạng đóng khi có.

### 5.2 `src/scoring/rules.py` — proper scoring rules

- `crps_sample(samples, y)` — dùng **ước lượng fair/unbiased** (Zamo–Naveau).
  Lý do: ước lượng thường phạt ensemble nhỏ, sẽ thiên vị chống lại QRW một cách giả tạo.
- `pinball_loss(quantiles, levels, y)` — tại 1/5/25/50/75/95/99%. Đuôi là nơi tuyên bố nằm.
- `log_score(forecast, y)` — **chỉ cho model có density giải tích**.

**Quyết định: không KDE các sample để ép ra log-score cho QRW.** Đó là hack, nhiễu, và sẽ
làm hỏng kết luận. Chấp nhận QRW thiếu một metric phụ. CRPS + pinball là metric chính và
áp dụng được cho mọi model.

### 5.3 `src/scoring/dm.py` — Diebold–Mariano

`diebold_mariano(loss_a, loss_b, horizon, hac_lag=None)`.

**Bắt buộc HAC.** Horizon chồng lấn tạo tự tương quan MA(h−1) trong chuỗi hiệu điểm số.
Newey–West với `lag ≥ h−1`. Bỏ qua điều này sẽ cho p-value nhỏ giả tạo — chính là loại lỗi
mà audit R5 đã cấm ("không dùng per-minute Welch test làm evidence chính").
Báo cáo DM stat + CI, không chỉ p-value. Không in `p=0`.

### 5.4 `src/evaluation/rolling_origin.py` — harness

Walk-forward: fit trên cửa sổ quá khứ → dự báo h bước → lăn tiếp.
- Refit theo cadence (mặc định: hàng ngày) thay vì mỗi phút, vì lý do compute.
- Origins lấy mẫu thưa; số lượng cấu hình được.
- Seed cố định, ghi vào output.
- Không có look-ahead: mọi tham số fit chỉ từ dữ liệu trước origin.

### 5.5 Tham số cụ thể (đối tượng của tiền đăng ký ở §7)

Tiền đăng ký chỉ có nghĩa nếu tham số là cụ thể. Chốt như sau:

| Tham số | Giá trị | Lý do |
|---|---|---|
| Tài sản | BTCUSDT, ETHUSDT, BNBUSDT | Config đã có sẵn (`config/data_config*.yaml`); 3 tài sản cho phép kiểm tra tính ổn định giữa các thị trường |
| Horizon `h` | 1, 5, 30, 60 phút | Trải từ vi cấu trúc tới trong phiên; `h>1` là nơi hiệu ứng ballistic của QRW đáng lẽ phải lộ ra |
| Level pinball | 1, 5, 25, 50, 75, 95, 99% | Đối xứng; 1/99% là nơi tuyên bố về đuôi nằm |
| Dữ liệu | Binance Vision 1m, 2017→2026 | Miễn phí, importer đã có, không phụ thuộc R2 |
| Split | Theo thời gian: train 2017–2022, val 2023, test 2024–2026 | Chronological, không random-split theo phút (luật đã có trong plan VN, giữ nguyên cho crypto) |
| Refit cadence | Hàng ngày | Cân bằng giữa realism và compute |
| Ensemble size | 2.000 sample/dự báo | Đủ để ước lượng CRPS fair hội tụ; xác nhận bằng test hội tụ ở §6 |
| Seed | 2026 (như `BenchmarkSuite` hiện có) | Nhất quán với repo; ghi vào output |

Tolerance cho §9 được chốt ở bước tiền đăng ký, **trước** khi chạm test set, không phải bây giờ —
chốt lúc này sẽ là đoán mò khi chưa biết thang điểm CRPS thực tế trên val.

### 5.6 Baseline mới

- `src/baselines/har_rv.py` — HAR-RV (Corsi): RV ngày/tuần/tháng.
- `src/baselines/egarch.py` — EGARCH, bắt được hiệu ứng đòn bẩy mà GARCH đối xứng bỏ lỡ.

Cả hai cần vì GARCH-t một mình là baseline yếu cho tuyên bố về đuôi.

## 6. Chiến lược kiểm thử

**Neo dạng đóng — đây là lý do làm `scoring/` trước `forecast/` theo TDD.**

CRPS của Gaussian có dạng đóng:
```
CRPS(N(μ,σ), y) = σ·[ z·(2Φ(z) − 1) + 2φ(z) − 1/√π ],  z = (y−μ)/σ
```
Nghĩa là `crps_sample()` test được bằng **golden value** — lấy mẫu từ N(0,1), so với dạng
đóng, phải hội tụ. Đây là test tự-kiểm-chứng thật, không phải test tự khẳng định.

Các neo khác:
- Pinball tại level 0.5 phải bằng ½·MAE.
- Proper scoring rule: điểm số phải tối ưu khi dự báo đúng phân bố sinh dữ liệu.
  Test: forecast N(0,1) cho data ~ N(0,1) phải ghi điểm tốt hơn N(0,2) và N(1,1).
- DM stat trên hai chuỗi loss giống hệt nhau phải ra 0.
- `check_archive_isolation.py` phải fail khi cố tình thêm một import `archive.*`.

Tất cả test hiện có phải giữ xanh sau mỗi bước move.

## 7. Governance

Khung mới đi qua đúng `claim_policy` đã có. Không nới gate.

**Tiền đăng ký bắt buộc trước khi chạm test set:**
- Đóng băng: horizon, level pinball, refit cadence, seed, tolerance, định nghĩa train/val/test.
- Ghi hash config vào `reports/pivot/preregistration.json`, commit.
- Chỉ chạy test set **một lần**, sau khi đóng băng.

`claim_level` giữ `EXPLORATORY_RESEARCH` cho tới khi có kết quả test set đã tiền đăng ký.
Nâng lên `VALIDATED_RESEARCH` chỉ qua cổng `claim_fields()` — vốn raise lỗi nếu
`predictive_validation=False`.

## 8. Thứ tự thực thi (giữ test luôn xanh)

1. ✅ `git init` + commit baseline trên `master`; nhánh `pivot/distributional-forecasting`.
2. Xoá 2 shim dead; sửa import test; xoá shim thứ ba. → test xanh
3. Archive lane crisis + VN; sửa `src/models/__init__.py`; viết
   `check_archive_isolation.py`. → test xanh
4. Tách `src/models/` → `src/qrw/` + `src/baselines/`. → test xanh
5. `src/scoring/` theo TDD, neo dạng đóng. → test mới xanh
6. `src/forecast/` protocol + adapter QRW + adapter giải tích. → test mới xanh
7. Baseline mới: HAR-RV, EGARCH. → test mới xanh
8. `rolling_origin.py` harness. → test mới xanh
9. Tiền đăng ký, đóng băng config, commit.
10. Chạy trên test set. Báo cáo kết quả dù âm tính.

Mỗi bước là một commit riêng, revert được độc lập.

## 9. Tiêu chí thành công

**Tái cấu trúc:**
- `check_archive_isolation.py` pass.
- Toàn bộ test hiện có vẫn xanh (217 passed; test dashboard chuyển sang `skip` khi thiếu
  artifact thay vì `fail`).
- Không file nào bị xoá ngoài 3 shim đã liệt kê.

**Khoa học:**
- Một câu trả lời dứt khoát có/không cho câu hỏi ở §1, với CI đủ hẹp để không còn tranh cãi.
- Delta CRPS/pinball giữa QRW và baseline tốt nhất, kèm CI qua DM-HAC.
- Kết quả được báo cáo **dù âm tính**. Nếu QRW không thắng: áp dụng đúng luật R5 mà nhóm đã
  tự viết — baseline thành production candidate, gate không được nới.

## 10. Rủi ro

| Rủi ro | Giảm thiểu |
|---|---|
| Move làm gãy import ngầm | `check_archive_isolation.py` + test xanh sau mỗi bước; mỗi bước một commit |
| Chi phí compute của rolling-origin trên hàng triệu phút | Refit theo cadence, subsample origin, cấu hình được; đo trên mẫu nhỏ trước |
| QRW chạm biên lattice ở horizon dài | `qrw_core` đã raise `RuntimeError` khi chạm biên; cỡ lattice theo horizon, test riêng |
| Tự lừa mình bằng cách chỉnh sau khi thấy kết quả | Tiền đăng ký + hash config + chạy test set một lần |
| Ước lượng CRPS thiên vị theo cỡ ensemble | Dùng ước lượng fair (Zamo–Naveau); test hội tụ với dạng đóng |

## 11. Những gì cố ý không làm

- **Không KDE để ép log-score cho QRW.** Chấp nhận thiếu metric phụ.
- **Không refactor `benchmark_suite.py`.** Giữ nguyên làm bằng chứng lịch sử.
- **Không sửa nhánh crisis/EWS.** Archive nguyên trạng.
- **Không xoá gì ngoài 3 shim đã xác minh.**
