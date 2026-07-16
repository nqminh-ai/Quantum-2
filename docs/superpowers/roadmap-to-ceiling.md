# Roadmap kéo dự án từ 53 lên trần 90-95

**Ngày:** 2026-07-16
**Điểm hiện tại (chấm gắt):** 53/100
**Mục tiêu đã chốt:** tối đa cái kiểm soát được — **sàn ~78, trần 90-95**

---

## Sự thật nền: 90-95 KHÔNG bảo đảm được bằng kế hoạch

Trần 90-95 đòi hỏi một **kết quả khoa học dương tính** (QRW thắng GARCH/HAR-RV trên
dự báo phân bố) mà không kế hoạch nào chế ra được. Nếu QRW thua một cách trung thực,
trần là **~78** (kết quả âm tính sạch, có tiền đăng ký).

Kế hoạch này tối đa hoá cái **kiểm soát được**: data thật, tái lập, sự nghiêm ngặt,
cỗ máy cho ra câu trả lời dứt khoát. Cái **không** kiểm soát được — câu trả lời ngả
về đâu — được xử lý bằng cách khiến *cả hai* ngả đều cho ra sản phẩm đáng công bố.

**Điểm không phụ thuộc may rủi:** một kết quả âm tính chặt chẽ (~78) vẫn cao hơn
tình trạng "chưa quyết" hôm nay (53). Giá trị nằm ở việc **đóng** được câu hỏi.

## Rubric chấm gắt (để neo mỗi phase vào điểm)

| Chiều | Trọng số | Hiện tại |
|---|---|---|
| Khoa học đã validate | 45% | 15 |
| Kỹ thuật / code craft | 20% | 86 |
| Liêm chính | 15% | 90 |
| Tái lập từ repo nguyên trạng | 10% | 28 |
| Chiến lược / quản trị | 10% | 62 |
| **Tổng** | | **53** |

Đòn bẩy lớn nhất là **khoa học đã validate (45%)** — hiện 15. Đây là biến duy nhất
đưa được điểm lên vùng 90. Data + tái lập (10%) là điều kiện cần, không phải điều
kiện đủ.

---

## Phase 0 — Data thật + tái lập  ·  53 → ~62  ·  ĐANG CHẠY

Xoá nỗi xấu hổ "không có data" mà chính bạn đã chỉ ra.

- [x] Downloader lịch sử liên tục `scripts/fetch_forecast_data.py`, verify SHA256 công bố.
- [~] Tải BTC+ETH+BNB 1m toàn lịch sử (2017→nay), ~250-400 MB, dưới ngân sách 2GB.
- [ ] Commit `data/forecast/manifest.json` (kèm checksum công bố) + một slice mẫu nhỏ
  vào git → repo **tự chứng minh** tái lập, bulk vẫn gitignore.
- [ ] Test: `manifest` khớp checksum công bố cho slice đã commit.

**Điểm dịch:** tái lập 28 → ~75. Tổng ≈ 62. **Khoa học vẫn 15** — chưa có kết quả nào.

**Exit gate:** người ngoài clone repo, chạy downloader, tái tạo đúng data theo checksum.

## Phase 1 — Scoring engine (TDD, neo dạng đóng)  ·  ~62 → ~65

Nền cho mọi so sánh. Xây trước vì metric hỏng thì mọi thứ trên nó vô nghĩa.

- [ ] `src/scoring/rules.py`: CRPS (ước lượng fair Zamo-Naveau), pinball, log-score.
- [ ] `src/scoring/dm.py`: Diebold-Mariano bắt buộc HAC (horizon chồng lấn → MA(h-1)).
- [ ] Neo test dạng đóng: CRPS Gaussian có công thức đóng → test bằng golden value.
- [ ] Test proper-scoring: forecast đúng phân bố sinh phải ghi điểm tốt hơn forecast sai.

**Điểm dịch:** kỹ thuật +, khoa học 15 → ~22 (giao thức chấm điểm đáng tin đã tồn tại).

**Exit gate:** neo dạng đóng pass; DM trên hai chuỗi loss giống hệt ra 0.

## Phase 2 — Forecaster + baseline mới  ·  ~65 → ~68

- [ ] `src/forecast/base.py`: protocol `DistributionForecaster` (nền sample-based).
- [ ] `src/forecast/qrw.py`: adapter QRW (dùng `src.qrw.HeavyTailAdaptiveQRW`).
- [ ] `src/baselines/har_rv.py`, `src/baselines/egarch.py` — đối thủ đủ mạnh cho đuôi.
- [ ] Adapter giải tích cho GARCH-t/EGARCH/HAR-RV (dùng dạng đóng khi có).

**Điểm dịch:** khoa học 22 → ~30 (cỗ máy so sánh hoàn chỉnh, chưa chạy).

**Exit gate:** mọi forecaster cho ra `DistributionForecast` hợp lệ trên data Phase 0.

## Phase 3 — Rolling-origin harness  ·  ~68 → ~70

- [ ] `src/evaluation/rolling_origin.py`: walk-forward, refit theo cadence, không look-ahead.
- [ ] Split theo thời gian: train 2017-2022 / val 2023 / test 2024-2026 (spec §5.5).
- [ ] Chạy trên val để hiệu chỉnh + đo thang CRPS thực tế (chưa chạm test set).

**Exit gate:** harness chạy sạch trên val cho cả 3 coin × 4 horizon, không look-ahead.

## Phase 4 — Tiền đăng ký + chạy test set  ·  ~70 → **78 (âm tính) / 90-92 (dương tính)**

**Đây là phase quyết định điểm.** Trọng số 45% dồn hết vào đây.

- [ ] Đóng băng giả thuyết, tolerance, seed vào `reports/pivot/preregistration.json`, ký hash, commit.
- [ ] Chạy test set **đúng một lần** sau khi đóng băng.
- [ ] So sánh ghép cặp QRW vs baseline bằng CRPS/pinball + DM-HAC, báo cáo CI (không p=0).
- [ ] Áp luật R5: nếu QRW không thắng ngoài tolerance → baseline thành production candidate,
  **gate không được nới**. Ghi kết quả dù âm tính.

**Điểm dịch — hai ngả, cả hai đều là sản phẩm thật:**
- QRW **thắng**: khoa học 30 → ~90 → **tổng ~88-92**.
- QRW **thua trung thực**: khoa học 30 → ~72 (âm tính có tiền đăng ký, tái lập = khoa học
  thật đã giao) → **tổng ~78-80**.

**Cảnh báo kỷ luật:** sau khi chạm test set, KHÔNG được thử biến thể QRW mới rồi chạy lại.
Đó là p-hacking. Một lần chạm, một kết quả, ghi nguyên trạng. Đây là điều kiện để con
số 78/90 có nghĩa.

## Phase 5 — Kết xuất + framework governance như đóng góp  ·  +2-4 mỗi ngả

- [ ] Paper/notebook: dương tính → "QRW dự báo đuôi tốt hơn GARCH"; âm tính → kết quả
  âm tính có tiền đăng ký.
- [ ] Trình bày tầng claim-policy + audit nhân quả như đóng góp phương pháp luận riêng.
- [ ] Nâng `claim_level` qua đúng cổng `claim_fields()` (chỉ khi có kết quả test set).

---

## Bảng điểm dự phóng

| Sau phase | Âm tính | Dương tính |
|---|---|---|
| Hiện tại | 53 | 53 |
| Phase 0 (data + tái lập) | ~62 | ~62 |
| Phase 1-3 (cỗ máy nghiên cứu) | ~70 | ~70 |
| Phase 4 (chạy test set) | **~78** | **~90** |
| Phase 5 (kết xuất) | **~80** | **~92** |

## Cái KHÔNG làm (giữ liêm chính)

- Không chạm test set quá một lần. Không thử-tới-khi-thắng.
- Không mở khoá nhánh VN (vẫn R2 NO_GO — vấn đề tiền, không phải kỹ thuật).
- Không nới tolerance sau khi thấy kết quả.
- Không KDE để ép log-score cho QRW.

## Việc kế tiếp

Phase 0 đang chạy. Khi data về, viết Plan 2 (TDD chi tiết cho Phase 1-4) trên nền
`src.qrw` + `src.baselines`, rồi thực thi bằng subagent-driven-development như Plan 1.
