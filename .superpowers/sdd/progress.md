# Tiến độ: Plan 1 — Tái cấu trúc cho khung dự báo phân bố

Plan: docs/superpowers/plans/2026-07-15-restructure-for-distributional-pivot.md
Nhánh: pivot/distributional-forecasting
Baseline (master): bf0d162

Pre-flight: 4 mâu thuẫn đã sửa (testpaths, conftest, ngoại lệ xoá __init__, tiêu chí rename).
Quyết định của người dùng: phương án (a) — xoá src/models/__init__.py rỗng, sửa lại constraint.

## Trạng thái task
(chưa task nào hoàn thành)
- Task 1: complete (commit ea23db9, review clean: spec ✅ / quality Approved)
  - Reviewer bắt 1 Important về plan (không phải về code Task 1): ROOT parents[1]
    sẽ sai sau khi move test sâu 3 cấp -> đã sửa plan (Task 4 Step 4b/4c, Task 5 Step 5b/5c).
  - Phát hiện thêm: conftest.py move lên root cũng cần parents[1] -> parents[0].
  - Minor bỏ qua: vị trí import theo isort thay vì literal brief; brief ghi nhầm
    "4 passed" cho file (thực tế 8 test).
- Task 2: complete (commits f73f237..79dfee4, review clean sau 1 vòng fix)
  - Fix: implementer dùng git add -A nên cuốn .claude/settings.json vào commit.
    Đã gỡ. BÀI HỌC: mọi dispatch sau phải cấm git add -A, dùng đường dẫn tường minh.
- Task 3: complete (commits cc718b1..6d128f2, review clean sau 1 vòng fix)
  - Fix Critical: hardcode ".test-tmp-plan" phá `make test` (Makefile dùng .test-tmp-full).
  - Fix Important (gốc): SKIP_DIRS so khớp path tuyệt đối -> false-negative nếu tổ tiên
    tên venv. Sửa bằng relative_to(root).parts. Controller đã tự xác minh lại.
  - Sổ đếm test: Task 3 giờ ra 222 passed (5 test mới, không phải 4).
  - GHI NHẬN cho Task 7: `make` KHÔNG có trên máy này -> không verify bằng `make check` được.
- Task 4: complete (commits 3fbba2a..7a4c3b8, review clean sau 1 vòng fix)
  - Implementer bắt được thứ brief bỏ sót: monkeypatch.setattr("src.dashboard...")
    là tham chiếu CHUỖI, grep import không thấy.
  - Reviewer bắt 2 Important: (1) start.bat gãy - plan tôi bỏ sót, gộp vào Task 7;
    (2) 8 file ROOT parents[N] sai độ sâu. Người dùng chốt: SỬA. Đã sửa + verify máy 8/8.
  - Ràng buộc "không sửa logic" đã được làm rõ trong plan: logic nghiệp vụ != path plumbing.
  - CÒN NỢ Task 7: Makefile VÀ start.bat đều trỏ path cũ.
- Task 5: complete (commit c8bfd45, review clean ngay vòng đầu)
  - Implementer mở rộng đúng đắn: 25 file ROOT (brief chỉ nêu 3) + path list trong
    r3/r4_readiness_audit + run_ssi_r2_local.ps1. Reviewer xác nhận là path plumbing,
    bằng chứng: test_r3_readiness assert engineering_ready=True -> không sửa thì test đỏ.
  - futures_roll.py -> lane VN (đúng: VN30 futures roll, import vn_schema).
  - CÒN NỢ: docs/vn/*.md + config/ssi_credentials.example.env còn path cũ (tài liệu, non-code).
- Task 6: complete (commit 938a965, review clean ngay vòng đầu)
  - src/models/ tách thành src/qrw/ + src/baselines/, rename detection giữ nguyên.
  - API surface KHÔNG bị nới rộng (hàm coin vẫn không export, đúng như bản cũ).
  - qrw_heavy_tail hết mồ côi: import tương đối + được export.
  - NGUYÊN TẮC reviewer rút ra (dùng cho các quyết định sau): ranh giới không phải
    "có phải chuỗi path không" mà là "có test đang pass phụ thuộc giá trị đúng của nó không".
- Task 7: complete (commit e79dbc2 - Makefile + start.bat + docs/plans), controller tự làm
  inline vì subagent bị cắt do chạm giới hạn phiên (không kịp sửa gì, cây làm việc sạch).
  - Xoá 5 target Makefile gãy; all: track_b_finalize -> all: check.
  - LỆCH PLAN CÓ CHỦ ĐÍCH: plan bảo `data:` -> track_b_import_data.py nhưng va chạm với
    `data:` (phase2_pipeline) đang có và `rebuild_data: data`. Giữ nguyên cả hai.
  - start.bat -> src/dashboard/app.py (dashboard QRW active), không phải lane archive.
  - `make` không có trên máy -> xác minh bằng lệnh tương đương.
- Task 7: review clean (spec OK / quality Approved), khong finding.

## Toan bo 7 task hoan thanh. Chuan bi review toan nhanh.
