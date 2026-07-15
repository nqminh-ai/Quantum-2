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
