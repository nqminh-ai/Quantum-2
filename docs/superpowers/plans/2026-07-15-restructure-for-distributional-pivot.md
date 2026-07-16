# Tái cấu trúc repo cho khung dự báo phân bố — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Tái cấu trúc repo để cấu trúc mã hoá câu hỏi nghiên cứu mới (dự báo phân bố), archive nguyên trạng lane crisis/EWS và VN, xoá 3 shim dead — mà không mất một dòng công sức nào và test luôn xanh.

**Architecture:** Ba bước có thứ tự nghiêm ngặt. (1) Làm suite xanh tuyệt đối trước, vì nếu còn 1 test đỏ thì không phân biệt được "đỏ sẵn" với "tôi vừa làm gãy". (2) Xây công cụ xác minh `check_archive_isolation.py` **trước** khi archive, để máy kiểm tra phân loại thay vì người đoán. (3) Move từng lane một, chạy suite sau mỗi lane. Mọi thao tác dùng `git mv` để giữ history.

**Tech Stack:** Python 3.13, pytest 9, git. Không thêm dependency mới.

## Global Constraints

- **Không xoá file chứa logic nào.** Đúng hai ngoại lệ, cả hai đều là file rỗng nghĩa:
  (1) 3 shim ở Task 2 — chúng chỉ `import *` từ nơi khác;
  (2) `src/models/__init__.py` ở Task 6 — sau khi mọi module đã chuyển đi thì nó rỗng,
  và được **thay thế** bởi `src/qrw/__init__.py` + `src/baselines/__init__.py`.
  Mọi thứ khác là `git mv`. (spec §4)
- **Dùng `git mv`, không dùng `mv`/`rm` + tạo lại** — giữ history để `git log --follow` còn dùng được.
- **Sau mỗi task, toàn bộ suite phải xanh.** Lệnh chuẩn: `python -m pytest -q -p no:cacheprovider --basetemp=.test-tmp-plan`
- **Test đã archive VẪN chạy trong suite mặc định.** Chúng là bằng chứng cho negative-result paper; để mục ruỗng thì bằng chứng vô giá trị.
  Điều này **không tự nhiên xảy ra** — cần hai thay đổi ở Task 4 Step 1, làm trước khi move test:
  (1) `pyproject.toml` hiện có `testpaths = ["tests"]` → pytest sẽ **không collect** `archive/`.
  Phải đổi thành `testpaths = ["tests", "archive"]`.
  (2) `tests/conftest.py` (thêm ROOT vào `sys.path`) chỉ áp cho subtree `tests/` → test đã move
  sẽ mất thiết lập đó và không `import src.*` được. Phải chuyển nó lên root.
  `archive/` cũng phải importable (có `__init__.py`).
- **Mỗi task một commit riêng**, revert được độc lập.
- **Không sửa logic** của bất cứ module nào trong plan này. Sửa logic thuộc plan sau.
  **"Logic" ở đây nghĩa là logic nghiệp vụ** — thuật toán, ngưỡng, tham số thống kê.
  Nó **không** bao gồm *dây dẫn đường dẫn* (path plumbing) mà chính việc move gây ra:
  đường import, và `ROOT = Path(__file__).resolve().parents[N]`. Cả hai **bắt buộc phải
  sửa** để giữ đúng **hành vi** gốc.
  Lý do: mục đích của `archive/` là bằng chứng **tái lập được** cho paper kết quả âm tính.
  Trước move, ROOT tính đúng; để nó sai sau move không phải "bảo tồn nguyên trạng" mà là
  để lọt một hồi quy do chính việc move gây ra. Giữ nguyên con số `parents[N]` chính là
  **thay đổi** hành vi.
  Mọi lần sửa `parents[N]` phải kèm kiểm tra máy: `(ROOT / "pyproject.toml").exists()`.
- Ngôn ngữ commit message: tiếng Việt, kèm `Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>`.

---

## File Structure

**Sau khi hoàn thành plan này:**

| Đường dẫn | Trách nhiệm |
|---|---|
| `src/qrw/` | Vật lý QRW: `qrw_core`, `coin_operators`, `qrw_market_sim`, `adaptive_market_qrw`, `qrw_heavy_tail` |
| `src/baselines/` | Đối thủ: `garch_model`, `gbm_model`, `classical_rw` |
| `src/evaluation/` | `benchmark_suite`, `statistical_tests`, `results_compiler` (giữ nguyên logic) |
| `src/data/` | Loader dữ liệu non-VN |
| `src/governance/` | `claim_policy` |
| `src/visualization/`, `src/reporting/` | Giữ nguyên |
| `archive/crisis/` | Lane crisis/EWS nguyên trạng + test của nó |
| `archive/vn/` | Lane VN nguyên trạng + test của nó |
| `scripts/check_archive_isolation.py` | **Mới.** Khẳng định không module active nào import `archive.*` |
| `conftest.py` (root) | Chuyển từ `tests/conftest.py` — `sys.path` setup phải phủ cả `archive/` |
| `pyproject.toml` | `testpaths = ["tests", "archive"]` để test đã archive vẫn được collect |
| `docs/plans/` | 4 file `Track_B_*.md` chuyển từ root vào |

**Không tạo `src/forecast/` và `src/scoring/` trong plan này** — chúng thuộc Plan 2.

---

### Task 1: Làm test suite xanh tuyệt đối

Hiện tại 217 passed / 1 failed. Test `test_dashboard_resources_load` fail vì thiếu
`results/track_b/regime_classifier.pkl` — artifact sinh từ pipeline, bị gitignore, nên
**mọi checkout sạch đều thấy suite đỏ**. Đây không phải lỗi code; test đang thiếu guard.

Phải sửa trước tiên: nếu còn 1 test đỏ, các task sau không phân biệt được "đỏ sẵn" với
"tôi vừa làm gãy khi move".

**Files:**
- Modify: `tests/test_crisis_dashboard.py:58-63`

**Interfaces:**
- Consumes: `load_resources()` từ `src/dashboard/crisis_monitor.py:259`
- Produces: không có API mới; chỉ đảm bảo suite xanh cho các task sau

- [ ] **Step 1: Xác nhận test đang fail và fail đúng lý do đã nêu**

Run:
```bash
python -m pytest tests/test_crisis_dashboard.py::test_dashboard_resources_load -q -p no:cacheprovider --basetemp=.test-tmp-plan
```
Expected: FAIL với `FileNotFoundError: ... results\track_b\regime_classifier.pkl`

- [ ] **Step 2: Thêm guard skip vào test**

Sửa `tests/test_crisis_dashboard.py`. Thêm vào phần import ở đầu file (sau `from pathlib import Path`):

```python
import pytest
import yaml
```

Thêm helper ngay sau dòng `ROOT = Path(__file__).resolve().parents[1]`:

```python
def _pipeline_artifacts_present() -> bool:
    """Artifact của pipeline bị gitignore; checkout sạch sẽ không có chúng."""
    config_path = ROOT / "config/track_b_data.yaml"
    if not config_path.exists():
        return False
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    return (ROOT / config["paths"]["model"]).exists()
```

Thêm decorator vào đúng test đang fail (dòng 58):

```python
@pytest.mark.skipif(
    not _pipeline_artifacts_present(),
    reason="cần artifact sinh từ pipeline (make track_b_phase1); vắng mặt trong checkout sạch",
)
def test_dashboard_resources_load() -> None:
    config, classifier, fingerprinter = load_resources()
    labels = load_demo_labels(str(ROOT / config["paths"]["labels"]))
    assert not labels.empty
    assert classifier.FEATURE_NAMES
    assert fingerprinter.fingerprints
```

- [ ] **Step 3: Chạy lại — phải SKIP, không phải FAIL**

Run:
```bash
python -m pytest tests/test_crisis_dashboard.py -q -p no:cacheprovider --basetemp=.test-tmp-plan
```
Expected: `4 passed, 1 skipped` (không còn failed)

- [ ] **Step 4: Chạy toàn bộ suite — đây là mốc xanh chuẩn**

Run:
```bash
python -m pytest -q -p no:cacheprovider --basetemp=.test-tmp-plan 2>&1 | tail -3
```
Expected: `217 passed, 1 skipped` — **0 failed**.

**Sổ đếm test cho cả plan** (mọi task phải khớp đúng, lệch = có gì đó gãy):

| Sau task | Kỳ vọng | Vì sao đổi |
|---|---|---|
| Task 1 | `217 passed, 1 skipped` | mốc xanh chuẩn |
| Task 2 | `217 passed, 1 skipped` | xoá shim, không đụng test |
| Task 3 | `222 passed, 1 skipped` | **+5** test của `test_archive_isolation.py` |
| Task 4–7 | `222 passed, 1 skipped` | chỉ move, không thêm/bớt test |

Move **không được** làm đổi số test — test archive vẫn chạy từ vị trí mới (Global Constraints).
Nếu tổng giảm sau một lần move → pytest không collect được test đã move; dừng và sửa.

- [ ] **Step 5: Commit**

```bash
git add tests/test_crisis_dashboard.py
git commit -m "$(cat <<'EOF'
Test: skip test dashboard khi thiếu artifact pipeline thay vì fail

test_dashboard_resources_load cần results/track_b/regime_classifier.pkl,
vốn sinh từ pipeline và bị gitignore. Mọi checkout sạch đều thấy suite đỏ
dù code không có lỗi.

Suite giờ xanh tuyệt đối (217 passed, 1 skipped), làm mốc để phát hiện
hỏng hóc do tái cấu trúc.

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>
EOF
)"
```

---

### Task 2: Xoá 3 shim dead

3 file trong `scripts/` chỉ là shim 10 dòng `from scripts.audits.X import *`. Hai file không
có importer nào; file thứ ba có đúng một importer là test.

**Files:**
- Modify: `tests/test_phase3_overfitting_audit.py:9`
- Delete: `scripts/phase3_adaptive_decoherence_audit.py`
- Delete: `scripts/phase3_multiday_edge_audit.py`
- Delete: `scripts/phase3_overfitting_audit.py`

**Interfaces:**
- Consumes: `scripts/audits/phase3_overfitting_audit.py` (đích thật của shim)
- Produces: không có API mới

- [ ] **Step 1: Xác nhận nhóm A thật sự không có importer**

Run:
```bash
grep -rn "phase3_adaptive_decoherence_audit\|phase3_multiday_edge_audit" --include=*.py . | grep -v "^./scripts/audits/" | grep -v "^./scripts/phase3_"
```
Expected: **không có dòng nào**. Nếu có kết quả → dừng, phân loại sai, báo lại.

- [ ] **Step 2: Xác nhận nhóm B có đúng một importer**

Run:
```bash
grep -rn "from scripts.phase3_overfitting_audit\|import scripts.phase3_overfitting_audit" --include=*.py .
```
Expected: đúng một dòng — `tests/test_phase3_overfitting_audit.py:9`

- [ ] **Step 3: Trỏ import của test sang đích thật**

Trong `tests/test_phase3_overfitting_audit.py`, đổi dòng 9 từ:

```python
from scripts.phase3_overfitting_audit import (
```

thành:

```python
from scripts.audits.phase3_overfitting_audit import (
```

- [ ] **Step 4: Chạy test đó — phải xanh trước khi xoá shim**

Run:
```bash
python -m pytest tests/test_phase3_overfitting_audit.py -q -p no:cacheprovider --basetemp=.test-tmp-plan
```
Expected: PASS. Nếu fail → shim đang re-export thứ mà `scripts.audits.*` không có; dừng và báo lại.

- [ ] **Step 5: Xoá cả 3 shim**

```bash
git rm scripts/phase3_adaptive_decoherence_audit.py scripts/phase3_multiday_edge_audit.py scripts/phase3_overfitting_audit.py
```

- [ ] **Step 6: Chạy toàn bộ suite**

Run:
```bash
python -m pytest -q -p no:cacheprovider --basetemp=.test-tmp-plan 2>&1 | tail -3
```
Expected: `217 passed, 1 skipped` — không đổi so với Task 1.

- [ ] **Step 7: Commit**

```bash
git add -A
git commit -m "$(cat <<'EOF'
Xoá 3 shim dead trong scripts/

Cả ba chỉ là shim 10 dòng re-export từ scripts/audits/. Hai file không có
importer nào; phase3_overfitting_audit có đúng một importer là test, đã
trỏ thẳng sang scripts.audits.*.

Đây là 3 file duy nhất bị xoá trong toàn bộ đợt tái cấu trúc.

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>
EOF
)"
```

---

### Task 3: Công cụ xác minh cô lập archive

Xây **trước** khi archive. Lý do: 146 file là quá nhiều để phân loại thủ công rồi hy vọng
đúng. Để máy khẳng định "không module active nào import `archive.*`". Nếu script fail nghĩa
là phân loại sai → sửa ngay, không phải phát hiện sau ba tuần.

**Files:**
- Create: `scripts/check_archive_isolation.py`
- Create: `tests/test_archive_isolation.py`

**Interfaces:**
- Produces:
  - `find_archive_imports(root: Path) -> list[tuple[Path, int, str]]` — trả về
    `(file, lineno, dòng vi phạm)` cho mọi module **ngoài** `archive/` có import `archive.*`
  - `main() -> int` — in vi phạm, trả 0 nếu sạch, 1 nếu có vi phạm

- [ ] **Step 1: Viết test thất bại trước**

Tạo `tests/test_archive_isolation.py`:

```python
"""Xác minh công cụ kiểm tra cô lập archive hoạt động."""

from __future__ import annotations

from pathlib import Path

from scripts.check_archive_isolation import find_archive_imports


def test_phat_hien_import_archive_tu_module_active(tmp_path: Path) -> None:
    (tmp_path / "archive").mkdir()
    (tmp_path / "archive" / "__init__.py").write_text("", encoding="utf-8")
    active = tmp_path / "src"
    active.mkdir()
    (active / "bad.py").write_text(
        "from archive.crisis.early_warning import QRWEarlyWarningSystem\n",
        encoding="utf-8",
    )

    violations = find_archive_imports(tmp_path)

    assert len(violations) == 1
    assert violations[0][0].name == "bad.py"
    assert violations[0][1] == 1


def test_bat_moi_dang_import_archive(tmp_path: Path) -> None:
    """Gồm cả `import archive` trần — dạng dễ lọt nhất."""
    (tmp_path / "archive").mkdir()
    active = tmp_path / "src"
    active.mkdir()
    for name, line in [
        ("a.py", "from archive.crisis.x import Y\n"),
        ("b.py", "import archive.crisis\n"),
        ("c.py", "import archive\n"),
        ("d.py", "from archive import x\n"),
    ]:
        (active / name).write_text(line, encoding="utf-8")

    found = {path.name for path, _, _ in find_archive_imports(tmp_path)}

    assert found == {"a.py", "b.py", "c.py", "d.py"}


def test_khong_bao_dong_gia_khi_archive_tu_import(tmp_path: Path) -> None:
    archive = tmp_path / "archive" / "crisis"
    archive.mkdir(parents=True)
    (archive / "a.py").write_text(
        "from archive.crisis.b import thing\n", encoding="utf-8"
    )

    assert find_archive_imports(tmp_path) == []


def test_repo_that_khong_co_vi_pham() -> None:
    root = Path(__file__).resolve().parents[1]
    assert find_archive_imports(root) == []
```

- [ ] **Step 2: Chạy test để xác nhận nó fail**

Run:
```bash
python -m pytest tests/test_archive_isolation.py -q -p no:cacheprovider --basetemp=.test-tmp-plan
```
Expected: FAIL với `ModuleNotFoundError: No module named 'scripts.check_archive_isolation'`

- [ ] **Step 3: Viết implementation tối thiểu**

Tạo `scripts/check_archive_isolation.py`:

```python
"""Khẳng định không module active nào phụ thuộc vào archive/.

Archive là lane bị cách ly: test của nó vẫn chạy (chúng là bằng chứng cho
negative-result paper), nhưng không code active nào được import từ nó.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

IMPORT_PATTERN = re.compile(r"^\s*(?:from|import)\s+archive(?:[.\s]|$)")
SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules"}


def find_archive_imports(root: Path) -> list[tuple[Path, int, str]]:
    """Trả về (file, lineno, dòng) cho mọi module ngoài archive/ import archive.*"""
    violations: list[tuple[Path, int, str]] = []
    archive_root = (root / "archive").resolve()
    for path in sorted(root.rglob("*.py")):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        resolved = path.resolve()
        if resolved.is_relative_to(archive_root):
            continue
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except (UnicodeDecodeError, OSError):
            continue
        for lineno, line in enumerate(lines, start=1):
            if IMPORT_PATTERN.match(line):
                violations.append((path, lineno, line.strip()))
    return violations


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    violations = find_archive_imports(root)
    if not violations:
        print("OK: không module active nào import archive.*")
        return 0
    print(f"FAIL: {len(violations)} module active đang import archive.*:")
    for path, lineno, line in violations:
        print(f"  {path.relative_to(root)}:{lineno}: {line}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 4: Chạy test để xác nhận pass**

Run:
```bash
python -m pytest tests/test_archive_isolation.py -q -p no:cacheprovider --basetemp=.test-tmp-plan
```
Expected: `5 passed`

- [ ] **Step 5: Chạy công cụ trên repo thật**

Run:
```bash
python scripts/check_archive_isolation.py
```
Expected: `OK: không module active nào import archive.*` (chưa có archive/ nên đương nhiên sạch)

- [ ] **Step 6: Commit**

```bash
git add scripts/check_archive_isolation.py tests/test_archive_isolation.py
git commit -m "$(cat <<'EOF'
Thêm công cụ xác minh cô lập archive

Xây trước khi archive: 146 file là quá nhiều để phân loại thủ công rồi hy
vọng đúng. Máy khẳng định không module active nào import archive.*, thay
vì người đoán.

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>
EOF
)"
```

---

### Task 4: Archive lane crisis/EWS

Đồ thị phụ thuộc đã xác minh: **crisis là lá.** Không có gì trong đường forecasting phụ
thuộc vào `crisis_*` hay `regime_classifier`. Chỉ `src/models/__init__.py` re-export chúng.

**Files:**
- Create: `archive/__init__.py`, `archive/crisis/__init__.py`
- Move → `archive/crisis/models/`: `src/models/crisis_fingerprinter.py`,
  `crisis_simulator.py`, `early_warning.py`, `regime_classifier.py`, `gaussian_hmm.py`
- Move → `archive/crisis/dashboard/`: `src/dashboard/crisis_monitor.py`
- Move → `archive/crisis/scripts/`: `scripts/backtest_early_warning.py`,
  `build_crisis_library.py`, `calibrate_crisis_library.py`, `track_b_phase1.py`,
  `track_b_finalize.py`, `r0_stabilize.py`, `r1_causal_audit.py`, `run_crisis_monitor.ps1`
- Move → `archive/crisis/tests/`: `tests/test_crisis_dashboard.py`,
  `test_crisis_fingerprinter.py`, `test_crisis_simulator.py`, `test_early_warning.py`,
  `test_regime_classifier.py`, `test_r0_stabilization.py`
- Modify: `src/models/__init__.py`

**Interfaces:**
- Consumes: `find_archive_imports()` từ Task 3
- Produces: `archive.crisis.*` — lane cách ly, chỉ test của chính nó import

**LƯU Ý:** `scripts/track_b_import_data.py` **KHÔNG** archive — nó là downloader Binance
thuần (chỉ dùng `hashlib`/`zipfile`, không import crisis) và là nguồn dữ liệu cho lane mới.
`tests/test_r3_readiness.py` và `test_r4_readiness.py` thuộc lane VN (Task 5), không phải đây.

- [ ] **Step 1: Tạo khung archive VÀ làm cho test archive chạy được**

Hai thay đổi hạ tầng dưới đây phải làm **trước** khi move test ở Step 4, nếu không test đã move
sẽ lặng lẽ biến mất khỏi suite (pytest không collect) hoặc gãy import.

```bash
mkdir -p archive/crisis/models archive/crisis/dashboard archive/crisis/scripts archive/crisis/tests
printf '"""Lane đã cách ly. Không code active nào được import từ đây."""\n' > archive/__init__.py
printf '"""Lane crisis/EWS, đóng băng nguyên trạng làm bằng chứng cho negative-result paper.\n\nXem docs/superpowers/specs/2026-07-15-distributional-forecasting-design.md §1.\n"""\n' > archive/crisis/__init__.py
touch archive/crisis/models/__init__.py archive/crisis/dashboard/__init__.py archive/crisis/scripts/__init__.py
```

**(1) Cho pytest collect `archive/`.** Trong `pyproject.toml`, đổi:

```toml
[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "--tb=short"
```

thành:

```toml
[tool.pytest.ini_options]
testpaths = ["tests", "archive"]
addopts = "--tb=short"
```

**(2) Đưa `sys.path` setup lên root.** `tests/conftest.py` chỉ áp cho subtree `tests/`; test
sau khi move sang `archive/` sẽ mất nó và không `import src.*` được. Chuyển lên root — vị trí
mới phủ cả `tests/` lẫn `archive/`, nên không mất gì:

```bash
git mv tests/conftest.py conftest.py
```

**Bắt buộc sửa kèm — nếu không sẽ hỏng ngầm.** `conftest.py` tính root theo độ sâu file:

```python
ROOT = Path(__file__).resolve().parents[1]
```

Ở `tests/conftest.py` thì `parents[1]` = repo root (đúng). Ở `conftest.py` **tại root** thì
`parents[0]` mới là repo root — `parents[1]` sẽ trỏ ra **thư mục cha của repo** và đẩy nhầm
đường dẫn đó vào `sys.path`. Sửa trong `conftest.py` sau khi move:

```python
# cũ (đúng khi file ở tests/):
ROOT = Path(__file__).resolve().parents[1]

# mới (đúng khi file ở root):
ROOT = Path(__file__).resolve().parents[0]
```

- [ ] **Step 1b: Xác nhận hai thay đổi trên có tác dụng, TRƯỚC khi move**

Run:
```bash
python -m pytest -q -p no:cacheprovider --basetemp=.test-tmp-plan 2>&1 | tail -3
```
Expected: `222 passed, 1 skipped` — không đổi. Nếu số tụt → việc chuyển conftest làm gãy
đường import của test hiện có; dừng và sửa trước khi move bất cứ thứ gì.

- [ ] **Step 2: Move model của lane crisis**

```bash
git mv src/models/crisis_fingerprinter.py src/models/crisis_simulator.py src/models/early_warning.py src/models/regime_classifier.py src/models/gaussian_hmm.py archive/crisis/models/
git mv src/dashboard/crisis_monitor.py archive/crisis/dashboard/
```

- [ ] **Step 3: Move script của lane crisis**

```bash
git mv scripts/backtest_early_warning.py scripts/build_crisis_library.py scripts/calibrate_crisis_library.py scripts/track_b_phase1.py scripts/track_b_finalize.py scripts/r0_stabilize.py scripts/r1_causal_audit.py scripts/run_crisis_monitor.ps1 archive/crisis/scripts/
```

- [ ] **Step 4: Move test của lane crisis**

```bash
git mv tests/test_crisis_dashboard.py tests/test_crisis_fingerprinter.py tests/test_crisis_simulator.py tests/test_early_warning.py tests/test_regime_classifier.py tests/test_r0_stabilization.py archive/crisis/tests/
```

- [ ] **Step 4b: Sửa `ROOT` trong test vừa move — BẮT BUỘC, chống hỏng ngầm**

`archive/crisis/tests/test_crisis_dashboard.py` tính root theo độ sâu file:

```python
ROOT = Path(__file__).resolve().parents[1]
```

Ở `tests/` (1 cấp dưới root) thì `parents[1]` = root. Ở `archive/crisis/tests/` (3 cấp) thì
`parents[1]` = `archive/crisis`. Sửa:

```python
ROOT = Path(__file__).resolve().parents[3]
```

**Vì sao đây là lỗi nguy hiểm nhất trong plan:** guard `_pipeline_artifacts_present()` trả
`False` khi không thấy config → test **skip vĩnh viễn kể cả khi artifact có mặt**. Và sổ đếm
test **không bắt được**, vì `1 skipped` vẫn là `1 skipped`. Bài test chết lặng lẽ.

Sửa luôn guard để lỗi này không bao giờ ẩn được nữa. `config/track_b_data.yaml` được track
trong git nên **luôn tồn tại** ở mọi checkout; nếu không thấy nó thì `ROOT` sai, chứ không
phải "thiếu artifact". Đổi từ trả `False` sang báo lỗi to:

```python
def _pipeline_artifacts_present() -> bool:
    """Artifact của pipeline bị gitignore; checkout sạch sẽ không có chúng."""
    config_path = ROOT / "config/track_b_data.yaml"
    if not config_path.exists():
        raise RuntimeError(
            f"ROOT tính sai: không thấy config đã track git tại {config_path}. "
            f"Kiểm tra số cấp trong Path(__file__).resolve().parents[N]."
        )
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    return (ROOT / config["paths"]["model"]).exists()
```

- [ ] **Step 4c: Xác minh `ROOT` thật sự trỏ đúng root**

Run:
```bash
python -c "
from pathlib import Path
f = Path('archive/crisis/tests/test_crisis_dashboard.py').resolve()
root = f.parents[3]
print('ROOT =', root)
assert (root / 'pyproject.toml').exists(), f'SAI: {root} không phải repo root'
print('OK: ROOT trỏ đúng repo root')
"
```
Expected: `OK: ROOT trỏ đúng repo root`

- [ ] **Step 5: Bỏ re-export crisis khỏi `src/models/__init__.py`**

Xoá 4 dòng import sau khỏi `src/models/__init__.py` và xoá tên tương ứng khỏi `__all__`:

```python
from .crisis_fingerprinter import CrisisFingerprinter
from .crisis_simulator import QRWCrisisSimulator
from .early_warning import QRWEarlyWarningSystem
from .regime_classifier import QRWRegimeClassifier
```

Giữ nguyên các dòng còn lại (`adaptive_market_qrw`, `classical_rw`, `garch_model`,
`gbm_model`, `qrw_core`, `qrw_market_sim`).

- [ ] **Step 6: Sửa import trong file đã archive**

Các file vừa move dùng import tương đối (`from .qrw_core import ...`) trỏ tới module giờ nằm
ở `src/qrw/`. Sửa chúng sang import tuyệt đối. Tìm mọi chỗ cần sửa:

```bash
grep -rn "^from \.\|^from src\.models\|^from src\.dashboard" archive/crisis/
```

Với mỗi kết quả, đổi sang đường dẫn tuyệt đối đúng — ví dụ trong
`archive/crisis/models/crisis_fingerprinter.py`:

```python
# cũ:
from .coin_operators import obi_adaptive_coin
from .qrw_core import QuantumRandomWalk
from .regime_classifier import QRWRegimeClassifier

# mới:
from src.models.coin_operators import obi_adaptive_coin
from src.models.qrw_core import QuantumRandomWalk
from archive.crisis.models.regime_classifier import QRWRegimeClassifier
```

Quy tắc: module vẫn ở `src/` → `from src.models.X`; module đã archive → `from archive.crisis.models.X`.
(Task 6 sẽ đổi `src.models` → `src.qrw`; chưa làm bây giờ.)

Sửa tương tự trong `archive/crisis/tests/` — đổi `from src.models.early_warning` thành
`from archive.crisis.models.early_warning`, v.v.

- [ ] **Step 7: Chạy công cụ cô lập — phải báo vi phạm bằng 0 cho module ACTIVE**

Run:
```bash
python scripts/check_archive_isolation.py
```
Expected: `OK: không module active nào import archive.*`

Nếu FAIL: một module active còn phụ thuộc lane crisis → phân loại sai. Đọc danh sách vi
phạm, quyết định module đó thuộc lane nào, sửa. **Không** thêm ngoại lệ vào công cụ.

- [ ] **Step 8: Chạy toàn bộ suite**

Run:
```bash
python -m pytest -q -p no:cacheprovider --basetemp=.test-tmp-plan 2>&1 | tail -3
```
Expected: `222 passed, 1 skipped` — tổng không đổi so với Task 3. Test archive vẫn chạy từ vị trí mới.

- [ ] **Step 9: Commit**

```bash
git add -A
git commit -m "$(cat <<'EOF'
Archive lane crisis/EWS nguyên trạng

Chuyển models, dashboard, scripts và tests của lane crisis vào archive/crisis/.
Không sửa logic — chỉ di chuyển và sửa đường import.

Lane này được giữ làm bằng chứng cho negative-result paper (spec §2). Test
của nó vẫn chạy trong suite mặc định để bằng chứng không mục ruỗng.

check_archive_isolation.py xác nhận không module active nào phụ thuộc nó.

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>
EOF
)"
```

---

### Task 5: Archive lane VN

22 test + 16 script + ~25 module. R2 vẫn NO_GO; lane này đóng băng chờ ngân sách/giấy phép.

**Files:**
- Create: `archive/vn/__init__.py` và các thư mục con
- Move → `archive/vn/data/`: mọi `src/data/vn_*.py`, `ssi_*.py`, `fiinquant_*.py`
- Move → `archive/vn/models/`: `src/models/vn_event_miner.py`, `vn_event_split.py`
- Move → `archive/vn/governance/`: `src/governance/vn_competition_integrity.py`
- Move → `archive/vn/reporting/`: `src/reporting/vn_competition_brief.py`
- Move → `archive/vn/scripts/`: mọi `scripts/vn_*.py`, `ssi_*.py`, `configure_*.py`,
  `promote_vn_history_route.py`, `validate_vn_history_route.py`, `run_ssi_r2_local.ps1`,
  `r3_readiness_audit.py`, `r4_readiness_audit.py`
- Move → `archive/vn/tests/`: mọi `tests/test_vn_*.py`, `test_ssi_*.py`,
  `test_fiinquant_*.py`, `test_r3_readiness.py`, `test_r4_readiness.py`
- Modify: `src/data/__init__.py`, `src/governance/__init__.py`, `src/reporting/__init__.py`

**Interfaces:**
- Consumes: `find_archive_imports()` từ Task 3
- Produces: `archive.vn.*` — lane cách ly

**LƯU Ý:** `src/governance/claim_policy.py` **KHÔNG** archive — nó là cổng claim cho cả
khung mới (spec §7). Chỉ `vn_competition_integrity.py` mới thuộc lane VN.
`src/data/futures_roll.py` chỉ có 1 importer; xác minh ở Step 2 xem nó thuộc lane nào.

- [ ] **Step 1: Tạo khung**

```bash
mkdir -p archive/vn/data archive/vn/models archive/vn/governance archive/vn/reporting archive/vn/scripts archive/vn/tests
printf '"""Lane VN, đóng băng khi R2 = NO_GO. Chờ giấy phép dữ liệu, không phải chờ kỹ thuật.\n\nXem reports/vn/r2_remediation_status.json.\n"""\n' > archive/vn/__init__.py
touch archive/vn/data/__init__.py archive/vn/models/__init__.py archive/vn/governance/__init__.py archive/vn/reporting/__init__.py archive/vn/scripts/__init__.py
```

- [ ] **Step 2: Xác minh `futures_roll` thuộc lane nào trước khi move**

Run:
```bash
grep -rn "futures_roll" --include=*.py src/ scripts/ tests/ | grep -v "^src/data/futures_roll.py"
```
Nếu chỉ `tests/test_futures_roll.py` dùng nó và module nói về VN30F → thuộc lane VN, move
cả hai vào `archive/vn/`. Nếu có module active non-VN dùng → giữ ở `src/data/`.
Ghi lại quyết định vào commit message.

- [ ] **Step 3: Move module VN**

```bash
git mv src/data/vn_*.py src/data/ssi_*.py src/data/fiinquant_*.py archive/vn/data/
git mv src/models/vn_event_miner.py src/models/vn_event_split.py archive/vn/models/
git mv src/governance/vn_competition_integrity.py archive/vn/governance/
git mv src/reporting/vn_competition_brief.py archive/vn/reporting/
```

- [ ] **Step 4: Move script VN**

```bash
git mv scripts/vn_*.py scripts/ssi_*.py scripts/configure_ssi.py scripts/configure_fiinquant.py scripts/promote_vn_history_route.py scripts/validate_vn_history_route.py scripts/run_ssi_r2_local.ps1 scripts/r3_readiness_audit.py scripts/r4_readiness_audit.py archive/vn/scripts/
```

- [ ] **Step 5: Move test VN**

```bash
git mv tests/test_vn_*.py tests/test_ssi_*.py tests/test_fiinquant_*.py tests/test_r3_readiness.py tests/test_r4_readiness.py archive/vn/tests/
```

- [ ] **Step 5b: Sửa `ROOT` trong test VN vừa move — BẮT BUỘC**

Ba file dưới đây dùng `ROOT = Path(__file__).resolve().parents[1]`, đúng khi ở `tests/`
(1 cấp) nhưng sai khi ở `archive/vn/tests/` (3 cấp) — sẽ trỏ vào `archive/vn`:

- `archive/vn/tests/test_vn_calendar.py`
- `archive/vn/tests/test_vn_cleaner.py`
- `archive/vn/tests/test_vn_importer.py`

Trong cả ba, đổi `parents[1]` thành `parents[3]`.

Đây cùng loại lỗi với Task 4 Step 4b: nếu `ROOT` sai, test có thể lặng lẽ skip hoặc đọc
nhầm đường dẫn mà sổ đếm test không phát hiện được.

- [ ] **Step 5c: Xác minh cả ba trỏ đúng root**

Run:
```bash
python -c "
from pathlib import Path
files = [
    'archive/vn/tests/test_vn_calendar.py',
    'archive/vn/tests/test_vn_cleaner.py',
    'archive/vn/tests/test_vn_importer.py',
]
for name in files:
    root = Path(name).resolve().parents[3]
    assert (root / 'pyproject.toml').exists(), f'SAI cho {name}: {root}'
    print(f'OK {name} -> {root.name}')
"
```
Expected: 3 dòng `OK ... -> Quantum-2-main`

- [ ] **Step 6: Dọn re-export trong `__init__.py` của package bị ảnh hưởng**

Xoá mọi dòng import trỏ tới module vừa move khỏi `src/data/__init__.py`,
`src/governance/__init__.py`, `src/reporting/__init__.py`, `src/models/__init__.py`, cùng
tên tương ứng trong `__all__`. Tìm chúng:

```bash
grep -rn "vn_\|ssi_\|fiinquant" src/*/__init__.py
```

**Giữ lại** `from .claim_policy import ...` trong `src/governance/__init__.py`.

- [ ] **Step 7: Sửa import trong file đã archive**

```bash
grep -rn "^from \.\|^from src\.data\|^from src\.models\|^from src\.governance\|^from src\.reporting" archive/vn/
```

Quy tắc như Task 4: module vẫn ở `src/` → `from src.X`; module đã archive →
`from archive.vn.X`. Ví dụ trong `archive/vn/data/vn_cleaner.py`:

```python
# cũ:
from .vn_schema import VNSchema
from .common import load_config

# mới:
from archive.vn.data.vn_schema import VNSchema
from src.data.common import load_config
```

- [ ] **Step 8: Chạy công cụ cô lập**

Run:
```bash
python scripts/check_archive_isolation.py
```
Expected: `OK: không module active nào import archive.*`

- [ ] **Step 9: Chạy toàn bộ suite**

Run:
```bash
python -m pytest -q -p no:cacheprovider --basetemp=.test-tmp-plan 2>&1 | tail -3
```
Expected: `222 passed, 1 skipped`

- [ ] **Step 10: Commit**

```bash
git add -A
git commit -m "$(cat <<'EOF'
Archive lane VN nguyên trạng chờ mở khoá R2

Chuyển ~25 module vn_*/ssi_*/fiinquant_*, 16 script và 22 test vào archive/vn/.
Không sửa logic — chỉ di chuyển và sửa đường import.

R2 vẫn NO_GO: đây là chặn về ngân sách và giấy phép, không phải kỹ thuật.
Lane đóng băng nguyên trạng để khi có giấy phép thì phát lại phương pháp
đã validate, không phải làm lại từ đầu.

claim_policy.py Ở LẠI src/governance/ — nó là cổng claim cho cả khung mới.

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>
EOF
)"
```

---

### Task 6: Tách `src/models/` thành `src/qrw/` + `src/baselines/`

Sau Task 4–5, `src/models/` còn: `qrw_core`, `coin_operators`, `qrw_market_sim`,
`adaptive_market_qrw`, `qrw_heavy_tail`, `garch_model`, `gbm_model`, `classical_rw`.
Đó là hai trách nhiệm khác nhau — vật lý QRW và đối thủ để so sánh — nên tách.

**Files:**
- Move → `src/qrw/`: `qrw_core.py`, `coin_operators.py`, `qrw_market_sim.py`,
  `adaptive_market_qrw.py`, `qrw_heavy_tail.py`
- Move → `src/baselines/`: `garch_model.py`, `gbm_model.py`, `classical_rw.py`
- Delete (sau khi rỗng): `src/models/__init__.py` → thay bằng `src/qrw/__init__.py`,
  `src/baselines/__init__.py`
- Modify: mọi file import `src.models.*`

**Interfaces:**
- Produces:
  - `src.qrw` export: `QuantumRandomWalk`, `DensityMatrixQRW`, `MarketQRW`,
    `AdaptiveDecoherenceQRW`, `HeavyTailAdaptiveQRW`
  - `src.baselines` export: `GARCHBaseline`, `GBMBaseline`, `ClassicalRandomWalk`
  - Hàm coin (`obi_adaptive_coin`, `hadamard_coin`, …) **không** nằm trong `__all__` —
    giống hệt `src/models/__init__.py` cũ. Import thẳng `from src.qrw.coin_operators import ...`
- Plan 2 dựa vào chính hai đường import này.

**LƯU Ý:** `qrw_heavy_tail.py` hiện dùng import **tuyệt đối**
(`from src.models.adaptive_market_qrw import ...`) trong khi các module anh em dùng tương
đối. Nó cũng **chưa** nằm trong `src/models/__init__.py`. Task này sửa cả hai: chuyển sang
import tương đối và export nó — nó là trung tâm của khung mới (spec §1).

- [ ] **Step 1: Tạo package mới và move**

```bash
mkdir -p src/qrw src/baselines
git mv src/models/qrw_core.py src/models/coin_operators.py src/models/qrw_market_sim.py src/models/adaptive_market_qrw.py src/models/qrw_heavy_tail.py src/qrw/
git mv src/models/garch_model.py src/models/gbm_model.py src/models/classical_rw.py src/baselines/
```

- [ ] **Step 2: Viết `src/qrw/__init__.py`**

```python
"""Vật lý quantum random walk cho vi cấu trúc thị trường."""

from .adaptive_market_qrw import AdaptiveDecoherenceQRW
from .qrw_core import DensityMatrixQRW, QuantumRandomWalk
from .qrw_heavy_tail import HeavyTailAdaptiveQRW
from .qrw_market_sim import MarketQRW

__all__ = [
    "AdaptiveDecoherenceQRW",
    "DensityMatrixQRW",
    "HeavyTailAdaptiveQRW",
    "MarketQRW",
    "QuantumRandomWalk",
]
```

**Chỉ giữ đúng bề mặt API cũ, cộng một bổ sung có lý do.** `src/models/__init__.py` cũ
không export hàm coin nào (`hadamard_coin`, `obi_adaptive_coin`, `obi_expected_step`, …) —
module cần chúng vẫn import thẳng `from .coin_operators import ...`. Đừng thêm chúng vào
`__all__`: đó là mở rộng API không ai yêu cầu.

Bổ sung duy nhất là `HeavyTailAdaptiveQRW`, và nó có lý do: spec §1 đặt nó làm trung tâm
khung mới, trong khi hiện tại nó mồ côi (không được export, chỉ 1 script + 1 test chạm tới).

- [ ] **Step 3: Viết `src/baselines/__init__.py`**

```python
"""Baseline cổ điển để so sánh với QRW."""

from .classical_rw import ClassicalRandomWalk
from .garch_model import GARCHBaseline
from .gbm_model import GBMBaseline

__all__ = ["ClassicalRandomWalk", "GARCHBaseline", "GBMBaseline"]
```

- [ ] **Step 4: Xoá `src/models/` đã rỗng**

```bash
git rm src/models/__init__.py
```

Nếu `git status` còn báo file sót trong `src/models/` → có module chưa phân loại. Dừng, đọc
tên, quyết định nó thuộc `src/qrw/` hay `src/baselines/`, đừng bỏ qua.

- [ ] **Step 5: Sửa import tuyệt đối của `qrw_heavy_tail`**

Trong `src/qrw/qrw_heavy_tail.py`, đổi:

```python
from src.models.adaptive_market_qrw import AdaptiveDecoherenceQRW
```

thành:

```python
from .adaptive_market_qrw import AdaptiveDecoherenceQRW
```

- [ ] **Step 6: Tìm và sửa mọi import `src.models` còn lại**

```bash
grep -rln "src\.models\|from src import models" --include=*.py . | grep -v "^./.git"
```

Với mỗi file, đổi theo bảng:

| Cũ | Mới |
|---|---|
| `src.models.qrw_core` | `src.qrw.qrw_core` |
| `src.models.coin_operators` | `src.qrw.coin_operators` |
| `src.models.qrw_market_sim` | `src.qrw.qrw_market_sim` |
| `src.models.adaptive_market_qrw` | `src.qrw.adaptive_market_qrw` |
| `src.models.qrw_heavy_tail` | `src.qrw.qrw_heavy_tail` |
| `src.models.garch_model` | `src.baselines.garch_model` |
| `src.models.gbm_model` | `src.baselines.gbm_model` |
| `src.models.classical_rw` | `src.baselines.classical_rw` |

Nhớ cả `archive/` — Task 4–5 đã đặt `from src.models.*` ở đó; giờ chúng phải trỏ sang
`src.qrw.*` / `src.baselines.*`.

- [ ] **Step 7: Xác nhận không còn tham chiếu `src.models`**

Run:
```bash
grep -rn "src\.models" --include=*.py . | grep -v "^./.git"
```
Expected: **không có dòng nào**

- [ ] **Step 8: Chạy toàn bộ suite + công cụ cô lập**

Run:
```bash
python scripts/check_archive_isolation.py && python -m pytest -q -p no:cacheprovider --basetemp=.test-tmp-plan 2>&1 | tail -3
```
Expected: `OK: ...` rồi `222 passed, 1 skipped`

- [ ] **Step 9: Commit**

```bash
git add -A
git commit -m "$(cat <<'EOF'
Tách src/models thành src/qrw và src/baselines

src/models trộn hai trách nhiệm: vật lý QRW và baseline để so sánh. Cấu
trúc mới tách chúng, mã hoá đúng câu hỏi nghiên cứu mới.

qrw_heavy_tail được sửa hai lỗi cũ: dùng import tuyệt đối trong khi anh em
dùng tương đối, và không hề được export. Nó là trung tâm của khung dự báo
phân bố nên giờ nằm trong src/qrw/__init__.py.

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>
EOF
)"
```

---

### Task 7: Sửa Makefile và dọn root

`Makefile` có `all: track_b_finalize`, và chuỗi này gọi các script vừa archive ở Task 4 →
`make all` sẽ gãy. Root cũng có 4 file plan ~158KB nằm lẫn với code.

**Files:**
- Modify: `Makefile:1-22`
- Move → `docs/plans/`: `Track_B_Detailed_Plan.md`, `Track_B_Implementation_Plan.md`,
  `Track_B_VN_Market_Implementation_Plan.md`, `Track_B_VN_Remediation_Pipeline.md`

**Interfaces:**
- Produces: `make test`, `make check` — dùng ở CI và ở Plan 2

- [ ] **Step 1: Xác nhận target nào gãy**

Run:
```bash
grep -nE "track_b_phase1|build_crisis|calibrate_crisis|backtest_early|track_b_finalize" Makefile
```
Expected: các dòng 1, 4, 9-22 — toàn bộ chuỗi `all`

- [ ] **Step 2: Viết lại phần đầu Makefile**

Thay khối từ dòng 1 tới dòng 22 bằng:

```makefile
.PHONY: all test check data simulate report clean archive_pipeline

# Lane active giờ là dự báo phân bố. Mặc định = xác minh, không phải chạy pipeline cũ.
all: check

# Xác minh: cô lập archive + toàn bộ test
check:
	python scripts/check_archive_isolation.py
	python -m pytest -q -p no:cacheprovider --basetemp=.test-tmp-full

test:
	python -m pytest -q -p no:cacheprovider --basetemp=.test-tmp-full

# Tải dữ liệu Binance 1m — nguồn cho lane dự báo phân bố
data:
	python scripts/track_b_import_data.py

# Pipeline crisis/EWS cũ đã archive. Giữ lại để tái tạo bằng chứng cho
# negative-result paper. Xem archive/crisis/scripts/.
archive_pipeline:
	@echo "Pipeline crisis/EWS đã archive vào archive/crisis/scripts/."
	@echo "Xem docs/superpowers/specs/2026-07-15-distributional-forecasting-design.md §1"
	@echo "để biết vì sao khung này bị bỏ (rò rỉ in-sample 75%, metric bão hoà, N=4)."
```

Giữ nguyên các target `simulate`, `report`, `clean`, `rebuild_data` ở phía dưới nếu chúng
không gọi script đã archive; nếu có gọi thì xoá target đó và ghi lý do vào commit message.

- [ ] **Step 3: Kiểm tra Makefile không còn trỏ tới script đã archive**

Run:
```bash
grep -oE "scripts/[a-z0-9_]+\.py" Makefile | sort -u | while read -r f; do [ -f "$f" ] || echo "GÃY: $f"; done
```
Expected: **không có dòng GÃY nào**

- [ ] **Step 4: Chuyển plan doc ra khỏi root**

```bash
mkdir -p docs/plans
git mv Track_B_Detailed_Plan.md Track_B_Implementation_Plan.md Track_B_VN_Market_Implementation_Plan.md Track_B_VN_Remediation_Pipeline.md docs/plans/
```

- [ ] **Step 5: Chạy `make check`**

Run:
```bash
make check 2>&1 | tail -4
```
Expected: `OK: không module active nào import archive.*` rồi `222 passed, 1 skipped`

- [ ] **Step 6: Commit**

```bash
git add -A
git commit -m "$(cat <<'EOF'
Sửa Makefile cho lane active mới và dọn root

Makefile có all: track_b_finalize, gọi chuỗi script vừa archive nên make all
sẽ gãy. Mặc định giờ là 'check' (cô lập archive + test) thay vì chạy pipeline
crisis cũ.

Chuyển 4 file plan ~158KB từ root vào docs/plans/.

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>
EOF
)"
```

---

## Tiêu chí hoàn thành plan

- [ ] `python scripts/check_archive_isolation.py` → `OK`
- [ ] `make check` → `222 passed, 1 skipped`, **0 failed**
- [ ] `grep -rn "src\.models" --include=*.py . | grep -v "^./.git"` → rỗng
- [ ] `git log --oneline` cho thấy 7 commit riêng biệt, mỗi task một cái
- [ ] Đúng 3 file bị xoá trong toàn đợt; xác minh:
      `git diff --diff-filter=D --name-only master..HEAD` → đúng 3 shim
      (cộng `src/models/__init__.py` bị thay bằng `src/qrw/__init__.py` + `src/baselines/__init__.py`)
- [ ] Không file nào trong `archive/` bị sửa logic. **Không** dùng pathspec `-- archive/` để
      kiểm tra: pathspec chặn git thấy đường dẫn nguồn nên rename detection tắt, và mọi dòng
      sẽ hiện là `+` — cho ra kết quả vô nghĩa. Dùng rename detection trên toàn diff:

      ```bash
      git diff -M --find-renames=50% --stat master..HEAD | grep -E "=>" | head -40
      ```
      Mỗi file đã archive phải hiện dưới dạng rename (`src/... => archive/...`). Xem mức độ
      thay đổi kèm theo:
      ```bash
      git diff -M --find-renames=50% master..HEAD -- 'src/**' 'archive/**' | grep -E "^[-+]" | grep -vE "^(\+\+\+|---)" | grep -vE "^[-+]\s*(from|import)\b" | head -20
      ```
      Expected: rỗng, hoặc chỉ còn dòng `__all__`/docstring của `__init__.py`. Bất kỳ dòng
      logic nào xuất hiện → có người sửa code trong lúc move, vi phạm Global Constraints.

## Sau plan này

Plan 2 (`docs/superpowers/plans/`, sẽ viết sau) xây `src/scoring/` và `src/forecast/` theo
TDD với neo dạng đóng CRPS, thêm baseline HAR-RV/EGARCH, harness rolling-origin, rồi tiền
đăng ký và chạy test set. Plan 2 dựa vào đường import `src.qrw.*` và `src.baselines.*` mà
Task 6 tạo ra.
