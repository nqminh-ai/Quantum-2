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
