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

    # Only skip .test-tmp-plan if root is NOT inside it
    skip_dirs = SKIP_DIRS.copy()
    root_parts = root.resolve().parts
    if ".test-tmp-plan" not in root_parts:
        skip_dirs.add(".test-tmp-plan")

    for path in sorted(root.rglob("*.py")):
        if any(part in skip_dirs for part in path.parts):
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
