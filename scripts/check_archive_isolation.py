"""Khẳng định không module active nào phụ thuộc vào archive/.

Archive là lane bị cách ly: test của nó vẫn chạy (chúng là bằng chứng cho
negative-result paper), nhưng không code active nào được import từ nó.

Giới hạn: đây là kiểm tra bằng regex một dòng, KHÔNG phải AST parser, nên
"OK" không phải bảo đảm tuyệt đối. Các dạng import sau đây không được phát
hiện:
  - import nhiều module trên một dòng mà archive không phải tên đầu tiên,
    ví dụ: `import os, archive.crisis.x`
  - import động, ví dụ: `importlib.import_module("archive.x")` hay
    `__import__("archive")`
  - import tương đối dạng `from .archive import x`
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

IMPORT_PATTERN = re.compile(r"^\s*(?:from|import)\s+archive(?:[.\s]|$)")
SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules"}
TMP_DIR_PREFIX = ".test-tmp-"


def find_archive_imports(root: Path) -> list[tuple[Path, int, str]]:
    """Trả về (file, lineno, dòng) cho mọi module ngoài archive/ import archive.*"""
    violations: list[tuple[Path, int, str]] = []
    resolved_root = root.resolve()
    archive_root = (resolved_root / "archive").resolve()

    for path in sorted(root.rglob("*.py")):
        resolved = path.resolve()
        rel_parts = resolved.relative_to(resolved_root).parts
        if any(
            part in SKIP_DIRS or part.startswith(TMP_DIR_PREFIX)
            for part in rel_parts
        ):
            continue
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
