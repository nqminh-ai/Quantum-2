"""Audit VN pilot artifacts for competition-safe technical claims."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import yaml


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from archive.vn.governance.vn_competition_integrity import (  # noqa: E402
    build_vn_competition_integrity_report,
)


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/vn_market.yaml")
    args = parser.parse_args(argv)
    config = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    output = ROOT / config["outputs"].get(
        "competition_integrity",
        "reports/vn/pilot/competition_integrity.json",
    )
    report = build_vn_competition_integrity_report(ROOT)
    _atomic_json(output, report)
    print(json.dumps({
        "status": report["status"],
        "presentation_scope": report["presentation_scope"],
        "r2_decision": report["r2_decision"],
        "r3_allowed": report["r3_allowed"],
        "r4_allowed": report["r4_allowed"],
        "credentials": "<redacted>",
    }, ensure_ascii=False))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())

