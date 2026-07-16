"""Generate a competition-safe VN pilot brief."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import yaml


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from archive.vn.reporting.vn_competition_brief import (  # noqa: E402
    VNCompetitionBriefError,
    build_vn_competition_brief,
)


def _atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(path)


def _atomic_json(path: Path, value: dict) -> None:
    _atomic_text(path, json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/vn_market.yaml")
    args = parser.parse_args(argv)
    config = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    outputs = config["outputs"]
    json_output = ROOT / outputs.get(
        "competition_brief_json",
        "reports/vn/pilot/competition_brief.json",
    )
    markdown_output = ROOT / outputs.get(
        "competition_brief_md",
        "reports/vn/pilot/competition_brief.md",
    )
    try:
        report, markdown = build_vn_competition_brief(ROOT)
    except VNCompetitionBriefError as exc:
        print(json.dumps({"status": "blocked", "reason": str(exc), "credentials": "<redacted>"}))
        return 2
    report["outputs"] = {
        "json": str(json_output.relative_to(ROOT)).replace("\\", "/"),
        "markdown": str(markdown_output.relative_to(ROOT)).replace("\\", "/"),
    }
    _atomic_json(json_output, report)
    _atomic_text(markdown_output, markdown)
    print(json.dumps({
        "status": report["status"],
        "presentation_scope": report["presentation_scope"],
        "claim_verdict": report["claim_verdict"],
        "r2_decision": report["r2_decision"],
        "markdown": report["outputs"]["markdown"],
        "credentials": "<redacted>",
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

