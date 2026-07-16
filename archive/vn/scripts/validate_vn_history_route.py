"""Validate a licensed VN history offer and its five-day sample bundle."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from archive.vn.data.ssi_feasibility import load_probe_config  # noqa: E402
from archive.vn.data.vn_history_route import load_route_manifest, validate_history_route  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--config", default="config/vn_market.yaml")
    args = parser.parse_args(argv)
    config = load_probe_config(ROOT / args.config)
    manifest_path = args.manifest.resolve()
    report = validate_history_route(
        load_route_manifest(manifest_path),
        base_dir=manifest_path.parent,
        minimum_years=int(config["feasibility"]["minimum_historical_years"]),
        minimum_sessions=int(config["feasibility"]["minimum_sessions"]),
    )
    output = ROOT / config["outputs"]["historical_route"]
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(json.dumps({
        "result": report["result"],
        "route_ready": report["route_ready"],
        "failed_checks": report["failed_checks"],
    }, ensure_ascii=False))
    return 0 if report["route_ready"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
