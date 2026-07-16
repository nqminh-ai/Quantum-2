"""Promote a validated licensed archive into the source-neutral R2 gate."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from archive.vn.data.ssi_feasibility import evaluate_feasibility, load_probe_config  # noqa: E402
from archive.vn.data.vn_history_route import load_route_manifest, validate_history_route  # noqa: E402


def _read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def promote_route(root: Path, manifest_path: Path) -> tuple[dict, dict]:
    config = load_probe_config(root / "config/vn_market.yaml")
    route = validate_history_route(
        load_route_manifest(manifest_path),
        base_dir=manifest_path.parent,
        minimum_years=int(config["feasibility"]["minimum_historical_years"]),
        minimum_sessions=int(config["feasibility"]["minimum_sessions"]),
    )
    _atomic_json(root / config["outputs"]["historical_route"], route)
    entitlements = _read_json(root / config["outputs"]["entitlements"])
    auth = entitlements.get("authentication", {"result": "not_run"})
    endpoints = entitlements.get("http_endpoints", {})
    history_path = root / config["outputs"]["history_probe"]
    history_rows: list[dict] = []
    if history_path.is_file():
        with history_path.open("r", encoding="utf-8-sig", newline="") as handle:
            history_rows = list(csv.DictReader(handle))
    feasibility = evaluate_feasibility(
        config,
        auth,
        endpoints,
        history_rows,
        route_evidence=route,
    )
    feasibility["selected_provider"] = route["provider"]
    feasibility["selected_dataset_id"] = route["dataset_id"]
    feasibility["core_profile"] = route["core_profile"]
    feasibility["claim_limitations"] = route["claim_limitations"]
    feasibility["historical_route_evidence"] = config["outputs"]["historical_route"]
    _atomic_json(root / config["outputs"]["feasibility"], feasibility)
    return route, feasibility


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args(argv)
    route, feasibility = promote_route(ROOT, args.manifest.resolve())
    print(json.dumps({
        "route_ready": route["route_ready"],
        "decision": feasibility["decision"],
        "r3_allowed": feasibility["r3_allowed"],
        "blocking_gaps": feasibility["blocking_gaps"],
    }))
    return 0 if feasibility["r3_allowed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
