"""Build the fail-closed VN budget-pilot checkpoint."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Mapping

import yaml


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def build_checkpoint(root: Path = ROOT) -> dict[str, Any]:
    config_path = root / "config/vn_market.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    outputs = config["outputs"]
    feasibility = _read_json(root / outputs["feasibility"])
    fiinquant_probe = _read_json(root / outputs["fiinquant_probe"])
    selected = config.get("selected_data_rights", {})
    pilot = config.get("budget_pilot", {})

    r2_decision = str(feasibility.get("decision", "NO_GO"))
    r2_r3_allowed = feasibility.get("r3_allowed") is True
    pilot_enabled = pilot.get("enabled") is True
    pilot_claim = pilot.get("claim_level")
    pilot_r3_allowed = pilot.get("r3_allowed") is True
    pilot_r4_allowed = pilot.get("r4_allowed") is True
    budget_tier_no_go = selected.get("r2_decision_for_budget_tier") == "NO_GO"
    one_year_daily = (
        selected.get("visible_budget_tier_constraints", {}).get("historical_timeframe") == "1D"
        and selected.get("visible_budget_tier_constraints", {}).get("historical_max_depth")
        == "1_year"
    )
    no_forbidden_unlocks = not pilot_r3_allowed and not pilot_r4_allowed
    no_predictive_claim = (
        pilot_claim == "ENGINEERING_ONLY"
        and pilot.get("predictive_validation") is False
    )

    checks = {
        "pilot_enabled": pilot_enabled,
        "r2_research_gate_closed": r2_decision != "GO" and not r2_r3_allowed,
        "budget_tier_not_r2_capable": budget_tier_no_go and one_year_daily,
        "no_r3_or_r4_unlock": no_forbidden_unlocks,
        "no_predictive_claim": no_predictive_claim,
        "allowed_outputs_scoped": "reports/vn/budget_pilot_checkpoint.json"
        in set(pilot.get("allowed_outputs", [])),
    }
    status = "PASS" if all(checks.values()) else "FAIL"
    return {
        "schema_version": "vn_budget_pilot_checkpoint_v1",
        "generated_at_utc": _utc_now(),
        "status": status,
        "mode": pilot.get("mode", "VN_BUDGET_PILOT"),
        "claim_level": pilot_claim,
        "predictive_validation": False,
        "validation_scope": "budget_pilot_engineering_demo_only",
        "r2_decision": r2_decision,
        "r2_r3_allowed": r2_r3_allowed,
        "pilot_allowed": status == "PASS",
        "r3_allowed": False,
        "r4_allowed": False,
        "checks": checks,
        "allowed_inputs": list(pilot.get("allowed_inputs", [])),
        "allowed_outputs": list(pilot.get("allowed_outputs", [])),
        "prohibited_outputs": list(pilot.get("prohibited_outputs", [])),
        "limitations": list(pilot.get("limitations", [])),
        "fiinquant_budget_tier": {
            "r2_decision_for_budget_tier": selected.get("r2_decision_for_budget_tier"),
            "historical_timeframe": selected.get("visible_budget_tier_constraints", {}).get(
                "historical_timeframe"
            ),
            "historical_max_depth": selected.get("visible_budget_tier_constraints", {}).get(
                "historical_max_depth"
            ),
            "probe_result": fiinquant_probe.get("result", "not_run"),
        },
        "next_actions": [
            "Build pilot ingestion/demo only under data/vn/pilot and reports/vn/pilot.",
            "Keep reports/vn/phase2_quality_checkpoint.json absent until R2 GO.",
            "Ask provider for 1-minute 5-year historical add-on if validated research is required.",
        ],
        "credentials": "<redacted>",
    }


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(dict(value), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Defaults to config outputs.budget_pilot",
    )
    args = parser.parse_args(argv)

    config = yaml.safe_load((ROOT / "config/vn_market.yaml").read_text(encoding="utf-8"))
    output = args.output or ROOT / config["outputs"]["budget_pilot"]
    if not output.is_absolute():
        output = ROOT / output
    checkpoint = build_checkpoint(ROOT)
    _atomic_json(output, checkpoint)
    print(json.dumps({
        "status": checkpoint["status"],
        "mode": checkpoint["mode"],
        "pilot_allowed": checkpoint["pilot_allowed"],
        "r2_decision": checkpoint["r2_decision"],
        "r3_allowed": checkpoint["r3_allowed"],
        "claim_level": checkpoint["claim_level"],
    }))
    return 0 if checkpoint["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
