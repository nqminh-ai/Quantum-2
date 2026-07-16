"""Audit R3 engineering readiness without bypassing the R2 data gate."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import yaml


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from archive.vn.data.vn_calendar import VNTradingCalendar  # noqa: E402
from archive.vn.data.vn_breadth import BREADTH_FEATURE_REGISTRY  # noqa: E402
from archive.vn.data.vn_feature_engineer import FEATURE_REGISTRY  # noqa: E402
from archive.vn.data.vn_importer import R2GateClosedError, require_r2_go  # noqa: E402


def _is_real_vn_data_artifact(path: Path, data_root: Path) -> bool:
    if not path.is_file() or path.name == "README.md":
        return False
    relative = path.relative_to(data_root).as_posix()
    return not relative.startswith("pilot/")


def build_readiness(root: Path = ROOT) -> dict:
    feasibility_path = root / "reports/vn/phase0_data_feasibility.json"
    feasibility = json.loads(feasibility_path.read_text(encoding="utf-8"))
    config = yaml.safe_load((root / "config/vn_market.yaml").read_text(encoding="utf-8"))
    r2_allows_import = (
        feasibility.get("decision") == "GO" and feasibility.get("r3_allowed") is True
    )
    gate_behavior = False
    try:
        require_r2_go(feasibility_path)
    except R2GateClosedError:
        gate_behavior = not r2_allows_import
    else:
        gate_behavior = r2_allows_import

    futures_calendar = VNTradingCalendar(config["session_rules"], market="futures")
    cash_calendar = VNTradingCalendar(config["session_rules"], market="cash")
    source_files = [
        "archive/vn/data/vn_schema.py",
        "archive/vn/data/vn_calendar.py",
        "archive/vn/data/vn_importer.py",
        "archive/vn/data/vn_cleaner.py",
        "archive/vn/data/futures_roll.py",
        "archive/vn/data/vn_feature_engineer.py",
        "archive/vn/data/vn_breadth.py",
        "archive/vn/scripts/vn_phase1_import.py",
    ]
    checks = {
        "r2_gate_enforced": gate_behavior,
        "foundation_sources_present": all((root / path).is_file() for path in source_files),
        "feature_registry_all_causal": bool(FEATURE_REGISTRY)
        and all(
            item["causal"] is True
            for item in {**FEATURE_REGISTRY, **BREADTH_FEATURE_REGISTRY}.values()
        ),
        "feature_registry_has_availability": all(
            bool(item["available_at"])
            for item in {**FEATURE_REGISTRY, **BREADTH_FEATURE_REGISTRY}.values()
        ),
        "futures_session_minutes_versioned": futures_calendar.expected_minutes() == 270,
        "cash_session_minutes_versioned": cash_calendar.expected_minutes() == 255,
        "generated_vn_data_not_tracked_as_readiness": not any(
            _is_real_vn_data_artifact(path, root / "data/vn")
            for path in (root / "data/vn").rglob("*")
        ),
    }
    engineering_ready = all(checks.values())
    return {
        "schema_version": "vn_r3_readiness_v1",
        "status": (
            "ENGINEERING_READY_WAITING_R2"
            if engineering_ready and not r2_allows_import
            else "READY_FOR_ACTUAL_IMPORT"
            if engineering_ready and r2_allows_import
            else "READINESS_FAIL"
        ),
        "engineering_ready": engineering_ready,
        "r2_decision": feasibility.get("decision"),
        "actual_import_allowed": r2_allows_import,
        "claim_level": "ENGINEERING_EVIDENCE",
        "checks": checks,
        "required_tests": [
            "test_raw_checksum_rebuild_is_deterministic",
            "test_point_in_time_membership",
            "test_roll_policy_no_lookahead",
            "test_feature_availability_timestamp",
            "test_vn_feature_prefix_invariance",
        ],
    }


def main() -> int:
    report = build_readiness()
    output = ROOT / "reports/vn/r3_readiness.json"
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(json.dumps({
        "status": report["status"],
        "engineering_ready": report["engineering_ready"],
        "actual_import_allowed": report["actual_import_allowed"],
    }))
    return 0 if report["engineering_ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
