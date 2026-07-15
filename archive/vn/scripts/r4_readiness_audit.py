"""Audit R4 engineering readiness without creating a synthetic VN catalog."""

from __future__ import annotations

import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from archive.vn.data.vn_importer import R2GateClosedError  # noqa: E402
from archive.vn.data.vn_quality_gate import (  # noqa: E402
    R3QualityGateClosedError,
    require_r3_quality_pass,
)


def build_readiness(root: Path = ROOT) -> dict:
    source_files = [
        "archive/vn/models/vn_event_miner.py",
        "archive/vn/models/vn_event_split.py",
        "archive/vn/data/vn_quality_gate.py",
        "archive/vn/scripts/vn_phase4_events.py",
    ]
    test_source = "\n".join(
        path.read_text(encoding="utf-8")
        for path in sorted((root / "archive/vn/tests").glob("test_vn_event_*.py"))
    )
    required_tests = [
        "test_event_miner_deterministic",
        "test_event_clusters_do_not_cross_splits",
        "test_controls_outside_event_embargo",
        "test_no_overlapping_lookback_windows",
        "test_final_test_manifest_immutable",
    ]
    actual_allowed = False
    blockers: list[str] = []
    feasibility_path = root / "reports/vn/phase0_data_feasibility.json"
    try:
        feasibility = json.loads(feasibility_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        blockers.append("R2 feasibility checkpoint is missing or invalid")
    else:
        if feasibility.get("decision") != "GO" or feasibility.get("r3_allowed") is not True:
            blockers.append(f"R2 decision is {feasibility.get('decision', 'missing')}")
    for label, relative in (
        ("VN2 quality", "reports/vn/phase2_quality_checkpoint.json"),
        ("VN3 feature", "reports/vn/phase3_feature_checkpoint.json"),
    ):
        if not (root / relative).is_file():
            blockers.append(f"{label} checkpoint is missing")
    try:
        require_r3_quality_pass(
            root / "reports/vn/phase0_data_feasibility.json",
            root / "reports/vn/phase2_quality_checkpoint.json",
            root / "reports/vn/phase3_feature_checkpoint.json",
        )
    except (R2GateClosedError, R3QualityGateClosedError) as exc:
        if not blockers:
            blockers.append(str(exc))
    else:
        actual_allowed = True

    event_root = root / "data/vn/events"
    checks = {
        "r4_sources_present": all((root / path).is_file() for path in source_files),
        "required_tests_present": all(name in test_source for name in required_tests),
        "actual_gate_fail_closed": actual_allowed or bool(blockers),
        "no_placeholder_vn_event_catalog": not event_root.exists()
        or not any(path.is_file() for path in event_root.rglob("*")),
    }
    engineering_ready = all(checks.values())
    return {
        "schema_version": "vn_r4_readiness_v1",
        "status": (
            "READY_FOR_ACTUAL_EVENT_MINING"
            if engineering_ready and actual_allowed
            else "ENGINEERING_READY_UPSTREAM_GATES_CLOSED"
            if engineering_ready
            else "READINESS_FAIL"
        ),
        "engineering_ready": engineering_ready,
        "actual_event_mining_allowed": actual_allowed,
        "upstream_blocker": blockers[0] if blockers else None,
        "upstream_blockers": blockers,
        "claim_level": "ENGINEERING_EVIDENCE",
        "checks": checks,
        "required_tests": required_tests,
    }


def main() -> int:
    report = build_readiness()
    output = ROOT / "reports/vn/r4_readiness.json"
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(json.dumps({
        "status": report["status"],
        "engineering_ready": report["engineering_ready"],
        "actual_event_mining_allowed": report["actual_event_mining_allowed"],
    }))
    return 0 if report["engineering_ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
