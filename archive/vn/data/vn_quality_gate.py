"""Fail-closed VN2/VN3 quality gate for actual R4 event mining."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from archive.vn.data.vn_importer import require_r2_go


class R3QualityGateClosedError(RuntimeError):
    """Raised until real processed data and features pass their checkpoints."""


VN2_REQUIRED_CHECKS_BY_PROFILE = {
    "FULL_VN_MICROSTRUCTURE_1M": (
        "session_coverage_ge_98pct",
        "minimum_1000_sessions",
        "deterministic_rebuild",
        "point_in_time_membership",
        "roll_policy_no_lookahead",
        "no_cross_session_fill",
    ),
    "VENDOR_CONTINUOUS_1M": (
        "session_coverage_ge_98pct",
        "minimum_1000_sessions",
        "deterministic_rebuild",
        "continuous_methodology_verified",
        "no_cross_session_fill",
    ),
}
VN3_REQUIRED_CHECKS = (
    "feature_availability",
    "feature_prefix_invariance",
    "historical_core_isolated",
    "feature_rebuild_deterministic",
)


def _read_pass_report(path: str | Path, label: str, required_checks: tuple[str, ...]) -> dict[str, Any]:
    report_path = Path(path)
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise R3QualityGateClosedError(f"{label} checkpoint is missing or invalid") from exc
    checks = report.get("checks")
    failed = [name for name in required_checks if not isinstance(checks, dict) or checks.get(name) is not True]
    if report.get("status") != "PASS" or failed:
        detail = ",".join(failed) if failed else "status"
        raise R3QualityGateClosedError(f"{label} checkpoint is not PASS: {detail}")
    return report


def require_r3_quality_pass(
    r2_report_path: str | Path,
    vn2_quality_path: str | Path,
    vn3_feature_path: str | Path,
) -> dict[str, Any]:
    """Require real R2 GO plus complete VN2 and VN3 evidence before R4."""
    require_r2_go(r2_report_path)
    try:
        quality_candidate = json.loads(Path(vn2_quality_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise R3QualityGateClosedError("VN2 quality checkpoint is missing or invalid") from exc
    profile = quality_candidate.get("core_profile")
    required_vn2 = VN2_REQUIRED_CHECKS_BY_PROFILE.get(str(profile))
    if required_vn2 is None:
        raise R3QualityGateClosedError(f"VN2 quality core profile is unsupported: {profile}")
    quality = _read_pass_report(vn2_quality_path, "VN2 quality", required_vn2)
    features = _read_pass_report(vn3_feature_path, "VN3 feature", VN3_REQUIRED_CHECKS)
    if features.get("core_profile") != profile:
        raise R3QualityGateClosedError("VN2/VN3 core profiles differ")
    if features.get("r4_allowed") is not True:
        raise R3QualityGateClosedError("VN3 feature checkpoint does not allow R4")
    return {"vn2": quality, "vn3": features}
