from __future__ import annotations

import json
from pathlib import Path

import pytest

from archive.vn.data.vn_quality_gate import R3QualityGateClosedError, require_r3_quality_pass


def _write(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


def _r2_go() -> dict:
    return {"decision": "GO", "r3_allowed": True}


def _vn2_pass() -> dict:
    return {
        "status": "PASS",
        "core_profile": "FULL_VN_MICROSTRUCTURE_1M",
        "checks": {
            "session_coverage_ge_98pct": True,
            "minimum_1000_sessions": True,
            "deterministic_rebuild": True,
            "point_in_time_membership": True,
            "roll_policy_no_lookahead": True,
            "no_cross_session_fill": True,
        },
    }


def _vn3_pass() -> dict:
    return {
        "status": "PASS",
        "core_profile": "FULL_VN_MICROSTRUCTURE_1M",
        "r4_allowed": True,
        "checks": {
            "feature_availability": True,
            "feature_prefix_invariance": True,
            "historical_core_isolated": True,
            "feature_rebuild_deterministic": True,
        },
    }


def test_r4_quality_gate_requires_complete_real_checkpoints(tmp_path: Path) -> None:
    r2, vn2, vn3 = tmp_path / "r2.json", tmp_path / "vn2.json", tmp_path / "vn3.json"
    _write(r2, _r2_go())
    _write(vn2, _vn2_pass())
    _write(vn3, _vn3_pass())
    assert require_r3_quality_pass(r2, vn2, vn3)["vn3"]["r4_allowed"] is True

    failed = _vn2_pass()
    failed["checks"]["session_coverage_ge_98pct"] = False
    _write(vn2, failed)
    with pytest.raises(R3QualityGateClosedError, match="session_coverage_ge_98pct"):
        require_r3_quality_pass(r2, vn2, vn3)


def test_r4_quality_gate_fails_when_checkpoint_missing(tmp_path: Path) -> None:
    r2, vn2 = tmp_path / "r2.json", tmp_path / "vn2.json"
    _write(r2, _r2_go())
    _write(vn2, _vn2_pass())
    with pytest.raises(R3QualityGateClosedError, match="missing or invalid"):
        require_r3_quality_pass(r2, vn2, tmp_path / "missing.json")


def test_vendor_continuous_profile_uses_profile_specific_checks(tmp_path: Path) -> None:
    r2, vn2, vn3 = tmp_path / "r2.json", tmp_path / "vn2.json", tmp_path / "vn3.json"
    _write(r2, _r2_go())
    quality = _vn2_pass()
    quality["core_profile"] = "VENDOR_CONTINUOUS_1M"
    quality["checks"].pop("point_in_time_membership")
    quality["checks"].pop("roll_policy_no_lookahead")
    quality["checks"]["continuous_methodology_verified"] = True
    features = _vn3_pass()
    features["core_profile"] = "VENDOR_CONTINUOUS_1M"
    _write(vn2, quality)
    _write(vn3, features)
    assert require_r3_quality_pass(r2, vn2, vn3)["vn2"]["status"] == "PASS"
