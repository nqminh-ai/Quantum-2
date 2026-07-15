from __future__ import annotations

import json
from pathlib import Path

import yaml

from archive.vn.scripts.vn_budget_pilot_checkpoint import build_checkpoint


def _write_fixture(root: Path, *, pilot_r3_allowed: bool = False) -> None:
    config = {
        "outputs": {
            "feasibility": "reports/vn/phase0_data_feasibility.json",
            "fiinquant_probe": "reports/vn/phase0_fiinquant_probe.json",
            "budget_pilot": "reports/vn/budget_pilot_checkpoint.json",
        },
        "selected_data_rights": {
            "r2_decision_for_budget_tier": "NO_GO",
            "visible_budget_tier_constraints": {
                "historical_timeframe": "1D",
                "historical_max_depth": "1_year",
            },
        },
        "budget_pilot": {
            "enabled": True,
            "mode": "VN_BUDGET_PILOT",
            "claim_level": "ENGINEERING_ONLY",
            "predictive_validation": False,
            "r3_allowed": pilot_r3_allowed,
            "r4_allowed": False,
            "allowed_inputs": ["fiinquant_1y_daily_history"],
            "allowed_outputs": ["reports/vn/budget_pilot_checkpoint.json"],
            "prohibited_outputs": ["reports/vn/phase2_quality_checkpoint.json"],
            "limitations": ["no_validated_research_claim"],
        },
    }
    (root / "config").mkdir(parents=True)
    (root / "config/vn_market.yaml").write_text(
        yaml.safe_dump(config), encoding="utf-8"
    )
    (root / "reports/vn").mkdir(parents=True)
    (root / "reports/vn/phase0_data_feasibility.json").write_text(
        json.dumps({"decision": "NO_GO", "r3_allowed": False}),
        encoding="utf-8",
    )
    (root / "reports/vn/phase0_fiinquant_probe.json").write_text(
        json.dumps({"result": "blocked"}),
        encoding="utf-8",
    )


def test_budget_pilot_passes_without_unlocking_research_gates(tmp_path: Path) -> None:
    _write_fixture(tmp_path)
    checkpoint = build_checkpoint(tmp_path)
    assert checkpoint["status"] == "PASS"
    assert checkpoint["pilot_allowed"] is True
    assert checkpoint["r3_allowed"] is False
    assert checkpoint["r4_allowed"] is False
    assert checkpoint["claim_level"] == "ENGINEERING_ONLY"
    assert checkpoint["predictive_validation"] is False


def test_budget_pilot_fails_if_config_attempts_to_unlock_r3(tmp_path: Path) -> None:
    _write_fixture(tmp_path, pilot_r3_allowed=True)
    checkpoint = build_checkpoint(tmp_path)
    assert checkpoint["status"] == "FAIL"
    assert checkpoint["checks"]["no_r3_or_r4_unlock"] is False
    assert checkpoint["r3_allowed"] is False
