from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from src.data.artifact_provenance import sha256_file
from archive.vn.data.vn_budget_pilot import PILOT_HISTORY_FIELDS
from archive.vn.reporting.vn_competition_brief import (
    VNCompetitionBriefError,
    build_vn_competition_brief,
)


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def _write_fixture(root: Path, *, integrity_status: str = "PASS") -> None:
    config = {
        "outputs": {
            "feasibility": "reports/vn/phase0_data_feasibility.json",
            "budget_pilot_run": "reports/vn/pilot/pilot_run.json",
            "competition_integrity": "reports/vn/pilot/competition_integrity.json",
        },
        "selected_data_rights": {
            "visible_budget_tier_constraints": {
                "historical_timeframe": "1D",
                "historical_max_depth": "1_year",
                "realtime_max_history": "1_month",
            },
        },
    }
    config_path = root / "config/vn_market.yaml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    _write_json(root / "reports/vn/phase0_data_feasibility.json", {
        "decision": "NO_GO",
        "r3_allowed": False,
        "blocking_gaps": [
            "historical_route_5y_1000_sessions",
            "license_and_retention_confirmed",
        ],
    })
    summary = root / "data/vn/pilot/ssi_history_probe_summary.csv"
    summary.parent.mkdir(parents=True, exist_ok=True)
    summary.write_text(
        ",".join(PILOT_HISTORY_FIELDS)
        + "\nssi_fastconnect,sample_day,normal,05/06/2019,VN30F1906,pass,243,9,engineering_parser_sample\n"
        + "ssi_fastconnect,anchor,anchor_current,26/06/2026,VN30F2607,fail,0,0,gap_evidence\n",
        encoding="utf-8",
    )
    _write_json(root / "reports/vn/pilot/pilot_run.json", {
        "status": "PASS",
        "claim_level": "ENGINEERING_ONLY",
        "predictive_validation": False,
        "r2_decision": "NO_GO",
        "r3_allowed": False,
        "r4_allowed": False,
        "input_summary": {"fiinquant_probe_result": "blocked"},
        "outputs": {
            "ssi_history_probe_summary": "data/vn/pilot/ssi_history_probe_summary.csv",
            "ssi_history_probe_summary_sha256": sha256_file(summary),
        },
    })
    _write_json(root / "reports/vn/pilot/competition_integrity.json", {
        "status": integrity_status,
        "presentation_scope": "ENGINEERING_DEMO_ONLY",
        "evidence": [
            {"path": "reports/vn/phase0_data_feasibility.json"},
            {"path": "reports/vn/pilot/pilot_run.json"},
            {"path": "data/vn/pilot/ssi_history_probe_summary.csv"},
        ],
    })


def test_competition_brief_is_engineering_demo_only(tmp_path: Path) -> None:
    _write_fixture(tmp_path)

    report, markdown = build_vn_competition_brief(
        tmp_path, generated_at_utc="2026-07-09T00:00:00Z"
    )

    assert report["status"] == "PASS"
    assert report["presentation_scope"] == "ENGINEERING_DEMO_ONLY"
    assert report["claim_verdict"] == "NOT_VALIDATED_FOR_FORECASTING"
    assert report["r2_decision"] == "NO_GO"
    assert report["r3_allowed"] is False
    assert report["pilot_summary"]["engineering_parser_sample"] == 1
    assert "Presentation scope: **ENGINEERING_DEMO_ONLY**" in markdown
    assert "R2 decision: **NO_GO**" in markdown
    assert "Do not claim validated VN forecasting accuracy." in markdown


def test_competition_brief_refuses_failed_integrity_gate(tmp_path: Path) -> None:
    _write_fixture(tmp_path, integrity_status="FAIL")

    with pytest.raises(VNCompetitionBriefError, match="competition integrity must PASS"):
        build_vn_competition_brief(tmp_path)


def test_competition_brief_refuses_non_budget_pilot_r2_state(tmp_path: Path) -> None:
    _write_fixture(tmp_path)
    feasibility = tmp_path / "reports/vn/phase0_data_feasibility.json"
    payload = json.loads(feasibility.read_text(encoding="utf-8"))
    payload["decision"] = "GO"
    feasibility.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(VNCompetitionBriefError, match="expects R2 to remain NO_GO"):
        build_vn_competition_brief(tmp_path)

