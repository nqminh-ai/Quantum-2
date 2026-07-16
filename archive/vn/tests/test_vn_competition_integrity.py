from __future__ import annotations

import json
from pathlib import Path

import yaml

from src.data.artifact_provenance import sha256_file
from archive.vn.data.vn_budget_pilot import PILOT_HISTORY_FIELDS
from archive.vn.governance.vn_competition_integrity import build_vn_competition_integrity_report


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def _write_fixture(root: Path) -> None:
    config = {
        "outputs": {
            "feasibility": "reports/vn/phase0_data_feasibility.json",
            "budget_pilot": "reports/vn/budget_pilot_checkpoint.json",
            "budget_pilot_run": "reports/vn/pilot/pilot_run.json",
            "competition_integrity": "reports/vn/pilot/competition_integrity.json",
        },
        "selected_data_rights": {
            "r2_decision_for_budget_tier": "NO_GO",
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
        "blocking_gaps": ["historical_route_5y_1000_sessions"],
    })
    _write_json(root / "reports/vn/budget_pilot_checkpoint.json", {
        "status": "PASS",
        "claim_level": "ENGINEERING_ONLY",
        "predictive_validation": False,
        "r2_decision": "NO_GO",
        "r3_allowed": False,
        "r4_allowed": False,
        "prohibited_outputs": [
            "reports/vn/phase2_quality_checkpoint.json",
            "reports/vn/phase3_feature_checkpoint.json",
            "data/vn/events/event_catalog.json",
        ],
    })

    summary_path = root / "data/vn/pilot/ssi_history_probe_summary.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        ",".join(PILOT_HISTORY_FIELDS)
        + "\nssi_fastconnect,sample_day,normal,05/06/2019,VN30F1906,pass,243,9,engineering_parser_sample\n",
        encoding="utf-8",
    )
    _write_json(root / "reports/vn/pilot/pilot_run.json", {
        "status": "PASS",
        "claim_level": "ENGINEERING_ONLY",
        "predictive_validation": False,
        "r2_decision": "NO_GO",
        "r3_allowed": False,
        "r4_allowed": False,
        "outputs": {
            "ssi_history_probe_summary": "data/vn/pilot/ssi_history_probe_summary.csv",
            "run_report": "reports/vn/pilot/pilot_run.json",
            "ssi_history_probe_summary_sha256": sha256_file(summary_path),
        },
        "forbidden_outputs": [
            "reports/vn/phase2_quality_checkpoint.json",
            "reports/vn/phase3_feature_checkpoint.json",
            "data/vn/events/event_catalog.json",
        ],
    })
    _write_json(root / "reports/vn/r3_readiness.json", {
        "actual_import_allowed": False,
    })
    _write_json(root / "reports/vn/r4_readiness.json", {
        "actual_event_mining_allowed": False,
    })


def test_competition_integrity_passes_for_engineering_only_pilot(tmp_path: Path) -> None:
    _write_fixture(tmp_path)
    report = build_vn_competition_integrity_report(
        tmp_path, generated_at_utc="2026-07-09T00:00:00Z"
    )

    assert report["status"] == "PASS"
    assert report["presentation_scope"] == "ENGINEERING_DEMO_ONLY"
    assert report["r2_decision"] == "NO_GO"
    assert all(report["checks"].values())
    assert any(
        item["path"] == "data/vn/pilot/ssi_history_probe_summary.csv"
        and item["sha256"]
        for item in report["evidence"]
    )


def test_competition_integrity_fails_on_validated_claim(tmp_path: Path) -> None:
    _write_fixture(tmp_path)
    checkpoint_path = tmp_path / "reports/vn/budget_pilot_checkpoint.json"
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    checkpoint["claim_level"] = "VALIDATED_RESEARCH"
    checkpoint_path.write_text(json.dumps(checkpoint), encoding="utf-8")

    report = build_vn_competition_integrity_report(tmp_path)

    assert report["status"] == "FAIL"
    assert report["checks"]["claim_level_engineering_only"] is False


def test_competition_integrity_fails_if_forbidden_output_exists(tmp_path: Path) -> None:
    _write_fixture(tmp_path)
    _write_json(tmp_path / "reports/vn/phase2_quality_checkpoint.json", {"status": "PASS"})

    report = build_vn_competition_integrity_report(tmp_path)

    assert report["status"] == "FAIL"
    assert report["checks"]["forbidden_research_outputs_absent"] is False


def test_competition_integrity_fails_on_summary_checksum_drift(tmp_path: Path) -> None:
    _write_fixture(tmp_path)
    summary_path = tmp_path / "data/vn/pilot/ssi_history_probe_summary.csv"
    summary_path.write_text(summary_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    report = build_vn_competition_integrity_report(tmp_path)

    assert report["status"] == "FAIL"
    assert report["checks"]["pilot_csv_sha256_matches_manifest"] is False

