from __future__ import annotations

from archive.vn.data.vn_budget_pilot import build_budget_pilot_run, summarize_ssi_history_probe


def _config() -> dict:
    return {
        "selected_data_rights": {
            "r2_decision_for_budget_tier": "NO_GO",
            "visible_budget_tier_constraints": {
                "historical_timeframe": "1D",
                "historical_max_depth": "1_year",
                "realtime_max_history": "1_month",
            },
        },
        "budget_pilot": {
            "enabled": True,
            "mode": "VN_BUDGET_PILOT",
            "claim_level": "ENGINEERING_ONLY",
            "r3_allowed": False,
            "r4_allowed": False,
            "allowed_outputs": [
                "reports/vn/budget_pilot_checkpoint.json",
                "data/vn/pilot/",
                "reports/vn/pilot/",
            ],
            "prohibited_outputs": [
                "reports/vn/phase2_quality_checkpoint.json",
                "reports/vn/phase3_feature_checkpoint.json",
            ],
            "limitations": ["no_validated_research_claim"],
        },
    }


def _feasibility() -> dict:
    return {"decision": "NO_GO", "r3_allowed": False}


def _checkpoint() -> dict:
    return {
        "status": "PASS",
        "claim_level": "ENGINEERING_ONLY",
        "predictive_validation": False,
        "r2_decision": "NO_GO",
        "r3_allowed": False,
        "r4_allowed": False,
    }


def _history_rows() -> list[dict]:
    return [
        {
            "probe_kind": "sample_day",
            "label": "normal",
            "date": "05/06/2019",
            "symbol": "VN30F1906",
            "result": "pass",
            "record_count": "243",
            "fields": "Close|High|Low|Open|Symbol|Time|TradingDate|Value|Volume",
        },
        {
            "probe_kind": "anchor",
            "label": "anchor_current",
            "date": "26/06/2026",
            "symbol": "VN30F2607",
            "result": "fail",
            "record_count": "0",
            "fields": "",
        },
    ]


def test_history_probe_summary_marks_parser_samples_without_claiming_research() -> None:
    summary = summarize_ssi_history_probe(_history_rows())
    assert summary[0]["usable_for"] == "engineering_parser_sample"
    assert summary[0]["fields_count"] == 9
    assert summary[1]["usable_for"] == "gap_evidence"


def test_budget_pilot_run_builds_scoped_engineering_manifest() -> None:
    manifest, summary = build_budget_pilot_run(
        config=_config(),
        feasibility=_feasibility(),
        budget_checkpoint=_checkpoint(),
        fiinquant_probe={"result": "blocked"},
        history_rows=_history_rows(),
        generated_at_utc="2026-07-09T00:00:00Z",
    )

    assert manifest["status"] == "PASS"
    assert manifest["claim_level"] == "ENGINEERING_ONLY"
    assert manifest["predictive_validation"] is False
    assert manifest["r3_allowed"] is False
    assert manifest["r4_allowed"] is False
    assert manifest["checks"]["outputs_scoped_to_pilot_lane"] is True
    assert manifest["checks"]["pilot_data_evidence_present"] is True
    assert manifest["input_summary"]["ssi_passed_sample_days"] == 1
    assert summary[0]["usable_for"] == "engineering_parser_sample"


def test_budget_pilot_run_fails_if_research_gate_is_unlocked() -> None:
    checkpoint = _checkpoint()
    checkpoint["r3_allowed"] = True
    manifest, _ = build_budget_pilot_run(
        config=_config(),
        feasibility=_feasibility(),
        budget_checkpoint=checkpoint,
        fiinquant_probe={"result": "blocked"},
        history_rows=_history_rows(),
    )

    assert manifest["status"] == "FAIL"
    assert manifest["checks"]["no_r3_or_r4_unlock"] is False
    assert manifest["r3_allowed"] is False


def test_budget_pilot_run_fails_for_non_pilot_output_paths() -> None:
    manifest, _ = build_budget_pilot_run(
        config=_config(),
        feasibility=_feasibility(),
        budget_checkpoint=_checkpoint(),
        fiinquant_probe={"result": "blocked"},
        history_rows=_history_rows(),
        run_report_output="reports/vn/phase2_quality_checkpoint.json",
    )

    assert manifest["status"] == "FAIL"
    assert manifest["checks"]["outputs_scoped_to_pilot_lane"] is False

