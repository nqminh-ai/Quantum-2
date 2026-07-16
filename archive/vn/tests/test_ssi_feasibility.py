from __future__ import annotations

import json

import requests

from archive.vn.data.ssi_feasibility import (
    classify_auth_evidence,
    evaluate_feasibility,
    extract_records,
    network_error_summary,
    safe_response_summary,
)


def _response(body: dict, status: int = 200) -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response._content = json.dumps(body).encode("utf-8")
    return response


def _config(*, license_confirmed: bool = False, live_status: str = "not_run") -> dict:
    return {
        "historical_routes": {
            "current_v3": {"documented_limit_years": 1, "can_satisfy_core": False},
            "legacy_v2": {"status": "unverified_pending_network_probe"},
            "hnx_licensed_archive": {"status": "candidate_requires_contract_and_sample"},
        },
        "feasibility": {
            "required_endpoint_checks": ["intraday"],
            "required_anchor_labels": [
                "anchor_2018", "anchor_2020", "anchor_2022", "anchor_current"
            ],
            "minimum_historical_years": 5,
            "minimum_sessions": 1000,
            "live_shadow_required_for_r3": False,
        },
        "license_and_retention": {"confirmed": license_confirmed},
        "streaming": {"live_capture_status": live_status},
    }


def _history(samples_pass: bool = True) -> list[dict]:
    rows = [
        {"probe_kind": "anchor", "label": label, "result": "pass", "record_count": 100}
        for label in ("anchor_2018", "anchor_2020", "anchor_2022", "anchor_current")
    ]
    rows.append({
        "probe_kind": "sample_day", "label": "normal",
        "result": "pass" if samples_pass else "fail",
        "record_count": 100 if samples_pass else 0,
    })
    return rows


def test_extract_records_supports_nested_ssi_shape() -> None:
    body = {"status": 200, "data": {"totalRecord": 2, "data": [{"Symbol": "A"}, {"Symbol": "B"}]}}
    assert [row["Symbol"] for row in extract_records(body)] == ["A", "B"]


def test_safe_summary_never_contains_token_or_body() -> None:
    response = _response({
        "status": 200,
        "data": {"accessToken": "secret-token", "data": [{"Symbol": "VN30F2607"}]},
    })
    summary, _, _ = safe_response_summary(response, latency_ms=12)
    serialized = json.dumps(summary)
    assert "secret-token" not in serialized
    assert "accessToken" not in serialized
    assert summary["body_type"] == "dict"


def test_network_error_summary_omits_exception_message() -> None:
    summary = network_error_summary(requests.Timeout("secret URL and token"))
    assert "secret" not in json.dumps(summary)
    assert summary["error_class"] == "Timeout"


def test_network_failure_does_not_claim_key_is_invalid() -> None:
    evidence = classify_auth_evidence({"result": "network_error"})
    assert evidence == {
        "failure_class": "infrastructure_unreachable",
        "credential_validity": "untested",
    }


def test_http_unauthorized_is_distinct_from_network_failure() -> None:
    evidence = classify_auth_evidence({"result": "fail", "http_status": 401})
    assert evidence["failure_class"] == "credential_or_entitlement_rejected"


def test_sdk_connection_error_is_not_mislabeled_as_bad_credentials() -> None:
    evidence = classify_auth_evidence({"result": "fail", "error_class": "ConnectError"})
    assert evidence["credential_validity"] == "untested"


def test_missing_history_is_no_go_even_when_auth_passes() -> None:
    result = evaluate_feasibility(
        _config(), {"result": "pass"},
        {"intraday": {"result": "pass", "record_count": 1}}, []
    )
    assert result["decision"] == "NO_GO"
    assert result["r3_allowed"] is False
    assert result["source_constraints"]["current_v3_alone_satisfies_core"] is False


def test_validated_archive_can_close_history_and_sample_checks() -> None:
    result = evaluate_feasibility(
        _config(),
        {"result": "pass"},
        {"intraday": {"result": "pass", "record_count": 1}},
        [],
        route_evidence={"route_ready": True},
    )
    assert result["checks"]["historical_route_5y_1000_sessions"] is True
    assert result["checks"]["five_day_sample_parse"] is True
    assert result["decision"] == "GO"
    assert result["r3_allowed"] is True
    assert result["selected_core_route"] == "licensed_archive"


def test_history_with_unclosed_operational_gaps_is_conditional_go() -> None:
    result = evaluate_feasibility(
        _config(), {"result": "pass"},
        {"intraday": {"result": "pass", "record_count": 1}}, _history()
    )
    assert result["decision"] == "CONDITIONAL_GO"
    assert set(result["blocking_gaps"]) == {"license_and_retention_confirmed"}


def test_only_all_pass_can_open_r3() -> None:
    result = evaluate_feasibility(
        _config(license_confirmed=True, live_status="pass"),
        {"result": "pass"},
        {"intraday": {"result": "pass", "record_count": 1}},
        _history(),
    )
    assert result["decision"] == "GO"
    assert result["r3_allowed"] is True


def test_licensed_archive_is_source_neutral_and_does_not_require_ssi_live() -> None:
    result = evaluate_feasibility(
        _config(),
        {"result": "network_error"},
        {},
        [],
        route_evidence={"route_ready": True},
    )
    assert result["decision"] == "GO"
    assert result["checks"]["source_access"] is True
    assert result["capabilities"]["ssi_auth_verified"] is False
    assert result["capabilities"]["live_x_mi_audit_passed"] is False
