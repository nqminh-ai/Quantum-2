"""Competition-facing integrity checks for the VN budget-pilot lane."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from src.data.artifact_provenance import sha256_file
from archive.vn.data.vn_budget_pilot import PILOT_HISTORY_FIELDS


SENSITIVE_TEXT_MARKERS = (
    "consumersecret",
    "access_token",
    "accesstoken",
    "authorization:",
    "bearer ",
    "api_secret",
    "api-secret",
    "password=",
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError:
        return {}
    return value if isinstance(value, dict) else {}


def _as_bool_false(value: Any) -> bool:
    return value is False


def _dir_has_files(path: Path) -> bool:
    return path.exists() and any(item.is_file() for item in path.rglob("*"))


def _artifact_exists(root: Path, relative: str) -> bool:
    path = root / relative
    if relative.endswith("/"):
        return _dir_has_files(path)
    return path.exists()


def _forbidden_outputs_absent(root: Path, paths: Sequence[str]) -> bool:
    return not any(_artifact_exists(root, str(path)) for path in paths)


def _csv_header(path: Path) -> list[str]:
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            return next(reader, [])
    except OSError:
        return []


def _text_has_sensitive_marker(path: Path) -> bool:
    try:
        text = path.read_text(encoding="utf-8", errors="ignore").lower()
    except OSError:
        return False
    return any(marker in text for marker in SENSITIVE_TEXT_MARKERS)


def _listed_paths_have_no_sensitive_text(root: Path, paths: Sequence[str]) -> bool:
    existing_files = [
        root / relative
        for relative in paths
        if (root / relative).is_file()
    ]
    return not any(_text_has_sensitive_marker(path) for path in existing_files)


def _output_paths_from_pilot_run(pilot_run: Mapping[str, Any]) -> list[str]:
    outputs = pilot_run.get("outputs", {})
    if not isinstance(outputs, Mapping):
        return []
    return [
        str(value)
        for key, value in outputs.items()
        if key != "ssi_history_probe_summary_sha256" and isinstance(value, str)
    ]


def _evidence_item(root: Path, relative: str) -> dict[str, Any]:
    path = root / relative
    return {
        "path": relative,
        "exists": path.is_file(),
        "sha256": sha256_file(path) if path.is_file() else None,
    }


def build_vn_competition_integrity_report(
    root: str | Path,
    *,
    generated_at_utc: str | None = None,
) -> dict[str, Any]:
    root_path = Path(root)
    config = _read_yaml(root_path / "config/vn_market.yaml")
    outputs = config.get("outputs", {})
    if not isinstance(outputs, Mapping):
        outputs = {}
    selected_rights = config.get("selected_data_rights", {})
    if not isinstance(selected_rights, Mapping):
        selected_rights = {}
    budget_tier = selected_rights.get("visible_budget_tier_constraints", {})
    if not isinstance(budget_tier, Mapping):
        budget_tier = {}

    feasibility = _read_json(root_path / str(outputs.get(
        "feasibility", "reports/vn/phase0_data_feasibility.json"
    )))
    checkpoint = _read_json(root_path / str(outputs.get(
        "budget_pilot", "reports/vn/budget_pilot_checkpoint.json"
    )))
    pilot_run = _read_json(root_path / str(outputs.get(
        "budget_pilot_run", "reports/vn/pilot/pilot_run.json"
    )))
    r3_readiness = _read_json(root_path / "reports/vn/r3_readiness.json")
    r4_readiness = _read_json(root_path / "reports/vn/r4_readiness.json")

    pilot_outputs = _output_paths_from_pilot_run(pilot_run)
    summary_relative = str(pilot_run.get("outputs", {}).get(
        "ssi_history_probe_summary", "data/vn/pilot/ssi_history_probe_summary.csv"
    )) if isinstance(pilot_run.get("outputs"), Mapping) else "data/vn/pilot/ssi_history_probe_summary.csv"
    summary_path = root_path / summary_relative
    expected_summary_sha = (
        pilot_run.get("outputs", {}).get("ssi_history_probe_summary_sha256")
        if isinstance(pilot_run.get("outputs"), Mapping)
        else None
    )
    observed_summary_sha = sha256_file(summary_path) if summary_path.is_file() else None
    forbidden_outputs = list(
        checkpoint.get("prohibited_outputs")
        or pilot_run.get("forbidden_outputs")
        or []
    )

    checks = {
        "pilot_checkpoint_passed": checkpoint.get("status") == "PASS",
        "pilot_run_passed": pilot_run.get("status") == "PASS",
        "claim_level_engineering_only": (
            checkpoint.get("claim_level") == "ENGINEERING_ONLY"
            and pilot_run.get("claim_level") == "ENGINEERING_ONLY"
        ),
        "predictive_validation_false": (
            checkpoint.get("predictive_validation") is False
            and pilot_run.get("predictive_validation") is False
        ),
        "r2_remains_closed": (
            feasibility.get("decision") == "NO_GO"
            and checkpoint.get("r2_decision") == "NO_GO"
            and pilot_run.get("r2_decision") == "NO_GO"
        ),
        "r3_r4_not_unlocked": (
            _as_bool_false(feasibility.get("r3_allowed"))
            and _as_bool_false(checkpoint.get("r3_allowed"))
            and _as_bool_false(checkpoint.get("r4_allowed"))
            and _as_bool_false(pilot_run.get("r3_allowed"))
            and _as_bool_false(pilot_run.get("r4_allowed"))
            and _as_bool_false(r3_readiness.get("actual_import_allowed"))
            and _as_bool_false(r4_readiness.get("actual_event_mining_allowed"))
        ),
        "budget_tier_limits_explicit": (
            selected_rights.get("r2_decision_for_budget_tier") == "NO_GO"
            and budget_tier.get("historical_timeframe") == "1D"
            and budget_tier.get("historical_max_depth") == "1_year"
            and budget_tier.get("realtime_max_history") == "1_month"
        ),
        "pilot_csv_schema_is_summary_only": _csv_header(summary_path) == PILOT_HISTORY_FIELDS,
        "pilot_csv_sha256_matches_manifest": (
            isinstance(expected_summary_sha, str)
            and expected_summary_sha == observed_summary_sha
        ),
        "forbidden_research_outputs_absent": _forbidden_outputs_absent(
            root_path, [str(path) for path in forbidden_outputs]
        ),
        "pilot_outputs_have_no_sensitive_text": _listed_paths_have_no_sensitive_text(
            root_path, pilot_outputs
        ),
    }
    technical_integrity_passed = all(checks.values())
    evidence_paths = [
        str(outputs.get("feasibility", "reports/vn/phase0_data_feasibility.json")),
        str(outputs.get("budget_pilot", "reports/vn/budget_pilot_checkpoint.json")),
        str(outputs.get("budget_pilot_run", "reports/vn/pilot/pilot_run.json")),
        summary_relative,
        "reports/vn/r3_readiness.json",
        "reports/vn/r4_readiness.json",
    ]
    return {
        "schema_version": "vn_competition_integrity_v1",
        "generated_at_utc": generated_at_utc or _utc_now_iso(),
        "status": "PASS" if technical_integrity_passed else "FAIL",
        "presentation_scope": (
            "ENGINEERING_DEMO_ONLY"
            if technical_integrity_passed
            else "DO_NOT_PRESENT_UNTIL_FIXED"
        ),
        "competition_claim": (
            "Connector, parser and governance demo only; no validated forecasting "
            "accuracy, no VN crisis backtest claim and no production claim."
        ),
        "r2_decision": feasibility.get("decision", "missing"),
        "r3_allowed": False,
        "r4_allowed": False,
        "checks": checks,
        "evidence": [_evidence_item(root_path, path) for path in evidence_paths],
        "blocking_gaps": feasibility.get("blocking_gaps", []),
        "forbidden_outputs": forbidden_outputs,
        "next_actions": [
            "Label every VN demo screen and report as ENGINEERING_DEMO_ONLY.",
            "Do not show performance metrics as predictive accuracy until R2/R3/R4 and final-test gates pass.",
            "Upgrade to a licensed 1-minute historical route before claiming validated research.",
        ],
        "credentials": "<redacted>",
    }

