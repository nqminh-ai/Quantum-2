"""Build scoped VN budget-pilot artifacts without opening research gates."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Mapping, Sequence


PILOT_HISTORY_FIELDS = [
    "source",
    "probe_kind",
    "label",
    "date",
    "symbol",
    "result",
    "record_count",
    "fields_count",
    "usable_for",
]


class BudgetPilotError(RuntimeError):
    """Raised when the pilot package cannot be built from scoped evidence."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def read_json(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    try:
        value = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BudgetPilotError(f"JSON evidence is missing or invalid: {source}") from exc
    if not isinstance(value, dict):
        raise BudgetPilotError(f"JSON evidence must be an object: {source}")
    return value


def read_csv_rows(path: str | Path) -> list[dict[str, str]]:
    source = Path(path)
    try:
        with source.open("r", encoding="utf-8", newline="") as handle:
            return [dict(row) for row in csv.DictReader(handle)]
    except OSError as exc:
        raise BudgetPilotError(f"CSV evidence is missing or invalid: {source}") from exc


def file_sha256(path: str | Path) -> str:
    return sha256(Path(path).read_bytes()).hexdigest()


def _bool_false(value: Any) -> bool:
    return value is False


def _int(value: Any) -> int:
    try:
        return int(float(str(value)))
    except (TypeError, ValueError):
        return 0


def _normalize_path(value: str) -> str:
    return value.replace("\\", "/").lstrip("./")


def _path_is_allowed(relative_path: str, allowed_outputs: Sequence[str]) -> bool:
    path = _normalize_path(relative_path)
    for allowed in allowed_outputs:
        normalized = _normalize_path(str(allowed))
        if normalized.endswith("/") and path.startswith(normalized):
            return True
        if path == normalized:
            return True
    return False


def summarize_ssi_history_probe(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    summary: list[dict[str, Any]] = []
    for row in rows:
        result = str(row.get("result", "")).lower()
        probe_kind = str(row.get("probe_kind", ""))
        record_count = _int(row.get("record_count"))
        fields = [item for item in str(row.get("fields", "")).split("|") if item]
        if result == "pass" and probe_kind == "sample_day" and record_count > 0:
            usable_for = "engineering_parser_sample"
        elif result == "pass" and probe_kind == "anchor" and record_count > 0:
            usable_for = "engineering_anchor_evidence"
        else:
            usable_for = "gap_evidence"
        summary.append({
            "source": "ssi_fastconnect",
            "probe_kind": probe_kind,
            "label": str(row.get("label", "")),
            "date": str(row.get("date", "")),
            "symbol": str(row.get("symbol", "")),
            "result": result or "missing",
            "record_count": record_count,
            "fields_count": len(fields),
            "usable_for": usable_for,
        })
    return summary


def build_budget_pilot_run(
    *,
    config: Mapping[str, Any],
    feasibility: Mapping[str, Any],
    budget_checkpoint: Mapping[str, Any],
    fiinquant_probe: Mapping[str, Any],
    history_rows: Sequence[Mapping[str, Any]],
    data_summary_output: str = "data/vn/pilot/ssi_history_probe_summary.csv",
    run_report_output: str = "reports/vn/pilot/pilot_run.json",
    generated_at_utc: str | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    pilot = config.get("budget_pilot", {})
    if not isinstance(pilot, Mapping):
        pilot = {}
    selected_rights = config.get("selected_data_rights", {})
    if not isinstance(selected_rights, Mapping):
        selected_rights = {}
    allowed_outputs = [str(item) for item in pilot.get("allowed_outputs", [])]
    history_summary = summarize_ssi_history_probe(history_rows)

    pass_samples = [
        row for row in history_summary
        if row["usable_for"] == "engineering_parser_sample"
    ]
    pass_anchors = [
        row for row in history_summary
        if row["usable_for"] == "engineering_anchor_evidence"
    ]
    gap_rows = [row for row in history_summary if row["usable_for"] == "gap_evidence"]
    fiinquant_result = str(fiinquant_probe.get("result", "missing"))
    pilot_data_evidence = bool(pass_samples or fiinquant_result in {"pass", "partial"})

    checks = {
        "pilot_enabled": pilot.get("enabled") is True,
        "budget_checkpoint_passed": budget_checkpoint.get("status") == "PASS",
        "engineering_only_claim": (
            pilot.get("claim_level") == "ENGINEERING_ONLY"
            and budget_checkpoint.get("claim_level") == "ENGINEERING_ONLY"
            and budget_checkpoint.get("predictive_validation") is False
        ),
        "r2_stays_no_go": (
            feasibility.get("decision") == "NO_GO"
            and budget_checkpoint.get("r2_decision") == "NO_GO"
        ),
        "no_r3_or_r4_unlock": (
            _bool_false(feasibility.get("r3_allowed"))
            and _bool_false(budget_checkpoint.get("r3_allowed"))
            and _bool_false(budget_checkpoint.get("r4_allowed"))
            and _bool_false(pilot.get("r3_allowed"))
            and _bool_false(pilot.get("r4_allowed"))
        ),
        "budget_tier_not_r2_capable": (
            selected_rights.get("r2_decision_for_budget_tier") == "NO_GO"
        ),
        "pilot_data_evidence_present": pilot_data_evidence,
        "outputs_scoped_to_pilot_lane": (
            _path_is_allowed(data_summary_output, allowed_outputs)
            and _path_is_allowed(run_report_output, allowed_outputs)
        ),
    }
    status = "PASS" if all(checks.values()) else "FAIL"
    manifest = {
        "schema_version": "vn_budget_pilot_run_v1",
        "generated_at_utc": generated_at_utc or utc_now_iso(),
        "status": status,
        "mode": pilot.get("mode", "VN_BUDGET_PILOT"),
        "claim_level": pilot.get("claim_level", "ENGINEERING_ONLY"),
        "predictive_validation": False,
        "r2_decision": feasibility.get("decision", "missing"),
        "r3_allowed": False,
        "r4_allowed": False,
        "checks": checks,
        "input_summary": {
            "ssi_history_probe_rows": len(history_summary),
            "ssi_passed_sample_days": len(pass_samples),
            "ssi_passed_anchor_days": len(pass_anchors),
            "ssi_gap_rows": len(gap_rows),
            "fiinquant_probe_result": fiinquant_result,
            "fiinquant_budget_tier": {
                "historical_timeframe": selected_rights
                .get("visible_budget_tier_constraints", {})
                .get("historical_timeframe"),
                "historical_max_depth": selected_rights
                .get("visible_budget_tier_constraints", {})
                .get("historical_max_depth"),
                "realtime_max_history": selected_rights
                .get("visible_budget_tier_constraints", {})
                .get("realtime_max_history"),
            },
        },
        "outputs": {
            "ssi_history_probe_summary": data_summary_output,
            "run_report": run_report_output,
        },
        "allowed_next_steps": [
            "Build connector and parser UI against pilot-scoped summaries or recent account data.",
            "Store any account-pulled recent data only under data/vn/pilot.",
            "Keep dashboard labels at ENGINEERING_ONLY until R2 is GO.",
        ],
        "forbidden_outputs": list(pilot.get("prohibited_outputs", [])),
        "limitations": list(pilot.get("limitations", [])),
        "credentials": "<redacted>",
    }
    return manifest, history_summary


def atomic_json(path: str | Path, value: Mapping[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(destination)


def atomic_csv(path: str | Path, rows: Sequence[Mapping[str, Any]]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PILOT_HISTORY_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(destination)

