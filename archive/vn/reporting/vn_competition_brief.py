"""Build a competition-safe VN pilot brief from audited evidence."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Mapping

import yaml

from src.data.artifact_provenance import sha256_file


class VNCompetitionBriefError(RuntimeError):
    """Raised when the competition brief would overstate current evidence."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise VNCompetitionBriefError(f"missing or invalid JSON evidence: {path}") from exc
    if not isinstance(value, dict):
        raise VNCompetitionBriefError(f"JSON evidence must be an object: {path}")
    return value


def _read_yaml(path: Path) -> dict[str, Any]:
    try:
        value = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise VNCompetitionBriefError(f"missing YAML config: {path}") from exc
    return value if isinstance(value, dict) else {}


def _read_pilot_summary(path: Path) -> dict[str, int]:
    counts = {
        "rows": 0,
        "engineering_parser_sample": 0,
        "engineering_anchor_evidence": 0,
        "gap_evidence": 0,
    }
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                counts["rows"] += 1
                usable_for = str(row.get("usable_for", ""))
                if usable_for in counts:
                    counts[usable_for] += 1
    except OSError as exc:
        raise VNCompetitionBriefError(f"missing pilot summary CSV: {path}") from exc
    return counts


def _evidence_hashes(root: Path, evidence: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for item in evidence:
        relative = str(item.get("path", ""))
        path = root / relative
        items.append({
            "path": relative,
            "exists": path.is_file(),
            "sha256": sha256_file(path) if path.is_file() else None,
        })
    return items


def _markdown(report: Mapping[str, Any]) -> str:
    evidence_lines = "\n".join(
        f"| `{item['path']}` | `{item['sha256'] or 'missing'}` |"
        for item in report["evidence"]
    )
    blockers = "\n".join(f"- `{item}`" for item in report["blocking_gaps"])
    allowed = "\n".join(f"- {item}" for item in report["allowed_statements"])
    prohibited = "\n".join(f"- {item}" for item in report["prohibited_statements"])
    demo_flow = "\n".join(f"{index}. {item}" for index, item in enumerate(report["demo_flow"], 1))
    return f"""# VN Quantum Finance Competition Brief

Status: **{report['status']}**  
Presentation scope: **{report['presentation_scope']}**  
Claim verdict: **{report['claim_verdict']}**  
R2 decision: **{report['r2_decision']}**

## One-Sentence Position

{report['headline']}

## Allowed Statements

{allowed}

## Prohibited Statements

{prohibited}

## Evidence Snapshot

| Item | Value |
|---|---:|
| SSI probe rows summarized | {report['pilot_summary']['rows']} |
| Parser sample days | {report['pilot_summary']['engineering_parser_sample']} |
| Anchor evidence days | {report['pilot_summary']['engineering_anchor_evidence']} |
| Gap evidence rows | {report['pilot_summary']['gap_evidence']} |
| FiinQuant probe result | `{report['fiinquant_probe_result']}` |
| Budget historical timeframe | `{report['budget_tier']['historical_timeframe']}` |
| Budget historical depth | `{report['budget_tier']['historical_max_depth']}` |
| Budget realtime history | `{report['budget_tier']['realtime_max_history']}` |

## Blocking Gaps

{blockers}

## Evidence Hashes

| Artifact | SHA-256 |
|---|---|
{evidence_lines}

## Demo Flow

{demo_flow}

## Upgrade To Validated Research

{report['upgrade_requirement']}
"""


def build_vn_competition_brief(
    root: str | Path,
    *,
    generated_at_utc: str | None = None,
) -> tuple[dict[str, Any], str]:
    root_path = Path(root)
    config = _read_yaml(root_path / "config/vn_market.yaml")
    outputs = config.get("outputs", {})
    if not isinstance(outputs, Mapping):
        outputs = {}

    integrity = _read_json(root_path / str(outputs.get(
        "competition_integrity", "reports/vn/pilot/competition_integrity.json"
    )))
    if integrity.get("status") != "PASS":
        raise VNCompetitionBriefError("competition integrity must PASS before building the brief")

    feasibility = _read_json(root_path / str(outputs.get(
        "feasibility", "reports/vn/phase0_data_feasibility.json"
    )))
    pilot_run = _read_json(root_path / str(outputs.get(
        "budget_pilot_run", "reports/vn/pilot/pilot_run.json"
    )))
    summary_relative = str(
        pilot_run.get("outputs", {}).get(
            "ssi_history_probe_summary",
            "data/vn/pilot/ssi_history_probe_summary.csv",
        )
    )
    pilot_summary = _read_pilot_summary(root_path / summary_relative)
    selected = config.get("selected_data_rights", {})
    if not isinstance(selected, Mapping):
        selected = {}
    budget = selected.get("visible_budget_tier_constraints", {})
    if not isinstance(budget, Mapping):
        budget = {}

    report = {
        "schema_version": "vn_competition_brief_v1",
        "generated_at_utc": generated_at_utc or _utc_now_iso(),
        "status": "PASS",
        "presentation_scope": "ENGINEERING_DEMO_ONLY",
        "claim_verdict": "NOT_VALIDATED_FOR_FORECASTING",
        "headline": (
            "This VN lane demonstrates connector, parser, evidence and governance "
            "readiness for a Quantum Finance project, while explicitly not claiming "
            "validated forecasting accuracy."
        ),
        "r2_decision": feasibility.get("decision", "missing"),
        "r3_allowed": False,
        "r4_allowed": False,
        "allowed_statements": [
            "The VN budget pilot has a passing engineering-only integrity audit.",
            "SSI partial samples can support parser and connector demonstration.",
            "The affordable FiinQuant tier is useful for recent/demo data and daily context.",
            "Current VN artifacts are evidence-governed and checksum-addressed.",
            "The quantum/QRW research claim remains separate from this VN data-readiness demo.",
        ],
        "prohibited_statements": [
            "Do not claim validated VN forecasting accuracy.",
            "Do not claim a VN crisis backtest or final test result.",
            "Do not claim R2, R3 or R4 is open.",
            "Do not claim production readiness.",
            "Do not infer liquidity stress from OHLCV-only pilot data.",
        ],
        "pilot_summary": pilot_summary,
        "fiinquant_probe_result": pilot_run.get("input_summary", {}).get(
            "fiinquant_probe_result", "missing"
        ),
        "budget_tier": {
            "historical_timeframe": budget.get("historical_timeframe"),
            "historical_max_depth": budget.get("historical_max_depth"),
            "realtime_max_history": budget.get("realtime_max_history"),
        },
        "blocking_gaps": list(feasibility.get("blocking_gaps", [])),
        "evidence": _evidence_hashes(root_path, list(integrity.get("evidence", []))),
        "demo_flow": [
            "Show the competition integrity PASS report and presentation scope.",
            "Show the pilot evidence summary and explain which rows are samples versus gaps.",
            "Explain why R2 remains NO_GO under the current data tier.",
            "Show the QRW/quantum methodology as an engineering research direction, not a VN validated forecast.",
            "Close with the exact data upgrade needed for validated research.",
        ],
        "upgrade_requirement": (
            "Acquire a licensed 1-minute VN30F1M/VN30 route with at least five years "
            "or 1,000 sessions, written storage/research/derived-output rights, "
            "timestamp semantics and causal roll methodology; then rerun R2->R4."
        ),
        "source_integrity_report": str(outputs.get(
            "competition_integrity", "reports/vn/pilot/competition_integrity.json"
        )),
        "credentials": "<redacted>",
    }
    if report["r2_decision"] != "NO_GO":
        raise VNCompetitionBriefError("budget-pilot brief expects R2 to remain NO_GO")
    return report, _markdown(report)

