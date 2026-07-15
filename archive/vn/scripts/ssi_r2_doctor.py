"""Produce a redacted action plan for closing the SSI R2 feasibility gate."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from archive.vn.data.ssi_credentials import (  # noqa: E402
    SSICredentialError,
    load_ssi_credentials,
    load_ssi_v3_credentials,
)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def build_status(root: Path = ROOT) -> dict[str, Any]:
    config = yaml.safe_load((root / "config/vn_market.yaml").read_text(encoding="utf-8"))
    entitlements = _read_json(root / config["outputs"]["entitlements"])
    feasibility = _read_json(root / config["outputs"]["feasibility"])

    try:
        legacy = load_ssi_credentials().safe_summary()
    except SSICredentialError:
        legacy = {"configured": False, "profile": "legacy_v2"}
    try:
        current = load_ssi_v3_credentials().safe_summary()
    except SSICredentialError:
        current = {"configured": False, "profile": "current_v3"}

    auth_evidence = entitlements.get("authentication_evidence", {})
    actions: list[dict[str, str]] = []
    if auth_evidence.get("failure_class") == "infrastructure_unreachable":
        actions.append({
            "code": "OPEN_OUTBOUND_HTTPS",
            "action": "Allow TCP 443 to fc-data.ssi.com.vn and api.ssi.com.vn, then rerun the probe.",
            "owner": "local_network",
        })
    legacy_auth_verified = auth_evidence.get("credential_validity") == "verified"
    if not current.get("configured") and not legacy_auth_verified:
        actions.append({
            "code": "PROVISION_SSI_V3",
            "action": "Register/approve FastConnect v3 and run configure_ssi.py configure-v3.",
            "owner": "ssi_account",
        })
    if importlib.util.find_spec("ssi_sdk") is None and not legacy_auth_verified:
        actions.append({
            "code": "INSTALL_SSI_V3_SDK",
            "action": "Install locked requirements after outbound package access is available.",
            "owner": "local_environment",
        })
    checks = feasibility.get("checks", {})
    if not checks.get("historical_route_5y_1000_sessions"):
        budget_tier = config.get("selected_data_rights", {})
        budget_no_go = budget_tier.get("r2_decision_for_budget_tier") == "NO_GO"
        actions.append({
            "code": "ACTIVATE_FIINQUANT_OR_LICENSED_ARCHIVE",
            "action": (
                "Use a higher-tier FiinQuant/licensed-archive route for 2018-current; "
                "the affordable FiinQuant tier is pilot-only."
                if budget_no_go
                else "Use the prepared FiinQuant/licensed-archive route for 2018-current; "
                "SSI v3 intraday is documented as one year only."
            ),
            "owner": "data_procurement",
        })
        if config.get("budget_pilot", {}).get("enabled") is True:
            actions.append({
                "code": "RUN_VN_BUDGET_PILOT",
                "action": (
                    "Run scripts/vn_budget_pilot_checkpoint.py for an ENGINEERING_ONLY "
                    "VN pilot while R2 remains closed."
                ),
                "owner": "project",
            })
    if not checks.get("license_and_retention_confirmed"):
        actions.append({
            "code": "CONFIRM_DATA_RIGHTS",
            "action": "Attach provider evidence for storage, retention, internal research and derived outputs.",
            "owner": "data_provider_account",
        })
    capabilities = feasibility.get("capabilities", {})
    if not capabilities.get("live_x_mi_audit_passed"):
        actions.append({
            "code": "CAPTURE_LIVE_SESSION",
            "action": "Before R8 live shadow, run one scheduled X+MI session and archive the redacted audit.",
            "owner": "project",
        })

    return {
        "schema_version": "ssi_r2_remediation_v1",
        "decision": feasibility.get("decision", "NO_GO"),
        "r3_allowed": bool(feasibility.get("r3_allowed")),
        "credential_profiles": {"legacy_v2": legacy, "current_v3": current},
        "authentication_evidence": auth_evidence,
        "blocking_gaps": feasibility.get("blocking_gaps", []),
        "source_constraints": feasibility.get("source_constraints", {}),
        "actions": actions,
        "credentials": "<redacted>",
    }


def main() -> int:
    status = build_status()
    config = yaml.safe_load((ROOT / "config/vn_market.yaml").read_text(encoding="utf-8"))
    output = ROOT / config["outputs"]["remediation"]
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(json.dumps({
        "decision": status["decision"],
        "r3_allowed": status["r3_allowed"],
        "action_codes": [item["code"] for item in status["actions"]],
        "credentials": "<redacted>",
    }, ensure_ascii=False))
    return 0 if status["r3_allowed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
