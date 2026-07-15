"""Validate a licensed five-year VN historical-data route and sample bundle."""

from __future__ import annotations

from datetime import date
from hashlib import sha256
from pathlib import Path
from typing import Any, Mapping

import pandas as pd
import yaml


REQUIRED_FIELDS = {
    "futures_1m": {"timestamp", "contract", "open", "high", "low", "close", "volume"},
    "index_1m": {"timestamp", "symbol", "open", "high", "low", "close"},
    "contract_metadata": {"contract", "expiry_date"},
    "vn30_membership": {"symbol", "effective_from", "effective_to"},
}
CORE_PROFILES = {
    "FULL_VN_MICROSTRUCTURE_1M": (
        "futures_1m", "index_1m", "contract_metadata", "vn30_membership"
    ),
    "VENDOR_CONTINUOUS_1M": ("futures_1m", "index_1m"),
    "VN30_INDEX_1M": ("index_1m",),
}
PROFILE_LIMITATIONS = {
    "FULL_VN_MICROSTRUCTURE_1M": [],
    "VENDOR_CONTINUOUS_1M": [
        "vendor_continuous_roll_not_reconstructed",
        "point_in_time_breadth_disabled",
        "historical_orderbook_disabled",
    ],
    "VN30_INDEX_1M": [
        "futures_basis_disabled",
        "point_in_time_breadth_disabled",
        "microstructure_claims_disabled",
        "historical_orderbook_disabled",
    ],
}
REQUIRED_SAMPLE_LABELS = {"normal", "stress", "expiry"}
REQUIRED_RIGHTS = {
    "storage_allowed",
    "internal_research_allowed",
    "derived_output_allowed",
    "retention_allowed",
}


def load_route_manifest(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ValueError("history route manifest must be a mapping")
    return value


def _read_sample(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    raise ValueError("sample format must be CSV or Parquet")


def _validate_sample(entry: Mapping[str, Any], base_dir: Path, fields: set[str]) -> bool:
    relative = entry.get("path")
    expected_hash = entry.get("sha256")
    if not isinstance(relative, str) or not isinstance(expected_hash, str):
        return False
    path = (base_dir / relative).resolve()
    try:
        path.relative_to(base_dir.resolve())
    except ValueError:
        return False
    if not path.is_file() or sha256(path.read_bytes()).hexdigest() != expected_hash.lower():
        return False
    try:
        frame = _read_sample(path)
    except (OSError, ValueError, ImportError):
        return False
    return not frame.empty and fields.issubset(set(map(str, frame.columns)))


def validate_history_route(
    manifest: Mapping[str, Any],
    *,
    base_dir: str | Path,
    minimum_years: int = 5,
    minimum_sessions: int = 1000,
) -> dict[str, Any]:
    base = Path(base_dir)
    checks: dict[str, bool] = {}
    core_profile = str(manifest.get("core_profile", "FULL_VN_MICROSTRUCTURE_1M"))
    checks["known_core_profile"] = core_profile in CORE_PROFILES
    required_datasets = CORE_PROFILES.get(core_profile, ())
    try:
        start = date.fromisoformat(str(manifest["coverage_start"]))
        end = date.fromisoformat(str(manifest["coverage_end"]))
        coverage_years = (end - start).days / 365.2425
    except (KeyError, TypeError, ValueError):
        coverage_years = 0.0
    checks["coverage_years"] = coverage_years >= minimum_years
    checks["minimum_sessions"] = int(manifest.get("estimated_sessions", 0)) >= minimum_sessions
    checks["granularity_1m"] = str(manifest.get("granularity", "")).lower() == "1m"

    rights = manifest.get("rights", {})
    checks["rights"] = (
        isinstance(rights, dict)
        and all(rights.get(name) is True for name in REQUIRED_RIGHTS)
        and isinstance(rights.get("evidence_reference"), str)
        and bool(rights.get("evidence_reference", "").strip())
    )

    datasets = manifest.get("datasets", {})
    sample_labels: set[str] = set()
    total_primary_samples = 0
    primary_dataset = "index_1m" if core_profile == "VN30_INDEX_1M" else "futures_1m"
    for name in required_datasets:
        required_fields = REQUIRED_FIELDS[name]
        dataset = datasets.get(name, {}) if isinstance(datasets, dict) else {}
        declared = set(map(str, dataset.get("fields", []))) if isinstance(dataset, dict) else set()
        samples = dataset.get("samples", []) if isinstance(dataset, dict) else []
        checks[f"{name}_declared_schema"] = required_fields.issubset(declared)
        valid_samples = [
            entry for entry in samples
            if isinstance(entry, dict) and _validate_sample(entry, base, required_fields)
        ]
        checks[f"{name}_sample_parse"] = bool(valid_samples)
        if name == primary_dataset:
            total_primary_samples = len(valid_samples)
            sample_labels = {
                str(entry.get("label", "")).lower() for entry in valid_samples
            }

    if core_profile == "VENDOR_CONTINUOUS_1M":
        methodology = manifest.get("continuous_methodology", {})
        checks["continuous_methodology"] = (
            isinstance(methodology, dict)
            and methodology.get("vendor_managed") is True
            and methodology.get("causal_roll_confirmed") is True
            and isinstance(methodology.get("evidence_reference"), str)
            and bool(methodology.get("evidence_reference", "").strip())
        )
        for name in ("futures_1m", "index_1m"):
            dataset = datasets.get(name, {}) if isinstance(datasets, dict) else {}
            checks[f"{name}_timestamp_semantics"] = (
                isinstance(dataset, dict)
                and dataset.get("timestamp_semantics") in {"bar_start", "bar_end"}
            )
    sample_check = (
        "five_index_sample_days"
        if primary_dataset == "index_1m"
        else "five_futures_sample_days"
    )
    checks[sample_check] = total_primary_samples >= 5
    checks["sample_regime_mix"] = REQUIRED_SAMPLE_LABELS.issubset(sample_labels)
    route_ready = all(checks.values())
    return {
        "schema_version": "vn_history_route_validation_v1",
        "result": "pass" if route_ready else "fail",
        "route_ready": route_ready,
        "provider": str(manifest.get("provider", "unconfigured")),
        "dataset_id": str(manifest.get("dataset_id", "unconfigured")),
        "core_profile": core_profile,
        "claim_limitations": PROFILE_LIMITATIONS.get(core_profile, ["unknown_core_profile"]),
        "coverage_years": round(coverage_years, 3),
        "estimated_sessions": int(manifest.get("estimated_sessions", 0)),
        "checks": checks,
        "failed_checks": [name for name, passed in checks.items() if not passed],
        "sample_values_persisted": False,
    }
