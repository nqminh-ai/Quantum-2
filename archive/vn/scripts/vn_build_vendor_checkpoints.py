"""Build real VN2/VN3 checkpoints from a promoted vendor-continuous route."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from archive.vn.data.vn_history_route import load_route_manifest, validate_history_route  # noqa: E402
from archive.vn.data.vn_importer import R2GateClosedError, require_r2_go  # noqa: E402
from archive.vn.data.vn_vendor_pipeline import (  # noqa: E402
    build_vendor_continuous_features,
    feature_prefix_invariant,
    file_sha256,
    historical_core_isolated,
    read_table,
    validate_vendor_index,
)


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--futures", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        require_r2_go(ROOT / "reports/vn/phase0_data_feasibility.json")
    except R2GateClosedError as exc:
        print(json.dumps({"status": "blocked", "reason": str(exc)}))
        return 2

    manifest_path = args.manifest.resolve()
    manifest = load_route_manifest(manifest_path)
    route = validate_history_route(manifest, base_dir=manifest_path.parent)
    if not route["route_ready"] or route["core_profile"] != "VENDOR_CONTINUOUS_1M":
        print(json.dumps({"status": "blocked", "reason": "vendor route is not ready"}))
        return 2
    timestamp_semantics = manifest["datasets"]["futures_1m"]["timestamp_semantics"]
    futures = read_table(args.futures)
    index = validate_vendor_index(read_table(args.index))
    first, coverage = build_vendor_continuous_features(
        futures, timestamp_semantics=timestamp_semantics
    )
    second, _ = build_vendor_continuous_features(
        futures, timestamp_semantics=timestamp_semantics
    )
    deterministic = first.equals(second)
    eligible_dates = set(first["trading_date"])
    index_dates = set(index["timestamp"].dt.date)
    index_overlap = len(eligible_dates.intersection(index_dates)) / max(len(eligible_dates), 1)

    vn2_checks = {
        "session_coverage_ge_98pct": coverage["eligible_minimum_coverage"] >= 0.98,
        "minimum_1000_sessions": coverage["eligible_sessions"] >= 1000,
        "deterministic_rebuild": deterministic,
        "continuous_methodology_verified": route["checks"].get("continuous_methodology") is True,
        "no_cross_session_fill": coverage["imputed_rows"] == 0,
        "index_session_overlap_ge_98pct": index_overlap >= 0.98,
    }
    vn2_pass = all(vn2_checks.values())
    vn2 = {
        "schema_version": "vn_phase2_quality_checkpoint_v1",
        "status": "PASS" if vn2_pass else "FAIL",
        "core_profile": route["core_profile"],
        "input_sha256": {
            "futures": file_sha256(args.futures),
            "index": file_sha256(args.index),
        },
        "coverage": coverage,
        "index_session_overlap": index_overlap,
        "checks": vn2_checks,
    }
    _atomic_json(ROOT / "reports/vn/phase2_quality_checkpoint.json", vn2)

    availability = (
        pd.to_datetime(first["feature_available_at"]) >= pd.to_datetime(first["timestamp"])
    ).all()
    vn3_checks = {
        "feature_availability": bool(availability),
        "feature_prefix_invariance": feature_prefix_invariant(
            futures, timestamp_semantics=timestamp_semantics
        ),
        "historical_core_isolated": historical_core_isolated(first),
        "feature_rebuild_deterministic": deterministic,
    }
    vn3_pass = vn2_pass and all(vn3_checks.values())
    output = ROOT / "data/vn/features/vn_minute_features.parquet"
    if vn3_pass:
        output.parent.mkdir(parents=True, exist_ok=True)
        first.to_parquet(output, index=False)
    vn3 = {
        "schema_version": "vn_phase3_feature_checkpoint_v1",
        "status": "PASS" if vn3_pass else "FAIL",
        "core_profile": route["core_profile"],
        "feature_rows": len(first),
        "feature_output": str(output.relative_to(ROOT)).replace("\\", "/") if vn3_pass else None,
        "r4_allowed": vn3_pass,
        "checks": vn3_checks,
    }
    _atomic_json(ROOT / "reports/vn/phase3_feature_checkpoint.json", vn3)
    print(json.dumps({
        "vn2_status": vn2["status"],
        "vn3_status": vn3["status"],
        "r4_allowed": vn3["r4_allowed"],
    }))
    return 0 if vn3_pass else 2


if __name__ == "__main__":
    raise SystemExit(main())
