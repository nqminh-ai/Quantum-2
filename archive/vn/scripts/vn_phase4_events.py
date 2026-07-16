"""Mine and freeze real VN crisis events after all upstream gates pass."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from archive.vn.data.vn_importer import R2GateClosedError  # noqa: E402
from archive.vn.data.vn_quality_gate import (  # noqa: E402
    R3QualityGateClosedError,
    require_r3_quality_pass,
)
from archive.vn.models.vn_event_miner import fit_event_policy, mine_vn_events  # noqa: E402
from archive.vn.models.vn_event_split import (  # noqa: E402
    assert_isolated_lookback_windows,
    build_split_manifest,
    canonical_frame_json,
    chronological_event_split,
    select_matched_controls,
    write_frozen_manifest,
    write_frozen_payload,
)


def _cutoff_for(series: pd.Series, value: str) -> pd.Timestamp:
    cutoff = pd.Timestamp(value)
    timezone = pd.to_datetime(series).dt.tz
    if timezone is not None and cutoff.tzinfo is None:
        cutoff = cutoff.tz_localize(timezone)
    return cutoff


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--features", type=Path,
        default=ROOT / "data/vn/features/vn_minute_features.parquet",
    )
    parser.add_argument("--train-end", required=True, help="Frozen train cutoff timestamp")
    parser.add_argument(
        "--validation-end", required=True, help="Frozen validation cutoff timestamp"
    )
    parser.add_argument("--lookback-minutes", type=int, default=180)
    parser.add_argument("--embargo-minutes", type=int, default=240)
    parser.add_argument("--controls-per-event", type=int, default=1)
    parser.add_argument(
        "--vn2-quality", type=Path,
        default=ROOT / "reports/vn/phase2_quality_checkpoint.json",
    )
    parser.add_argument(
        "--vn3-features", type=Path,
        default=ROOT / "reports/vn/phase3_feature_checkpoint.json",
    )
    args = parser.parse_args(argv)

    try:
        require_r3_quality_pass(
            ROOT / "reports/vn/phase0_data_feasibility.json",
            args.vn2_quality,
            args.vn3_features,
        )
    except (R2GateClosedError, R3QualityGateClosedError) as exc:
        print(json.dumps({"status": "blocked", "reason": str(exc)}))
        return 2

    frame = pd.read_parquet(args.features).sort_values("timestamp").reset_index(drop=True)
    missing_context = {"market_era", "liquidity_regime"}.difference(frame.columns)
    if missing_context:
        raise ValueError(f"R4 feature input missing matching context: {sorted(missing_context)}")
    train_end = _cutoff_for(frame["timestamp"], args.train_end)
    validation_end = _cutoff_for(frame["timestamp"], args.validation_end)
    if train_end >= validation_end:
        raise ValueError("train-end must precede validation-end")
    development_train = frame[pd.to_datetime(frame["timestamp"]) <= train_end]
    policy = fit_event_policy(
        development_train,
        merge_gap_trading_minutes=max(args.lookback_minutes, args.embargo_minutes),
    )
    catalog = mine_vn_events(frame, policy)
    empty_controls = pd.DataFrame(columns=["event_id", "control_id"])
    event_splits, _ = chronological_event_split(
        catalog,
        empty_controls,
        train_end=train_end,
        validation_end=validation_end,
        lookback_minutes=args.lookback_minutes,
    )
    timestamps = pd.to_datetime(frame["timestamp"])
    frame = frame.copy()
    frame["split"] = "final_test"
    frame.loc[timestamps <= validation_end, "split"] = "development_validation"
    frame.loc[timestamps <= train_end, "split"] = "development_train"
    controls = select_matched_controls(
        frame,
        event_splits,
        lookback_minutes=args.lookback_minutes,
        embargo_minutes=args.embargo_minutes,
        controls_per_event=args.controls_per_event,
    )
    assert_isolated_lookback_windows(
        event_splits, controls, lookback_minutes=args.lookback_minutes
    )
    event_splits, control_splits = chronological_event_split(
        catalog,
        controls,
        train_end=train_end,
        validation_end=validation_end,
        lookback_minutes=args.lookback_minutes,
    )
    manifest = build_split_manifest(
        event_splits,
        control_splits,
        policy_hash=policy.policy_hash,
        lookback_minutes=args.lookback_minutes,
        embargo_minutes=args.embargo_minutes,
    )

    event_payload = canonical_frame_json(event_splits, sort_by=["onset", "event_id"])
    control_payload = canonical_frame_json(
        control_splits, sort_by=["event_id", "control_id"]
    )
    write_frozen_payload(ROOT / "data/vn/events/event_catalog.json", event_payload)
    write_frozen_payload(ROOT / "data/vn/events/control_catalog.json", control_payload)
    write_frozen_manifest(ROOT / "data/vn/events/label_policy.json", policy.to_dict())
    write_frozen_manifest(ROOT / "data/vn/splits/split_manifest.json", manifest)

    checkpoint = {
        "schema_version": "vn_phase4_event_checkpoint_v1",
        "status": "PASS",
        "policy_hash": policy.policy_hash,
        "manifest_hash": manifest["manifest_hash"],
        "event_count": manifest["event_count"],
        "severe_event_count": manifest["severe_event_count"],
        "claim_level": manifest["claim_level"],
        "r5_allowed": True,
    }
    write_frozen_manifest(ROOT / "reports/vn/phase4_event_checkpoint.json", checkpoint)
    print(json.dumps(checkpoint))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
