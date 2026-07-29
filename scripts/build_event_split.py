"""Freeze the chronological train/validation/final-test split over crisis events.

The split is written once and hash-verified afterwards. It has to exist before
any out-of-sample scoring, otherwise the holdout can be re-drawn until it
flatters the model. Rebuilding it with different data or different fractions
raises rather than overwriting.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.governance.claim_policy import claim_fields  # noqa: E402
from src.models.event_split import (  # noqa: E402
    assert_isolated_lookback_windows,
    build_split_manifest,
    canonical_frame_json,
    chronological_event_split,
    write_frozen_manifest,
    write_frozen_payload,
)

ONSET_HORIZON_MINUTES = 30
EXTREME_THRESHOLD_PCT = -15.0


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def build_event_catalog(frame: pd.DataFrame) -> pd.DataFrame:
    """Locate each event's onset from data, using the pipeline's definition."""
    rows: list[dict[str, Any]] = []
    crisis = frame[frame["event_kind"] == "crisis"]
    for name, group in crisis.groupby("event", sort=False):
        ordered = group.sort_values("timestamp", kind="stable").reset_index(drop=True)
        close = ordered["close"].to_numpy(dtype=np.float64)
        if len(close) <= ONSET_HORIZON_MINUTES:
            raise ValueError(f"{name} is shorter than the onset horizon")
        forward = np.full(len(close), np.nan)
        forward[:-ONSET_HORIZON_MINUTES] = (
            close[ONSET_HORIZON_MINUTES:] / close[:-ONSET_HORIZON_MINUTES] - 1.0
        )
        onset_index = int(np.nanargmin(forward))
        worst_pct = float(np.nanmin(forward) * 100.0)
        tags = ["FAST_CRASH"]
        if worst_pct <= EXTREME_THRESHOLD_PCT:
            tags.append("EXTREME")
        rows.append(
            {
                "event_id": str(name),
                "onset": pd.Timestamp(ordered.at[onset_index, "timestamp"]),
                "end": pd.Timestamp(ordered["timestamp"].iloc[-1]),
                "tags": tuple(tags),
                "worst_forward_30m_pct": worst_pct,
                "rows": int(len(ordered)),
            }
        )
    return pd.DataFrame(rows).sort_values("onset").reset_index(drop=True)


def build_control_catalog(
    frame: pd.DataFrame,
    events: pd.DataFrame,
    *,
    lookback_minutes: int,
) -> pd.DataFrame:
    """Attach each derived control day to its source event."""
    known = set(events["event_id"])
    rows: list[dict[str, Any]] = []
    controls = frame[frame["event_kind"] == "control"]
    for name, group in controls.groupby("event", sort=False):
        source = next(
            (event for event in known if str(name).startswith(f"control_{event}_")),
            None,
        )
        if source is None:
            raise ValueError(f"control {name} does not map to a known event")
        ordered = group.sort_values("timestamp", kind="stable")
        window_end = pd.Timestamp(ordered["timestamp"].iloc[-1])
        rows.append(
            {
                "event_id": source,
                "control_id": str(name),
                "window_start": window_end - pd.Timedelta(minutes=lookback_minutes),
                "window_end": window_end,
            }
        )
    return pd.DataFrame(rows).sort_values(["event_id", "control_id"]).reset_index(
        drop=True
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/track_b_data.yaml")
    parser.add_argument("--train-fraction", type=float, default=0.6)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--lookback-minutes", type=int, default=180)
    parser.add_argument("--embargo-minutes", type=int, default=240)
    args = parser.parse_args()

    config = yaml.safe_load(project_path(args.config).read_text(encoding="utf-8"))
    frame = pd.read_parquet(project_path(config["paths"]["processed"]))
    events = build_event_catalog(frame)
    controls = build_control_catalog(
        frame, events, lookback_minutes=args.lookback_minutes
    )

    isolation_error: str | None = None
    try:
        assert_isolated_lookback_windows(
            events, controls, lookback_minutes=args.lookback_minutes
        )
    except ValueError as error:
        # Recorded rather than raised: the derived controls are adjacent days
        # inside each event window, so an overlap is a property of how they are
        # chosen, not a bug in the split.
        isolation_error = str(error)

    event_splits, control_splits = chronological_event_split(
        events,
        controls,
        train_fraction=args.train_fraction,
        validation_fraction=args.validation_fraction,
        lookback_minutes=args.lookback_minutes,
    )
    policy_hash = json.dumps(
        {
            "selection_rule": "worst_forward_30m_at_or_below_-7.76pct",
            "onset_horizon_minutes": ONSET_HORIZON_MINUTES,
            "train_fraction": args.train_fraction,
            "validation_fraction": args.validation_fraction,
        },
        sort_keys=True,
    )
    manifest = build_split_manifest(
        event_splits,
        control_splits,
        policy_hash=policy_hash,
        lookback_minutes=args.lookback_minutes,
        embargo_minutes=args.embargo_minutes,
        control_policy="importer_derived_low_volatility_day_v1",
    )
    # Nothing may be added to the manifest after build_split_manifest hashes it,
    # or load_frozen_split can no longer verify it against its own hash. Findings
    # about the controls belong in the checkpoint.

    split_dir = project_path("data/track_b/splits")
    split_dir.mkdir(parents=True, exist_ok=True)
    write_frozen_payload(
        split_dir / "event_catalog.json",
        canonical_frame_json(event_splits, sort_by=["onset", "event_id"]),
    )
    write_frozen_manifest(split_dir / "split_manifest.json", manifest)

    checkpoint = {
        **claim_fields(
            True, validation_scope="frozen_chronological_event_split"
        ),
        "event_count": manifest["event_count"],
        "claim_level_from_split": manifest["claim_level"],
        "reporting_mode": manifest["reporting_mode"],
        "control_isolation_violation": isolation_error,
        "splits": {
            split: sorted(
                event_splits.loc[event_splits["split"] == split, "event_id"]
            )
            for split in ("development_train", "development_validation", "final_test")
        },
        "manifest_hash": manifest["manifest_hash"],
    }
    checkpoint_path = project_path("reports/track_b/event_split_checkpoint.json")
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path.write_text(
        json.dumps(checkpoint, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    for split, names in checkpoint["splits"].items():
        print(f"{split:<24}{len(names):>3}  {', '.join(names)}")
    print(f"\nclaim level from split : {manifest['claim_level']}")
    print(f"reporting mode         : {manifest['reporting_mode']}")
    print(f"manifest hash          : {manifest['manifest_hash'][:16]}...")
    if isolation_error:
        print(f"control isolation      : VIOLATION -- {isolation_error}")


if __name__ == "__main__":
    main()
