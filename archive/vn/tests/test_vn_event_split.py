from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from archive.vn.models.vn_event_split import (
    FrozenManifestError,
    assert_isolated_lookback_windows,
    build_split_manifest,
    chronological_event_split,
    select_matched_controls,
    write_frozen_manifest,
)


def _events(count: int = 9) -> pd.DataFrame:
    onset = pd.date_range("2024-03-01 10:00", periods=count, freq="10D")
    return pd.DataFrame({
        "event_id": [f"VN-{index:03d}" for index in range(count)],
        "onset": onset,
        "peak": onset + pd.Timedelta(minutes=5),
        "end": onset + pd.Timedelta(minutes=20),
        "tags": [("FAST_CRASH",)] * count,
        "policy_hash": ["a" * 64] * count,
        "market_era": ["KATS_2023"] * count,
        "liquidity_regime": ["NORMAL"] * count,
    })


def _control_candidates() -> pd.DataFrame:
    timestamps = pd.date_range("2023-01-01 10:00", "2024-05-30 10:00", freq="D")
    return pd.DataFrame({
        "timestamp": timestamps,
        "market_era": "KATS_2023",
        "liquidity_regime": "NORMAL",
    })


def _selected() -> tuple[pd.DataFrame, pd.DataFrame]:
    events = _events()
    controls = select_matched_controls(
        _control_candidates(), events, lookback_minutes=180, embargo_minutes=240
    )
    return events, controls


def test_event_clusters_do_not_cross_splits() -> None:
    events, controls = _selected()
    event_splits, control_splits = chronological_event_split(events, controls)
    sets = [
        set(event_splits.loc[event_splits["split"] == split, "event_id"])
        for split in ("development_train", "development_validation", "final_test")
    ]
    assert sets[0].isdisjoint(sets[1] | sets[2])
    assert sets[1].isdisjoint(sets[2])
    expected = event_splits.set_index("event_id")["split"]
    assert (control_splits["split"] == control_splits["event_id"].map(expected)).all()


def test_explicit_cutoffs_keep_whole_clusters() -> None:
    events, controls = _selected()
    event_splits, _ = chronological_event_split(
        events,
        controls,
        train_end="2024-04-15 23:59",
        validation_end="2024-05-05 23:59",
    )
    assert event_splits.loc[event_splits["split"] == "development_train", "end"].max() < pd.Timestamp("2024-04-16")
    assert event_splits.loc[event_splits["split"] == "development_validation", "onset"].min() > pd.Timestamp("2024-04-15 23:59")
    assert event_splits.loc[event_splits["split"] == "final_test", "onset"].min() > pd.Timestamp("2024-05-05 23:59")


def test_controls_outside_event_embargo() -> None:
    events, controls = _selected()
    embargo = pd.Timedelta(minutes=240)
    for control in controls.itertuples(index=False):
        for event in events.itertuples(index=False):
            assert control.window_end < event.onset - embargo or control.window_start > event.end + embargo
        matched = events.set_index("event_id").loc[control.event_id]
        assert control.timestamp.time() == matched.onset.time()
        assert control.market_era == matched.market_era
        assert control.liquidity_regime == matched.liquidity_regime


def test_no_overlapping_lookback_windows() -> None:
    events, controls = _selected()
    assert_isolated_lookback_windows(events, controls, lookback_minutes=180)


def test_position_based_purge_uses_trading_rows_not_overnight_clock() -> None:
    frame = pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01 00:00", periods=12_000, freq="min"),
        "market_era": "KATS_2023",
        "liquidity_regime": "NORMAL",
    })
    positions = [3_000, 6_000, 9_000]
    events = pd.DataFrame({
        "event_id": ["VN-A", "VN-B", "VN-C"],
        "onset": [frame.iloc[position]["timestamp"] for position in positions],
        "end": [frame.iloc[position + 20]["timestamp"] for position in positions],
        "onset_position": positions,
        "end_position": [position + 20 for position in positions],
        "market_era": "KATS_2023",
        "liquidity_regime": "NORMAL",
    })
    controls = select_matched_controls(
        frame, events, lookback_minutes=180, embargo_minutes=240
    )
    assert_isolated_lookback_windows(events, controls, lookback_minutes=180)
    assert (controls["window_end_position"] - controls["window_start_position"] == 180).all()


def test_final_test_manifest_immutable(tmp_path: Path) -> None:
    events, controls = _selected()
    event_splits, control_splits = chronological_event_split(events, controls)
    manifest = build_split_manifest(
        event_splits,
        control_splits,
        policy_hash="a" * 64,
        lookback_minutes=180,
        embargo_minutes=240,
    )
    path = tmp_path / "split_manifest.json"
    write_frozen_manifest(path, manifest)
    write_frozen_manifest(path, manifest)

    changed = dict(manifest)
    changed["event_count"] += 1
    with pytest.raises(FrozenManifestError, match="cannot be changed"):
        write_frozen_manifest(path, changed)
    assert json.loads(path.read_text(encoding="utf-8")) == manifest
    assert manifest["claim_level"] == "EXPLORATORY"
