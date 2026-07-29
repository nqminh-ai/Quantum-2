"""Tests for building the crisis event catalog and freezing its split."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.build_event_split import build_control_catalog, build_event_catalog


def _event(name: str, start: str, crash_at: int, depth: float) -> pd.DataFrame:
    minutes = 400
    close = np.full(minutes, 100.0)
    # A single sharp drop so the onset is unambiguous and checkable by hand.
    close[crash_at:] = 100.0 * (1.0 - depth)
    return pd.DataFrame(
        {
            "event": name,
            "event_kind": "crisis",
            "timestamp": pd.date_range(start, periods=minutes, freq="min", tz="UTC"),
            "close": close,
        }
    )


def test_onset_is_the_worst_forward_thirty_minute_move() -> None:
    frame = _event("crash", "2021-01-01", crash_at=200, depth=0.10)
    catalog = build_event_catalog(frame)
    row = catalog.iloc[0]
    # The worst forward-30m window is the one that starts 30 bars before the drop.
    assert row["onset"] == pd.Timestamp("2021-01-01 02:50", tz="UTC")
    assert row["worst_forward_30m_pct"] == pytest.approx(-10.0)


def test_extreme_events_are_tagged() -> None:
    mild = build_event_catalog(_event("mild", "2021-01-01", 200, 0.10)).iloc[0]
    extreme = build_event_catalog(_event("severe", "2021-01-01", 200, 0.20)).iloc[0]
    assert tuple(mild["tags"]) == ("FAST_CRASH",)
    assert "EXTREME" in extreme["tags"]


def test_catalog_is_ordered_by_onset() -> None:
    frame = pd.concat(
        [
            _event("late", "2022-06-01", 200, 0.10),
            _event("early", "2020-01-01", 200, 0.10),
        ],
        ignore_index=True,
    )
    catalog = build_event_catalog(frame)
    assert catalog["event_id"].tolist() == ["early", "late"]


def test_control_must_map_to_a_known_event() -> None:
    frame = _event("crash", "2021-01-01", 200, 0.10)
    events = build_event_catalog(frame)
    orphan = pd.DataFrame(
        {
            "event": "control_unrelated_2021-01-05",
            "event_kind": "control",
            "timestamp": pd.date_range("2021-01-05", periods=60, freq="min", tz="UTC"),
            "close": 100.0,
        }
    )
    with pytest.raises(ValueError, match="does not map to a known event"):
        build_control_catalog(
            pd.concat([frame, orphan], ignore_index=True),
            events,
            lookback_minutes=180,
        )
