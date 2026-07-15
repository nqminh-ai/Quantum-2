from __future__ import annotations

import pandas as pd

from archive.vn.data.vn_breadth import BREADTH_FEATURE_REGISTRY, build_point_in_time_breadth
from archive.vn.data.vn_schema import PointInTimeMembership


def _membership(include_future: bool = False) -> PointInTimeMembership:
    rows = [
        ("VN30", "AAA", "2020-01-01", None),
        ("VN30", "BBB", "2020-01-01", None),
    ]
    if include_future:
        rows.append(("VN30", "CCC", "2027-01-01", None))
    return PointInTimeMembership(pd.DataFrame(
        rows, columns=["index_code", "symbol", "effective_from", "effective_to"]
    ))


def _bars() -> pd.DataFrame:
    timestamp = pd.Timestamp("2026-06-29 09:00", tz="Asia/Ho_Chi_Minh")
    return pd.DataFrame({
        "timestamp": [timestamp] * 3,
        "available_at": [timestamp + pd.Timedelta(minutes=1)] * 3,
        "trading_date": [timestamp.date()] * 3,
        "symbol": ["AAA", "BBB", "CCC"],
        "close": [101.0, 99.0, 1000.0],
        "reference": [100.0, 100.0, 100.0],
        "ceiling": [107.0, 107.0, 107.0],
        "floor": [93.0, 93.0, 93.0],
    })


def test_point_in_time_breadth_excludes_non_member() -> None:
    result = build_point_in_time_breadth(_bars(), _membership())
    assert result.loc[0, "observed_member_count"] == 2
    assert result.loc[0, "advance_share"] == 0.5
    assert result.loc[0, "decline_share"] == 0.5
    assert all(item["causal"] for item in BREADTH_FEATURE_REGISTRY.values())


def test_future_membership_cannot_change_past_breadth() -> None:
    original = build_point_in_time_breadth(_bars(), _membership())
    changed = build_point_in_time_breadth(_bars(), _membership(include_future=True))
    pd.testing.assert_frame_equal(original, changed)
