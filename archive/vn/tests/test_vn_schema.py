from __future__ import annotations

import pandas as pd
import pytest

from archive.vn.data.vn_schema import (
    PointInTimeMembership,
    VNDataValidationError,
    canonicalize_minute_bars,
)


def _bars() -> pd.DataFrame:
    return pd.DataFrame({
        "timestamp": pd.date_range("2026-06-29 09:00", periods=3, freq="min"),
        "contract": ["VN30F2607"] * 3,
        "open": [1500.0, 1501.0, 1502.0],
        "high": [1502.0, 1503.0, 1504.0],
        "low": [1499.0, 1500.0, 1501.0],
        "close": [1501.0, 1502.0, 1503.0],
        "volume": [10, 20, 30],
    })


def test_canonical_bars_are_timezone_aware_and_available_at_close() -> None:
    result = canonicalize_minute_bars(_bars(), instrument_column="contract")
    assert str(result["timestamp"].dt.tz) == "Asia/Ho_Chi_Minh"
    assert (result["available_at"] - result["timestamp"] == pd.Timedelta(minutes=1)).all()
    assert str(result["timestamp_utc"].dt.tz) == "UTC"


def test_duplicate_and_out_of_order_bars_are_rejected() -> None:
    duplicate = pd.concat([_bars(), _bars().iloc[[0]]], ignore_index=True)
    with pytest.raises(VNDataValidationError, match="duplicate"):
        canonicalize_minute_bars(duplicate, instrument_column="contract")
    out_of_order = _bars().iloc[[0, 2, 1]].reset_index(drop=True)
    with pytest.raises(VNDataValidationError, match="out of order"):
        canonicalize_minute_bars(out_of_order, instrument_column="contract")


def test_point_in_time_membership() -> None:
    membership = PointInTimeMembership(pd.DataFrame({
        "index_code": ["VN30", "VN30", "VN30"],
        "symbol": ["AAA", "AAA", "BBB"],
        "effective_from": ["2020-01-01", "2022-01-01", "2020-01-01"],
        "effective_to": ["2022-01-01", None, None],
    }))
    assert membership.members_at("VN30", "2021-06-01") == frozenset({"AAA", "BBB"})
    assert membership.members_at("VN30", "2023-06-01") == frozenset({"AAA", "BBB"})

    changed_future = PointInTimeMembership(pd.DataFrame({
        "index_code": ["VN30", "VN30", "VN30", "VN30"],
        "symbol": ["AAA", "AAA", "BBB", "CCC"],
        "effective_from": ["2020-01-01", "2022-01-01", "2020-01-01", "2025-01-01"],
        "effective_to": ["2022-01-01", None, None, None],
    }))
    assert changed_future.members_at("VN30", "2021-06-01") == membership.members_at(
        "VN30", "2021-06-01"
    )


def test_membership_rejects_overlapping_intervals() -> None:
    with pytest.raises(VNDataValidationError, match="overlapping"):
        PointInTimeMembership(pd.DataFrame({
            "index_code": ["VN30", "VN30"],
            "symbol": ["AAA", "AAA"],
            "effective_from": ["2020-01-01", "2021-01-01"],
            "effective_to": [None, None],
        }))
