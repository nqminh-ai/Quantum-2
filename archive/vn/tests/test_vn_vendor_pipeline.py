from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from archive.vn.data.vn_vendor_pipeline import (
    build_vendor_continuous_features,
    feature_prefix_invariant,
    historical_core_isolated,
)


def _futures(days: int = 5) -> pd.DataFrame:
    pieces = []
    level = 1_200.0
    for day in pd.bdate_range("2024-01-02", periods=days):
        timestamp = pd.date_range(day + pd.Timedelta(hours=9), periods=240, freq="min")
        returns = 0.0002 * np.sin(np.arange(240) / 11)
        close = level * np.exp(np.cumsum(returns))
        level = float(close[-1])
        pieces.append(pd.DataFrame({
            "timestamp": timestamp,
            "contract": "VN30F1M",
            "open": close,
            "high": close + 1,
            "low": close - 1,
            "close": close,
            "volume": np.arange(240) + 100,
        }))
    return pd.concat(pieces, ignore_index=True)


def test_vendor_continuous_build_creates_real_quality_evidence() -> None:
    features, coverage = build_vendor_continuous_features(
        _futures(), timestamp_semantics="bar_start"
    )
    assert coverage["eligible_sessions"] == 5
    assert coverage["eligible_minimum_coverage"] == 1.0
    assert (features["feature_available_at"] > features["timestamp"]).all()
    assert set(features["source_profile"]) == {"VENDOR_CONTINUOUS_1M"}
    assert historical_core_isolated(features)


def test_vendor_continuous_rebuild_and_prefix_are_deterministic() -> None:
    source = _futures()
    first, _ = build_vendor_continuous_features(source, timestamp_semantics="bar_end")
    second, _ = build_vendor_continuous_features(source.copy(), timestamp_semantics="bar_end")
    assert_frame_equal(first, second)
    assert feature_prefix_invariant(source, timestamp_semantics="bar_end")
