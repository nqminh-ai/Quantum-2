from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from archive.vn.data.vn_feature_engineer import build_vn_core_features
from archive.vn.data.vn_schema import VNDataValidationError, canonicalize_minute_bars


FEATURES = [
    "vn30f_log_return", "vn30f_log_range", "vn30f_realized_vol_30",
    "vn30f_volume_z_60", "vn30f_basis", "vn30f_basis_z_60",
]


def _input(rows: int = 90) -> pd.DataFrame:
    close = 1500 + np.linspace(0, 10, rows) + np.sin(np.arange(rows) / 4)
    frame = pd.DataFrame({
        "timestamp": pd.date_range("2026-06-29 09:00", periods=rows, freq="min"),
        "contract": ["VN30F2607"] * rows,
        "open": close - 0.2,
        "high": close + 0.8,
        "low": close - 0.8,
        "close": close,
        "volume": 100 + np.arange(rows),
    })
    canonical = canonicalize_minute_bars(frame, instrument_column="contract")
    canonical["raw_active_close"] = canonical["close"]
    canonical["index_close"] = canonical["close"] - np.linspace(1, 3, rows)
    return canonical


def test_feature_availability_timestamp() -> None:
    features, registry = build_vn_core_features(_input())
    assert (features["feature_available_at"] == features["available_at"]).all()
    assert (features["feature_available_at"] > features["timestamp"]).all()
    assert all(item["causal"] for item in registry.values())


def test_vn_feature_prefix_invariance() -> None:
    data = _input()
    full, _ = build_vn_core_features(data)
    for length in (20, 45, 75):
        prefix, _ = build_vn_core_features(data.iloc[:length].copy())
        pd.testing.assert_frame_equal(
            full.iloc[:length][FEATURES].reset_index(drop=True),
            prefix[FEATURES].reset_index(drop=True),
            check_exact=False,
            rtol=1e-12,
            atol=1e-12,
        )


def test_historical_core_rejects_live_depth_fields() -> None:
    data = _input()
    data["bid_price_1"] = 1.0
    with pytest.raises(VNDataValidationError, match="live depth"):
        build_vn_core_features(data)


def test_feature_windows_reset_at_trading_date_boundary() -> None:
    first = _input(20)
    second = _input(20)
    second["timestamp"] = second["timestamp"] + pd.Timedelta(days=1)
    second["timestamp_utc"] = second["timestamp_utc"] + pd.Timedelta(days=1)
    second["available_at"] = second["available_at"] + pd.Timedelta(days=1)
    second["trading_date"] = second["timestamp"].dt.date
    combined = pd.concat([first, second], ignore_index=True)
    features, _ = build_vn_core_features(combined)
    assert pd.isna(features.loc[20, "vn30f_log_return"])
    assert pd.isna(features.loc[20, "vn30f_volume_z_60"])
