from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from archive.vn.models.vn_event_miner import fit_event_policy, mine_vn_events


def _feature_frame() -> pd.DataFrame:
    pieces: list[pd.DataFrame] = []
    level = 1_200.0
    for day_number, trading_day in enumerate(pd.bdate_range("2023-01-02", periods=10)):
        timestamp = pd.date_range(
            trading_day + pd.Timedelta(hours=9), periods=120, freq="min"
        )
        minute = np.arange(120)
        returns = 0.00015 * np.sin(minute / 7 + day_number)
        if day_number in {2, 6, 9}:
            returns[55:62] -= 0.008
        close = level * np.exp(np.cumsum(returns))
        level = float(close[-1])
        realized = pd.Series(returns).rolling(30, min_periods=5).std(ddof=0).to_numpy()
        volume_z = np.cos(minute / 9)
        if day_number in {2, 6, 9}:
            volume_z[58:64] = 8.0
        pieces.append(pd.DataFrame({
            "timestamp": timestamp,
            "trading_date": trading_day.date(),
            "close": close,
            "vn30f_log_return": returns,
            "vn30f_realized_vol_30": realized,
            "vn30f_volume_z_60": volume_z,
            "market_era": "KATS_2023",
            "liquidity_regime": "NORMAL",
        }))
    return pd.concat(pieces, ignore_index=True)


def test_event_miner_deterministic() -> None:
    frame = _feature_frame()
    development_train = frame[frame["trading_date"] <= frame["trading_date"].iloc[599]]
    policy = fit_event_policy(development_train)

    first = mine_vn_events(frame, policy)
    second = mine_vn_events(frame.copy(), policy)

    assert not first.empty
    assert first["event_id"].is_unique
    assert set(first["threshold_source"]) == {"development_only"}
    assert first["tags"].map(lambda value: isinstance(value, tuple)).all()
    assert not first["tags"].map(lambda value: "LIQUIDITY_STRESS" in value).any()
    assert policy.liquidity_feature is None
    assert policy.policy_hash == fit_event_policy(development_train).policy_hash
    assert_frame_equal(first, second)


def test_thresholds_do_not_change_when_future_rows_change() -> None:
    frame = _feature_frame()
    development_train = frame.iloc[:600].copy()
    future_changed = frame.copy()
    future_changed.loc[600:, "vn30f_log_return"] = -0.5

    assert (
        fit_event_policy(development_train).policy_hash
        == fit_event_policy(future_changed.iloc[:600]).policy_hash
    )
