"""Causal historical-core VN features with explicit availability timestamps."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

import numpy as np
import pandas as pd

from archive.vn.data.vn_schema import VNDataValidationError


HISTORICAL_CORE = "HISTORICAL_1M_CORE"
LIVE_DEPTH_SHADOW = "LIVE_DEPTH10_SHADOW"
DEPTH_MARKERS = ("bid_price", "ask_price", "bid_qty", "ask_qty", "obi", "depth")


@dataclass(frozen=True)
class FeatureDefinition:
    name: str
    source: tuple[str, ...]
    lookback: str
    lag: int
    available_at: str
    causal: bool
    missing_policy: str
    data_tier: str


FEATURE_REGISTRY = {
    definition.name: asdict(definition)
    for definition in (
        FeatureDefinition(
            "vn30f_log_return", ("vn30f_contract_bar",), "1 minute", 0,
            "bar_close", True, "reset_each_trading_date", HISTORICAL_CORE,
        ),
        FeatureDefinition(
            "vn30f_log_range", ("vn30f_contract_bar",), "current closed bar", 0,
            "bar_close", True, "positive_ohlc_required", HISTORICAL_CORE,
        ),
        FeatureDefinition(
            "vn30f_realized_vol_30", ("vn30f_log_return",), "30 trading minutes", 0,
            "bar_close", True, "warmup_nan_no_cross_session_fill", HISTORICAL_CORE,
        ),
        FeatureDefinition(
            "vn30f_volume_z_60", ("vn30f_contract_bar",), "60 prior trading minutes", 1,
            "bar_close", True, "warmup_nan_no_cross_session_fill", HISTORICAL_CORE,
        ),
        FeatureDefinition(
            "vn30f_basis", ("vn30f_contract_bar", "vn30_index_bar"), "as-of same closed minute", 0,
            "max_input_bar_close", True, "no_forward_fill", HISTORICAL_CORE,
        ),
        FeatureDefinition(
            "vn30f_basis_z_60", ("vn30f_basis",), "60 prior trading minutes", 1,
            "max_input_bar_close", True, "warmup_nan_no_cross_session_fill", HISTORICAL_CORE,
        ),
    )
}


def _rolling_prior_zscore(series: pd.Series, window: int, min_periods: int) -> pd.Series:
    prior = series.shift(1)
    mean = prior.rolling(window, min_periods=min_periods).mean()
    std = prior.rolling(window, min_periods=min_periods).std(ddof=0)
    return (series - mean) / std.replace(0.0, np.nan)


def build_vn_core_features(
    frame: pd.DataFrame,
    *,
    data_tier: str = HISTORICAL_CORE,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    required = {
        "timestamp", "available_at", "trading_date", "contract",
        "open", "high", "low", "close", "volume",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise VNDataValidationError(f"feature input missing fields: {sorted(missing)}")
    if data_tier not in {HISTORICAL_CORE, LIVE_DEPTH_SHADOW}:
        raise VNDataValidationError("unknown VN data tier")
    if data_tier == HISTORICAL_CORE:
        forbidden = [
            column for column in frame.columns
            if any(marker in column.lower() for marker in DEPTH_MARKERS)
        ]
        if forbidden:
            raise VNDataValidationError(
                f"live depth fields cannot enter historical core: {sorted(forbidden)}"
            )

    result = frame.copy()
    if not result["timestamp"].is_monotonic_increasing:
        raise VNDataValidationError("feature input must be time ordered")
    if (pd.to_datetime(result["available_at"]) < pd.to_datetime(result["timestamp"])).any():
        raise VNDataValidationError("available_at precedes source timestamp")
    groups = result.groupby("trading_date", sort=False, group_keys=False)
    result["vn30f_log_return"] = groups["close"].transform(
        lambda values: np.log(values.astype(float)).diff()
    )
    result["vn30f_log_range"] = np.log(
        result["high"].astype(float) / result["low"].astype(float)
    )
    result["vn30f_realized_vol_30"] = result.groupby(
        "trading_date", sort=False
    )["vn30f_log_return"].transform(
        lambda values: values.rolling(30, min_periods=5).std(ddof=0)
    )
    result["vn30f_volume_z_60"] = result.groupby(
        "trading_date", sort=False
    )["volume"].transform(
        lambda values: _rolling_prior_zscore(values.astype(float), 60, 10)
    )

    active_features = [
        "vn30f_log_return", "vn30f_log_range", "vn30f_realized_vol_30",
        "vn30f_volume_z_60",
    ]
    if "index_close" in result.columns:
        result["index_close"] = pd.to_numeric(result["index_close"], errors="coerce")
        active_price = (
            result["raw_active_close"].astype(float)
            if "raw_active_close" in result.columns
            else result["close"].astype(float)
        )
        result["vn30f_basis"] = active_price - result["index_close"]
        result["vn30f_basis_z_60"] = result.groupby(
            "trading_date", sort=False
        )["vn30f_basis"].transform(
            lambda values: _rolling_prior_zscore(values, 60, 10)
        )
        active_features.extend(["vn30f_basis", "vn30f_basis_z_60"])

    feature_available = pd.to_datetime(result["available_at"])
    if "index_available_at" in result.columns:
        index_available = pd.to_datetime(result["index_available_at"])
        feature_available = pd.concat(
            [feature_available.rename("futures"), index_available.rename("index")], axis=1
        ).max(axis=1)
    result["feature_available_at"] = feature_available
    result["feature_schema_version"] = "vn_historical_core_features_v1"
    result["data_tier"] = data_tier
    registry = {name: FEATURE_REGISTRY[name] for name in active_features}
    return result, registry
