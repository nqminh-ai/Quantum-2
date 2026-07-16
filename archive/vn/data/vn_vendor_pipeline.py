"""Deterministic feature preparation for a licensed vendor-continuous VN route."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from archive.vn.data.vn_feature_engineer import DEPTH_MARKERS, build_vn_core_features
from archive.vn.data.vn_schema import VNDataValidationError, VN_TIMEZONE


def read_table(path: str | Path) -> pd.DataFrame:
    source = Path(path)
    if source.suffix.lower() == ".csv":
        return pd.read_csv(source)
    if source.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(source)
    raise VNDataValidationError("vendor input must be CSV or Parquet")


def file_sha256(path: str | Path) -> str:
    return sha256(Path(path).read_bytes()).hexdigest()


def _local_timestamp(values: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(values, errors="coerce")
    if parsed.isna().any():
        raise VNDataValidationError("vendor timestamps are unparseable")
    if parsed.dt.tz is None:
        return parsed.dt.tz_localize(VN_TIMEZONE)
    return parsed.dt.tz_convert(VN_TIMEZONE)


def validate_vendor_index(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"timestamp", "symbol", "open", "high", "low", "close"}
    missing = required.difference(frame.columns)
    if missing:
        raise VNDataValidationError(f"vendor index missing fields: {sorted(missing)}")
    result = frame.copy()
    result["timestamp"] = _local_timestamp(result["timestamp"])
    result["symbol"] = result["symbol"].astype(str).str.upper()
    if result.duplicated(["symbol", "timestamp"]).any():
        raise VNDataValidationError("vendor index has duplicate timestamps")
    if not result["timestamp"].is_monotonic_increasing:
        raise VNDataValidationError("vendor index must be time ordered")
    return result


def build_vendor_continuous_features(
    futures: pd.DataFrame,
    *,
    timestamp_semantics: str,
    expected_continuous_minutes: int = 240,
    minimum_coverage: float = 0.98,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    required = {
        "timestamp", "contract", "open", "high", "low", "close", "volume"
    }
    missing = required.difference(futures.columns)
    if missing:
        raise VNDataValidationError(f"vendor futures missing fields: {sorted(missing)}")
    if timestamp_semantics not in {"bar_start", "bar_end"}:
        raise VNDataValidationError("timestamp semantics must be bar_start or bar_end")
    result = futures.copy()
    result["timestamp"] = _local_timestamp(result["timestamp"])
    if not result["timestamp"].is_monotonic_increasing:
        raise VNDataValidationError("vendor futures must be time ordered")
    result = result.reset_index(drop=True)
    if result.duplicated(["contract", "timestamp"]).any():
        raise VNDataValidationError("vendor futures has duplicate timestamps")
    result["trading_date"] = result["timestamp"].dt.date
    for column in ("open", "high", "low", "close", "volume"):
        result[column] = pd.to_numeric(result[column], errors="coerce")
    if result[["open", "high", "low", "close", "volume"]].isna().any().any():
        raise VNDataValidationError("vendor futures contains non-numeric OHLCV")
    numeric = result[["open", "high", "low", "close", "volume"]].to_numpy(float)
    if not np.isfinite(numeric).all():
        raise VNDataValidationError("vendor futures contains non-finite OHLCV")
    if (
        (result[["open", "high", "low", "close"]] <= 0).any().any()
        or (result["volume"] < 0).any()
        or (result["high"] < result[["open", "close", "low"]].max(axis=1)).any()
        or (result["low"] > result[["open", "close", "high"]].min(axis=1)).any()
    ):
        raise VNDataValidationError("vendor futures violates OHLCV invariants")
    result["available_at"] = result["timestamp"] + (
        pd.Timedelta(minutes=1) if timestamp_semantics == "bar_start" else pd.Timedelta(0)
    )

    counts = result.groupby("trading_date")["timestamp"].nunique().sort_index()
    threshold = int(np.ceil(expected_continuous_minutes * minimum_coverage))
    eligible_dates = counts[counts >= threshold].index
    eligible = result[result["trading_date"].isin(eligible_dates)].copy()
    features, _ = build_vn_core_features(eligible)
    feature_time = pd.to_datetime(features["timestamp"])
    features["market_era"] = np.where(
        feature_time < pd.Timestamp("2025-05-05", tz=VN_TIMEZONE),
        "PRE_KRX_2025",
        "KRX_2025",
    )
    volume_z = features["vn30f_volume_z_60"]
    features["liquidity_regime"] = np.select(
        [volume_z <= -1.5, volume_z >= 1.5, volume_z.isna()],
        ["LOW", "HIGH", "WARMUP"],
        default="NORMAL",
    )
    features["source_profile"] = "VENDOR_CONTINUOUS_1M"
    features["vendor_continuous"] = True
    coverage = (counts / expected_continuous_minutes).clip(upper=1.0)
    report = {
        "expected_continuous_minutes": expected_continuous_minutes,
        "minimum_coverage_threshold": minimum_coverage,
        "observed_sessions": int(len(counts)),
        "eligible_sessions": int(len(eligible_dates)),
        "excluded_sessions": int(len(counts) - len(eligible_dates)),
        "eligible_minimum_coverage": (
            float(coverage.loc[eligible_dates].min()) if len(eligible_dates) else 0.0
        ),
        "timestamp_semantics": timestamp_semantics,
        "imputed_rows": 0,
    }
    return features.reset_index(drop=True), report


def feature_prefix_invariant(futures: pd.DataFrame, *, timestamp_semantics: str) -> bool:
    ordered = futures.sort_values("timestamp").reset_index(drop=True)
    if len(ordered) < 100:
        return False
    cutoff = max(60, int(len(ordered) * 0.7))
    prefix = ordered.iloc[:cutoff].copy()
    full_features, _ = build_vendor_continuous_features(
        ordered, timestamp_semantics=timestamp_semantics
    )
    prefix_features, _ = build_vendor_continuous_features(
        prefix, timestamp_semantics=timestamp_semantics
    )
    common = full_features[full_features["timestamp"].isin(prefix_features["timestamp"])]
    columns = [
        "timestamp", "vn30f_log_return", "vn30f_log_range",
        "vn30f_realized_vol_30", "vn30f_volume_z_60", "feature_available_at",
        "market_era", "liquidity_regime",
    ]
    try:
        pd.testing.assert_frame_equal(
            common[columns].reset_index(drop=True),
            prefix_features[columns].reset_index(drop=True),
            check_dtype=False,
        )
    except AssertionError:
        return False
    return True


def historical_core_isolated(frame: pd.DataFrame) -> bool:
    return not any(
        any(marker in column.lower() for marker in DEPTH_MARKERS)
        for column in frame.columns
    )
