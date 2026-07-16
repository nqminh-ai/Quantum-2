"""Session-aware VN cleaning, gap segmentation and causal index alignment."""

from __future__ import annotations

from typing import Any

import pandas as pd

from archive.vn.data.vn_calendar import VNTradingCalendar
from archive.vn.data.vn_schema import VNDataValidationError


def segment_minute_bars(
    frame: pd.DataFrame,
    calendar: VNTradingCalendar,
) -> pd.DataFrame:
    """Flag gaps and boundaries without filling or deleting market observations."""
    required = {"timestamp", "trading_date", "volume"}
    missing = required.difference(frame.columns)
    if missing:
        raise VNDataValidationError(f"cleaner input missing fields: {sorted(missing)}")
    if not frame["timestamp"].is_monotonic_increasing:
        raise VNDataValidationError("cleaner input must be time ordered")
    result = calendar.attach(frame)
    previous_timestamp = result["timestamp"].shift(1)
    minute_delta = (result["timestamp"] - previous_timestamp).dt.total_seconds() / 60.0
    boundary = (
        result["trading_date"].ne(result["trading_date"].shift(1))
        | result["session"].ne(result["session"].shift(1))
        | minute_delta.ne(1.0)
    )
    boundary.iloc[0] = True
    result["segment_id"] = boundary.cumsum().astype("int64")
    result["gap_from_previous_minutes"] = minute_delta.where(
        ~result["trading_date"].ne(result["trading_date"].shift(1))
    )
    result["gap_flag"] = (
        minute_delta.gt(1.0)
        & result["trading_date"].eq(result["trading_date"].shift(1))
        & result["session"].eq(result["session"].shift(1))
    )
    result["zero_volume_flag"] = result["volume"].eq(0)
    result["outside_session_flag"] = result["session"].eq("OUTSIDE")
    result["imputed"] = False
    return result


def session_coverage_report(
    segmented: pd.DataFrame,
    calendar: VNTradingCalendar,
    *,
    include_auctions: bool = True,
) -> dict[str, Any]:
    trading = segmented[~segmented["outside_session_flag"]].copy()
    if not include_auctions:
        trading = trading[trading["session_kind"] == "continuous"]
    per_day = trading.groupby("trading_date")["timestamp"].nunique()
    expected = calendar.expected_minutes(include_auctions=include_auctions)
    coverage = (per_day / expected).clip(upper=1.0)
    return {
        "schema_version": "vn_session_coverage_v1",
        "expected_minutes_per_session": expected,
        "session_count": int(len(per_day)),
        "minimum_coverage": float(coverage.min()) if len(coverage) else 0.0,
        "mean_coverage": float(coverage.mean()) if len(coverage) else 0.0,
        "sessions_below_98pct": int((coverage < 0.98).sum()),
        "gap_rows": int(segmented["gap_flag"].sum()),
        "outside_session_rows": int(segmented["outside_session_flag"].sum()),
        "imputed_rows": int(segmented["imputed"].sum()),
    }


def align_index_backward_asof(
    futures: pd.DataFrame,
    index_bars: pd.DataFrame,
    *,
    tolerance: str | pd.Timedelta = "59s",
) -> pd.DataFrame:
    """Align only an index observation already available at futures score time."""
    for name, frame in (("futures", futures), ("index", index_bars)):
        required = {"timestamp", "available_at", "close"}
        missing = required.difference(frame.columns)
        if missing:
            raise VNDataValidationError(f"{name} alignment input missing {sorted(missing)}")
        if not frame["available_at"].is_monotonic_increasing:
            raise VNDataValidationError(f"{name} available_at must be ordered")
    right = index_bars[["timestamp", "available_at", "close"]].rename(columns={
        "timestamp": "index_timestamp",
        "available_at": "index_available_at",
        "close": "index_close",
    })
    result = pd.merge_asof(
        futures.sort_values("available_at"),
        right.sort_values("index_available_at"),
        left_on="available_at",
        right_on="index_available_at",
        direction="backward",
        tolerance=pd.Timedelta(tolerance),
    )
    invalid = result["index_available_at"].notna() & (
        result["index_available_at"] > result["available_at"]
    )
    if invalid.any():
        raise VNDataValidationError("index as-of alignment used future availability")
    result["index_alignment_missing"] = result["index_close"].isna()
    return result.sort_values("timestamp").reset_index(drop=True)
