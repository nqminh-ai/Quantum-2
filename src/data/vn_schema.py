"""Canonical VN minute-bar schemas and point-in-time membership contracts."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Iterable

import numpy as np
import pandas as pd


VN_TIMEZONE = "Asia/Ho_Chi_Minh"
PRICE_COLUMNS = ("open", "high", "low", "close")


class VNDataValidationError(ValueError):
    """Raised when source data violates a canonical, causal data contract."""


def _localized_timestamp(series: pd.Series, timezone: str) -> pd.Series:
    parsed = pd.to_datetime(series, errors="coerce")
    if parsed.isna().any():
        raise VNDataValidationError("timestamp contains unparseable values")
    try:
        timezone_info = parsed.dt.tz
    except AttributeError as exc:
        raise VNDataValidationError("timestamp must have one consistent timezone") from exc
    if timezone_info is None:
        return parsed.dt.tz_localize(timezone, ambiguous="raise", nonexistent="raise")
    return parsed.dt.tz_convert(timezone)


def canonicalize_minute_bars(
    frame: pd.DataFrame,
    *,
    instrument_column: str,
    timezone: str = VN_TIMEZONE,
    timestamp_semantics: str = "bar_start",
) -> pd.DataFrame:
    """Validate and normalize one-minute OHLCV without reordering bad input."""
    required = {"timestamp", instrument_column, *PRICE_COLUMNS, "volume"}
    missing = required.difference(frame.columns)
    if missing:
        raise VNDataValidationError(f"missing required columns: {sorted(missing)}")
    if timestamp_semantics not in {"bar_start", "bar_end"}:
        raise VNDataValidationError("timestamp_semantics must be bar_start or bar_end")

    result = frame.copy()
    result["timestamp"] = _localized_timestamp(result["timestamp"], timezone)
    result[instrument_column] = result[instrument_column].astype("string").str.strip()
    if result[instrument_column].isna().any() or (result[instrument_column] == "").any():
        raise VNDataValidationError("instrument identifiers must be non-empty")

    for column in (*PRICE_COLUMNS, "volume"):
        result[column] = pd.to_numeric(result[column], errors="coerce")
        if result[column].isna().any() or not np.isfinite(result[column].to_numpy()).all():
            raise VNDataValidationError(f"{column} contains non-finite values")
    if (result[list(PRICE_COLUMNS)] <= 0).any().any():
        raise VNDataValidationError("OHLC prices must be positive")
    if (result["volume"] < 0).any():
        raise VNDataValidationError("volume must be non-negative")
    if (result["high"] < result[["open", "low", "close"]].max(axis=1)).any():
        raise VNDataValidationError("high violates OHLC ordering")
    if (result["low"] > result[["open", "high", "close"]].min(axis=1)).any():
        raise VNDataValidationError("low violates OHLC ordering")

    business_key = [instrument_column, "timestamp"]
    if result.duplicated(business_key).any():
        raise VNDataValidationError("duplicate instrument/timestamp business key")
    for _, group in result.groupby(instrument_column, sort=False):
        if not group["timestamp"].is_monotonic_increasing:
            raise VNDataValidationError("timestamps are out of order within instrument")

    result["timestamp_utc"] = result["timestamp"].dt.tz_convert("UTC")
    result["trading_date"] = result["timestamp"].dt.date
    result["available_at"] = (
        result["timestamp"] + pd.Timedelta(minutes=1)
        if timestamp_semantics == "bar_start"
        else result["timestamp"]
    )
    result["timestamp_semantics"] = timestamp_semantics
    return result.reset_index(drop=True)


@dataclass(frozen=True)
class MembershipInterval:
    index_code: str
    symbol: str
    effective_from: date
    effective_to: date | None


class PointInTimeMembership:
    """Immutable effective-date lookup; ``effective_to`` is exclusive."""

    def __init__(self, frame: pd.DataFrame) -> None:
        required = {"index_code", "symbol", "effective_from", "effective_to"}
        missing = required.difference(frame.columns)
        if missing:
            raise VNDataValidationError(f"membership missing fields: {sorted(missing)}")
        data = frame.copy()
        data["index_code"] = data["index_code"].astype("string").str.upper().str.strip()
        data["symbol"] = data["symbol"].astype("string").str.upper().str.strip()
        parsed_from = pd.to_datetime(data["effective_from"], errors="coerce")
        parsed_to = pd.to_datetime(data["effective_to"], errors="coerce")
        data["effective_from"] = pd.Series(
            [None if pd.isna(value) else value.date() for value in parsed_from], dtype="object"
        )
        data["effective_to"] = pd.Series(
            [None if pd.isna(value) else value.date() for value in parsed_to], dtype="object"
        )
        if data[["index_code", "symbol", "effective_from"]].isna().any().any():
            raise VNDataValidationError("membership contains missing identity/effective_from")
        invalid_end = data["effective_to"].notna() & (
            data["effective_to"] <= data["effective_from"]
        )
        if invalid_end.any():
            raise VNDataValidationError("membership effective_to must be after effective_from")

        data = data.sort_values(["index_code", "symbol", "effective_from"]).reset_index(drop=True)
        for _, group in data.groupby(["index_code", "symbol"], sort=False):
            rows = list(group.itertuples(index=False))
            for previous, current in zip(rows, rows[1:]):
                if pd.isna(previous.effective_to) or previous.effective_to > current.effective_from:
                    raise VNDataValidationError("overlapping membership intervals")
        self._data = data

    def members_at(self, index_code: str, as_of: str | date | pd.Timestamp) -> frozenset[str]:
        point = pd.Timestamp(as_of).date()
        data = self._data
        active = data[
            (data["index_code"] == index_code.upper())
            & (data["effective_from"] <= point)
            & (data["effective_to"].isna() | (point < data["effective_to"]))
        ]
        return frozenset(active["symbol"].astype(str))

    def membership_mask(
        self,
        index_code: str,
        dates: Iterable[str | date | pd.Timestamp],
        symbols: Iterable[str],
    ) -> np.ndarray:
        date_values = list(dates)
        symbol_values = list(symbols)
        if len(date_values) != len(symbol_values):
            raise VNDataValidationError("membership dates and symbols must have equal length")
        return np.asarray(
            [
                symbol.upper() in self.members_at(index_code, point)
                for point, symbol in zip(date_values, symbol_values)
            ],
            dtype=bool,
        )
