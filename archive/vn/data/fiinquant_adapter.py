"""Optional FiinQuant historical adapter for a licensed VN 1-minute route."""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np
import pandas as pd

from archive.vn.data.fiinquant_credentials import FiinQuantCredentials


class FiinQuantAdapterError(RuntimeError):
    """Raised without exposing provider credentials or raw server messages."""


def _timestamp(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    if numeric.notna().all():
        magnitude = float(np.nanmedian(np.abs(numeric.to_numpy(float))))
        unit = "ns" if magnitude >= 1e17 else "ms" if magnitude >= 1e11 else "s"
        parsed = pd.to_datetime(numeric, unit=unit, errors="coerce", utc=True)
        return parsed.dt.tz_convert("Asia/Ho_Chi_Minh")
    parsed = pd.to_datetime(values, errors="coerce")
    if parsed.dt.tz is None:
        return parsed.dt.tz_localize("Asia/Ho_Chi_Minh")
    return parsed.dt.tz_convert("Asia/Ho_Chi_Minh")


def normalize_fiinquant_bars(
    frame: pd.DataFrame,
    *,
    instrument_kind: str,
) -> pd.DataFrame:
    """Normalize documented FiinQuant fields without guessing bar semantics."""
    required = ["ticker", "timestamp", "open", "high", "low", "close", "volume"]
    missing = set(required).difference(frame.columns)
    if missing:
        raise FiinQuantAdapterError(f"FiinQuant data missing fields: {sorted(missing)}")
    if instrument_kind not in {"futures", "index"}:
        raise FiinQuantAdapterError("instrument_kind must be futures or index")
    result = frame[required].copy()
    result["timestamp"] = _timestamp(result["timestamp"])
    if result["timestamp"].isna().any():
        raise FiinQuantAdapterError("FiinQuant timestamps are unparseable")
    for column in ("open", "high", "low", "close", "volume"):
        result[column] = pd.to_numeric(result[column], errors="coerce")
    if result[["open", "high", "low", "close", "volume"]].isna().any().any():
        raise FiinQuantAdapterError("FiinQuant OHLCV contains non-numeric values")
    instrument_column = "contract" if instrument_kind == "futures" else "symbol"
    result[instrument_column] = result.pop("ticker").astype(str).str.upper()
    result["trading_date"] = result["timestamp"].dt.date
    result["source"] = "fiinquant"
    result["timestamp_semantics"] = "provider_audit_required"
    result = result.sort_values([instrument_column, "timestamp"]).reset_index(drop=True)
    if result.duplicated([instrument_column, "timestamp"]).any():
        raise FiinQuantAdapterError("FiinQuant data has duplicate instrument timestamps")
    return result


class FiinQuantHistoricalClient:
    """Thin wrapper around the provider library documented as ``FiinQuantX``."""

    def __init__(self, credentials: FiinQuantCredentials, module: Any | None = None) -> None:
        try:
            package = module or importlib.import_module("FiinQuantX")
        except (ImportError, ModuleNotFoundError) as exc:
            raise FiinQuantAdapterError(
                "FiinQuantX is not installed; install it from the provider account"
            ) from exc
        try:
            self._client = package.FiinSession(
                username=credentials.username, password=credentials.password
            ).login()
        except Exception as exc:
            raise FiinQuantAdapterError(
                f"FiinQuant login failed ({type(exc).__name__})"
            ) from None

    def fetch(
        self,
        *,
        ticker: str,
        from_date: str,
        to_date: str,
        instrument_kind: str,
        timeframe: str = "1m",
    ) -> pd.DataFrame:
        try:
            event = self._client.Fetch_Trading_Data(
                realtime=False,
                tickers=[ticker.upper()],
                fields=["open", "high", "low", "close", "volume"],
                adjusted=False,
                by=timeframe,
                from_date=from_date,
                to_date=to_date,
            )
            value = event.get_data()
            if hasattr(value, "to_dataFrame"):
                value = value.to_dataFrame()
            frame = value if isinstance(value, pd.DataFrame) else pd.DataFrame(value)
        except Exception as exc:
            raise FiinQuantAdapterError(
                f"FiinQuant fetch failed ({type(exc).__name__})"
            ) from None
        if frame.empty:
            raise FiinQuantAdapterError("FiinQuant fetch returned no rows")
        return normalize_fiinquant_bars(frame, instrument_kind=instrument_kind)
