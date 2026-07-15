from __future__ import annotations

import pandas as pd
import pytest

from archive.vn.data.fiinquant_adapter import (
    FiinQuantAdapterError,
    FiinQuantHistoricalClient,
    normalize_fiinquant_bars,
)
from archive.vn.data.fiinquant_credentials import FiinQuantCredentials


def _raw() -> pd.DataFrame:
    return pd.DataFrame({
        "ticker": ["vn30f1m", "vn30f1m"],
        "timestamp": [1717380000000, 1717380060000],
        "open": [1_200, 1_201],
        "high": [1_202, 1_203],
        "low": [1_199, 1_200],
        "close": [1_201, 1_202],
        "volume": [100, 120],
    })


def test_normalize_fiinquant_bars_is_timezone_and_schema_explicit() -> None:
    result = normalize_fiinquant_bars(_raw(), instrument_kind="futures")
    assert list(result["contract"].unique()) == ["VN30F1M"]
    assert str(result["timestamp"].dt.tz) == "Asia/Ho_Chi_Minh"
    assert set(result["timestamp_semantics"]) == {"provider_audit_required"}


def test_normalize_fiinquant_bars_rejects_duplicates() -> None:
    raw = pd.concat([_raw(), _raw().iloc[[0]]], ignore_index=True)
    with pytest.raises(FiinQuantAdapterError, match="duplicate"):
        normalize_fiinquant_bars(raw, instrument_kind="futures")


class _Event:
    def get_data(self) -> pd.DataFrame:
        return _raw()


class _LoggedIn:
    def Fetch_Trading_Data(self, **_: object) -> _Event:  # noqa: N802
        return _Event()


class _Session:
    def __init__(self, **_: object) -> None:
        pass

    def login(self) -> _LoggedIn:
        return _LoggedIn()


class _Module:
    FiinSession = _Session


def test_fiinquant_client_can_use_provider_contract_without_leaking_credentials() -> None:
    credentials = FiinQuantCredentials("user-name", "secret-password")
    client = FiinQuantHistoricalClient(credentials, module=_Module())
    result = client.fetch(
        ticker="VN30F1M",
        from_date="2024-06-03",
        to_date="2024-06-03",
        instrument_kind="futures",
    )
    assert len(result) == 2
    assert "secret-password" not in repr(credentials)
