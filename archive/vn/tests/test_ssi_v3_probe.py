from __future__ import annotations

import json
from dataclasses import dataclass

from archive.vn.data.ssi_v3_probe import summarize_sdk_value


@dataclass
class Candle:
    symbol: str
    trading_date: str
    close_price: float


def test_sdk_summary_keeps_schema_but_not_market_values() -> None:
    summary = summarize_sdk_value([Candle("SECRET_SYMBOL", "2026/01/01", 123.0)])
    rendered = json.dumps(summary)
    assert summary["record_count"] == 1
    assert set(summary["fields"]) == {"symbol", "trading_date", "close_price"}
    assert "SECRET_SYMBOL" not in rendered
    assert "123.0" not in rendered
