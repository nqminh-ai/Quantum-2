from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

from archive.vn.data.vn_calendar import VNTradingCalendar
from archive.vn.data.vn_schema import VNDataValidationError


ROOT = Path(__file__).resolve().parents[3]


def _rules() -> dict:
    return yaml.safe_load((ROOT / "config/vn_market.yaml").read_text(encoding="utf-8"))[
        "session_rules"
    ]


def test_futures_session_and_lunch_boundaries() -> None:
    calendar = VNTradingCalendar(_rules(), market="futures")
    assert calendar.classify(pd.Timestamp("2026-06-29 08:45", tz="Asia/Ho_Chi_Minh"))[:2] == (
        "ATO", "auction"
    )
    assert calendar.classify(pd.Timestamp("2026-06-29 11:29", tz="Asia/Ho_Chi_Minh"))[0] == "CONTINUOUS_AM"
    assert calendar.classify(pd.Timestamp("2026-06-29 11:30", tz="Asia/Ho_Chi_Minh"))[0] == "OUTSIDE"
    assert calendar.classify(pd.Timestamp("2026-06-29 13:00", tz="Asia/Ho_Chi_Minh"))[0] == "CONTINUOUS_PM"
    assert calendar.classify(pd.Timestamp("2026-06-29 14:45", tz="Asia/Ho_Chi_Minh"))[0] == "OUTSIDE"
    assert calendar.expected_minutes() == 270
    assert calendar.expected_minutes(include_auctions=False) == 240


def test_attach_never_labels_lunch_as_a_trading_session() -> None:
    calendar = VNTradingCalendar(_rules(), market="cash")
    frame = pd.DataFrame({"timestamp": pd.to_datetime([
        "2026-06-29 11:29", "2026-06-29 11:30", "2026-06-29 12:59", "2026-06-29 13:00"
    ]).tz_localize("Asia/Ho_Chi_Minh")})
    attached = calendar.attach(frame)
    assert attached["session"].tolist() == [
        "CONTINUOUS_AM", "OUTSIDE", "OUTSIDE", "CONTINUOUS_PM"
    ]


def test_current_rule_refuses_older_market_era() -> None:
    calendar = VNTradingCalendar(_rules(), market="futures")
    with pytest.raises(VNDataValidationError, match="not effective"):
        calendar.classify(pd.Timestamp("2020-03-12 09:00", tz="Asia/Ho_Chi_Minh"))
