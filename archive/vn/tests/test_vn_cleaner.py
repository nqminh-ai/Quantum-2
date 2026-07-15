from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from archive.vn.data.vn_calendar import VNTradingCalendar
from archive.vn.data.vn_cleaner import (
    align_index_backward_asof,
    segment_minute_bars,
    session_coverage_report,
)
from archive.vn.data.vn_schema import canonicalize_minute_bars


ROOT = Path(__file__).resolve().parents[3]


def _calendar() -> VNTradingCalendar:
    rules = yaml.safe_load((ROOT / "config/vn_market.yaml").read_text(encoding="utf-8"))[
        "session_rules"
    ]
    return VNTradingCalendar(rules, market="futures")


def _bars(times: list[str], *, symbol: str = "F") -> pd.DataFrame:
    rows = len(times)
    return canonicalize_minute_bars(pd.DataFrame({
        "timestamp": pd.to_datetime(times),
        "contract": [symbol] * rows,
        "open": [100.0] * rows, "high": [101.0] * rows,
        "low": [99.0] * rows, "close": [100.0] * rows,
        "volume": [1] * rows,
    }), instrument_column="contract")


def test_gap_segmentation_does_not_fill_lunch_or_missing_minutes() -> None:
    frame = _bars([
        "2026-06-29 11:29", "2026-06-29 13:00", "2026-06-29 13:02"
    ])
    segmented = segment_minute_bars(frame, _calendar())
    assert segmented["imputed"].sum() == 0
    assert segmented["segment_id"].nunique() == 3
    assert segmented["gap_flag"].tolist() == [False, False, True]
    report = session_coverage_report(segmented, _calendar())
    assert report["gap_rows"] == 1
    assert report["imputed_rows"] == 0


def test_index_alignment_is_backward_on_availability() -> None:
    futures = _bars(["2026-06-29 09:00", "2026-06-29 09:01"])
    index = _bars(["2026-06-29 09:00", "2026-06-29 09:01"], symbol="VN30")
    aligned = align_index_backward_asof(futures, index)
    assert (aligned["index_available_at"] <= aligned["available_at"]).all()
    assert aligned["index_alignment_missing"].sum() == 0


def test_future_index_row_cannot_fill_earlier_futures_bar() -> None:
    futures = _bars(["2026-06-29 09:00"])
    future_index = _bars(["2026-06-29 09:01"], symbol="VN30")
    aligned = align_index_backward_asof(futures, future_index)
    assert aligned.loc[0, "index_alignment_missing"]
