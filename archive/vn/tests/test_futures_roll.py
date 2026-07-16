from __future__ import annotations

import pandas as pd

from archive.vn.data.futures_roll import build_active_contract_schedule


def _daily() -> pd.DataFrame:
    return pd.DataFrame([
        ("2026-01-12", "F1", 100), ("2026-01-12", "F2", 50),
        ("2026-01-13", "F1", 80), ("2026-01-13", "F2", 120),
        ("2026-01-14", "F1", 70), ("2026-01-14", "F2", 500),
        ("2026-01-15", "F1", 10000), ("2026-01-15", "F2", 200),
    ], columns=["trading_date", "contract", "volume"])


def _metadata() -> pd.DataFrame:
    return pd.DataFrame({
        "contract": ["F1", "F2"],
        "expiry_date": ["2026-01-22", "2026-02-19"],
    })


def test_roll_policy_no_lookahead() -> None:
    calendar = pd.date_range("2026-01-12", "2026-02-19", freq="B")
    full = build_active_contract_schedule(
        _daily(), _metadata(), expiry_buffer_sessions=0, calendar_sessions=calendar
    )
    prefix = build_active_contract_schedule(
        _daily().query("trading_date <= '2026-01-14'"),
        _metadata(), expiry_buffer_sessions=0, calendar_sessions=calendar,
    )
    pd.testing.assert_frame_equal(full.iloc[: len(prefix)].reset_index(drop=True), prefix)
    assert full["active_contract"].tolist()[:3] == ["F1", "F1", "F2"]
    assert full.loc[2, "decision_information_cutoff"].isoformat() == "2026-01-13"


def test_future_volume_mutation_cannot_change_past_rolls() -> None:
    calendar = pd.date_range("2026-01-12", "2026-02-19", freq="B")
    original = build_active_contract_schedule(
        _daily(), _metadata(), expiry_buffer_sessions=0, calendar_sessions=calendar
    )
    mutated = _daily()
    mutated.loc[mutated["trading_date"] == "2026-01-15", "volume"] *= 99999
    changed = build_active_contract_schedule(
        mutated, _metadata(), expiry_buffer_sessions=0, calendar_sessions=calendar
    )
    pd.testing.assert_frame_equal(original.iloc[:4], changed.iloc[:4])
