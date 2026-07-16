"""Point-in-time VN30 breadth features without survivorship leakage."""

from __future__ import annotations

import numpy as np
import pandas as pd

from archive.vn.data.vn_schema import PointInTimeMembership, VNDataValidationError


BREADTH_FEATURE_REGISTRY = {
    name: {
        "name": name,
        "source": ["point_in_time_vn30_component_bars"],
        "lookback": "same closed minute cross-section",
        "lag": 0,
        "available_at": "maximum component bar close",
        "causal": True,
        "missing_policy": "report_member_coverage_no_imputation",
        "data_tier": "HISTORICAL_1M_CORE",
    }
    for name in (
        "advance_share", "decline_share", "floor_share", "ceiling_share",
        "return_dispersion", "member_coverage",
    )
}


def build_point_in_time_breadth(
    component_bars: pd.DataFrame,
    membership: PointInTimeMembership,
    *,
    index_code: str = "VN30",
) -> pd.DataFrame:
    required = {
        "timestamp", "available_at", "trading_date", "symbol",
        "close", "reference", "ceiling", "floor",
    }
    missing = required.difference(component_bars.columns)
    if missing:
        raise VNDataValidationError(f"breadth input missing fields: {sorted(missing)}")
    frame = component_bars.copy()
    if not frame["timestamp"].is_monotonic_increasing:
        raise VNDataValidationError("breadth input must be time ordered")
    frame["point_in_time_member"] = membership.membership_mask(
        index_code, frame["trading_date"], frame["symbol"]
    )
    active = frame[frame["point_in_time_member"]].copy()
    if active.empty:
        raise VNDataValidationError("no point-in-time members in breadth input")
    active["return_from_reference"] = active["close"] / active["reference"] - 1.0
    active["advance"] = active["close"] > active["reference"]
    active["decline"] = active["close"] < active["reference"]
    active["at_floor"] = active["close"] <= active["floor"]
    active["at_ceiling"] = active["close"] >= active["ceiling"]

    rows: list[dict[str, object]] = []
    for timestamp, group in active.groupby("timestamp", sort=True):
        trading_date = group["trading_date"].iloc[0]
        expected_members = membership.members_at(index_code, trading_date)
        observed_members = set(group["symbol"].astype(str).str.upper())
        rows.append({
            "timestamp": timestamp,
            "feature_available_at": pd.to_datetime(group["available_at"]).max(),
            "trading_date": trading_date,
            "observed_member_count": len(observed_members),
            "expected_member_count": len(expected_members),
            "member_coverage": (
                len(observed_members) / len(expected_members) if expected_members else np.nan
            ),
            "advance_share": float(group["advance"].mean()),
            "decline_share": float(group["decline"].mean()),
            "floor_share": float(group["at_floor"].mean()),
            "ceiling_share": float(group["at_ceiling"].mean()),
            "return_dispersion": float(group["return_from_reference"].std(ddof=0)),
        })
    result = pd.DataFrame(rows)
    result["membership_policy"] = "point_in_time_effective_interval_v1"
    return result
