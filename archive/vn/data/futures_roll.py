"""Causal VN30 futures roll schedule using only prior-session liquidity."""

from __future__ import annotations

from typing import Iterable

import pandas as pd

from archive.vn.data.vn_schema import VNDataValidationError


def build_active_contract_schedule(
    daily_contracts: pd.DataFrame,
    contract_metadata: pd.DataFrame,
    *,
    expiry_buffer_sessions: int = 2,
    calendar_sessions: Iterable[str | pd.Timestamp] | None = None,
) -> pd.DataFrame:
    """Choose each day's contract from metadata and information through D-1.

    Contract expiry and the official session calendar are reference data known
    before the roll decision; same-day/future price or volume is never used.
    """
    required_daily = {"trading_date", "contract", "volume"}
    required_meta = {"contract", "expiry_date"}
    if required_daily.difference(daily_contracts.columns):
        raise VNDataValidationError("daily contract data lacks trading_date/contract/volume")
    if required_meta.difference(contract_metadata.columns):
        raise VNDataValidationError("contract metadata lacks contract/expiry_date")
    if expiry_buffer_sessions < 0:
        raise VNDataValidationError("expiry buffer must be non-negative")

    daily = daily_contracts.copy()
    daily["trading_date"] = pd.to_datetime(daily["trading_date"]).dt.normalize()
    daily["contract"] = daily["contract"].astype("string")
    daily["volume"] = pd.to_numeric(daily["volume"], errors="coerce")
    if daily[["trading_date", "contract", "volume"]].isna().any().any():
        raise VNDataValidationError("daily contract data contains missing values")
    if daily.duplicated(["trading_date", "contract"]).any():
        raise VNDataValidationError("duplicate daily contract rows")

    metadata = contract_metadata.copy()
    metadata["contract"] = metadata["contract"].astype("string")
    metadata["expiry_date"] = pd.to_datetime(metadata["expiry_date"]).dt.normalize()
    if metadata.duplicated("contract").any() or metadata.isna().any().any():
        raise VNDataValidationError("contract metadata must be complete and unique")
    metadata = metadata.sort_values(["expiry_date", "contract"]).reset_index(drop=True)
    expiry = dict(zip(metadata["contract"].astype(str), metadata["expiry_date"]))
    ordered_contracts = metadata["contract"].astype(str).tolist()

    dates = sorted(daily["trading_date"].unique())
    if not dates:
        raise VNDataValidationError("daily contract data is empty")
    known_sessions = sorted(
        pd.Timestamp(value).normalize()
        for value in (calendar_sessions if calendar_sessions is not None else dates)
    )

    def sessions_until(point: pd.Timestamp, expiry_date: pd.Timestamp) -> int:
        return sum(point <= session <= expiry_date for session in known_sessions) - 1

    def nearest_unexpired(point: pd.Timestamp) -> str:
        candidates = [contract for contract in ordered_contracts if expiry[contract] >= point]
        if not candidates:
            raise VNDataValidationError(f"no unexpired contract for {point.date()}")
        return candidates[0]

    active = nearest_unexpired(pd.Timestamp(dates[0]))
    records: list[dict[str, object]] = []
    for index, raw_date in enumerate(dates):
        current_date = pd.Timestamp(raw_date)
        previous_active = active
        reason = "initial" if index == 0 else "hold"
        if index > 0:
            previous_date = pd.Timestamp(dates[index - 1])
            active_index = ordered_contracts.index(active)
            next_contract = (
                ordered_contracts[active_index + 1]
                if active_index + 1 < len(ordered_contracts)
                else None
            )
            if expiry[active] < current_date:
                if next_contract is None:
                    raise VNDataValidationError("expired active contract has no successor")
                active, reason = next_contract, "expired"
            elif next_contract is not None:
                remaining = sessions_until(current_date, expiry[active])
                previous_rows = daily[daily["trading_date"] == previous_date]
                volume_by_contract = dict(
                    zip(previous_rows["contract"].astype(str), previous_rows["volume"])
                )
                if remaining <= expiry_buffer_sessions:
                    active, reason = next_contract, "expiry_buffer"
                elif (
                    active in volume_by_contract
                    and next_contract in volume_by_contract
                    and volume_by_contract[next_contract] > volume_by_contract[active]
                ):
                    active, reason = next_contract, "prior_volume_crossover"

        available_today = set(
            daily.loc[daily["trading_date"] == current_date, "contract"].astype(str)
        )
        if active not in available_today:
            raise VNDataValidationError(
                f"active contract {active} has no data on {current_date.date()}"
            )
        records.append({
            "trading_date": current_date.date(),
            "active_contract": active,
            "roll_flag": active != previous_active,
            "roll_reason": reason,
            "decision_information_cutoff": (
                None if index == 0 else pd.Timestamp(dates[index - 1]).date()
            ),
            "expiry_date": expiry[active].date(),
            "days_to_expiry": (expiry[active] - current_date).days,
        })
    return pd.DataFrame(records)


def select_continuous_contract(
    minute_contracts: pd.DataFrame,
    schedule: pd.DataFrame,
) -> pd.DataFrame:
    required = {"trading_date", "contract", "timestamp", "close"}
    if required.difference(minute_contracts.columns):
        raise VNDataValidationError("minute contracts lack required fields")
    merged = minute_contracts.merge(schedule, on="trading_date", how="inner", validate="many_to_one")
    selected = merged[merged["contract"] == merged["active_contract"]].copy()
    expected_dates = set(schedule["trading_date"])
    if set(selected["trading_date"]) != expected_dates:
        raise VNDataValidationError("continuous series is missing an active-contract session")
    selected["raw_active_close"] = selected["close"]
    selected["price_adjustment"] = 0.0
    return selected.sort_values("timestamp").reset_index(drop=True)
