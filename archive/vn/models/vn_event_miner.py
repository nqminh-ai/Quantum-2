"""Deterministic causal VN stress-event mining with train-fitted thresholds."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from typing import Any, Mapping

import numpy as np
import pandas as pd


class VNEventMiningError(ValueError):
    """Raised when event mining would violate its frozen causal contract."""


@dataclass(frozen=True)
class VNEventPolicy:
    schema_version: str
    fitted_start: str
    fitted_end: str
    fitted_rows: int
    fast_return_30_threshold: float
    realized_vol_threshold: float
    drawdown_240_threshold: float
    liquidity_feature: str | None
    liquidity_transform: str | None
    liquidity_threshold: float | None
    basis_abs_z_threshold: float | None
    floor_share_threshold: float | None
    merge_gap_trading_minutes: int
    quantiles: tuple[tuple[str, float], ...]

    @property
    def policy_hash(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return sha256(payload.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["policy_hash"] = self.policy_hash
        return value


def _validate_frame(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"timestamp", "trading_date", "close", "vn30f_log_return", "vn30f_realized_vol_30"}
    missing = required.difference(frame.columns)
    if missing:
        raise VNEventMiningError(f"event input missing fields: {sorted(missing)}")
    if frame.empty:
        raise VNEventMiningError("event input is empty")
    result = frame.copy()
    result["timestamp"] = pd.to_datetime(result["timestamp"])
    if not result["timestamp"].is_monotonic_increasing:
        raise VNEventMiningError("event input must be time ordered")
    if result["timestamp"].duplicated().any():
        raise VNEventMiningError("event input has duplicate timestamps")
    for column in ("close", "vn30f_log_return", "vn30f_realized_vol_30"):
        result[column] = pd.to_numeric(result[column], errors="coerce")
    if (
        result["close"].isna().any()
        or not np.isfinite(result["close"].to_numpy(float)).all()
        or (result["close"] <= 0).any()
    ):
        raise VNEventMiningError("event input close must be finite and positive")
    result["_source_position"] = np.arange(len(result), dtype="int64")
    return result


def causal_event_indicators(frame: pd.DataFrame) -> pd.DataFrame:
    """Build current/past-only indicators; every daily window resets overnight."""
    result = _validate_frame(frame)
    by_day = result.groupby("trading_date", sort=False, group_keys=False)
    result["trailing_return_30"] = by_day["vn30f_log_return"].transform(
        lambda values: values.rolling(30, min_periods=15).sum()
    )
    # Drawdown spans trading observations across sessions; elapsed overnight
    # hours add no information and therefore do not consume the window.
    result["rolling_peak_240"] = result["close"].rolling(240, min_periods=30).max()
    result["drawdown_240"] = result["close"] / result["rolling_peak_240"] - 1.0
    return result


def fit_event_policy(
    development_frame: pd.DataFrame,
    *,
    quantiles: Mapping[str, float] | None = None,
    merge_gap_trading_minutes: int = 240,
) -> VNEventPolicy:
    """Fit thresholds on the caller-provided development interval only."""
    q = {
        "fast_return": 0.01,
        "realized_vol": 0.95,
        "drawdown": 0.01,
        "liquidity_pressure": 0.99,
        "basis_abs_z": 0.99,
        "floor_share": 0.95,
        **dict(quantiles or {}),
    }
    if not (
        0 < q["fast_return"] < 0.5
        and 0.5 < q["realized_vol"] < 1
        and 0 < q["drawdown"] < 0.5
        and 0.5 < q["liquidity_pressure"] < 1
        and 0.5 < q["basis_abs_z"] < 1
        and 0.5 < q["floor_share"] < 1
    ):
        raise VNEventMiningError("event quantiles are outside allowed ranges")
    if merge_gap_trading_minutes < 1:
        raise VNEventMiningError("merge gap must be positive")
    indicators = causal_event_indicators(development_frame)

    def finite_quantile(column: str, probability: float) -> float:
        values = pd.to_numeric(indicators[column], errors="coerce").to_numpy(float)
        values = values[np.isfinite(values)]
        if len(values) < 30:
            raise VNEventMiningError(f"insufficient development observations for {column}")
        return float(np.quantile(values, probability))

    # OHLCV volume alone is not labelled as liquidity. This tag opens only when
    # a defensible trade-flow, spread or depth feature exists in the data tier.
    liquidity_feature = None
    liquidity_transform = None
    liquidity_threshold = None
    for feature, transform in (
        ("spread_z_60", "identity"),
        ("depth_depletion_z_60", "identity"),
        ("trade_flow_pressure_z_60", "absolute"),
    ):
        if feature not in indicators:
            continue
        finite = pd.to_numeric(indicators[feature], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )
        if transform == "absolute":
            finite = finite.abs()
        if finite.notna().sum() >= 30:
            liquidity_feature = feature
            liquidity_transform = transform
            liquidity_threshold = float(finite.quantile(q["liquidity_pressure"]))
            break
    basis_threshold = None
    if "vn30f_basis_z_60" in indicators:
        finite = pd.to_numeric(
            indicators["vn30f_basis_z_60"], errors="coerce"
        ).replace([np.inf, -np.inf], np.nan).abs()
        if finite.notna().sum() >= 30:
            basis_threshold = float(finite.quantile(q["basis_abs_z"]))
    floor_threshold = None
    if "floor_share" in indicators:
        finite = pd.to_numeric(indicators["floor_share"], errors="coerce").replace(
            [np.inf, -np.inf], np.nan
        )
        if finite.notna().sum() >= 30:
            floor_threshold = float(finite.quantile(q["floor_share"]))

    return VNEventPolicy(
        schema_version="vn_event_policy_v1",
        fitted_start=indicators["timestamp"].iloc[0].isoformat(),
        fitted_end=indicators["timestamp"].iloc[-1].isoformat(),
        fitted_rows=len(indicators),
        fast_return_30_threshold=finite_quantile("trailing_return_30", q["fast_return"]),
        realized_vol_threshold=finite_quantile("vn30f_realized_vol_30", q["realized_vol"]),
        drawdown_240_threshold=finite_quantile("drawdown_240", q["drawdown"]),
        liquidity_feature=liquidity_feature,
        liquidity_transform=liquidity_transform,
        liquidity_threshold=liquidity_threshold,
        basis_abs_z_threshold=basis_threshold,
        floor_share_threshold=floor_threshold,
        merge_gap_trading_minutes=merge_gap_trading_minutes,
        quantiles=tuple(sorted((name, float(value)) for name, value in q.items())),
    )


def mine_vn_events(frame: pd.DataFrame, policy: VNEventPolicy) -> pd.DataFrame:
    indicators = causal_event_indicators(frame)
    tag_masks: dict[str, pd.Series] = {
        "FAST_CRASH": (
            (indicators["trailing_return_30"] <= policy.fast_return_30_threshold)
            & (indicators["vn30f_realized_vol_30"] >= policy.realized_vol_threshold)
        ),
        "GRADUAL_SELLOFF": indicators["drawdown_240"] <= policy.drawdown_240_threshold,
    }
    if policy.liquidity_feature is not None and policy.liquidity_threshold is not None:
        if policy.liquidity_feature not in indicators:
            raise VNEventMiningError("policy liquidity feature is absent from event input")
        liquidity = pd.to_numeric(indicators[policy.liquidity_feature], errors="coerce")
        if policy.liquidity_transform == "absolute":
            liquidity = liquidity.abs()
        tag_masks["LIQUIDITY_STRESS"] = liquidity >= policy.liquidity_threshold
    if policy.basis_abs_z_threshold is not None and "vn30f_basis_z_60" in indicators:
        tag_masks["BASIS_DISLOCATION"] = (
            indicators["vn30f_basis_z_60"].abs() >= policy.basis_abs_z_threshold
        )
    if policy.floor_share_threshold is not None and "floor_share" in indicators:
        tag_masks["LIMIT_PRESSURE"] = indicators["floor_share"] >= policy.floor_share_threshold

    candidate_tags: list[tuple[str, ...]] = []
    for row_index in range(len(indicators)):
        candidate_tags.append(tuple(sorted(
            tag for tag, mask in tag_masks.items() if bool(mask.iloc[row_index])
        )))
    candidates = indicators.copy()
    candidates["tags"] = candidate_tags
    candidates = candidates[candidates["tags"].map(bool)].reset_index(drop=True)
    if candidates.empty:
        return pd.DataFrame(columns=[
            "event_id", "onset", "onset_position", "peak", "peak_position",
            "end", "end_position", "tags", "policy_hash", "peak_is_offline",
            "threshold_source", "market_era", "liquidity_regime",
        ])

    # Separation is measured in observed trading minutes, not overnight wall
    # clock time, so one sustained selloff is not split at every market close.
    gaps = candidates["_source_position"].diff()
    new_cluster = gaps.gt(policy.merge_gap_trading_minutes)
    new_cluster.iloc[0] = True
    candidates["cluster_number"] = new_cluster.cumsum()
    events: list[dict[str, Any]] = []
    for _, cluster in candidates.groupby("cluster_number", sort=True):
        onset = cluster["timestamp"].iloc[0]
        end = cluster["timestamp"].iloc[-1]
        peak_index = cluster["trailing_return_30"].fillna(np.inf).idxmin()
        peak = candidates.loc[peak_index, "timestamp"]
        tags = tuple(sorted({tag for values in cluster["tags"] for tag in values}))
        onset_row = cluster.iloc[0]
        identity = f"{policy.policy_hash}:{onset.isoformat()}:{','.join(tags)}"
        events.append({
            "event_id": "VN-" + sha256(identity.encode("utf-8")).hexdigest()[:16],
            "onset": onset,
            "onset_position": int(cluster["_source_position"].iloc[0]),
            "peak": peak,
            "peak_position": int(candidates.loc[peak_index, "_source_position"]),
            "end": end,
            "end_position": int(cluster["_source_position"].iloc[-1]),
            "tags": tags,
            "policy_hash": policy.policy_hash,
            "peak_is_offline": True,
            "threshold_source": "development_only",
            "market_era": str(onset_row.get("market_era", "UNSPECIFIED")),
            "liquidity_regime": str(onset_row.get("liquidity_regime", "UNSPECIFIED")),
        })
    return pd.DataFrame(events).sort_values("onset").reset_index(drop=True)
