"""Track B QRW crisis-proximity scoring and historical backtesting."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from .crisis_fingerprinter import CrisisFingerprinter
from .regime_classifier import QRWRegimeClassifier


REGIME_WEIGHTS = {"NORMAL": 0.5, "PRE_CRISIS": 1.0, "CRISIS": 1.5}
CPS_ALERT_THRESHOLD = 70.0
CPS_PERCENTILE_EXPONENT = float(np.log(0.70) / np.log(0.90))
CAUSAL_INFERENCE_MODE = "causal_forward_filter"


class QRWEarlyWarningSystem:
    """Combine regime state and crisis analog similarity into a CPS score."""

    def __init__(
        self,
        regime_classifier: QRWRegimeClassifier,
        fingerprinter: CrisisFingerprinter,
        alert_threshold: float = CPS_ALERT_THRESHOLD,
        alert_persistence: int = 1,
    ) -> None:
        if not 0.0 <= alert_threshold <= 100.0:
            raise ValueError("alert_threshold must be in [0, 100]")
        if alert_persistence < 1:
            raise ValueError("alert_persistence must be positive")
        self.rc = regime_classifier
        self.fp = fingerprinter
        self.alert_threshold = float(alert_threshold)
        self.alert_persistence = int(alert_persistence)
        self.cps_history: list[dict[str, Any]] = []
        self.alert_history: list[dict[str, Any]] = []
        self.regime_history: list[dict[str, Any]] = []
        self.control_calibration_scores: dict[str, np.ndarray] = {}
        self._alert_streak = 0
        self._filter_posterior: np.ndarray | None = None

    @staticmethod
    def _reject_offline_schema(frame: pd.DataFrame) -> None:
        if "inference_mode" not in frame:
            return
        modes = set(frame["inference_mode"].dropna().astype(str).unique())
        unsupported = sorted(modes.difference({CAUSAL_INFERENCE_MODE}))
        if unsupported:
            raise ValueError(
                "EWS rejects offline/smoothed regime schemas: "
                f"{unsupported}; expected {CAUSAL_INFERENCE_MODE}"
            )

    def _filter_regime(self, vector: np.ndarray) -> str:
        if not getattr(self.rc, "_fitted", False):
            return "NORMAL"
        filter_step = getattr(self.rc, "filter_step_features", None)
        if filter_step is None:
            raise RuntimeError(
                "regime classifier must implement causal filter_step_features"
            )
        regime, _, self._filter_posterior = filter_step(
            vector,
            self._filter_posterior,
        )
        return str(regime)

    def _reset_sequence_state(self) -> None:
        self._alert_streak = 0
        self._filter_posterior = None

    @staticmethod
    def raw_risk_score(similarity: float, regime: str) -> float:
        if not np.isfinite(similarity):
            raise ValueError("similarity must be finite")
        weight = REGIME_WEIGHTS.get(regime, 1.0)
        return float(np.clip(similarity, 0.0, 1.0) * weight)

    def compute_cps(self, similarity: float, regime: str) -> float:
        raw_score = self.raw_risk_score(similarity, regime)
        calibration = self.control_calibration_scores.get(regime)
        if calibration is None:
            return float(np.clip(raw_score * 100.0, 0.0, 100.0))
        percentile = float(
            np.searchsorted(calibration, raw_score, side="right")
            / (len(calibration) + 1)
        )
        # A convex percentile map preserves the familiar 0-100 CPS while
        # making CPS=70 approximately a top-decile control event.
        return float(
            np.clip(
                100.0 * percentile**CPS_PERCENTILE_EXPONENT,
                0.0,
                100.0,
            )
        )

    def fit_control_calibration(
        self, control_features: pd.DataFrame
    ) -> dict[str, np.ndarray]:
        """Fit the empirical normal-risk reference without updating histories."""
        required = set(self.rc.FEATURE_NAMES)
        missing = sorted(required.difference(control_features.columns))
        if missing:
            raise ValueError(f"control_features is missing columns: {missing}")
        self._reject_offline_schema(control_features)
        scores: dict[str, list[float]] = {}
        groups = (
            control_features.groupby("event", sort=False)
            if "event" in control_features
            else [("control", control_features)]
        )
        for _, group in groups:
            previous: np.ndarray | None = None
            ordered = (
                group.sort_values("timestamp", kind="stable")
                if "timestamp" in group
                else group
            )
            for _, row in ordered.iterrows():
                vector = row[list(self.rc.FEATURE_NAMES)].to_numpy(dtype=np.float64)
                if getattr(self.rc, "_fitted", False):
                    filter_step = getattr(self.rc, "filter_step_features", None)
                    if filter_step is None:
                        raise RuntimeError(
                            "regime classifier must implement causal filter_step_features"
                        )
                    regime, _, previous = filter_step(vector, previous)
                else:
                    regime = "NORMAL"
                analogs = self.fp.get_top_similar_crisis(vector, n=1)
                similarity = analogs[0]["similarity"] if analogs else 0.0
                scores.setdefault(str(regime), []).append(
                    self.raw_risk_score(similarity, str(regime))
                )
        if sum(len(values) for values in scores.values()) < 20:
            raise ValueError("control calibration requires at least 20 rows")
        self.control_calibration_scores = {
            regime: np.sort(np.asarray(values, dtype=np.float64))
            for regime, values in scores.items()
            if values
        }
        return {
            regime: values.copy()
            for regime, values in self.control_calibration_scores.items()
        }

    @staticmethod
    def _time_label(timestamp: Any | None) -> str:
        if timestamp is None:
            return datetime.now().strftime("%H:%M:%S")
        parsed = pd.Timestamp(timestamp)
        return parsed.isoformat()

    @staticmethod
    def _recommendation(cps: float, regime: str) -> str:
        if cps < 30.0:
            return f"Market appears normal (CPS={cps:.0f}). No action needed."
        if cps < 60.0:
            return f"Elevated risk (CPS={cps:.0f}). Monitor closely."
        if cps < 80.0:
            return f"HIGH risk (CPS={cps:.0f}, {regime}). Consider reducing exposure."
        return f"CRISIS ALERT (CPS={cps:.0f}). Immediate risk management required."

    def update_features(
        self,
        feature_vector: np.ndarray,
        *,
        timestamp: Any | None = None,
        regime: str | None = None,
        regime_source: str | None = None,
        exclude_analogs: Iterable[str] = (),
    ) -> dict[str, Any]:
        features = np.asarray(feature_vector, dtype=np.float64).reshape(-1)
        if features.shape != (5,) or not np.isfinite(features).all():
            raise ValueError("feature_vector must contain five finite values")
        if regime is None:
            regime = self._filter_regime(features)
            regime_source = CAUSAL_INFERENCE_MODE
        elif regime_source != CAUSAL_INFERENCE_MODE:
            raise ValueError(
                "explicit regime requires regime_source='causal_forward_filter'; "
                "offline/smoothed labels are forbidden"
            )
        top_analogs = self.fp.get_top_similar_crisis(
            features, n=3, exclude=exclude_analogs
        )
        max_similarity = top_analogs[0]["similarity"] if top_analogs else 0.0
        cps = self.compute_cps(max_similarity, regime)
        candidate_alert = cps >= self.alert_threshold
        self._alert_streak = self._alert_streak + 1 if candidate_alert else 0
        is_alert = self._alert_streak >= self.alert_persistence
        time_label = self._time_label(timestamp)
        recommendation = self._recommendation(cps, regime)
        analog_name = top_analogs[0]["name"] if top_analogs else "no analog"

        self.cps_history.append({"timestamp": time_label, "cps": cps})
        self.regime_history.append(
            {"timestamp": time_label, "regime": regime, "cps": cps}
        )
        self.alert_history.append(
            {
                "timestamp": time_label,
                "message": f"CPS {cps:.1f} — {analog_name}",
                "is_alert": is_alert,
            }
        )
        return {
            "cps": cps,
            "regime": regime,
            "alert": is_alert,
            "candidate_alert": candidate_alert,
            "top_analogs": top_analogs,
            "recommendation": recommendation,
            "timestamp": time_label,
            "max_similarity": float(max_similarity),
            "regime_source": regime_source,
        }

    def update(
        self,
        amplitude_state: np.ndarray,
        obi: float = 0.0,
        *,
        timestamp: Any | None = None,
    ) -> dict[str, Any]:
        features = self.rc.extract_qrw_features([amplitude_state])[0]
        features[4] = float(np.clip(obi, -1.0, 1.0))
        return self.update_features(features, timestamp=timestamp)

    def reset_history(self) -> None:
        self.cps_history.clear()
        self.alert_history.clear()
        self.regime_history.clear()
        self._reset_sequence_state()

    def backtest_features(
        self,
        historical_features: pd.DataFrame,
        crisis_events: list[dict[str, Any]],
        *,
        lookback_minutes: int = 180,
    ) -> dict[str, Any]:
        required = {"timestamp", *self.rc.FEATURE_NAMES}
        missing = sorted(required.difference(historical_features.columns))
        if missing:
            raise ValueError(f"historical_features is missing columns: {missing}")
        self._reject_offline_schema(historical_features)
        events: list[dict[str, Any]] = []
        for event in crisis_events:
            self._reset_sequence_state()
            crisis_time = pd.Timestamp(event["crisis_timestamp"])
            if crisis_time.tzinfo is None:
                crisis_time = crisis_time.tz_localize("UTC")
            frame = historical_features.copy()
            if "event" in frame and event.get("name") is not None:
                frame = frame[frame["event"] == event["name"]]
            timestamp = pd.to_datetime(frame["timestamp"], utc=True)
            mask = (timestamp >= crisis_time - pd.Timedelta(minutes=lookback_minutes)) & (
                timestamp < crisis_time
            )
            window = frame.loc[mask].sort_values("timestamp", kind="stable")
            # Leave-one-event-out: an event must not be scored against a
            # fingerprint built from its own window.
            held_out = {
                key
                for key in (event.get("name"), event.get("key"))
                if key is not None
            }
            first_alert: pd.Timestamp | None = None
            peak_cps = 0.0
            for _, row in window.iterrows():
                vector = row[list(self.rc.FEATURE_NAMES)].to_numpy(dtype=np.float64)
                result = self.update_features(
                    vector,
                    timestamp=row["timestamp"],
                    exclude_analogs=held_out,
                )
                peak_cps = max(peak_cps, float(result["cps"]))
                if result["alert"] and first_alert is None:
                    first_alert = pd.Timestamp(row["timestamp"])
            lead_minutes = (
                float((crisis_time - first_alert).total_seconds() / 60.0)
                if first_alert is not None
                else None
            )
            events.append(
                {
                    "name": event.get("name", "crisis"),
                    "crisis_date": crisis_time.isoformat(),
                    "alert_time": first_alert.isoformat() if first_alert is not None else None,
                    "lead_minutes": lead_minutes,
                    "recalled": bool(lead_minutes is not None and lead_minutes > 0.0),
                    "peak_cps": peak_cps,
                    "window_rows": len(window),
                    "excluded_analogs": sorted(held_out),
                    "analog_library_size": len(self.fp.fingerprints) - len(
                        held_out.intersection(self.fp.fingerprints)
                    ),
                }
            )
        recalled = [event for event in events if event["recalled"]]
        leads = [float(event["lead_minutes"]) for event in recalled]
        return {
            "events": events,
            "avg_lead_minutes": float(np.mean(leads)) if leads else None,
            "median_lead_minutes": float(np.median(leads)) if leads else None,
            "recall_rate": len(recalled) / len(events) if events else 0.0,
            "n_events": len(events),
            "n_recalled": len(recalled),
            "alert_threshold": self.alert_threshold,
            "lookback_minutes": lookback_minutes,
            "inference_mode": CAUSAL_INFERENCE_MODE,
            "analog_selection": "leave_one_event_out",
            "match_signature": CrisisFingerprinter.DEFAULT_MATCH_SIGNATURE,
        }

    def control_false_positive_rate(
        self,
        control_features: pd.DataFrame,
    ) -> dict[str, Any]:
        """Measure alert frequency on independently imported control windows."""
        required = set(self.rc.FEATURE_NAMES)
        missing = sorted(required.difference(control_features.columns))
        if missing:
            raise ValueError(f"control_features is missing columns: {missing}")
        self._reject_offline_schema(control_features)
        alert_count = 0
        scores: list[float] = []
        groups = (
            control_features.groupby("event", sort=False)
            if "event" in control_features
            else [("control", control_features)]
        )
        for _, group in groups:
            self._reset_sequence_state()
            for _, row in group.sort_values("timestamp", kind="stable").iterrows() if "timestamp" in group else group.iterrows():
                vector = row[list(self.rc.FEATURE_NAMES)].to_numpy(dtype=np.float64)
                result = self.update_features(
                    vector,
                    timestamp=row.get("timestamp"),
                )
                scores.append(float(result["cps"]))
                alert_count += int(result["alert"])
        n_rows = len(control_features)
        return {
            "rows": n_rows,
            "alerts": alert_count,
            "false_positive_rate": alert_count / n_rows if n_rows else 0.0,
            "median_cps": float(np.median(scores)) if scores else 0.0,
            "p95_cps": float(np.percentile(scores, 95.0)) if scores else 0.0,
            "inference_mode": CAUSAL_INFERENCE_MODE,
        }
