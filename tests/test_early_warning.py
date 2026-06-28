"""Track B Phase 7 early-warning tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.early_warning import QRWEarlyWarningSystem


class StubClassifier:
    FEATURE_NAMES = ("variance", "skewness", "kurtosis", "entropy", "obi")
    _fitted = True

    @staticmethod
    def extract_qrw_features(amplitudes):
        return np.tile(np.array([4.0, -0.5, 4.0, 2.0, 0.0]), (len(amplitudes), 1))

    @staticmethod
    def predict_features(features):
        return ["CRISIS" if row[0] >= 3.0 else "NORMAL" for row in features]


class StubFingerprinter:
    def get_top_similar_crisis(self, features, n=3):
        similarity = 0.9 if features[0] >= 3.0 else 0.2
        return [{"name": "Synthetic crisis", "similarity": similarity, "metadata": {}}]


def system(threshold: float = 70.0) -> QRWEarlyWarningSystem:
    return QRWEarlyWarningSystem(StubClassifier(), StubFingerprinter(), threshold)


def test_update_returns_all_keys() -> None:
    result = system().update_features(np.array([4.0, 0.0, 3.0, 2.0, -0.5]))
    assert {"cps", "regime", "alert", "top_analogs", "recommendation"} <= result.keys()


def test_cps_in_range_zero_to_one_hundred() -> None:
    assert 0.0 <= system().compute_cps(2.0, "CRISIS") <= 100.0


def test_regime_weight_applied() -> None:
    normal = system().compute_cps(0.6, "NORMAL")
    pre_crisis = system().compute_cps(0.6, "PRE_CRISIS")
    crisis = system().compute_cps(0.6, "CRISIS")
    assert crisis > pre_crisis > normal


def test_alert_triggered_above_threshold() -> None:
    assert system().update_features(np.array([4.0, 0.0, 3.0, 2.0, -0.5]))["alert"]


def test_alert_not_triggered_below_threshold() -> None:
    assert not system().update_features(np.array([1.0, 0.0, 3.0, 2.0, 0.0]))["alert"]


def test_lead_time_positive() -> None:
    timestamp = pd.date_range("2022-01-01 09:00", periods=180, freq="min", tz="UTC")
    variance = np.where(np.arange(180) >= 90, 4.0, 1.0)
    frame = pd.DataFrame(
        {
            "timestamp": timestamp,
            "event": "synthetic",
            "variance": variance,
            "skewness": 0.0,
            "kurtosis": 3.0,
            "entropy": 2.0,
            "obi": np.where(variance > 1.0, -0.7, 0.0),
        }
    )
    result = system().backtest_features(
        frame,
        [{"name": "synthetic", "crisis_timestamp": "2022-01-01T12:00:00+00:00"}],
    )
    assert result["n_recalled"] == 1
    assert result["avg_lead_minutes"] > 0.0


def test_recommendation_not_empty() -> None:
    result = system().update_features(np.array([4.0, 0.0, 3.0, 2.0, -0.5]))
    assert result["recommendation"].strip()


def test_history_accumulated() -> None:
    warning = system()
    for _ in range(4):
        warning.update_features(np.array([1.0, 0.0, 3.0, 2.0, 0.0]))
    assert len(warning.cps_history) == 4
    assert len(warning.regime_history) == 4
    assert len(warning.alert_history) == 4


def test_control_false_positive_rate() -> None:
    frame = pd.DataFrame(
        {
            "variance": [1.0] * 10,
            "skewness": [0.0] * 10,
            "kurtosis": [3.0] * 10,
            "entropy": [2.0] * 10,
            "obi": [0.0] * 10,
            "regime": ["NORMAL"] * 10,
        }
    )
    result = system().control_false_positive_rate(frame)
    assert result["false_positive_rate"] == 0.0


def test_control_calibration_maps_extremes_to_higher_cps() -> None:
    warning = system()
    frame = pd.DataFrame(
        {
            "variance": np.r_[np.ones(20), np.full(20, 4.0)],
            "skewness": 0.0,
            "kurtosis": 3.0,
            "entropy": 2.0,
            "obi": 0.0,
            "regime": ["NORMAL"] * 40,
        }
    )
    warning.fit_control_calibration(frame)
    low = warning.compute_cps(0.2, "NORMAL")
    high = warning.compute_cps(0.9, "NORMAL")
    assert high > low


def test_alert_persistence_filters_single_spike() -> None:
    warning = QRWEarlyWarningSystem(
        StubClassifier(), StubFingerprinter(), alert_persistence=3
    )
    vector = np.array([4.0, 0.0, 3.0, 2.0, -0.5])
    assert not warning.update_features(vector)["alert"]
    assert not warning.update_features(vector)["alert"]
    assert warning.update_features(vector)["alert"]
