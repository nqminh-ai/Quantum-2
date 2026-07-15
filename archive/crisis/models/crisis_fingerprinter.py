"""Track B crisis fingerprint extraction, storage, and comparison."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

from src.models.coin_operators import obi_adaptive_coin
from src.models.qrw_core import QuantumRandomWalk
from archive.crisis.models.regime_classifier import QRWRegimeClassifier


class CrisisFingerprinter:
    """Build comparable QRW signatures for historical crisis windows."""

    REQUIRED_SIGNATURE_KEYS = {
        "amplitude_mean",
        "amplitude_std",
        "variance_series",
        "skewness_series",
        "kurtosis_series",
        "entropy_series",
        "obi_series",
        "feature_mean",
        "feature_std",
    }

    def __init__(
        self,
        qrw_model: Any | None = None,
        regime_classifier: QRWRegimeClassifier | None = None,
    ) -> None:
        self.qrw = qrw_model
        self.rc = regime_classifier or QRWRegimeClassifier()
        self.fingerprints: dict[str, dict[str, Any]] = {}

    @staticmethod
    def detect_crisis_onset(
        crisis_df: pd.DataFrame,
        *,
        horizon_minutes: int = 30,
    ) -> pd.Timestamp:
        """Locate the start of the worst forward drawdown in an event."""
        price_column = "close" if "close" in crisis_df else "price"
        required = {"timestamp", price_column}
        missing = sorted(required.difference(crisis_df.columns))
        if missing:
            raise ValueError(f"crisis_df is missing columns: {missing}")
        frame = crisis_df.sort_values("timestamp", kind="stable").reset_index(drop=True)
        if len(frame) <= horizon_minutes:
            raise ValueError("crisis_df is shorter than the drawdown horizon")
        prices = frame[price_column].to_numpy(dtype=np.float64)
        forward_return = np.full(len(frame), np.nan)
        forward_return[:-horizon_minutes] = (
            prices[horizon_minutes:] / prices[:-horizon_minutes] - 1.0
        )
        onset_index = int(np.nanargmin(forward_return))
        return pd.Timestamp(frame.at[onset_index, "timestamp"])

    @staticmethod
    def _prepare_market_frame(crisis_df: pd.DataFrame) -> pd.DataFrame:
        required = {"timestamp", "obi"}
        missing = sorted(required.difference(crisis_df.columns))
        if missing:
            raise ValueError(f"crisis_df is missing columns: {missing}")
        frame = crisis_df.sort_values("timestamp", kind="stable").reset_index(drop=True).copy()
        if "log_return" not in frame:
            price_column = "close" if "close" in frame else "price"
            if price_column not in frame:
                raise ValueError("crisis_df requires log_return, close, or price")
            frame["log_return"] = np.log(
                frame[price_column].astype(float)
            ).diff().fillna(0.0)
        numeric = frame[["obi", "log_return"]].to_numpy(dtype=np.float64)
        if not np.isfinite(numeric).all():
            raise ValueError("crisis_df contains non-finite market inputs")
        frame["obi"] = frame["obi"].astype(float).clip(-1.0, 1.0)
        return frame

    def _sample_qrw_states(
        self,
        frame: pd.DataFrame,
        *,
        qrw_window: int,
        coin_sensitivity: float,
        max_points: int,
    ) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        if qrw_window < 3:
            raise ValueError("qrw_window must be at least 3")
        if max_points < 3:
            raise ValueError("max_points must be at least 3")
        returns = frame["log_return"].to_numpy(dtype=np.float64)
        obi = frame["obi"].to_numpy(dtype=np.float64)
        rolling_volatility = (
            pd.Series(returns)
            .rolling(qrw_window, min_periods=qrw_window)
            .std(ddof=0)
            .to_numpy()
        )
        volatility_baseline = self.rc.causal_volatility_baseline(
            rolling_volatility
        )
        eligible = np.arange(qrw_window - 1, len(frame))
        if not len(eligible):
            raise ValueError("crisis_df does not contain a complete QRW window")
        if len(eligible) > max_points:
            eligible = np.unique(
                np.linspace(eligible[0], eligible[-1], max_points).round().astype(int)
            )

        probabilities: list[np.ndarray] = []
        features: list[np.ndarray] = []
        records: list[dict[str, Any]] = []
        for index in eligible:
            start = index - qrw_window + 1
            window_returns = returns[start : index + 1]
            window_obi = obi[start : index + 1]
            local_scale = max(float(np.std(window_returns)), 1e-12)
            return_signal = np.tanh(window_returns / local_scale)
            signal = np.clip(0.75 * window_obi + 0.25 * return_signal, -1.0, 1.0)
            walk = QuantumRandomWalk(2 * qrw_window + 3)
            for value in signal:
                walk.step(obi_adaptive_coin(float(value), alpha=coin_sensitivity))
            probability = walk.get_probability()
            amplitude = np.sqrt(probability).astype(np.complex128)
            feature = self.rc.extract_qrw_features([amplitude])[0]
            volatility_ratio = float(
                np.clip(
                    rolling_volatility[index] / volatility_baseline[index],
                    0.25,
                    4.0,
                )
            )
            feature[0] *= volatility_ratio**2
            feature[4] = obi[index]
            probabilities.append(probability)
            features.append(feature)
            records.append(
                {
                    "timestamp": frame.at[index, "timestamp"],
                    "realized_volatility": rolling_volatility[index],
                }
            )
        return (
            np.asarray(probabilities, dtype=np.float64),
            np.asarray(features, dtype=np.float64),
            pd.DataFrame(records),
        )

    @staticmethod
    def _feature_dict(feature: np.ndarray) -> dict[str, float]:
        return {
            "variance": float(feature[0]),
            "skew": float(feature[1]),
            "kurt": float(feature[2]),
            "ent": float(feature[3]),
            "obi": float(feature[4]),
        }

    def extract_fingerprint(
        self,
        crisis_df: pd.DataFrame,
        name: str,
        metadata: dict[str, Any] | None = None,
        *,
        qrw_window: int = 30,
        coin_sensitivity: float = 1.5,
        max_points: int = 240,
    ) -> dict[str, Any]:
        """Extract a probability signature and five QRW feature series."""
        frame = self._prepare_market_frame(crisis_df)
        metadata = dict(metadata or {})
        onset = pd.Timestamp(
            metadata.get("crisis_timestamp", self.detect_crisis_onset(frame))
        )
        probabilities, features, records = self._sample_qrw_states(
            frame,
            qrw_window=qrw_window,
            coin_sensitivity=coin_sensitivity,
            max_points=max_points,
        )
        amplitude_mean = probabilities.mean(axis=0)
        amplitude_mean /= amplitude_mean.sum()

        def closest_feature(minutes_before: int) -> np.ndarray:
            target = onset - pd.Timedelta(minutes=minutes_before)
            deltas = (pd.to_datetime(records["timestamp"], utc=True) - target).abs()
            return features[int(np.argmin(deltas.to_numpy()))]

        price_column = "close" if "close" in frame else "price"
        prices = frame[price_column].to_numpy(dtype=np.float64)
        running_peak = np.maximum.accumulate(prices)
        drawdown = prices / running_peak - 1.0
        timestamp = pd.to_datetime(frame["timestamp"], utc=True)
        metadata.setdefault("date_start", timestamp.min().date().isoformat())
        metadata.setdefault("date_end", timestamp.max().date().isoformat())
        metadata.setdefault("asset", "BTCUSDT")
        metadata.setdefault("source", "Binance Vision 1m klines")
        metadata.setdefault("synthetic", False)
        metadata.setdefault("crisis_type", "historical_selloff")
        metadata["crisis_timestamp"] = onset.isoformat()
        metadata["peak_drawdown_pct"] = float(drawdown.min() * 100.0)
        metadata["duration_hours"] = float(
            (timestamp.max() - timestamp.min()).total_seconds() / 3600.0
        )

        fingerprint: dict[str, Any] = {
            "schema_version": 1,
            "name": str(name),
            "metadata": metadata,
            "qrw_signature": {
                "amplitude_mean": amplitude_mean.tolist(),
                "amplitude_std": probabilities.std(axis=0).tolist(),
                "variance_series": features[:, 0].tolist(),
                "skewness_series": features[:, 1].tolist(),
                "kurtosis_series": features[:, 2].tolist(),
                "entropy_series": features[:, 3].tolist(),
                "obi_series": features[:, 4].tolist(),
                "feature_mean": features.mean(axis=0).tolist(),
                "feature_std": features.std(axis=0).tolist(),
                "timestamps": [pd.Timestamp(value).isoformat() for value in records["timestamp"]],
            },
            "onset_signature": {
                "t_minus_30min": self._feature_dict(closest_feature(30)),
                "t_minus_15min": self._feature_dict(closest_feature(15)),
                "t_minus_5min": self._feature_dict(closest_feature(5)),
            },
            "calibrated_coin": {
                "theta": None,
                "phi": None,
                "calibration_error": None,
                "calibration_date": None,
            },
        }
        self.validate_fingerprint(fingerprint)
        return fingerprint

    @classmethod
    def validate_fingerprint(cls, fingerprint: dict[str, Any]) -> None:
        required = {"name", "metadata", "qrw_signature", "onset_signature", "calibrated_coin"}
        missing = sorted(required.difference(fingerprint))
        if missing:
            raise ValueError(f"fingerprint is missing keys: {missing}")
        signature = fingerprint["qrw_signature"]
        missing_signature = sorted(cls.REQUIRED_SIGNATURE_KEYS.difference(signature))
        if missing_signature:
            raise ValueError(f"QRW signature is missing keys: {missing_signature}")
        amplitude = np.asarray(signature["amplitude_mean"], dtype=np.float64)
        if amplitude.ndim != 1 or len(amplitude) < 3:
            raise ValueError("amplitude_mean must be a one-dimensional distribution")
        if not np.isfinite(amplitude).all() or np.any(amplitude < 0.0):
            raise ValueError("amplitude_mean must be finite and non-negative")
        if not np.isclose(amplitude.sum(), 1.0, atol=1e-8):
            raise ValueError("amplitude_mean must sum to one")
        feature_mean = np.asarray(signature["feature_mean"], dtype=np.float64)
        if feature_mean.shape != (5,) or not np.isfinite(feature_mean).all():
            raise ValueError("feature_mean must contain five finite values")

    def save_fingerprint(
        self,
        name: str,
        fingerprint: dict[str, Any],
        fingerprint_dir: str | Path = "data/track_b/crisis_fingerprints",
    ) -> Path:
        self.validate_fingerprint(fingerprint)
        directory = Path(fingerprint_dir)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{name}.json"
        path.write_text(
            json.dumps(fingerprint, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        self.fingerprints[name] = fingerprint
        return path

    def load_all_fingerprints(
        self,
        fingerprint_dir: str | Path = "data/track_b/crisis_fingerprints",
    ) -> dict[str, dict[str, Any]]:
        self.fingerprints = {}
        directory = Path(fingerprint_dir)
        if not directory.exists():
            return self.fingerprints
        for path in sorted(directory.glob("*.json")):
            fingerprint = json.loads(path.read_text(encoding="utf-8"))
            self.validate_fingerprint(fingerprint)
            self.fingerprints[path.stem] = fingerprint
        return self.fingerprints

    @staticmethod
    def _feature_vector(fingerprint: dict[str, Any]) -> np.ndarray:
        vector = np.asarray(
            fingerprint["qrw_signature"]["feature_mean"], dtype=np.float64
        )
        if vector.shape != (5,) or not np.isfinite(vector).all():
            raise ValueError("fingerprint feature_mean must have five finite values")
        return vector

    @staticmethod
    def _transform_features(features: np.ndarray) -> np.ndarray:
        values = np.asarray(features, dtype=np.float64).reshape(-1)
        if values.shape != (5,) or not np.isfinite(values).all():
            raise ValueError("current_features must contain five finite values")
        return np.array(
            [
                np.log1p(max(values[0], 0.0)),
                values[1],
                np.log1p(max(values[2], 0.0)),
                values[3],
                values[4],
            ],
            dtype=np.float64,
        )

    def compute_similarity(
        self,
        current_features: np.ndarray,
        fingerprint: dict[str, Any],
        method: str = "cosine",
    ) -> float:
        """Return a bounded similarity between the current and stored signature."""
        current = self._transform_features(current_features)
        reference = self._transform_features(self._feature_vector(fingerprint))
        if method == "cosine":
            denominator = float(np.linalg.norm(current) * np.linalg.norm(reference))
            similarity = (
                1.0
                if denominator <= 1e-15 and np.allclose(current, reference)
                else 0.0
                if denominator <= 1e-15
                else 0.5 * (float(current @ reference) / denominator + 1.0)
            )
        elif method == "wasserstein":
            distance = float(wasserstein_distance(current, reference))
            similarity = 1.0 / (1.0 + distance)
        elif method == "combined":
            similarity = 0.6 * self.compute_similarity(
                current_features, fingerprint, "cosine"
            ) + 0.4 * self.compute_similarity(
                current_features, fingerprint, "wasserstein"
            )
        else:
            raise ValueError("method must be cosine, wasserstein, or combined")
        return float(np.clip(similarity, 0.0, 1.0))

    def get_top_similar_crisis(
        self,
        current_features: np.ndarray,
        n: int = 3,
        method: str = "combined",
    ) -> list[dict[str, Any]]:
        if n < 1:
            raise ValueError("n must be positive")
        ranked = sorted(
            (
                (name, self.compute_similarity(current_features, fingerprint, method))
                for name, fingerprint in self.fingerprints.items()
            ),
            key=lambda item: item[1],
            reverse=True,
        )
        return [
            {
                "key": name,
                "name": self.fingerprints[name].get("name", name),
                "similarity": score,
                "metadata": self.fingerprints[name].get("metadata", {}),
            }
            for name, score in ranked[:n]
        ]
