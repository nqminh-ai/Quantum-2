"""Track B crisis fingerprint extraction, storage, and comparison."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

from .coin_operators import obi_adaptive_coin
from .qrw_core import QuantumRandomWalk
from .regime_classifier import QRWRegimeClassifier


class CrisisFingerprinter:
    """Build comparable QRW signatures for historical crisis windows.

    Every fingerprint carries two signatures over two different windows, because
    the two consumers have incompatible information requirements:

    ``crisis_signature``
        Spans the whole event window, including the drawdown after onset. The
        scenario simulator needs this: a crisis scenario that omits the crash is
        not a crisis scenario.
    ``precursor_signature``
        Strictly before onset. The early-warning system must use this one, since
        scoring a pre-onset window against a reference that contains post-onset
        data is look-ahead leakage.

    Matching defaults to ``precursor`` so the leak-free path is the default path.
    """

    SCHEMA_VERSION = 2
    SIGNATURE_KINDS = ("crisis", "precursor")
    DEFAULT_MATCH_SIGNATURE = "precursor"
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

    def _signature_payload(
        self,
        frame: pd.DataFrame,
        *,
        qrw_window: int,
        coin_sensitivity: float,
        max_points: int,
    ) -> tuple[dict[str, Any], np.ndarray, pd.DataFrame]:
        """Return one serializable signature plus its raw features and records."""
        probabilities, features, records = self._sample_qrw_states(
            frame,
            qrw_window=qrw_window,
            coin_sensitivity=coin_sensitivity,
            max_points=max_points,
        )
        amplitude_mean = probabilities.mean(axis=0)
        amplitude_mean /= amplitude_mean.sum()
        signature = {
            "amplitude_mean": amplitude_mean.tolist(),
            "amplitude_std": probabilities.std(axis=0).tolist(),
            "variance_series": features[:, 0].tolist(),
            "skewness_series": features[:, 1].tolist(),
            "kurtosis_series": features[:, 2].tolist(),
            "entropy_series": features[:, 3].tolist(),
            "obi_series": features[:, 4].tolist(),
            "feature_mean": features.mean(axis=0).tolist(),
            "feature_std": features.std(axis=0).tolist(),
            "timestamps": [
                pd.Timestamp(value).isoformat() for value in records["timestamp"]
            ],
        }
        return signature, features, records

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
        """Extract the crisis and precursor signatures for one event.

        The precursor window is derived here rather than by the caller so the
        two windows cannot drift apart. Both statistics feeding the QRW features
        are causal, so a value computed on the precursor frame equals the value
        the full frame would produce for the same row.
        """
        frame = self._prepare_market_frame(crisis_df)
        metadata = dict(metadata or {})
        onset = pd.Timestamp(
            metadata.get("crisis_timestamp", self.detect_crisis_onset(frame))
        )
        onset_utc = (
            onset.tz_localize("UTC") if onset.tzinfo is None else onset.tz_convert("UTC")
        )
        observed = pd.to_datetime(frame["timestamp"], utc=True)
        precursor_frame = frame.loc[observed < onset_utc].reset_index(drop=True)
        if len(precursor_frame) < qrw_window + 1:
            raise ValueError(
                f"{name}: only {len(precursor_frame)} pre-onset rows; "
                f"need more than qrw_window={qrw_window}"
            )

        crisis_signature, _, _ = self._signature_payload(
            frame,
            qrw_window=qrw_window,
            coin_sensitivity=coin_sensitivity,
            max_points=max_points,
        )
        precursor_signature, precursor_features, precursor_records = (
            self._signature_payload(
                precursor_frame,
                qrw_window=qrw_window,
                coin_sensitivity=coin_sensitivity,
                max_points=max_points,
            )
        )

        def closest_feature(minutes_before: int) -> np.ndarray:
            # Sampled from the precursor window only: t-30/t-15/t-5 are pre-onset
            # by construction, and searching the full window could otherwise
            # return a post-onset row when pre-onset sampling is sparse.
            target = onset - pd.Timedelta(minutes=minutes_before)
            deltas = (
                pd.to_datetime(precursor_records["timestamp"], utc=True) - target
            ).abs()
            return precursor_features[int(np.argmin(deltas.to_numpy()))]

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

        metadata["precursor_window_end"] = onset_utc.isoformat()
        metadata["precursor_rows"] = int(len(precursor_frame))
        metadata["crisis_window_rows"] = int(len(frame))

        # Carried so the scenario return scale can be fitted from the fingerprint
        # alone. Without this the simulator has no way to know what a move of one
        # lattice site is worth, and the magnitude has to be hard-coded.
        realized_returns = frame["log_return"].to_numpy(dtype=np.float64)

        fingerprint: dict[str, Any] = {
            "schema_version": self.SCHEMA_VERSION,
            "name": str(name),
            "metadata": metadata,
            "crisis_signature": crisis_signature,
            "precursor_signature": precursor_signature,
            "realized": {
                "log_return": realized_returns.tolist(),
                "bar_minutes": 1,
                "window": "crisis",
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
        """Validate both signatures and enforce the precursor causality bound."""
        # Version first: a schema-1 fingerprint must be rejected for carrying the
        # early-warning leak, not for happening to lack a schema-2 key.
        version = fingerprint.get("schema_version")
        if version != cls.SCHEMA_VERSION:
            raise ValueError(
                f"fingerprint schema_version {version!r} is not supported; "
                f"expected {cls.SCHEMA_VERSION}. Rebuild with "
                "scripts/build_crisis_library.py"
            )
        required = {
            "name",
            "metadata",
            "crisis_signature",
            "precursor_signature",
            "realized",
            "onset_signature",
            "calibrated_coin",
        }
        missing = sorted(required.difference(fingerprint))
        if missing:
            raise ValueError(f"fingerprint is missing keys: {missing}")

        for kind in cls.SIGNATURE_KINDS:
            signature = fingerprint[f"{kind}_signature"]
            missing_signature = sorted(
                cls.REQUIRED_SIGNATURE_KEYS.difference(signature)
            )
            if missing_signature:
                raise ValueError(
                    f"{kind} signature is missing keys: {missing_signature}"
                )
            amplitude = np.asarray(signature["amplitude_mean"], dtype=np.float64)
            if amplitude.ndim != 1 or len(amplitude) < 3:
                raise ValueError(
                    f"{kind} amplitude_mean must be a one-dimensional distribution"
                )
            if not np.isfinite(amplitude).all() or np.any(amplitude < 0.0):
                raise ValueError(
                    f"{kind} amplitude_mean must be finite and non-negative"
                )
            if not np.isclose(amplitude.sum(), 1.0, atol=1e-8):
                raise ValueError(f"{kind} amplitude_mean must sum to one")
            feature_mean = np.asarray(signature["feature_mean"], dtype=np.float64)
            if feature_mean.shape != (5,) or not np.isfinite(feature_mean).all():
                raise ValueError(
                    f"{kind} feature_mean must contain five finite values"
                )

        realized = np.asarray(
            fingerprint["realized"].get("log_return", []), dtype=np.float64
        )
        if realized.ndim != 1 or len(realized) < 30:
            raise ValueError(
                "realized.log_return must hold at least 30 one-minute returns"
            )
        if not np.isfinite(realized).all():
            raise ValueError("realized.log_return must be finite")

        onset = fingerprint["metadata"].get("crisis_timestamp")
        if onset is None:
            raise ValueError("fingerprint metadata is missing crisis_timestamp")
        boundary = pd.Timestamp(onset)
        boundary = (
            boundary.tz_localize("UTC")
            if boundary.tzinfo is None
            else boundary.tz_convert("UTC")
        )
        sampled = pd.to_datetime(
            fingerprint["precursor_signature"]["timestamps"], utc=True
        )
        if len(sampled) and sampled.max() >= boundary:
            raise ValueError(
                "precursor signature contains a sample at or after onset "
                f"({sampled.max().isoformat()} >= {boundary.isoformat()}); "
                "this would leak the future into early-warning matching"
            )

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

    @classmethod
    def _feature_vector(
        cls,
        fingerprint: dict[str, Any],
        which: str = DEFAULT_MATCH_SIGNATURE,
    ) -> np.ndarray:
        if which not in cls.SIGNATURE_KINDS:
            raise ValueError(
                f"which must be one of {cls.SIGNATURE_KINDS}, got {which!r}"
            )
        vector = np.asarray(
            fingerprint[f"{which}_signature"]["feature_mean"], dtype=np.float64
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
        *,
        which: str = DEFAULT_MATCH_SIGNATURE,
    ) -> float:
        """Return a bounded similarity between the current and stored signature.

        ``which`` defaults to ``precursor``: comparing a live pre-crisis state
        against a reference that contains post-onset data is look-ahead leakage.
        """
        current = self._transform_features(current_features)
        reference = self._transform_features(
            self._feature_vector(fingerprint, which)
        )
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
                current_features, fingerprint, "cosine", which=which
            ) + 0.4 * self.compute_similarity(
                current_features, fingerprint, "wasserstein", which=which
            )
        else:
            raise ValueError("method must be cosine, wasserstein, or combined")
        return float(np.clip(similarity, 0.0, 1.0))

    def get_top_similar_crisis(
        self,
        current_features: np.ndarray,
        n: int = 3,
        method: str = "combined",
        *,
        which: str = DEFAULT_MATCH_SIGNATURE,
        exclude: Iterable[str] = (),
    ) -> list[dict[str, Any]]:
        """Rank stored fingerprints against one live feature vector.

        ``exclude`` drops fingerprints by library key. Backtests must pass the
        event under evaluation, otherwise each event is scored against a
        reference built from its own data.
        """
        if n < 1:
            raise ValueError("n must be positive")
        excluded = frozenset(exclude)
        ranked = sorted(
            (
                (
                    name,
                    self.compute_similarity(
                        current_features, fingerprint, method, which=which
                    ),
                )
                for name, fingerprint in self.fingerprints.items()
                if name not in excluded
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
