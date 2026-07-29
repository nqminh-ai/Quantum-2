"""Track B Phase 1 QRW volatility-regime classifier."""

from __future__ import annotations

import pickle
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import logsumexp
from sklearn.preprocessing import StandardScaler

from .coin_operators import obi_adaptive_coin
from .gaussian_hmm import DiagonalGaussianHMM
from .qrw_core import QuantumRandomWalk

# One backend, always. This used to fall back to DiagonalGaussianHMM only when
# hmmlearn was missing, which meant every regime label depended on which optional
# packages happened to be installed. requirements.txt documents why hmmlearn must
# not be added back.
_GaussianHMM = DiagonalGaussianHMM
HMM_BACKEND = "native"


class QRWRegimeClassifier:
    """Classify NORMAL, PRE_CRISIS, and CRISIS QRW observations."""

    FEATURE_NAMES = ("variance", "skewness", "kurtosis", "entropy", "obi")
    REGIME_NAMES = ("NORMAL", "PRE_CRISIS", "CRISIS")
    REGIME_COLORS = {
        "NORMAL": "#00E676",
        "PRE_CRISIS": "#FFB300",
        "CRISIS": "#FF4444",
    }

    def __init__(
        self,
        n_regimes: int = 3,
        n_iter: int = 100,
        *,
        random_state: int = 42,
    ) -> None:
        if n_regimes < 2:
            raise ValueError("n_regimes must be at least 2")
        self.n_regimes = int(n_regimes)
        self.model = _GaussianHMM(
            n_components=self.n_regimes,
            covariance_type="diag",
            n_iter=n_iter,
            random_state=random_state,
        )
        self.scaler = StandardScaler()
        self.backend = HMM_BACKEND
        self._fitted = False
        self._state_to_name: dict[int, str] = {}
        self._ordered_states: list[int] = []

    @staticmethod
    def _probability(amplitude: np.ndarray) -> np.ndarray:
        values = np.asarray(amplitude)
        if values.ndim == 2 and values.shape[0] == 2:
            probability = np.sum(np.abs(values) ** 2, axis=0)
        elif values.ndim == 1:
            probability = np.abs(values) ** 2
        else:
            raise ValueError("each amplitude must have shape (N,) or (2, N)")
        if not np.isfinite(probability).all() or probability.sum() <= 0.0:
            raise ValueError("amplitudes must define a finite non-zero state")
        return probability / probability.sum()

    def extract_qrw_features(
        self,
        amplitude_series: Sequence[np.ndarray],
    ) -> np.ndarray:
        """Return ``[variance, skewness, kurtosis, entropy, OBI]`` per state."""
        features: list[list[float]] = []
        for amplitude in amplitude_series:
            probability = self._probability(amplitude)
            positions = np.arange(len(probability), dtype=np.float64)
            positions -= len(probability) // 2
            mean = float(positions @ probability)
            centered = positions - mean
            variance = float(centered**2 @ probability)
            standard_deviation = float(np.sqrt(max(variance, 0.0)))
            if standard_deviation > 1e-12:
                skewness = float(
                    centered**3 @ probability / standard_deviation**3
                )
                kurtosis = float(
                    centered**4 @ probability / standard_deviation**4
                )
            else:
                skewness = 0.0
                kurtosis = 0.0
            positive = probability > 0.0
            entropy = float(
                -np.sum(probability[positive] * np.log(probability[positive]))
            )
            features.append(
                [variance, skewness, kurtosis, entropy, 0.0]
            )
        return np.asarray(features, dtype=np.float64).reshape(-1, 5)

    @staticmethod
    def add_obi(
        feature_matrix: np.ndarray,
        obi_series: np.ndarray,
    ) -> np.ndarray:
        """Inject order-flow imbalance into feature column five."""
        features = np.asarray(feature_matrix, dtype=np.float64)
        obi = np.asarray(obi_series, dtype=np.float64).reshape(-1)
        if features.ndim != 2 or features.shape[1] != 5:
            raise ValueError("feature_matrix must have shape (T, 5)")
        if len(obi) != len(features):
            raise ValueError("obi_series length must match feature_matrix")
        if not np.isfinite(obi).all():
            raise ValueError("obi_series must contain only finite values")
        result = features.copy()
        result[:, 4] = np.clip(obi, -1.0, 1.0)
        return result

    @staticmethod
    def _regime_names(n_regimes: int) -> list[str]:
        if n_regimes == 2:
            return ["NORMAL", "CRISIS"]
        if n_regimes == 3:
            return list(QRWRegimeClassifier.REGIME_NAMES)
        middle = [f"PRE_CRISIS_{index + 1}" for index in range(n_regimes - 2)]
        return ["NORMAL", *middle, "CRISIS"]

    def _map_states_to_risk(self) -> None:
        means = np.asarray(self.model.means_, dtype=np.float64)
        risk = (
            means[:, 0]
            + 0.50 * np.abs(means[:, 1])
            + 0.50 * means[:, 2]
            - 0.25 * means[:, 3]
            + 0.75 * np.abs(means[:, 4])
        )
        self._ordered_states = np.argsort(risk).astype(int).tolist()
        names = self._regime_names(self.n_regimes)
        self._state_to_name = {
            state: names[rank]
            for rank, state in enumerate(self._ordered_states)
        }

    @staticmethod
    def _validate_features(feature_matrix: np.ndarray) -> np.ndarray:
        features = np.asarray(feature_matrix, dtype=np.float64)
        if features.ndim != 2 or features.shape[1] != 5 or len(features) == 0:
            raise ValueError("feature_matrix must have shape (T, 5)")
        if not np.isfinite(features).all():
            raise ValueError("feature_matrix must contain only finite values")
        return features

    def fit_features(
        self,
        feature_matrix: np.ndarray,
        *,
        lengths: Sequence[int] | None = None,
    ) -> "QRWRegimeClassifier":
        """Fit the HMM without transitions crossing independent events."""
        features = self._validate_features(feature_matrix)
        normalized = self.scaler.fit_transform(features)
        self.model.fit(normalized, lengths=lengths)
        self._map_states_to_risk()
        self._fitted = True
        return self

    def fit(
        self,
        amplitude_series: Sequence[np.ndarray],
        obi_series: np.ndarray | None = None,
        *,
        lengths: Sequence[int] | None = None,
    ) -> "QRWRegimeClassifier":
        features = self.extract_qrw_features(amplitude_series)
        if obi_series is not None:
            features = self.add_obi(features, obi_series)
        return self.fit_features(features, lengths=lengths)

    def _require_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("Call fit() or fit_features() first")

    def _native_filter_step(
        self,
        normalized_feature: np.ndarray,
        previous_posterior: np.ndarray | None = None,
    ) -> np.ndarray:
        """Backend-independent diagonal-Gaussian forward-filter step."""
        value = np.asarray(normalized_feature, dtype=np.float64).reshape(1, -1)
        means = np.asarray(self.model.means_, dtype=np.float64)
        variance = np.asarray(self.model.covars_, dtype=np.float64)
        if variance.ndim == 3:
            variance = np.diagonal(variance, axis1=1, axis2=2)
        variance = np.maximum(variance, 1e-6)
        difference = value[:, None, :] - means[None, :, :]
        emission = -0.5 * (
            np.sum(np.log(2.0 * np.pi * variance), axis=1)[None, :]
            + np.sum(difference**2 / variance[None, :, :], axis=2)
        )[0]
        if previous_posterior is None:
            log_prior = np.log(np.maximum(self.model.startprob_, 1e-300))
        else:
            previous = np.asarray(previous_posterior, dtype=np.float64).reshape(-1)
            if previous.shape != (self.n_regimes,) or not np.isfinite(previous).all():
                raise ValueError(
                    "previous_posterior must contain one finite value per regime"
                )
            previous = np.clip(previous, 0.0, None)
            previous /= max(float(previous.sum()), 1e-300)
            log_prior = logsumexp(
                np.log(np.maximum(previous, 1e-300))[:, None]
                + np.log(np.maximum(self.model.transmat_, 1e-300)),
                axis=0,
            )
        log_posterior = log_prior + emission
        log_posterior -= float(logsumexp(log_posterior))
        return np.exp(log_posterior)

    def filter_proba_features(
        self,
        feature_matrix: np.ndarray,
        *,
        lengths: Sequence[int] | None = None,
    ) -> np.ndarray:
        """Causal forward-filter probabilities ordered by semantic risk."""
        self._require_fitted()
        features = self._validate_features(feature_matrix)
        normalized = self.scaler.transform(features)
        slices = DiagonalGaussianHMM._sequence_slices(len(normalized), lengths)
        native = np.empty((len(normalized), self.n_regimes), dtype=np.float64)
        for sequence in slices:
            previous: np.ndarray | None = None
            for index in range(sequence.start, sequence.stop):
                previous = self._native_filter_step(normalized[index], previous)
                native[index] = previous
        return native[:, self._ordered_states]

    def filter_features(
        self,
        feature_matrix: np.ndarray,
        *,
        lengths: Sequence[int] | None = None,
    ) -> list[str]:
        """Causal regime labels from maximum forward-filter probability."""
        posterior = self.filter_proba_features(feature_matrix, lengths=lengths)
        names = self._regime_names(self.n_regimes)
        return [names[int(index)] for index in np.argmax(posterior, axis=1)]

    def filter_step_features(
        self,
        feature_vector: np.ndarray,
        previous_posterior: np.ndarray | None = None,
    ) -> tuple[str, np.ndarray, np.ndarray]:
        """Filter one observation and return label, semantic and native posterior."""
        self._require_fitted()
        features = self._validate_features(
            np.asarray(feature_vector, dtype=np.float64).reshape(1, -1)
        )
        normalized = self.scaler.transform(features)[0]
        native = self._native_filter_step(normalized, previous_posterior)
        semantic = native[self._ordered_states]
        names = self._regime_names(self.n_regimes)
        label = names[int(np.argmax(semantic))]
        return label, semantic, native

    def predict_features(
        self,
        feature_matrix: np.ndarray,
        *,
        lengths: Sequence[int] | None = None,
    ) -> list[str]:
        """Backward-compatible alias for causal forward filtering."""
        return self.filter_features(feature_matrix, lengths=lengths)

    def smooth_features_offline(
        self,
        feature_matrix: np.ndarray,
        *,
        lengths: Sequence[int] | None = None,
    ) -> list[str]:
        """Offline Viterbi labels; forbidden in backtest and live schemas."""
        self._require_fitted()
        features = self._validate_features(feature_matrix)
        states = self.model.predict(
            self.scaler.transform(features), lengths=lengths
        )
        return [self._state_to_name[int(state)] for state in states]

    def predict_regime(
        self,
        amplitude_series: Sequence[np.ndarray],
        obi_series: np.ndarray | None = None,
        *,
        lengths: Sequence[int] | None = None,
    ) -> list[str]:
        features = self.extract_qrw_features(amplitude_series)
        if obi_series is not None:
            features = self.add_obi(features, obi_series)
        return self.predict_features(features, lengths=lengths)

    def predict_proba_features(
        self,
        feature_matrix: np.ndarray,
        *,
        lengths: Sequence[int] | None = None,
    ) -> np.ndarray:
        """Backward-compatible alias for causal forward filtering."""
        return self.filter_proba_features(feature_matrix, lengths=lengths)

    def smooth_proba_features_offline(
        self,
        feature_matrix: np.ndarray,
        *,
        lengths: Sequence[int] | None = None,
    ) -> np.ndarray:
        """Offline forward-backward posterior; descriptive analysis only."""
        self._require_fitted()
        features = self._validate_features(feature_matrix)
        posterior = self.model.predict_proba(
            self.scaler.transform(features), lengths=lengths
        )
        return posterior[:, self._ordered_states]

    def predict_proba(
        self,
        amplitude_series: Sequence[np.ndarray],
        obi_series: np.ndarray | None = None,
        *,
        lengths: Sequence[int] | None = None,
    ) -> np.ndarray:
        features = self.extract_qrw_features(amplitude_series)
        if obi_series is not None:
            features = self.add_obi(features, obi_series)
        return self.predict_proba_features(features, lengths=lengths)

    def extract_market_features(
        self,
        market_data: pd.DataFrame,
        *,
        qrw_window: int = 30,
        coin_sensitivity: float = 1.5,
    ) -> pd.DataFrame:
        """Build one QRW observation per minute from imported Track B bars.

        Each rolling market window drives a fresh unitary QRW.  Order-flow
        imbalance controls the coin phase; standardized returns provide a
        smaller directional term.  The latent position scale is calibrated by
        trailing realized volatility, preserving the planned relationship
        between QRW variance and market volatility without future leakage.
        """
        required = {"timestamp", "event", "log_return", "obi"}
        missing = sorted(required.difference(market_data.columns))
        if missing:
            raise ValueError(f"market_data is missing columns: {missing}")
        if qrw_window < 3:
            raise ValueError("qrw_window must be at least 3")
        if coin_sensitivity < 0.0 or not np.isfinite(coin_sensitivity):
            raise ValueError("coin_sensitivity must be finite and non-negative")

        rows: list[dict[str, object]] = []
        for event, raw_group in market_data.groupby("event", sort=False):
            group = raw_group.sort_values("timestamp", kind="stable").reset_index(
                drop=True
            )
            returns = group["log_return"].to_numpy(dtype=np.float64)
            obi = np.clip(group["obi"].to_numpy(dtype=np.float64), -1.0, 1.0)
            rolling_volatility = (
                pd.Series(returns)
                .rolling(qrw_window, min_periods=qrw_window)
                .std(ddof=0)
                .to_numpy()
            )
            volatility_baseline = self.causal_volatility_baseline(
                rolling_volatility
            )

            for index in range(qrw_window - 1, len(group)):
                start = index - qrw_window + 1
                window_returns = returns[start : index + 1]
                window_obi = obi[start : index + 1]
                local_scale = max(float(np.std(window_returns)), 1e-12)
                return_signal = np.tanh(window_returns / local_scale)
                signal = np.clip(
                    0.75 * window_obi + 0.25 * return_signal,
                    -1.0,
                    1.0,
                )
                walk = QuantumRandomWalk(2 * qrw_window + 3)
                for value in signal:
                    walk.step(
                        obi_adaptive_coin(
                            float(value), alpha=coin_sensitivity
                        )
                    )
                probability = walk.get_probability()
                amplitude = np.sqrt(probability).astype(np.complex128)
                feature = self.extract_qrw_features([amplitude])[0]
                volatility_ratio = float(
                    np.clip(
                        rolling_volatility[index] / volatility_baseline[index],
                        0.25,
                        4.0,
                    )
                )
                feature[0] *= volatility_ratio**2
                feature[4] = obi[index]
                rows.append(
                    {
                        "timestamp": group.at[index, "timestamp"],
                        "event": event,
                        "event_kind": (
                            group.at[index, "event_kind"]
                            if "event_kind" in group
                            else "unknown"
                        ),
                        "variance": feature[0],
                        "skewness": feature[1],
                        "kurtosis": feature[2],
                        "entropy": feature[3],
                        "obi": feature[4],
                        "realized_volatility": rolling_volatility[index],
                    }
                )
        result = pd.DataFrame(rows)
        if result.empty:
            raise ValueError("market_data does not contain a complete QRW window")
        return result

    @staticmethod
    def causal_volatility_baseline(rolling_volatility: np.ndarray) -> np.ndarray:
        """Trailing median scale using only values strictly before each row."""
        volatility = pd.Series(
            np.asarray(rolling_volatility, dtype=np.float64), dtype="float64"
        )
        positive = volatility.where(np.isfinite(volatility) & (volatility > 0.0))
        previous_median = positive.shift(1).expanding(min_periods=1).median()
        fallback = positive.fillna(1.0)
        baseline = previous_median.fillna(fallback).fillna(1.0)
        return np.maximum(baseline.to_numpy(dtype=np.float64), 1e-12)

    def validate_regime_separation(
        self,
        feature_matrix: np.ndarray,
        regime_labels: Sequence[str],
    ) -> dict[str, dict[str, float | bool]]:
        """Run Welch tests between NORMAL and CRISIS observations."""
        features = self._validate_features(feature_matrix)
        labels = np.asarray(regime_labels, dtype=object)
        if len(labels) != len(features):
            raise ValueError("regime_labels length must match feature_matrix")
        normal = labels == "NORMAL"
        crisis = labels == "CRISIS"
        results: dict[str, dict[str, float | bool]] = {}
        for index, feature_name in enumerate(self.FEATURE_NAMES):
            if normal.sum() < 2 or crisis.sum() < 2:
                statistic, p_value = float("nan"), float("nan")
            else:
                statistic, p_value = stats.ttest_ind(
                    features[normal, index],
                    features[crisis, index],
                    equal_var=False,
                )
            insufficient = bool(normal.sum() < 2 or crisis.sum() < 2)
            results[feature_name] = {
                "t_stat": float(statistic),
                "p_value": float(p_value),
                # An untestable comparison reports NaN rather than a p-value of
                # 1.0, which would read as a real "not significant" result.
                "significant": False if insufficient else bool(p_value < 0.05),
                "insufficient_sample": insufficient,
            }
        return results

    def save(self, path: str | Path) -> Path:
        self._require_fitted()
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("wb") as handle:
            pickle.dump(self, handle)
        return destination

    @classmethod
    def load(cls, path: str | Path) -> "QRWRegimeClassifier":
        with Path(path).open("rb") as handle:
            classifier = pickle.load(handle)
        if not isinstance(classifier, cls):
            raise TypeError("file does not contain a QRWRegimeClassifier")
        return classifier
