"""Track B Phase 1 tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.models.regime_classifier import QRWRegimeClassifier


def make_amplitude(n: int = 61, bias: float = 0.0) -> np.ndarray:
    positions = np.arange(n, dtype=np.float64) - n // 2
    center = -8.0 * bias
    width = 1.5 + 8.0 * bias
    probability = np.exp(-0.5 * ((positions - center) / width) ** 2)
    probability /= probability.sum()
    return np.sqrt(probability).astype(np.complex128)


def training_amplitudes() -> list[np.ndarray]:
    rng = np.random.default_rng(42)
    biases = np.concatenate(
        [
            rng.normal(0.05, 0.015, 20),
            rng.normal(0.40, 0.025, 20),
            rng.normal(0.80, 0.025, 20),
        ]
    )
    return [make_amplitude(bias=float(np.clip(value, 0.0, 0.95))) for value in biases]


def test_feature_extraction_shape() -> None:
    classifier = QRWRegimeClassifier()
    features = classifier.extract_qrw_features([make_amplitude()] * 10)
    assert features.shape == (10, 5)


def test_variance_always_non_negative() -> None:
    classifier = QRWRegimeClassifier()
    features = classifier.extract_qrw_features(
        [make_amplitude(bias=value) for value in (0.0, 0.2, 0.5, 0.8)]
    )
    assert (features[:, 0] >= 0.0).all()


def test_entropy_is_finite_and_non_negative() -> None:
    classifier = QRWRegimeClassifier()
    entropy = classifier.extract_qrw_features([make_amplitude()])[0, 3]
    assert np.isfinite(entropy)
    assert entropy >= 0.0


def test_predict_before_fit_raises() -> None:
    classifier = QRWRegimeClassifier()
    with pytest.raises(RuntimeError, match="fit"):
        classifier.predict_regime([make_amplitude()])


def test_fit_runs_without_error() -> None:
    classifier = QRWRegimeClassifier(n_iter=30).fit(training_amplitudes())
    assert classifier._fitted
    assert classifier.backend in {"hmmlearn", "native"}


def test_predict_returns_valid_labels() -> None:
    amplitudes = training_amplitudes()
    classifier = QRWRegimeClassifier(n_iter=30).fit(amplitudes)
    labels = classifier.predict_regime(amplitudes)
    assert set(labels) == {"NORMAL", "PRE_CRISIS", "CRISIS"}


def test_high_bias_differs_from_low_bias() -> None:
    classifier = QRWRegimeClassifier()
    low, high = classifier.extract_qrw_features(
        [make_amplitude(bias=0.0), make_amplitude(bias=0.8)]
    )
    assert not np.allclose(low, high, atol=1e-3)
    assert high[0] > low[0]


def test_predict_proba_sums_to_one() -> None:
    amplitudes = training_amplitudes()
    classifier = QRWRegimeClassifier(n_iter=30).fit(amplitudes)
    posterior = classifier.predict_proba(amplitudes[:5])
    assert posterior.shape == (5, 3)
    assert np.allclose(posterior.sum(axis=1), 1.0, atol=1e-8)


def test_n_regimes_configurable() -> None:
    classifier = QRWRegimeClassifier(n_regimes=2)
    assert classifier.model.n_components == 2


def test_obi_integration() -> None:
    classifier = QRWRegimeClassifier()
    features = classifier.extract_qrw_features([make_amplitude()] * 5)
    obi = np.array([0.1, 0.2, -0.3, 0.5, -0.1])
    enriched = classifier.add_obi(features, obi)
    assert np.allclose(enriched[:, 4], obi)
    assert np.allclose(features[:, 4], 0.0)


def test_feature_prefix_invariance() -> None:
    rng = np.random.default_rng(2026)
    count = 480
    returns = rng.normal(0.0, 0.0005, count)
    returns[320:] += rng.normal(0.0, 0.01, count - 320)
    frame = pd.DataFrame(
        {
            "timestamp": pd.date_range("2022-01-01", periods=count, freq="min", tz="UTC"),
            "event": "prefix_test",
            "event_kind": "test",
            "log_return": returns,
            "obi": np.tanh(returns * 100.0),
        }
    )
    classifier = QRWRegimeClassifier()
    full = classifier.extract_market_features(frame, qrw_window=20)
    prefix = classifier.extract_market_features(frame.iloc[:300], qrw_window=20)
    comparable = full[full["timestamp"].isin(prefix["timestamp"])].reset_index(drop=True)
    columns = list(classifier.FEATURE_NAMES) + ["realized_volatility"]
    assert np.allclose(
        prefix[columns].to_numpy(),
        comparable[columns].to_numpy(),
        rtol=1e-12,
        atol=1e-12,
    )


def test_online_filter_prefix_invariance() -> None:
    amplitudes = training_amplitudes()
    classifier = QRWRegimeClassifier(n_iter=30).fit(amplitudes)
    features = classifier.extract_qrw_features(amplitudes)
    full = classifier.filter_proba_features(features)
    for end in range(1, len(features) + 1, 7):
        prefix = classifier.filter_proba_features(features[:end])
        assert prefix[-1] == pytest.approx(full[end - 1], abs=1e-12)


def test_train_scaler_not_refit_on_validation() -> None:
    amplitudes = training_amplitudes()
    classifier = QRWRegimeClassifier(n_iter=30).fit(amplitudes)
    mean_before = classifier.scaler.mean_.copy()
    validation = classifier.extract_qrw_features(
        [make_amplitude(bias=0.95), make_amplitude(bias=0.0)]
    )
    classifier.filter_proba_features(validation)
    assert classifier.scaler.mean_ == pytest.approx(mean_before)


def test_sequence_boundary_resets_filter_state() -> None:
    amplitudes = training_amplitudes()
    classifier = QRWRegimeClassifier(n_iter=30).fit(amplitudes)
    features = classifier.extract_qrw_features(amplitudes)
    first = features[:20]
    second = features[20:40]
    combined = classifier.filter_proba_features(
        np.vstack([first, second]), lengths=[len(first), len(second)]
    )
    separate = np.vstack(
        [
            classifier.filter_proba_features(first),
            classifier.filter_proba_features(second),
        ]
    )
    assert combined == pytest.approx(separate, abs=1e-12)


def test_hmm_backend_is_pinned() -> None:
    """Regime labels must not depend on which optional packages are installed."""
    from src.models.regime_classifier import HMM_BACKEND

    assert HMM_BACKEND == "native"


def test_regime_separation_reports_untestable_rather_than_not_significant() -> None:
    """Too few samples must not be reported as a p-value of 1.0."""
    classifier = QRWRegimeClassifier(n_regimes=2, n_iter=5, random_state=0)
    features = np.tile(np.array([1.0, 0.0, 3.0, 2.0, 0.0]), (8, 1))
    features += np.linspace(0.0, 1.0, 8)[:, None]
    classifier.fit_features(features)
    result = classifier.validate_regime_separation(features, ["NORMAL"] * 8)
    variance = result["variance"]
    assert variance["insufficient_sample"] is True
    assert np.isnan(variance["p_value"])
    assert variance["significant"] is False
