"""Track B Phase 1 tests."""

from __future__ import annotations

import numpy as np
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
