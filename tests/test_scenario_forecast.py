"""Tests for the out-of-sample scenario forecast protocol."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from scripts.scenario_validation import amplification, forecast, precursor_returns
from src.models.crisis_simulator import QRWCrisisSimulator


def _fingerprint(seed: int, precursor_rows: int = 200) -> dict:
    rng = np.random.default_rng(seed)
    calm = rng.normal(-1e-4, 5e-4, precursor_rows)
    crash = rng.normal(-2e-3, 4e-3, 200)
    return {
        "metadata": {"precursor_rows": precursor_rows},
        "realized": {"log_return": np.concatenate([calm, crash]).tolist()},
        "calibrated_coin": {"theta": 1.05, "phi": 1.2, "tail_index": 0.5},
    }


def _simulator() -> QRWCrisisSimulator:
    return QRWCrisisSimulator(n_steps=20, n_paths=300, random_state=5)


def test_precursor_returns_stop_at_onset() -> None:
    fingerprint = _fingerprint(1, precursor_rows=150)
    assert len(precursor_returns(fingerprint)) == 150


def test_forecast_ignores_the_target_post_onset_data() -> None:
    """The guarantee that makes this a forecast rather than a fit.

    Replacing everything after onset with different numbers must not move the
    result. If it does, the protocol is reading data it would not have had.
    """
    simulator = _simulator()
    target = _fingerprint(2)
    analog = _fingerprint(3)
    rows = target["metadata"]["precursor_rows"]

    tampered = copy.deepcopy(target)
    rng = np.random.default_rng(99)
    tampered["realized"]["log_return"][rows:] = rng.normal(
        0.05, 0.05, len(target["realized"]["log_return"]) - rows
    ).tolist()

    for variant in ("raw", "amplified", "amplified_median"):
        base = forecast(
            simulator, target, analog,
            variant=variant, horizon=20, library_amplification=4.0,
        )
        moved = forecast(
            simulator, tampered, analog,
            variant=variant, horizon=20, library_amplification=4.0,
        )
        assert base["var_95"] == pytest.approx(moved["var_95"]), variant
        assert base["es_95"] == pytest.approx(moved["es_95"]), variant


def test_amplification_exceeds_one_when_the_crash_is_larger() -> None:
    """A crisis window is more volatile than its run-up, so the ratio is above 1."""
    assert amplification(_simulator(), _fingerprint(4), 20) > 1.0


def test_amplified_variants_scale_the_forecast() -> None:
    simulator = _simulator()
    target, analog = _fingerprint(5), _fingerprint(6)
    raw = forecast(simulator, target, analog, variant="raw", horizon=20)
    scaled = forecast(
        simulator, target, analog,
        variant="amplified_median", horizon=20, library_amplification=5.0,
    )
    assert scaled["amplification_factor"] == 5.0
    assert scaled["var_95"] < raw["var_95"]


def test_amplified_median_requires_a_library_factor() -> None:
    with pytest.raises(ValueError, match="library amplification"):
        forecast(
            _simulator(), _fingerprint(7), _fingerprint(8),
            variant="amplified_median", horizon=20,
        )
