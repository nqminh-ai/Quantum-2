"""Track B Phase 5 crisis-simulator tests."""

from __future__ import annotations

import json

import numpy as np
import pytest

from src.models.crisis_simulator import (
    SCENARIOS,
    QRWCrisisSimulator,
    ReturnScale,
)


def simulator() -> QRWCrisisSimulator:
    return QRWCrisisSimulator(n_steps=20, n_paths=300, random_state=11)


def synthetic_fingerprint(sim: QRWCrisisSimulator) -> dict:
    target = sim._run_qrw_deterministic(sim.crisis_coin(np.pi / 6.0, 0.3))
    rng = np.random.default_rng(3)
    return {
        "crisis_signature": {"amplitude_mean": target.tolist()},
        "calibrated_coin": {"theta": np.pi / 6.0, "phi": 0.3},
        "realized": {"log_return": rng.normal(-2e-4, 2e-3, 400).tolist()},
        "calibrated_return_scale": SCALE.to_dict(),
    }


SCALE = ReturnScale(
    slope=0.08,
    intercept=-0.01,
    fit_error=0.05,
    horizon_minutes=20,
    n_observations=380,
)


def test_hadamard_is_unitary() -> None:
    coin = simulator().hadamard_coin()
    assert np.allclose(coin.conj().T @ coin, np.eye(2), atol=1e-12)


def test_crisis_coin_unitary() -> None:
    sim = simulator()
    for theta, phi in ((0.1, -1.0), (np.pi / 4.0, 0.0), (1.2, 2.0)):
        coin = sim.crisis_coin(theta, phi)
        assert np.allclose(coin.conj().T @ coin, np.eye(2), atol=1e-12)


def test_normal_coin_matches_hadamard_and_is_symmetric() -> None:
    sim = simulator()
    coin = sim.crisis_coin(np.pi / 4.0, 0.0)
    probability = sim._run_qrw_deterministic(coin)
    assert np.allclose(coin, sim.hadamard_coin())
    assert np.allclose(probability, probability[::-1], atol=1e-12)


def test_biased_coin_produces_asymmetric_distribution() -> None:
    sim = simulator()
    probability = sim._run_qrw_deterministic(sim.crisis_coin(np.pi / 6.0, 0.4))
    assert not np.allclose(probability, probability[::-1], atol=1e-4)


def test_calibrate_returns_tuple() -> None:
    result = simulator().calibrate_from_fingerprint(synthetic_fingerprint(simulator()))
    assert len(result) == 3
    assert all(np.isfinite(result))


def test_calibration_error_below_threshold() -> None:
    sim = simulator()
    _, _, error = sim.calibrate_from_fingerprint(synthetic_fingerprint(sim))
    assert error < 0.1


def test_simulate_paths_shape() -> None:
    paths = simulator().simulate_crisis_paths(np.pi / 6.0, 0.3, SCALE)
    assert paths.shape == (300, 20)
    assert np.isfinite(paths).all()


def test_severity_increases_downside_tail() -> None:
    sim = simulator()
    mild = sim.run_scenario("moderate_crash", severity=0.5, return_scale=SCALE)
    severe = sim.run_scenario("moderate_crash", severity=1.8, return_scale=SCALE)
    assert severe["var_95"] < mild["var_95"]


def test_return_scale_tracks_realized_volatility() -> None:
    """VaR must follow the data. Doubling realized returns must move it."""
    sim = simulator()
    base = synthetic_fingerprint(sim)
    louder = json.loads(json.dumps(base))
    louder["realized"]["log_return"] = [
        2.0 * value for value in base["realized"]["log_return"]
    ]
    quiet_scale = sim.calibrate_return_scale(base, horizon=20)
    loud_scale = sim.calibrate_return_scale(louder, horizon=20)
    assert loud_scale.slope > 1.5 * quiet_scale.slope

    quiet = sim.run_scenario("moderate_crash", return_scale=quiet_scale)
    loud = sim.run_scenario("moderate_crash", return_scale=loud_scale)
    assert loud["var_95"] < quiet["var_95"]


def test_simulate_requires_a_return_scale() -> None:
    """No magnitude may be assumed; the caller must supply a fitted scale."""
    with pytest.raises(TypeError):
        simulator().simulate_crisis_paths(np.pi / 6.0, 0.3, 0.05)


def test_run_scenario_without_calibrated_library_refuses() -> None:
    """Rather than invent a magnitude, the simulator refuses."""
    with pytest.raises(ValueError, match="calibrate_crisis_library"):
        simulator().run_scenario("moderate_crash", fingerprints={})


def test_return_scale_reports_its_provenance() -> None:
    result = simulator().run_scenario("severe_crisis", return_scale=SCALE)
    scale = result["return_scale"]
    assert scale["method"] == "quantile_regression_v1"
    assert scale["n_observations"] > 0
    assert scale["horizon_minutes"] > 0


def test_scenario_names_valid() -> None:
    assert {"normal", "mild_stress", "moderate_crash", "severe_crisis"} <= SCENARIOS.keys()


def test_run_scenario_returns_all_keys() -> None:
    result = simulator().run_scenario("severe_crisis", return_scale=SCALE)
    required = {"label", "theta", "phi", "paths", "var_95", "var_99", "es_95", "worst"}
    assert required <= result.keys()
