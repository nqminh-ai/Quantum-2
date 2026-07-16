"""Track B Phase 5 crisis-simulator tests."""

from __future__ import annotations

import numpy as np

from archive.crisis.models.crisis_simulator import QRWCrisisSimulator, SCENARIOS


def simulator() -> QRWCrisisSimulator:
    return QRWCrisisSimulator(n_steps=20, n_paths=300, random_state=11)


def synthetic_fingerprint(sim: QRWCrisisSimulator) -> dict:
    target = sim._run_qrw_deterministic(sim.crisis_coin(np.pi / 6.0, 0.3))
    return {"qrw_signature": {"amplitude_mean": target.tolist()}}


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
    paths = simulator().simulate_crisis_paths(np.pi / 6.0, 0.3)
    assert paths.shape == (300, 20)
    assert np.isfinite(paths).all()


def test_severity_increases_downside_tail() -> None:
    sim = simulator()
    mild = sim.run_scenario("moderate_crash", severity=0.5)
    severe = sim.run_scenario("moderate_crash", severity=1.8)
    assert severe["var_95"] < mild["var_95"]


def test_scenario_names_valid() -> None:
    assert {"normal", "mild_stress", "moderate_crash", "severe_crisis"} <= SCENARIOS.keys()


def test_run_scenario_returns_all_keys() -> None:
    result = simulator().run_scenario("severe_crisis")
    required = {"label", "theta", "phi", "paths", "var_95", "var_99", "es_95", "worst"}
    assert required <= result.keys()
