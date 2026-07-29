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


def _moments(positions: np.ndarray, probability: np.ndarray) -> tuple[float, float]:
    mean = float(positions @ probability)
    variance = float(((positions - mean) ** 2) @ probability)
    skew = float(((positions - mean) ** 3) @ probability) / variance**1.5
    kurtosis = float(((positions - mean) ** 4) @ probability) / variance**2
    return skew, kurtosis


CRISIS_KURTOSIS_FLOOR = 3.60  # lowest observed across the four events
CRISIS_SKEW_CEILING = -0.47   # least negative observed
# luna_collapse_2022, representative of the three events a constant-duration
# walk cannot represent. Measured on realized 30-minute returns.
DEMANDING_SKEW, DEMANDING_KURTOSIS = -1.56, 4.82


def _reachable(sim: QRWCrisisSimulator, tail_indices) -> list[tuple[float, float]]:
    return [
        _moments(*sim.terminal_position_law(theta, phi, tail))
        for theta in (0.2, 0.5, 0.79, 1.12, 1.4)
        for phi in np.linspace(-np.pi, np.pi, 17)
        for tail in tail_indices
    ]


def test_constant_duration_walk_cannot_reach_severe_crisis_moments() -> None:
    """The limitation that motivated the subordinator, locked in as a test.

    A constant-duration QRW can reach high kurtosis or negative skew, but not
    both at once: its skew saturates near +-1 while kurtosis saturates near 4.
    Events outside that joint region cannot be represented by any affine map of
    it, which is what the pre-subordinator VaR gaps of 49-55% were showing.
    """
    reached = _reachable(simulator(), [None])
    assert not any(
        skew <= DEMANDING_SKEW and kurtosis >= DEMANDING_KURTOSIS
        for skew, kurtosis in reached
    )
    assert max(abs(skew) for skew, _ in reached) < 1.2


def test_subordinated_walk_reaches_severe_crisis_moments() -> None:
    """The subordinator opens the joint region the constant walk cannot."""
    reached = _reachable(simulator(), [0.01, 0.1, 0.3, 0.6, 1.0])
    assert any(
        skew <= DEMANDING_SKEW and kurtosis >= DEMANDING_KURTOSIS
        for skew, kurtosis in reached
    )


def test_subordinated_walk_reaches_crisis_moments() -> None:
    """Mixing over a heavy-tailed activity count restores both moments."""
    sim = simulator()
    skew, kurtosis = _moments(*sim.terminal_position_law(1.12, 1.5, 0.6))
    assert kurtosis > CRISIS_KURTOSIS_FLOOR
    assert skew < CRISIS_SKEW_CEILING


def test_tail_index_controls_kurtosis() -> None:
    """A thinner activity tail must give a thinner terminal law."""
    sim = simulator()
    heavy = _moments(*sim.terminal_position_law(1.12, 1.5, 0.6))[1]
    thin = _moments(*sim.terminal_position_law(1.12, 1.5, 5.0))[1]
    assert heavy > thin


def test_scenario_names_valid() -> None:
    assert {"normal", "mild_stress", "moderate_crash", "severe_crisis"} <= SCENARIOS.keys()


def test_run_scenario_returns_all_keys() -> None:
    result = simulator().run_scenario("severe_crisis", return_scale=SCALE)
    required = {"label", "theta", "phi", "paths", "var_95", "var_99", "es_95", "worst"}
    assert required <= result.keys()


def test_common_random_numbers_across_scenarios() -> None:
    """Scenario comparisons share a stream on purpose; that is variance reduction."""
    sim = simulator()
    first = sim.simulate_crisis_paths(np.pi / 6.0, 0.3, SCALE)
    second = sim.simulate_crisis_paths(np.pi / 6.0, 0.3, SCALE)
    assert np.allclose(first, second)


def test_replication_gives_independent_draws() -> None:
    """An explicit replication index is how to get a Monte Carlo error estimate."""
    sim = simulator()
    base = sim.simulate_crisis_paths(np.pi / 6.0, 0.3, SCALE, replication=0)
    other = sim.simulate_crisis_paths(np.pi / 6.0, 0.3, SCALE, replication=1)
    assert not np.allclose(base, other)


def test_terminal_risk_is_free_of_sampling_noise() -> None:
    """The reason terminal_risk exists.

    Reading VaR off 500 sampled paths carried a standard deviation of about 8%
    of |VaR| against a 20% acceptance tolerance, so the random seed could move a
    pass to a fail. The closed-form value does not depend on a stream at all.
    """
    sim = simulator()
    risk = sim.terminal_risk(np.pi / 6.0, 0.3, SCALE, tail_index=0.5)
    for _ in range(5):
        again = QRWCrisisSimulator(
            n_steps=20, n_paths=300, random_state=999
        ).terminal_risk(np.pi / 6.0, 0.3, SCALE, tail_index=0.5)
        assert again["var"] == pytest.approx(risk["var"])
        assert again["es"] == pytest.approx(risk["es"])


def test_terminal_risk_agrees_with_the_sampled_estimate() -> None:
    """Closed form and Monte Carlo must measure the same thing."""
    sim = QRWCrisisSimulator(n_steps=20, n_paths=40000, random_state=7)
    risk = sim.terminal_risk(np.pi / 6.0, 0.3, SCALE, tail_index=0.5)
    final = sim.simulate_crisis_paths(
        np.pi / 6.0, 0.3, SCALE, tail_index=0.5
    )[:, -1]
    assert risk["var"] == pytest.approx(float(np.quantile(final, 0.05)), abs=0.01)


def test_expected_shortfall_never_exceeds_value_at_risk() -> None:
    sim = simulator()
    for tail_index in (None, 0.05, 0.5, 2.0):
        risk = sim.terminal_risk(np.pi / 5.0, 0.7, SCALE, tail_index=tail_index)
        assert risk["es"] <= risk["var"]


def test_terminal_risk_interpolates_between_lattice_sites() -> None:
    """Snapping to the lattice would quantize VaR at the tolerance's own scale.

    Support spacing is slope/radius. Snapping made several distinct events
    report identical VaR values, so the quantile is interpolated instead.
    """
    sim = simulator()
    positions, _ = sim.terminal_position_law(np.pi / 6.0, 0.3, 0.5)
    support = set(np.round(SCALE.apply(positions), 12))
    off_lattice = 0
    for level in (0.03, 0.05, 0.07, 0.11):
        var = sim.terminal_risk(np.pi / 6.0, 0.3, SCALE, tail_index=0.5, level=level)["var"]
        if round(var, 12) not in support:
            off_lattice += 1
    assert off_lattice > 0


def test_deeper_level_gives_a_worse_loss() -> None:
    sim = simulator()
    shallow = sim.terminal_risk(np.pi / 6.0, 0.3, SCALE, tail_index=0.5, level=0.10)
    deep = sim.terminal_risk(np.pi / 6.0, 0.3, SCALE, tail_index=0.5, level=0.01)
    assert deep["var"] < shallow["var"]


def test_terminal_risk_rejects_an_invalid_level() -> None:
    sim = simulator()
    for level in (0.0, 1.0, -0.1):
        with pytest.raises(ValueError, match="level must be"):
            sim.terminal_risk(np.pi / 6.0, 0.3, SCALE, level=level)


def test_run_scenario_metrics_come_from_the_law_not_the_paths() -> None:
    """run_scenario still returns paths for display, but not for the numbers."""
    sim = simulator()
    result = sim.run_scenario("severe_crisis", return_scale=SCALE)
    expected = sim.terminal_risk(
        result["theta"], result["phi"], SCALE,
        severity=result["severity"], tail_index=result["tail_index"],
    )
    assert result["var_95"] == pytest.approx(expected["var"])
    assert result["es_95"] == pytest.approx(expected["es"])


def test_empirical_risk_matches_terminal_risk_on_a_large_sample() -> None:
    """Both sides of every reported gap must use one estimator."""
    sim = QRWCrisisSimulator(n_steps=20, n_paths=60000, random_state=13)
    model = sim.terminal_risk(np.pi / 6.0, 0.3, SCALE, tail_index=0.5)
    sample = sim.simulate_crisis_paths(
        np.pi / 6.0, 0.3, SCALE, tail_index=0.5
    )[:, -1]
    empirical = sim.empirical_risk(sample)
    assert empirical["var"] == pytest.approx(model["var"], abs=0.01)
    assert empirical["es"] == pytest.approx(model["es"], abs=0.01)


def test_empirical_risk_refuses_an_empty_sample() -> None:
    with pytest.raises(ValueError, match="at least one finite observation"):
        QRWCrisisSimulator(n_steps=20).empirical_risk(np.array([np.nan, np.inf]))
