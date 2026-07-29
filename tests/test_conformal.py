"""Tests for the distribution-free prediction intervals."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.models.conformal import (
    ConformalInterval,
    adaptive_intervals,
    coverage_report,
    exchangeability_diagnostic,
    fit_interval,
    nonconformity,
)


def test_nonconformity_is_symmetric_in_the_ratio() -> None:
    """Over- and under-forecasting by the same factor must score the same."""
    assert nonconformity(np.array([-0.10]), np.array([-0.05]))[0] == pytest.approx(
        nonconformity(np.array([-0.05]), np.array([-0.10]))[0]
    )
    assert nonconformity(np.array([-0.05]), np.array([-0.05]))[0] == pytest.approx(0.0)


def test_nonconformity_rejects_a_zero_magnitude() -> None:
    with pytest.raises(ValueError, match="no log-ratio"):
        nonconformity(np.array([-0.05, 0.0]), np.array([-0.05, -0.05]))


def test_finite_sample_correction_is_applied() -> None:
    """The guarantee comes from ceil((n+1)(1-alpha))/n, not the plain quantile."""
    forecast = np.full(19, -0.05)
    realized = -0.05 * np.exp(np.linspace(0.0, 1.8, 19))
    interval = fit_interval(forecast, realized, alpha=0.1)
    scores = np.sort(nonconformity(forecast, realized))
    rank = math.ceil((len(scores) + 1) * 0.9)
    assert interval.factor == pytest.approx(float(np.exp(scores[rank - 1])))
    # Strictly wider than the uncorrected empirical quantile.
    assert interval.factor >= float(np.exp(np.quantile(scores, 0.9)))


def test_coverage_holds_on_exchangeable_data() -> None:
    """The guarantee, checked by simulation on data that satisfies it."""
    generator = np.random.default_rng(11)
    shortfalls = []
    for _ in range(200):
        realized = -np.exp(generator.normal(-3.0, 0.5, 120))
        forecast = realized * np.exp(generator.normal(0.0, 0.4, 120))
        interval = fit_interval(forecast[:80], realized[:80], alpha=0.1)
        shortfalls.append(
            coverage_report(interval, forecast[80:], realized[80:])[
                "empirical_coverage"
            ]
        )
    # Averaged over calibration draws, coverage must reach the nominal level.
    assert float(np.mean(shortfalls)) >= 0.89


def test_a_tiny_calibration_set_refuses_rather_than_pretending() -> None:
    """Five events cannot certify 99 percent coverage; saying so is the answer."""
    forecast = np.full(5, -0.05)
    realized = np.full(5, -0.06)
    with pytest.raises(ValueError, match="cannot certify"):
        fit_interval(forecast, realized, alpha=0.01)


def test_interval_bounds_straddle_the_forecast_on_the_loss_side() -> None:
    interval = ConformalInterval(alpha=0.1, factor=1.5, calibration_size=20, scores=())
    near, far = interval.bounds(np.array([-0.06]))
    assert near[0] == pytest.approx(-0.04)
    assert far[0] == pytest.approx(-0.09)
    assert near[0] > far[0], "VaR is negative; further means more loss"


def test_relative_width_is_comparable_to_the_project_tolerance() -> None:
    interval = ConformalInterval(alpha=0.1, factor=1.2, calibration_size=30, scores=())
    assert interval.relative_width == pytest.approx(0.2)


def test_covers_is_true_exactly_inside_the_interval() -> None:
    interval = ConformalInterval(alpha=0.1, factor=2.0, calibration_size=20, scores=())
    forecast = np.array([-0.06, -0.06, -0.06])
    realized = np.array([-0.03, -0.06, -0.13])
    assert list(interval.covers(forecast, realized)) == [True, True, False]


def test_alpha_must_be_a_probability() -> None:
    forecast, realized = np.full(10, -0.05), np.full(10, -0.06)
    for alpha in (0.0, 1.0, -0.2, 1.5):
        with pytest.raises(ValueError, match="alpha must be"):
            fit_interval(forecast, realized, alpha=alpha)


def test_exchangeability_diagnostic_finds_a_planted_drift() -> None:
    """The assumption conformal makes, and the drift this project measured."""
    order = np.arange(60, dtype=np.float64)
    drifting = np.linspace(0.1, 0.9, 60) + np.random.default_rng(3).normal(0, 0.02, 60)
    result = exchangeability_diagnostic(drifting, order)
    assert result["spearman_rho"] > 0.8
    assert result["p_value"] < 0.01


def test_exchangeability_diagnostic_is_quiet_on_exchangeable_residuals() -> None:
    order = np.arange(60, dtype=np.float64)
    stable = np.random.default_rng(4).normal(0.5, 0.1, 60)
    assert exchangeability_diagnostic(stable, order)["p_value"] > 0.05


def test_exchangeability_diagnostic_handles_too_few_points() -> None:
    result = exchangeability_diagnostic(np.array([0.1, 0.2]), np.array([0.0, 1.0]))
    assert math.isnan(result["spearman_rho"])
    assert result["events"] == 2


def _drifting_stream(n: int = 140, drift: float = 0.9, seed: int = 5):
    """Later events systematically larger than forecast: the situation measured."""
    generator = np.random.default_rng(seed)
    realized = -np.exp(generator.normal(-3.0, 0.4, n) + np.linspace(0.0, drift, n))
    forecast = -np.exp(generator.normal(-3.0, 0.4, n))
    return forecast, realized


def test_adaptive_conformal_beats_split_on_a_drifting_stream() -> None:
    """The claim, stated as a comparison rather than an absolute threshold.

    Split conformal assumes exchangeability. Under drift it under-covers, and by
    how much depends on the draw -- so the test asserts the ordering, which is
    the property being claimed, across several streams rather than one number
    from one seed.
    """
    shortfalls = []
    for seed in range(6):
        forecast, realized = _drifting_stream(seed=seed)
        half = len(forecast) // 2
        interval = fit_interval(forecast[:half], realized[:half], alpha=0.2)
        split = coverage_report(interval, forecast[half:], realized[half:])[
            "empirical_coverage"
        ]
        adaptive = adaptive_intervals(forecast, realized, alpha=0.2, warmup=20)[
            "empirical_coverage"
        ]
        shortfalls.append((split, adaptive))
    split_coverage = np.array([pair[0] for pair in shortfalls])
    adaptive_coverage = np.array([pair[1] for pair in shortfalls])
    assert split_coverage.mean() < 0.8, "split should miss its nominal level"
    assert adaptive_coverage.mean() > split_coverage.mean() + 0.1
    assert adaptive_coverage.mean() > 0.7


def test_adaptive_conformal_reaches_its_target_when_there_is_no_drift() -> None:
    generator = np.random.default_rng(9)
    realized = -np.exp(generator.normal(-3.0, 0.5, 300))
    forecast = realized * np.exp(generator.normal(0.0, 0.4, 300))
    result = adaptive_intervals(forecast, realized, alpha=0.2, warmup=20)
    assert 0.72 <= result["empirical_coverage"] <= 0.90


def test_a_miss_widens_the_next_interval() -> None:
    """The update rule, checked directly rather than through aggregate coverage."""
    forecast, realized = _drifting_stream(drift=2.5)
    result = adaptive_intervals(forecast, realized, alpha=0.2, warmup=15, step=0.1)
    covered = np.array(result["covered"])
    levels = np.array(result["working_levels"])
    missed = np.flatnonzero(~covered[:-1])
    assert len(missed) > 0
    # After a miss the working alpha falls, which widens the interval.
    assert np.mean(levels[missed + 1] <= levels[missed]) > 0.9


def test_adaptive_conformal_needs_more_events_than_its_warmup() -> None:
    forecast, realized = _drifting_stream(n=10)
    with pytest.raises(ValueError, match="more than 20 events"):
        adaptive_intervals(forecast, realized, alpha=0.2, warmup=20)


def test_adaptive_conformal_validates_its_arguments() -> None:
    forecast, realized = _drifting_stream(n=60)
    for alpha in (0.0, 1.0):
        with pytest.raises(ValueError, match="alpha must be"):
            adaptive_intervals(forecast, realized, alpha=alpha)
    with pytest.raises(ValueError, match="step must be positive"):
        adaptive_intervals(forecast, realized, step=0.0)
    with pytest.raises(ValueError, match="same length"):
        adaptive_intervals(forecast[:-1], realized)
