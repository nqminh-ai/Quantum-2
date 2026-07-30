"""The scoring rule that replaced a broken one has to be the real thing.

The relative gap was retired from primary use because it is not a proper
scoring rule for a quantile and is asymmetric in the direction that matters for
risk. That argument is only worth making if the loss put in its place actually
has the properties claimed for it, so they are pinned here rather than asserted
in a report: minimised at the quantile it targets, and asymmetric in the
prescribed ratio rather than by accident.
"""

from __future__ import annotations

import numpy as np
import pytest

from scripts.robustness_sweep import pinball_loss


def test_the_loss_is_minimised_at_the_quantile_it_targets() -> None:
    """The defining property. Anything else is a different loss."""
    rng = np.random.default_rng(0)
    sample = rng.standard_normal(20_000)[None, :]
    for level in (0.01, 0.05, 0.10, 0.5):
        truth = float(np.quantile(sample, level))
        candidates = truth + np.linspace(-0.5, 0.5, 201)
        losses = pinball_loss(candidates, np.repeat(sample, 201, axis=0), level)
        assert abs(candidates[int(np.argmin(losses))] - truth) < 0.02


def test_at_the_median_it_is_half_the_absolute_error() -> None:
    """A closed form that a sign error cannot survive."""
    realized = np.array([[-3.0, -1.0, 0.5, 2.0]])
    forecast = np.array([0.0])
    expected = 0.5 * np.mean(np.abs(realized - forecast[:, None]))
    assert pinball_loss(forecast, realized, 0.5) == pytest.approx(expected)


def test_overstating_and_understating_are_penalised_in_the_stated_ratio() -> None:
    """At level tau, a shortfall costs (1 - tau) per unit and an excess tau.

    This is the asymmetry the project wants: at VaR99 an understated loss is
    penalised 99 times harder than an overstated one of the same size.
    """
    realized = np.zeros((1, 1))
    level = 0.01
    understated = pinball_loss(np.array([0.1]), realized, level)[0]
    overstated = pinball_loss(np.array([-0.1]), realized, level)[0]
    assert understated / overstated == pytest.approx((1 - level) / level)


def test_a_perfect_forecast_of_a_constant_costs_nothing() -> None:
    assert pinball_loss(np.array([2.0]), np.full((1, 8), 2.0), 0.05) == pytest.approx(0.0)


def test_the_loss_is_never_negative() -> None:
    rng = np.random.default_rng(1)
    realized = rng.standard_normal((17, 150))
    forecast = rng.standard_normal(17) * 3.0
    for level in (0.01, 0.05, 0.10):
        assert (pinball_loss(forecast, realized, level) >= 0.0).all()


def test_each_event_is_scored_against_its_own_returns_only() -> None:
    """Vectorising across events must not mix rows.

    A broadcast written the wrong way round scores every forecast against every
    event and still returns an array of the right shape.
    """
    rng = np.random.default_rng(2)
    realized = rng.standard_normal((6, 40))
    forecast = rng.standard_normal(6)
    vectorised = pinball_loss(forecast, realized, 0.05)
    one_at_a_time = np.array([
        pinball_loss(forecast[index:index + 1], realized[index:index + 1], 0.05)[0]
        for index in range(len(forecast))
    ])
    assert vectorised == pytest.approx(one_at_a_time)


def test_the_relative_gap_it_replaced_cannot_punish_understatement() -> None:
    """The defect that demoted the old metric, stated as an executable fact.

    An arm forecasting no loss at all scores 1.0; one overstating by a factor of
    three scores 2.0. Ranked by this, predicting zero risk beats being wrong in
    the safe direction, which is why GARCH won at VaR99 while understating the
    realised loss by 3.4 times.
    """
    realized = -0.09
    relative_gap = lambda forecast: abs(forecast - realized) / abs(realized)
    assert relative_gap(0.0) == pytest.approx(1.0)
    assert relative_gap(3 * realized) == pytest.approx(2.0)
    assert relative_gap(0.0) < relative_gap(3 * realized)
