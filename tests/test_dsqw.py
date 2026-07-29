"""Tests for the conditional forecaster ladder and its anti-leakage guarantees."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from scripts.build_ml_dataset import assign_splits  # noqa: E402
from src.models.dsqw import (  # noqa: E402
    RUNGS,
    ScenarioForecaster,
    Standardizer,
    forecast_risk,
    scenario_loss,
    scenario_score,
    summary_statistics,
)


def _batch(n: int = 6, minutes: int = 180, features: int = 5):
    generator = torch.Generator().manual_seed(7)
    inputs = torch.randn(n, minutes, features, generator=generator, dtype=torch.float64)
    targets = (
        torch.randn(n, 150, generator=generator, dtype=torch.float64) * 0.01 - 0.002
    )
    return inputs, targets


@pytest.mark.parametrize("rung", RUNGS)
def test_every_rung_emits_a_normalized_distribution(rung: str) -> None:
    inputs, _ = _batch()
    output = ScenarioForecaster(rung)(inputs)
    total = output["probability"].sum(dim=-1)
    assert torch.allclose(total, torch.ones_like(total), atol=1e-10)
    assert (output["probability"] >= 0.0).all()


@pytest.mark.parametrize("rung", RUNGS)
def test_every_rung_produces_finite_gradients(rung: str) -> None:
    inputs, targets = _batch()
    model = ScenarioForecaster(rung)
    scenario_loss(model(inputs), targets).backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads
    assert all(torch.isfinite(g).all() for g in grads)
    assert sum(float(g.abs().sum()) for g in grads) > 0.0


def test_unconditional_output_does_not_depend_on_the_input() -> None:
    """Rung 0 is the no-information control; if it reads the input it is not one."""
    model = ScenarioForecaster("unconditional")
    first, _ = _batch()
    second = torch.randn_like(first) * 5.0
    assert torch.allclose(
        model(first)["probability"], model(second)["probability"], atol=1e-12
    )


@pytest.mark.parametrize("rung", ("linear", "dsqw", "direct"))
def test_conditional_rungs_do_depend_on_the_input(rung: str) -> None:
    model = ScenarioForecaster(rung)
    first, _ = _batch()
    second = torch.randn_like(first) * 5.0
    assert not torch.allclose(
        model(first)["probability"], model(second)["probability"], atol=1e-8
    )


def test_dsqw_and_direct_share_the_same_support() -> None:
    """The ablation isolates the shape constraint, so the support must match."""
    inputs, _ = _batch()
    torch.manual_seed(0)
    walk = ScenarioForecaster("dsqw")(inputs)
    torch.manual_seed(0)
    free = ScenarioForecaster("direct")(inputs)
    assert walk["values"].shape == free["values"].shape


def test_expected_shortfall_never_exceeds_value_at_risk() -> None:
    inputs, _ = _batch()
    for rung in RUNGS:
        var, es = forecast_risk(ScenarioForecaster(rung)(inputs))
        assert (es <= var + 1e-12).all(), rung


def test_tail_score_only_grades_the_lower_tail() -> None:
    """Changing mass above the threshold must not change the tail score."""
    inputs, targets = _batch()
    model = ScenarioForecaster("dsqw")
    output = model(inputs)
    raised = dict(output)
    # Move the observations far into the upper tail, well above any threshold.
    lifted = targets.clone()
    upper = targets > torch.quantile(targets, 0.5, dim=-1, keepdim=True)
    lifted[upper] = lifted[upper] + 1.0
    base = scenario_score(output, targets, weighting="tail")
    moved = scenario_score(raised, lifted, weighting="tail")
    assert torch.allclose(base, moved, atol=1e-9)


def test_crps_does_grade_the_whole_distribution() -> None:
    """The contrast that makes the tail score worth having."""
    inputs, targets = _batch()
    output = ScenarioForecaster("dsqw")(inputs)
    lifted = targets.clone()
    upper = targets > torch.quantile(targets, 0.5, dim=-1, keepdim=True)
    lifted[upper] = lifted[upper] + 1.0
    assert not torch.allclose(
        scenario_score(output, targets, weighting="crps"),
        scenario_score(output, lifted, weighting="crps"),
        atol=1e-6,
    )


def test_unknown_weighting_is_rejected() -> None:
    inputs, targets = _batch()
    with pytest.raises(ValueError, match="weighting must be"):
        scenario_score(ScenarioForecaster("dsqw")(inputs), targets, weighting="mse")


def test_unknown_rung_is_rejected() -> None:
    with pytest.raises(ValueError, match="rung must be one of"):
        ScenarioForecaster("transformer")


def test_standardizer_uses_only_the_events_it_was_fitted_on() -> None:
    """Fitting on everything would leak the scale of the predicted quantity."""
    train = torch.randn(10, 180, 5, dtype=torch.float64)
    held_out = torch.randn(5, 180, 5, dtype=torch.float64) * 100.0
    fitted = Standardizer.fit(train)
    everything = Standardizer.fit(torch.cat([train, held_out]))
    assert not torch.allclose(fitted.scale, everything.scale)
    normalized = fitted(train).reshape(-1, 5)
    assert torch.allclose(
        normalized.mean(dim=0), torch.zeros(5, dtype=torch.float64), atol=1e-10
    )


def test_standardizer_survives_a_constant_feature() -> None:
    constant = torch.ones(4, 180, 5, dtype=torch.float64)
    assert torch.isfinite(Standardizer.fit(constant)(constant)).all()


def test_summary_statistics_are_finite_for_a_flat_window() -> None:
    """A window with no movement must not produce a NaN skew or kurtosis."""
    flat = torch.zeros(3, 180, 5, dtype=torch.float64)
    assert torch.isfinite(summary_statistics(flat)).all()


def test_splits_never_put_one_date_on_both_sides() -> None:
    """Crises are market-wide: the same date on two assets is one observation.

    BTCUSDT and ETHUSDT crisis severities correlate at r = 0.78 on shared dates,
    so splitting per (asset, event) would leak most of the answer while looking
    like independent events.
    """
    dates = ["2020-03-12"] * 4 + ["2021-05-19"] * 3 + [f"2022-0{i}-01" for i in range(1, 8)]
    assignment = assign_splits(dates, (0.6, 0.2, 0.2))
    by_date: dict[str, set[str]] = {}
    for day in dates:
        by_date.setdefault(day, set()).add(assignment[day])
    assert all(len(splits) == 1 for splits in by_date.values())


def test_splits_are_chronological() -> None:
    dates = [f"20{y:02d}-01-01" for y in range(17, 27)]
    assignment = assign_splits(dates, (0.6, 0.2, 0.2))
    order = {"train": 0, "validation": 1, "test": 2}
    ranks = [order[assignment[day]] for day in sorted(set(dates))]
    assert ranks == sorted(ranks)


def test_splits_cover_every_date_exactly_once() -> None:
    dates = [f"2020-{month:02d}-01" for month in range(1, 13)]
    assignment = assign_splits(dates, (0.6, 0.2, 0.2))
    assert set(assignment) == set(dates)
    assert set(assignment.values()) <= {"train", "validation", "test"}
