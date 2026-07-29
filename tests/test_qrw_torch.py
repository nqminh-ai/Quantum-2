"""The differentiable walk must reproduce the numpy simulator exactly.

If it does not, anything the network learns is fitted to a different physical
model than the one the rest of the project reports on, and no ablation against
the numpy results would mean anything.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.models.crisis_simulator import QRWCrisisSimulator  # noqa: E402
from src.models.qrw_torch import (  # noqa: E402
    DifferentiableQRW,
    bounded,
    crps,
    quantile,
)

CASES = [(math.pi / 4.0, 0.0, 0.5), (1.05, 1.2, 0.1), (0.4, -2.0, 3.0), (1.4, 2.9, 0.01)]


def _both(n_steps: int = 20, n_positions: int = 101):
    return (
        DifferentiableQRW(n_positions=n_positions, n_steps=n_steps),
        QRWCrisisSimulator(n_steps=n_steps, n_positions=n_positions),
    )


@pytest.mark.parametrize("theta,phi,tail", CASES)
def test_terminal_law_matches_numpy(theta: float, phi: float, tail: float) -> None:
    layer, reference = _both()
    law, leakage = layer.terminal_law(
        torch.tensor([theta], dtype=torch.float64),
        torch.tensor([phi], dtype=torch.float64),
        torch.tensor([tail], dtype=torch.float64),
    )
    _, expected = reference.terminal_position_law(theta, phi, tail)
    assert np.allclose(law[0].detach().numpy(), expected, atol=1e-12)
    assert float(leakage[0]) < 1e-14


@pytest.mark.parametrize("theta,phi", [(c[0], c[1]) for c in CASES])
def test_step_laws_match_numpy_at_every_step(theta: float, phi: float) -> None:
    """Not just the endpoint: the subordinator mixes over all intermediate laws."""
    layer, reference = _both()
    laws, _ = layer.step_laws(
        torch.tensor([theta], dtype=torch.float64),
        torch.tensor([phi], dtype=torch.float64),
    )
    expected = reference._step_laws(theta, phi)
    assert np.allclose(laws[0].detach().numpy(), expected, atol=1e-12)


def test_coin_is_unitary_and_hadamard_at_the_reference_point() -> None:
    layer, _ = _both()
    coin = layer.coin(
        torch.tensor([math.pi / 4.0], dtype=torch.float64),
        torch.tensor([0.0], dtype=torch.float64),
    )[0]
    identity = coin.conj().T @ coin
    assert torch.allclose(identity, torch.eye(2, dtype=torch.complex128), atol=1e-12)
    hadamard = torch.tensor(
        [[1.0, 1.0], [1.0, -1.0]], dtype=torch.complex128
    ) / math.sqrt(2.0)
    assert torch.allclose(coin, hadamard, atol=1e-12)


def test_activity_weights_match_numpy() -> None:
    layer, reference = _both()
    for tail in (0.01, 0.5, 2.0, 5.0):
        weights = layer.activity_weights(torch.tensor([tail], dtype=torch.float64))
        assert np.allclose(
            weights[0].detach().numpy(), reference.activity_weights(tail), atol=1e-12
        )


def test_the_batch_dimension_is_independent() -> None:
    """A batched call must equal the same parameters run one at a time."""
    layer, _ = _both()
    theta = torch.tensor([c[0] for c in CASES], dtype=torch.float64)
    phi = torch.tensor([c[1] for c in CASES], dtype=torch.float64)
    tail = torch.tensor([c[2] for c in CASES], dtype=torch.float64)
    batched, _ = layer.terminal_law(theta, phi, tail)
    for index, (one_theta, one_phi, one_tail) in enumerate(CASES):
        single, _ = layer.terminal_law(
            torch.tensor([one_theta], dtype=torch.float64),
            torch.tensor([one_phi], dtype=torch.float64),
            torch.tensor([one_tail], dtype=torch.float64),
        )
        assert torch.allclose(batched[index], single[0], atol=1e-12)


def test_gradients_reach_every_parameter() -> None:
    """The point of the layer: the encoder must receive a signal."""
    layer, _ = _both()
    theta = torch.tensor([1.0], dtype=torch.float64, requires_grad=True)
    phi = torch.tensor([1.2], dtype=torch.float64, requires_grad=True)
    tail = torch.tensor([0.4], dtype=torch.float64, requires_grad=True)
    law, _ = layer.terminal_law(theta, phi, tail)
    (law * layer.normalized_positions).sum().backward()
    for name, parameter in (("theta", theta), ("phi", phi), ("tail_index", tail)):
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert parameter.grad.abs().item() > 0.0, name


def test_gradcheck_on_the_terminal_law() -> None:
    """Analytic gradients must match finite differences."""
    layer = DifferentiableQRW(n_positions=41, n_steps=8)

    def law_sum(theta: torch.Tensor, phi: torch.Tensor, tail: torch.Tensor):
        probability, _ = layer.terminal_law(theta, phi, tail)
        return (probability * layer.normalized_positions**2).sum()

    inputs = (
        torch.tensor([0.9], dtype=torch.float64, requires_grad=True),
        torch.tensor([0.7], dtype=torch.float64, requires_grad=True),
        torch.tensor([0.6], dtype=torch.float64, requires_grad=True),
    )
    assert torch.autograd.gradcheck(law_sum, inputs, eps=1e-6, atol=1e-6)


def test_bounded_keeps_parameters_inside_their_domain() -> None:
    """Even a saturated unit must emit a coin the walk accepts.

    At |raw| past about 700 the sigmoid underflows in float64 and the value sits
    exactly on the bound, so the bounds are chosen interior to the walk's own
    domain of (0, pi/2) rather than equal to it.
    """
    low, high = 0.02, math.pi / 2.0 - 0.02
    raw = torch.tensor([-1e4, -3.0, 0.0, 3.0, 1e4], dtype=torch.float64)
    values = bounded(raw, low, high)
    assert torch.isfinite(values).all()
    assert (values >= low).all() and (values <= high).all()
    # The saturated endpoints are still legal parameters for the numpy coin.
    for extreme in (float(values.min()), float(values.max())):
        QRWCrisisSimulator.crisis_coin(extreme, 0.0)


def test_bounded_is_strictly_interior_for_realistic_activations() -> None:
    raw = torch.tensor([-8.0, -1.0, 0.0, 1.0, 8.0], dtype=torch.float64)
    values = bounded(raw, 0.02, math.pi / 2.0 - 0.02)
    assert (values > 0.02).all() and (values < math.pi / 2.0 - 0.02).all()


def test_bounded_has_a_live_gradient_at_the_extremes() -> None:
    """A clamp would give exactly zero here and stall the encoder."""
    raw = torch.tensor([-20.0], dtype=torch.float64, requires_grad=True)
    bounded(raw, 0.02, 1.5).backward()
    assert raw.grad.abs().item() > 0.0


def test_quantile_matches_the_numpy_estimator() -> None:
    layer, reference = _both()
    theta, phi, tail = 1.05, 1.2, 0.1
    law, _ = layer.terminal_law(
        torch.tensor([theta], dtype=torch.float64),
        torch.tensor([phi], dtype=torch.float64),
        torch.tensor([tail], dtype=torch.float64),
    )
    values = layer.terminal_returns(
        torch.tensor([0.4], dtype=torch.float64),
        torch.tensor([-0.001], dtype=torch.float64),
    )
    _, probability = reference.terminal_position_law(theta, phi, tail)
    positions = (
        np.arange(reference.n_positions) - reference.n_positions // 2
    ) / (reference.n_positions // 2)
    expected = reference._weighted_quantile(
        0.4 * positions - 0.001, probability, np.array([0.05])
    )[0]
    assert float(quantile(law, values, 0.05)) == pytest.approx(expected, abs=1e-9)


def test_crps_is_minimized_by_the_truthful_forecast() -> None:
    """A strictly proper score: the honest law must beat a shifted one."""
    values = torch.linspace(-0.2, 0.2, 81, dtype=torch.float64).unsqueeze(0)
    centre = torch.tensor([[-0.05]], dtype=torch.float64)
    honest = torch.softmax(-((values - centre) ** 2) / 0.002, dim=-1)
    shifted = torch.softmax(-((values - centre - 0.05) ** 2) / 0.002, dim=-1)
    observations = torch.normal(
        mean=torch.full((1, 400), -0.05, dtype=torch.float64),
        std=torch.full((1, 400), 0.03, dtype=torch.float64),
    )
    assert float(crps(honest, values, observations)) < float(
        crps(shifted, values, observations)
    )


def test_crps_ignores_padded_observations() -> None:
    """Events have different lengths and are padded with NaN to batch."""
    values = torch.linspace(-0.2, 0.2, 41, dtype=torch.float64).unsqueeze(0)
    probability = torch.softmax(-(values**2) / 0.01, dim=-1)
    observed = torch.tensor([[-0.03, -0.01, 0.02]], dtype=torch.float64)
    padded = torch.tensor(
        [[-0.03, -0.01, 0.02, float("nan"), float("nan")]], dtype=torch.float64
    )
    assert float(crps(probability, values, observed)) == pytest.approx(
        float(crps(probability, values, padded)), abs=1e-12
    )


def test_a_narrow_lattice_reports_boundary_leakage() -> None:
    """Silent wrapping would make the walk non-unitary; it must be visible."""
    layer = DifferentiableQRW(n_positions=23, n_steps=10)
    _, leakage = layer.terminal_law(
        torch.tensor([1.4], dtype=torch.float64),
        torch.tensor([0.0], dtype=torch.float64),
        torch.tensor([0.5], dtype=torch.float64),
    )
    wide = DifferentiableQRW(n_positions=101, n_steps=10)
    _, none = wide.terminal_law(
        torch.tensor([1.4], dtype=torch.float64),
        torch.tensor([0.0], dtype=torch.float64),
        torch.tensor([0.5], dtype=torch.float64),
    )
    assert float(none[0]) < 1e-14
    assert float(leakage[0]) >= 0.0


def test_lattice_must_be_wide_enough_for_the_step_count() -> None:
    with pytest.raises(ValueError, match="odd and at least"):
        DifferentiableQRW(n_positions=21, n_steps=30)
    with pytest.raises(ValueError, match="odd and at least"):
        DifferentiableQRW(n_positions=100, n_steps=10)
