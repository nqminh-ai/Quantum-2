"""A differentiable subordinated quantum random walk, as a PyTorch layer.

The numpy simulator in :mod:`src.models.qrw_core` fits its three parameters with
L-BFGS against one event at a time. That cannot be conditioned on anything: the
coin is a free parameter per event, so nothing maps a pre-onset observation to a
crisis shape.

This module makes the walk a layer. A network can emit ``(theta, phi,
tail_index)`` from whatever it observed before onset, the walk turns them into a
terminal return distribution, and gradients flow back through the unitary
evolution to the encoder. The walk is a sequence of complex matrix products and
shifts, all of which autograd supports.

Why put a quantum walk in the middle of a neural network at all: it is a
three-parameter bottleneck with a physical interpretation, which at the sample
sizes available here -- low hundreds of crisis events -- is the difference
between a model that can be fitted and one that memorizes. An unconstrained
decoder mapping a latent vector to a 101-bin distribution has more free
parameters than there are events.

Everything here is verified against the numpy implementation, which stays the
reference: see tests/test_qrw_torch.py.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn

# The numpy simulator starts from (|0> + i|1>)/sqrt(2), localized at the centre.
INITIAL_COIN_STATE = (1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0))

THETA_RANGE = (0.02, math.pi / 2.0 - 0.02)
PHI_RANGE = (-math.pi, math.pi)
TAIL_RANGE = (0.01, 5.0)


def bounded(raw: Tensor, low: float, high: float) -> Tensor:
    """Map an unconstrained tensor into ``(low, high)``.

    The walk is only defined for ``theta`` in ``(0, pi/2)`` and a positive tail
    index, and a network that can emit anything will emit something invalid
    early in training. Squashing rather than clamping means the gradient decays
    smoothly instead of being exactly zero across a whole half-line, so a unit
    pushed out of range can still come back.

    It is not a guarantee: past ``|raw| ~ 700`` the sigmoid underflows in float64
    and both the value and its gradient sit exactly on the bound. The bounds
    themselves are interior to the walk's domain, so a saturated unit still
    produces a valid coin -- it just stops learning, which is why the encoder
    normalizes its inputs rather than relying on this.
    """
    return low + (high - low) * torch.sigmoid(raw)


class DifferentiableQRW(nn.Module):
    """Subordinated discrete-time quantum walk with autograd support.

    ``n_positions`` must be odd and wide enough that no amplitude reaches the
    boundary within ``n_steps``; the numpy simulator raises in that case, and
    :meth:`boundary_leakage` reports it here so a caller can assert on it rather
    than silently evolving a non-unitary walk.
    """

    def __init__(self, n_positions: int = 101, n_steps: int = 30) -> None:
        super().__init__()
        if n_positions % 2 == 0 or n_positions < 2 * n_steps + 3:
            raise ValueError("n_positions must be odd and at least 2*n_steps + 3")
        self.n_positions = int(n_positions)
        self.n_steps = int(n_steps)
        radius = n_positions // 2
        # Buffers so .to(device) moves them and they are not trained.
        self.register_buffer(
            "normalized_positions",
            (torch.arange(n_positions, dtype=torch.float64) - radius) / max(radius, 1),
        )
        self.register_buffer(
            "step_counts", torch.arange(1, n_steps + 1, dtype=torch.float64)
        )

    @staticmethod
    def coin(theta: Tensor, phi: Tensor) -> Tensor:
        """Return a batch of unitary coins, Hadamard at ``(pi/4, 0)``.

        ``C = [[cos t, e^{i p} sin t], [e^{-i p} sin t, -cos t]]``
        """
        cosine = torch.cos(theta).to(torch.complex128)
        sine = torch.sin(theta).to(torch.complex128)
        phase = torch.exp(1.0j * phi.to(torch.complex128))
        top = torch.stack([cosine, phase * sine], dim=-1)
        bottom = torch.stack([phase.conj() * sine, -cosine], dim=-1)
        return torch.stack([top, bottom], dim=-2)

    def step_laws(self, theta: Tensor, phi: Tensor) -> tuple[Tensor, Tensor]:
        """Return the position law after 1, 2, ... n_steps, plus boundary leakage.

        One walk yields every intermediate law, so the subordinated mixture costs
        one evolution rather than one per component.
        """
        batch = theta.shape[0]
        coin = self.coin(theta, phi)
        psi = torch.zeros(
            batch, 2, self.n_positions,
            dtype=torch.complex128, device=theta.device,
        )
        centre = self.n_positions // 2
        psi[:, 0, centre] = INITIAL_COIN_STATE[0]
        psi[:, 1, centre] = INITIAL_COIN_STATE[1] * 1.0j

        laws = []
        leakage = psi.new_zeros(batch, dtype=torch.float64)
        for _ in range(self.n_steps):
            coined = torch.einsum("bij,bjp->bip", coin, psi)
            # Amplitude that would leave the lattice on this step. The numpy
            # simulator raises on it; here it is measured and returned so the
            # caller can assert the lattice is wide enough.
            leakage = leakage + (
                coined[:, 0, -1].abs() ** 2 + coined[:, 1, 0].abs() ** 2
            )
            # Coin state 0 moves right, coin state 1 moves left. Non-wrapping:
            # a roll would reintroduce the amplitude on the far side.
            up = torch.nn.functional.pad(coined[:, 0, :-1], (1, 0))
            down = torch.nn.functional.pad(coined[:, 1, 1:], (0, 1))
            psi = torch.stack([up, down], dim=1)
            laws.append((psi.abs() ** 2).sum(dim=1))

        stacked = torch.stack(laws, dim=1)
        return stacked / stacked.sum(dim=-1, keepdim=True), leakage

    def activity_weights(self, tail_index: Tensor) -> Tensor:
        """Return ``P(T = k)`` for ``k = 1..n_steps`` under a truncated Pareto.

        ``T`` is the number of price-moving events inside the wall-clock horizon.
        Activity is bursty, so most sub-periods carry few and a minority carry
        many; mixing the walk over that is what gives the terminal law tails a
        fixed-duration walk cannot reach.
        """
        exponent = -(tail_index.unsqueeze(-1) + 1.0)
        weights = self.step_counts.unsqueeze(0) ** exponent
        return weights / weights.sum(dim=-1, keepdim=True)

    def terminal_law(
        self,
        theta: Tensor,
        phi: Tensor,
        tail_index: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Return the subordinated terminal position law and boundary leakage."""
        laws, leakage = self.step_laws(theta, phi)
        weights = self.activity_weights(tail_index)
        mixed = torch.einsum("bk,bkp->bp", weights, laws)
        return mixed / mixed.sum(dim=-1, keepdim=True), leakage

    def terminal_returns(self, slope: Tensor, intercept: Tensor) -> Tensor:
        """Map lattice positions to returns: ``slope * position + intercept``."""
        return (
            slope.unsqueeze(-1) * self.normalized_positions.unsqueeze(0)
            + intercept.unsqueeze(-1)
        )

    def forward(
        self,
        theta: Tensor,
        phi: Tensor,
        tail_index: Tensor,
        slope: Tensor,
        intercept: Tensor,
    ) -> dict[str, Tensor]:
        law, leakage = self.terminal_law(theta, phi, tail_index)
        return {
            "probability": law,
            "returns": self.terminal_returns(slope, intercept),
            "boundary_leakage": leakage,
        }


def crps(probability: Tensor, values: Tensor, observations: Tensor) -> Tensor:
    """Continuous ranked probability score for a discrete predictive law.

    ``CRPS = E|X - y| - 0.5 E|X - X'|`` with ``X, X'`` independent draws from the
    forecast. It is strictly proper, so a model cannot improve it by hedging the
    spread -- which matters here because the failure mode under a squared error
    on VaR alone is a forecast that is sharp and wrong.

    Shapes: ``probability`` and ``values`` are ``(B, P)``; ``observations`` is
    ``(B, M)`` with ``M`` realized returns per event. NaN entries in
    ``observations`` are ignored, so events of different length can be batched.
    """
    mask = torch.isfinite(observations)
    filled = torch.where(mask, observations, torch.zeros_like(observations))
    # E|X - y|, averaged over the observed sample.
    spread_to_data = (
        probability.unsqueeze(1) * (values.unsqueeze(1) - filled.unsqueeze(-1)).abs()
    ).sum(dim=-1)
    counts = mask.sum(dim=1).clamp(min=1)
    first = (spread_to_data * mask).sum(dim=1) / counts
    # 0.5 E|X - X'|, which does not depend on the data.
    pairwise = (values.unsqueeze(-1) - values.unsqueeze(-2)).abs()
    second = 0.5 * torch.einsum(
        "bi,bj,bij->b", probability, probability, pairwise
    )
    return first - second


def tail_weighted_crps(
    probability: Tensor,
    values: Tensor,
    observations: Tensor,
    threshold: Tensor,
) -> Tensor:
    """Threshold-weighted CRPS focused on the lower tail (Gneiting & Ranjan).

    Plain CRPS integrates the Brier score over every threshold, so it is
    dominated by the bulk of the distribution. A risk application is graded on
    VaR95 and ES95, which live in the lowest five percent, and a forecast can win
    on CRPS while placing the tail badly -- which is exactly what the
    unconstrained decoder does here.

    Applying the chaining function ``v(x) = min(x, threshold)`` to both forecast
    and observation keeps the score strictly proper while making everything above
    the threshold indistinguishable, so only the tail is scored.
    """
    limit = threshold.unsqueeze(-1)
    return crps(
        probability,
        torch.minimum(values, limit),
        torch.minimum(observations, limit),
    )


def quantile(
    probability: Tensor,
    values: Tensor,
    level: float | Tensor,
) -> Tensor:
    """Interpolated quantile of a discrete law, matching the numpy estimator.

    The support spacing is ``slope / radius``, which is around a tenth of a
    typical ``|VaR|``, so snapping to a support point would quantize the answer
    at the scale the tolerance is measured on.

    ``level`` may be a scalar or a vector. Expected shortfall integrates the
    quantile function over a grid, and calling this once per grid point put a
    64-iteration Python loop inside every training epoch; the batched form is
    the same computation with the levels moved into a tensor dimension.
    """
    order = torch.argsort(values, dim=-1)
    sorted_values = torch.gather(values, -1, order)
    sorted_probability = torch.gather(probability, -1, order)
    cumulative = torch.cumsum(sorted_probability, dim=-1)
    cumulative = cumulative / cumulative[..., -1:]
    midpoints = cumulative - 0.5 * sorted_probability / cumulative[..., -1:]

    levels = torch.as_tensor(level, dtype=values.dtype, device=values.device)
    scalar = levels.ndim == 0
    target = levels.reshape(1, -1).expand(values.shape[0], -1)
    # Linear interpolation between the two straddling support points.
    upper = torch.searchsorted(midpoints.contiguous(), target.contiguous())
    upper = upper.clamp(1, sorted_values.shape[-1] - 1)
    lower = upper - 1
    x0 = torch.gather(midpoints, -1, lower)
    x1 = torch.gather(midpoints, -1, upper)
    y0 = torch.gather(sorted_values, -1, lower)
    y1 = torch.gather(sorted_values, -1, upper)
    weight = ((target - x0) / (x1 - x0).clamp(min=1e-12)).clamp(0.0, 1.0)
    result = y0 + weight * (y1 - y0)
    return result.squeeze(-1) if scalar else result
