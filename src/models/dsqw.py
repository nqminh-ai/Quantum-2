"""Conditional crisis-scenario forecasters, and the ladder that compares them.

The project has established, on hand-crafted features and a small sample, that
nothing observable before onset predicts the crisis shape. That is a strong
claim tested weakly: fifteen features on thirteen events. This module tests it
properly -- learned representations, a multi-asset sample, and an ablation that
isolates which ingredient is responsible for any result.

Four rungs, all trained on the same target with the same loss, optimizer and
stopping rule, so the only difference between them is the one being tested:

``unconditional``  Learned constants, no input at all. The current deployed
                   protocol, refitted here so the comparison is like for like.
``linear``         Hand-crafted summary statistics into a linear map into the
                   walk's parameters. The published negative result, restated.
``dsqw``           A temporal convolutional encoder into the walk's parameters,
                   with gradients flowing through the unitary evolution.
``direct``         The same encoder emitting a distribution over the same
                   support directly, with no walk in the path.

``dsqw`` against ``unconditional`` asks whether conditioning helps at all.
``dsqw`` against ``linear`` asks whether learned features beat hand-crafted
ones. ``dsqw`` against ``direct`` asks whether the quantum structure earns its
place, or is only a bottleneck that a free decoder would do without.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .qrw_torch import (
    PHI_RANGE,
    TAIL_RANGE,
    THETA_RANGE,
    DifferentiableQRW,
    bounded,
    crps,
    quantile,
    tail_weighted_crps,
)

RUNGS = ("unconditional", "linear", "dsqw", "direct")
# Slope is strictly positive and spans about an order of magnitude across
# events, so it is emitted in log space rather than bounded linearly.
LOG_SLOPE_RANGE = (-4.0, 0.5)
INTERCEPT_RANGE = (-0.05, 0.05)


@dataclass(frozen=True)
class Standardizer:
    """Per-feature mean and scale, fitted on training events only."""

    mean: Tensor
    scale: Tensor

    @classmethod
    def fit(cls, inputs: Tensor) -> "Standardizer":
        flat = inputs.reshape(-1, inputs.shape[-1])
        scale = flat.std(dim=0)
        scale = torch.where(scale > 1e-12, scale, torch.ones_like(scale))
        return cls(mean=flat.mean(dim=0), scale=scale)

    def __call__(self, inputs: Tensor) -> Tensor:
        return (inputs - self.mean) / self.scale


def summary_statistics(inputs: Tensor) -> Tensor:
    """The hand-crafted view: what the fingerprint pipeline reduces a window to.

    Kept deliberately close to the existing precursor signature -- moments of the
    return series plus mean order-book imbalance -- so the ``linear`` rung is a
    fair restatement of the published negative result rather than a straw man.
    """
    returns = inputs[..., 0]
    obi = inputs[..., 1]
    centred = returns - returns.mean(dim=1, keepdim=True)
    variance = centred.pow(2).mean(dim=1)
    deviation = variance.clamp(min=1e-24).sqrt()
    return torch.stack([
        returns.mean(dim=1),
        deviation,
        (centred.pow(3).mean(dim=1)) / deviation.pow(3),
        (centred.pow(4).mean(dim=1)) / deviation.pow(4),
        obi.mean(dim=1),
        obi.std(dim=1),
        inputs[..., 2].mean(dim=1),
        inputs[..., 3].mean(dim=1),
        returns.abs().mean(dim=1),
        torch.log(deviation),
    ], dim=-1)


class TemporalEncoder(nn.Module):
    """Dilated causal convolutions over the pre-onset minute sequence.

    Dilation reaches the whole three-hour window in four layers without the
    parameter count of a recurrent stack, which matters at a couple of hundred
    events. Causal padding is not strictly required -- the whole window is
    observable before onset -- but it keeps the layer reusable for the
    streaming early-warning task, where it is required.
    """

    def __init__(
        self,
        n_features: int = 5,
        width: int = 32,
        latent: int = 32,
        kernel: int = 5,
        dilations: tuple[int, ...] = (1, 2, 4, 8),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        channels = n_features
        self.pads = []
        for dilation in dilations:
            layers.append(
                nn.Conv1d(channels, width, kernel_size=kernel, dilation=dilation)
            )
            self.pads.append((kernel - 1) * dilation)
            channels = width
        self.convolutions = nn.ModuleList(layers)
        self.norms = nn.ModuleList(
            [nn.GroupNorm(1, width) for _ in dilations]
        )
        self.dropout = nn.Dropout(dropout)
        self.project = nn.Linear(3 * width, latent)
        self.latent_dim = latent

    def forward(self, sequence: Tensor) -> Tensor:
        hidden = sequence.transpose(1, 2)
        for convolution, norm, pad in zip(self.convolutions, self.norms, self.pads):
            hidden = nn.functional.pad(hidden, (pad, 0))
            hidden = self.dropout(nn.functional.gelu(norm(convolution(hidden))))
        pooled = torch.cat(
            [hidden.mean(dim=-1), hidden.amax(dim=-1), hidden[..., -1]], dim=-1
        )
        return self.project(pooled)


class ScenarioForecaster(nn.Module):
    """One rung of the ladder. ``rung`` selects what conditions the forecast."""

    def __init__(
        self,
        rung: str,
        *,
        n_features: int = 5,
        n_positions: int = 101,
        n_steps: int = 30,
        latent: int = 32,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if rung not in RUNGS:
            raise ValueError(f"rung must be one of {RUNGS}, got {rung!r}")
        self.rung = rung
        self.walk = DifferentiableQRW(n_positions=n_positions, n_steps=n_steps)

        # Every rung emits log-slope and intercept, so the support of the
        # forecast distribution is produced the same way throughout and the
        # comparison isolates the shape.
        n_shape = n_positions if rung == "direct" else 3
        n_outputs = n_shape + 2

        if rung == "unconditional":
            self.encoder = None
            self.constant = nn.Parameter(torch.zeros(n_outputs, dtype=torch.float64))
            self.head = None
        elif rung == "linear":
            self.encoder = None
            self.constant = None
            self.head = nn.Linear(10, n_outputs)
        else:
            self.encoder = TemporalEncoder(
                n_features=n_features, latent=latent, dropout=dropout
            )
            self.constant = None
            self.head = nn.Sequential(
                nn.Linear(latent, latent), nn.GELU(), nn.Linear(latent, n_outputs)
            )
        self.n_shape = n_shape
        self.to(torch.float64)

    def raw_outputs(self, inputs: Tensor) -> Tensor:
        if self.rung == "unconditional":
            return self.constant.unsqueeze(0).expand(inputs.shape[0], -1)
        if self.rung == "linear":
            return self.head(summary_statistics(inputs))
        return self.head(self.encoder(inputs))

    def forward(self, inputs: Tensor) -> dict[str, Tensor]:
        raw = self.raw_outputs(inputs)
        shape_raw, scale_raw = raw[:, : self.n_shape], raw[:, self.n_shape :]
        slope = torch.exp(bounded(scale_raw[:, 0], *LOG_SLOPE_RANGE))
        intercept = bounded(scale_raw[:, 1], *INTERCEPT_RANGE)
        values = self.walk.terminal_returns(slope, intercept)

        if self.rung == "direct":
            # Same support, same loss, no walk: the control for the QRW itself.
            probability = torch.softmax(shape_raw, dim=-1)
            leakage = probability.new_zeros(probability.shape[0])
            parameters = {}
        else:
            theta = bounded(shape_raw[:, 0], *THETA_RANGE)
            phi = PHI_RANGE[1] * torch.tanh(shape_raw[:, 1])
            tail_index = bounded(shape_raw[:, 2], *TAIL_RANGE)
            probability, leakage = self.walk.terminal_law(theta, phi, tail_index)
            parameters = {"theta": theta, "phi": phi, "tail_index": tail_index}

        return {
            "probability": probability,
            "values": values,
            "slope": slope,
            "intercept": intercept,
            "boundary_leakage": leakage,
            **parameters,
        }


def forecast_risk(
    output: dict[str, Tensor], level: float = 0.05, n_quadrature: int = 64
) -> tuple[Tensor, Tensor]:
    """VaR and ES from a predicted law, matching the numpy estimator's convention."""
    probability, values = output["probability"], output["values"]
    midpoints = (
        torch.arange(n_quadrature, dtype=values.dtype, device=values.device) + 0.5
    ) / n_quadrature
    # VaR and the whole ES quadrature in one batched call: doing it level by
    # level put a 64-iteration Python loop inside every training epoch.
    levels = torch.cat([
        torch.tensor([level], dtype=values.dtype, device=values.device),
        midpoints * level,
    ])
    evaluated = quantile(probability, values, levels)
    var = evaluated[:, 0]
    return var, torch.minimum(evaluated[:, 1:].mean(dim=-1), var)


def scenario_score(
    output: dict[str, Tensor],
    targets: Tensor,
    *,
    weighting: str = "crps",
    level: float = 0.05,
) -> Tensor:
    """Per-event proper score of a predicted law against realized returns.

    ``crps`` grades the whole distribution. ``tail`` grades only the region the
    project reports on: VaR95 and ES95 sit in the lowest five percent, and plain
    CRPS is dominated by the bulk, so a forecast can win on it while placing the
    tail badly. Both are strictly proper, so neither can be gamed by hedging.
    """
    if weighting == "crps":
        return crps(output["probability"], output["values"], targets)
    if weighting == "tail":
        # Threshold at the realized quantile of each event, so the weighting is
        # set by the data rather than by a number chosen after seeing results.
        threshold = torch.quantile(targets, level, dim=-1)
        return tail_weighted_crps(
            output["probability"], output["values"], targets, threshold
        )
    raise ValueError(f"weighting must be 'crps' or 'tail', got {weighting!r}")


def scenario_loss(
    output: dict[str, Tensor],
    targets: Tensor,
    *,
    weighting: str = "crps",
) -> Tensor:
    """Training objective: a proper score plus a hard constraint made soft.

    Amplitude reaching the lattice edge means the walk is no longer unitary, and
    the numpy reference raises there rather than continuing.
    """
    score = scenario_score(output, targets, weighting=weighting)
    return score.mean() + 1e3 * output["boundary_leakage"].mean()
