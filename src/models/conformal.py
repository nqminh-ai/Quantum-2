"""Distribution-free prediction intervals for the crisis risk forecast.

A single number for VaR95 invites the question a jury will ask: how wrong can it
be? Split conformal prediction answers it without assuming anything about the
model or the error distribution -- given a calibration set the model never
trained on, the interval covers the truth with probability at least ``1 - alpha``
in finite samples.

Intervals are multiplicative, built on ``|log(forecast) - log(realized)|``,
because the project grades relative gaps against a 20 percent tolerance. A
multiplicative interval of ``[f/k, f*k]`` is directly comparable to it: if the
90 percent interval needs ``k = 1.6``, the model is 60 percent wide where the
tolerance asks for 20, and that is a sharper statement than a pass count.

**The exchangeability caveat, which is not decoration here.** The guarantee holds
if calibration and test residuals are exchangeable. They are not: crisis severity
drifts with time (Spearman rho +0.44 across the BTCUSDT events, p = 0.036), and
the splits are chronological, so calibration residuals come from an earlier era
than test residuals. :func:`exchangeability_diagnostic` measures the drift that
remains in the residuals so the reported coverage can be read with it rather
than presented as a guarantee it does not have.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import spearmanr


@dataclass(frozen=True)
class ConformalInterval:
    """A fitted multiplicative interval, and the calibration it came from."""

    alpha: float
    factor: float
    calibration_size: int
    scores: tuple[float, ...]

    @property
    def relative_width(self) -> float:
        """The interval as a plus-or-minus fraction, comparable to a tolerance."""
        return self.factor - 1.0

    def bounds(self, forecast: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(nearest, furthest)`` bounds for a loss-valued forecast.

        VaR is negative, so dividing by the factor moves the bound towards zero
        and multiplying moves it further into the loss. They are returned in that
        order rather than as ``(lower, upper)`` to keep the sign convention
        explicit at the call site.
        """
        magnitude = np.abs(np.asarray(forecast, dtype=np.float64))
        sign = np.where(np.asarray(forecast) < 0.0, -1.0, 1.0)
        return sign * magnitude / self.factor, sign * magnitude * self.factor

    def covers(self, forecast: np.ndarray, realized: np.ndarray) -> np.ndarray:
        near, far = self.bounds(forecast)
        low = np.minimum(near, far)
        high = np.maximum(near, far)
        realized = np.asarray(realized, dtype=np.float64)
        return (realized >= low) & (realized <= high)


def nonconformity(forecast: np.ndarray, realized: np.ndarray) -> np.ndarray:
    """Absolute log-ratio between forecast and realized magnitude."""
    forecast = np.abs(np.asarray(forecast, dtype=np.float64))
    realized = np.abs(np.asarray(realized, dtype=np.float64))
    if np.any(forecast <= 0.0) or np.any(realized <= 0.0):
        raise ValueError(
            "multiplicative conformal needs strictly non-zero magnitudes on "
            "both sides; a zero forecast or realization has no log-ratio"
        )
    return np.abs(np.log(forecast) - np.log(realized))


def fit_interval(
    forecast: np.ndarray,
    realized: np.ndarray,
    *,
    alpha: float = 0.1,
) -> ConformalInterval:
    """Calibrate a ``1 - alpha`` multiplicative interval by split conformal.

    The quantile level is ``ceil((n + 1) * (1 - alpha)) / n``, not ``1 - alpha``.
    The correction is what makes the coverage guarantee hold in finite samples
    rather than only asymptotically, and at the sample sizes here -- tens of
    calibration events -- the difference is several percentage points.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be strictly between 0 and 1")
    scores = np.sort(nonconformity(forecast, realized))
    n = len(scores)
    if n < 1:
        raise ValueError("conformal calibration needs at least one event")
    rank = math.ceil((n + 1) * (1.0 - alpha))
    if rank > n:
        # Too few calibration points to certify this level at all. Saying so is
        # the honest outcome; silently returning the maximum score would report
        # a guarantee the sample cannot support.
        raise ValueError(
            f"{n} calibration events cannot certify {1 - alpha:.0%} coverage; "
            f"need at least {math.ceil(1.0 / alpha) - 1 + 1}"
        )
    return ConformalInterval(
        alpha=float(alpha),
        factor=float(np.exp(scores[rank - 1])),
        calibration_size=int(n),
        scores=tuple(float(value) for value in scores),
    )


def exchangeability_diagnostic(
    scores: np.ndarray, order: np.ndarray
) -> dict[str, float]:
    """Measure the trend in residuals that conformal assumes is absent.

    Exchangeability is the one assumption split conformal makes. Chronological
    splits plus a drifting market break it in a specific direction: if residuals
    grow over time, calibration from an earlier era understates the interval a
    later era needs, and realized coverage falls below the nominal level.
    """
    scores = np.asarray(scores, dtype=np.float64)
    order = np.asarray(order, dtype=np.float64)
    if len(scores) != len(order):
        raise ValueError("scores and order must have the same length")
    if len(scores) < 3:
        return {"spearman_rho": float("nan"), "p_value": float("nan"), "events": len(scores)}
    rho, p_value = spearmanr(order, scores)
    return {
        "spearman_rho": float(rho),
        "p_value": float(p_value),
        "events": int(len(scores)),
    }


def adaptive_intervals(
    forecast: np.ndarray,
    realized: np.ndarray,
    *,
    alpha: float = 0.2,
    step: float = 0.05,
    warmup: int = 10,
) -> dict[str, Any]:
    """Adaptive conformal inference over a chronological stream.

    Split conformal needs exchangeability, and this market violates it: crisis
    severity drifts, and a chronological split means calibration residuals come
    from an earlier era than the events being covered. A fixed interval fitted
    once then under-covers exactly when it matters.

    Adaptive conformal (Gibbs and Candes, 2021) fixes the target coverage rather
    than the interval, and moves the working level after every observation:

        alpha_{t+1} = alpha_t + step * (alpha - miss_t)

    A miss widens the next interval, a hit narrows it. Long-run coverage
    converges to ``1 - alpha`` **without** assuming exchangeability, which is the
    property that matters here; the price is that any single interval carries no
    guarantee of its own.

    ``warmup`` events build the first score set and are excluded from the
    reported coverage, since before then there is nothing to calibrate on.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be strictly between 0 and 1")
    if step <= 0.0:
        raise ValueError("step must be positive")
    forecast = np.asarray(forecast, dtype=np.float64)
    realized = np.asarray(realized, dtype=np.float64)
    if len(forecast) != len(realized):
        raise ValueError("forecast and realized must have the same length")
    if len(forecast) <= warmup:
        raise ValueError(
            f"adaptive conformal needs more than {warmup} events, got {len(forecast)}"
        )

    scores = nonconformity(forecast, realized)
    working = float(alpha)
    covered: list[bool] = []
    factors: list[float] = []
    levels: list[float] = []
    for index in range(warmup, len(forecast)):
        history = np.sort(scores[:index])
        # The working level is clipped to what the history can express: with n
        # past scores no level below 1/(n+1) is representable.
        clipped = float(np.clip(working, 1.0 / (len(history) + 1.0), 0.999))
        rank = min(len(history), math.ceil((len(history) + 1) * (1.0 - clipped)))
        factor = float(np.exp(history[rank - 1]))
        hit = bool(scores[index] <= math.log(factor))
        covered.append(hit)
        factors.append(factor)
        levels.append(clipped)
        working = working + step * (alpha - (0.0 if hit else 1.0))

    return {
        "nominal_coverage": 1.0 - alpha,
        "empirical_coverage": float(np.mean(covered)),
        "median_factor": float(np.median(factors)),
        "median_relative_width": float(np.median(factors)) - 1.0,
        "events_scored": len(covered),
        "warmup": int(warmup),
        "step": float(step),
        "covered": covered,
        "factors": factors,
        "working_levels": levels,
    }


def coverage_report(
    interval: ConformalInterval,
    forecast: np.ndarray,
    realized: np.ndarray,
) -> dict[str, float]:
    """Empirical coverage of a fitted interval on held-out events."""
    covered = interval.covers(forecast, realized)
    return {
        "nominal_coverage": 1.0 - interval.alpha,
        "empirical_coverage": float(np.mean(covered)),
        "events": int(len(covered)),
        "interval_factor": interval.factor,
        "relative_width": interval.relative_width,
    }
