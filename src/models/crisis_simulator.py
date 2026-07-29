"""Track B QRW crisis-scenario calibration and path simulation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.optimize import minimize
from scipy.stats import wasserstein_distance

from .qrw_core import QuantumRandomWalk


SCENARIO_CONFIG_PATH = (
    Path(__file__).resolve().parents[2] / "config" / "crisis_scenarios.yaml"
)
QUANTILE_GRID = np.linspace(0.01, 0.99, 99)


def load_scenarios(path: str | Path = SCENARIO_CONFIG_PATH) -> dict[str, dict[str, Any]]:
    """Load the scenario coin presets from versioned configuration."""
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict) or "scenarios" not in config:
        raise ValueError(f"{path} must define a 'scenarios' mapping")
    scenarios = config["scenarios"]
    for name, entry in scenarios.items():
        missing = {"theta", "phi", "label"}.difference(entry)
        if missing:
            raise ValueError(f"scenario {name} is missing {sorted(missing)}")
    return scenarios


SCENARIOS: dict[str, dict[str, Any]] = load_scenarios()


@dataclass(frozen=True)
class ReturnScale:
    """Affine map from lattice position to cumulative log return.

    ``terminal_return = slope * (position / radius) + intercept``

    The QRW fixes the *shape* of the terminal distribution; this map fixes its
    *magnitude*. Both coefficients are fitted to an event's realized returns, so
    every VaR and expected-shortfall figure is traceable to observed data rather
    than to a chosen constant.
    """

    slope: float
    intercept: float
    fit_error: float
    horizon_minutes: int
    n_observations: int
    method: str = "quantile_regression_v1"

    def apply(self, normalized_position: np.ndarray) -> np.ndarray:
        return self.slope * np.asarray(normalized_position) + self.intercept

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ReturnScale":
        return cls(**{key: payload[key] for key in cls.__dataclass_fields__ if key in payload})


class QRWCrisisSimulator:
    """Generate and calibrate crisis scenarios from unitary QRW coins."""

    def __init__(
        self,
        n_steps: int = 50,
        n_paths: int = 500,
        n_positions: int | None = None,
        *,
        random_state: int = 42,
    ) -> None:
        if n_steps < 2 or n_paths < 1:
            raise ValueError("n_steps must be >= 2 and n_paths must be positive")
        minimum_positions = 2 * n_steps + 3
        positions = n_positions or max(101, minimum_positions)
        if positions % 2 == 0:
            positions += 1
        if positions < minimum_positions:
            raise ValueError("n_positions must be at least 2*n_steps + 3")
        self.n_steps = int(n_steps)
        self.n_paths = int(n_paths)
        self.n_positions = int(positions)
        self.random_state = int(random_state)

    @staticmethod
    def hadamard_coin() -> np.ndarray:
        return np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / np.sqrt(2.0)

    @staticmethod
    def crisis_coin(theta: float, phi: float) -> np.ndarray:
        """Return a unitary coin equal to Hadamard at ``(pi/4, 0)``."""
        if not np.isfinite(theta) or not np.isfinite(phi):
            raise ValueError("theta and phi must be finite")
        if not 0.0 < theta < np.pi / 2.0:
            raise ValueError("theta must be in (0, pi/2)")
        cosine = np.cos(theta)
        sine = np.sin(theta)
        phase = np.exp(1.0j * phi)
        return np.array(
            [
                [cosine, phase * sine],
                [phase.conjugate() * sine, -cosine],
            ],
            dtype=np.complex128,
        )

    def _run_qrw_deterministic(
        self,
        coin: np.ndarray,
        *,
        n_steps: int | None = None,
        n_positions: int | None = None,
    ) -> np.ndarray:
        steps = self.n_steps if n_steps is None else int(n_steps)
        positions = self.n_positions if n_positions is None else int(n_positions)
        if positions % 2 == 0 or positions < 2 * steps + 3:
            raise ValueError("QRW lattice must be odd and safely contain all steps")
        walk = QuantumRandomWalk(positions, coin=coin)
        probability = walk.run(steps)
        probability = np.clip(probability, 0.0, None)
        return probability / probability.sum()

    def calibrate_from_fingerprint(
        self,
        fingerprint: dict[str, Any],
    ) -> tuple[float, float, float]:
        """Fit ``theta, phi`` by weighted Wasserstein distance in position space."""
        # Scenario generation deliberately targets the crisis signature: a
        # scenario fitted only to the pre-onset window would not contain a crash.
        target = np.asarray(
            fingerprint["crisis_signature"]["amplitude_mean"], dtype=np.float64
        )
        if target.ndim != 1 or len(target) < 7 or len(target) % 2 == 0:
            raise ValueError("fingerprint amplitude must have an odd length >= 7")
        target = np.clip(target, 0.0, None)
        if target.sum() <= 0.0:
            raise ValueError("fingerprint amplitude cannot be empty")
        target /= target.sum()
        steps = min(self.n_steps, (len(target) - 3) // 2)
        radius = len(target) // 2
        positions = np.arange(len(target), dtype=np.float64) - radius

        def objective(parameters: np.ndarray) -> float:
            coin = self.crisis_coin(float(parameters[0]), float(parameters[1]))
            simulated = self._run_qrw_deterministic(
                coin, n_steps=steps, n_positions=len(target)
            )
            return float(
                wasserstein_distance(
                    positions,
                    positions,
                    u_weights=simulated,
                    v_weights=target,
                )
                / max(radius, 1)
            )

        starts = (
            (np.pi / 4.0, 0.0),
            (np.pi / 6.0, 0.3),
            (np.pi / 8.0, 0.6),
        )
        candidates = []
        bounds = ((0.05, np.pi / 2.0 - 0.05), (-np.pi, np.pi))
        for start in starts:
            result = minimize(
                objective,
                x0=np.asarray(start),
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": 150, "ftol": 1e-10},
            )
            candidates.append(result)
        best = min(candidates, key=lambda candidate: float(candidate.fun))
        if not np.isfinite(best.fun):
            raise RuntimeError("QRW coin calibration did not produce a finite result")
        return float(best.x[0]), float(best.x[1]), float(best.fun)

    @staticmethod
    def horizon_returns(log_return: np.ndarray, horizon: int) -> np.ndarray:
        """Return overlapping cumulative log returns over ``horizon`` bars."""
        values = np.asarray(log_return, dtype=np.float64)
        values = values[np.isfinite(values)]
        if horizon < 1:
            raise ValueError("horizon must be positive")
        if len(values) <= horizon:
            raise ValueError(
                f"need more than {horizon} returns, got {len(values)}"
            )
        cumulative = np.concatenate([[0.0], np.cumsum(values)])
        return cumulative[horizon:] - cumulative[:-horizon]

    def _step_laws(self, theta: float, phi: float) -> np.ndarray:
        """Return the terminal law after 1, 2, ... n_steps in one walk.

        One walk yields every intermediate law, so the subordinated mixture costs
        the same as a single simulation rather than one per component.
        """
        walk = QuantumRandomWalk(
            self.n_positions, coin=self.crisis_coin(theta, phi)
        )
        laws = np.empty((self.n_steps, self.n_positions), dtype=np.float64)
        for index in range(self.n_steps):
            laws[index] = walk.step()
        laws = np.clip(laws, 0.0, None)
        return laws / laws.sum(axis=1, keepdims=True)

    def activity_weights(self, tail_index: float) -> np.ndarray:
        """Return P(T = k) for k = 1..n_steps under a truncated discrete Pareto.

        ``T`` is the number of effective market events inside the wall-clock
        horizon, not the horizon itself. Activity is bursty: most sub-periods
        carry few price-moving events and a minority carry many. A power law over
        ``T`` reproduces that, and mixing QRW laws over it is what gives the
        terminal distribution tails a constant-duration walk cannot have.
        """
        if not np.isfinite(tail_index) or tail_index <= 0.0:
            raise ValueError("tail_index must be finite and positive")
        counts = np.arange(1, self.n_steps + 1, dtype=np.float64)
        weights = counts ** (-(tail_index + 1.0))
        return weights / weights.sum()

    def terminal_position_law(
        self,
        theta: float,
        phi: float,
        tail_index: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return normalized lattice positions and their terminal probabilities.

        With ``tail_index`` the walk is subordinated to a heavy-tailed activity
        count; without it the walk runs for exactly ``n_steps``, which is the
        constant-duration model kept for comparison.
        """
        radius = self.n_positions // 2
        positions = (np.arange(self.n_positions) - radius) / max(radius, 1)
        if tail_index is None:
            probability = self._run_qrw_deterministic(self.crisis_coin(theta, phi))
            return positions, probability
        laws = self._step_laws(theta, phi)
        probability = self.activity_weights(tail_index) @ laws
        return positions, probability / probability.sum()

    def _fit_affine(
        self,
        positions: np.ndarray,
        probability: np.ndarray,
        realized: np.ndarray,
    ) -> tuple[float, float, float]:
        """Fit the affine map by quantile regression; return slope, intercept, W1."""
        simulated_quantiles = self._weighted_quantile(
            positions, probability, QUANTILE_GRID
        )
        realized_quantiles = np.quantile(realized, QUANTILE_GRID)
        design = np.column_stack(
            [simulated_quantiles, np.ones_like(simulated_quantiles)]
        )
        slope, intercept = np.linalg.lstsq(design, realized_quantiles, rcond=None)[0]
        mapped = slope * positions + intercept
        spread = float(np.subtract(*np.quantile(realized, [0.75, 0.25])))
        distance = float(
            wasserstein_distance(mapped, realized, u_weights=probability)
        )
        return float(slope), float(intercept), distance / max(abs(spread), 1e-12)

    def calibrate_scenario(
        self,
        fingerprint: dict[str, Any],
        *,
        horizon: int | None = None,
    ) -> dict[str, Any]:
        """Fit coin and activity tail against an event's realized return law.

        Three shape parameters (theta, phi, tail_index) plus the two affine
        coefficients must reproduce a whole distribution, so the model stays
        falsifiable: a bad fit cannot be hidden by the map.

        This differs from :meth:`calibrate_from_fingerprint`, which matches the
        QRW feature distribution. Matching that does not imply matching returns,
        and returns are what the risk metrics are read from.
        """
        steps = self.n_steps if horizon is None else int(horizon)
        realized = self.horizon_returns(
            fingerprint["realized"]["log_return"], steps
        )
        if len(realized) < 20:
            raise ValueError(
                f"scenario calibration needs at least 20 horizon returns, "
                f"got {len(realized)}"
            )
        radius = self.n_positions // 2
        positions = (np.arange(self.n_positions) - radius) / max(radius, 1)

        def objective(parameters: np.ndarray) -> float:
            theta, phi, tail_index = (float(value) for value in parameters)
            try:
                laws = self._step_laws(theta, phi)
                probability = self.activity_weights(tail_index) @ laws
            except (ValueError, RuntimeError):
                return 1e6
            probability = np.clip(probability, 0.0, None)
            total = probability.sum()
            if not np.isfinite(total) or total <= 0.0:
                return 1e6
            _, _, error = self._fit_affine(
                positions, probability / total, realized
            )
            return error

        # tail_index is allowed down to 0.01: a scan showed the previous 0.1 floor
        # was binding for two events, and a binding arbitrary bound is a defect in
        # the search, not a property of the model.
        bounds = (
            (0.02, np.pi / 2.0 - 0.02),
            (-np.pi, np.pi),
            (0.01, 5.0),
        )
        # The (phi, tail_index) surface is not monotone: the skew of the mixture
        # changes sign as the activity tail thins, so a single start is unsafe.
        starts = (
            (np.pi / 4.0, 0.5, 0.6),
            (np.pi / 6.0, 1.5, 0.6),
            (1.12, 1.5, 1.0),
            (1.12, -1.5, 1.0),
            (np.pi / 8.0, 2.5, 1.8),
        )
        candidates = [
            minimize(
                objective,
                x0=np.asarray(start, dtype=np.float64),
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": 200},
            )
            for start in starts
        ]
        best = min(candidates, key=lambda item: float(item.fun))
        if not np.isfinite(best.fun):
            raise RuntimeError("scenario calibration did not converge")

        theta, phi, tail_index = (float(value) for value in best.x)
        _, probability = self.terminal_position_law(theta, phi, tail_index)
        slope, intercept, error = self._fit_affine(
            positions, probability, realized
        )
        return {
            "theta": theta,
            "phi": phi,
            "tail_index": tail_index,
            "return_scale": ReturnScale(
                slope=slope,
                intercept=intercept,
                fit_error=error,
                horizon_minutes=steps,
                n_observations=int(len(realized)),
                method="subordinated_qrw_joint_v1",
            ),
            "fit_error": error,
        }

    def calibrate_return_scale(
        self,
        fingerprint: dict[str, Any],
        *,
        theta: float | None = None,
        phi: float | None = None,
        tail_index: float | None = None,
        horizon: int | None = None,
    ) -> ReturnScale:
        """Fit the position-to-return map against an event's realized returns.

        The QRW gives a distribution over lattice positions; the event gives a
        distribution over realized ``horizon``-bar cumulative log returns. Both
        are summarized on a common quantile grid and related by ordinary least
        squares, which is exact for an affine map and does not assume normality.

        ``fit_error`` is the Wasserstein distance between the mapped and realized
        distributions, normalized by the realized interquartile range, so it is
        comparable across events of different volatility.
        """
        calibrated = fingerprint.get("calibrated_coin") or {}
        if theta is None:
            theta = calibrated.get("theta")
        if phi is None:
            phi = calibrated.get("phi")
        if theta is None or phi is None:
            raise ValueError(
                "return-scale calibration needs a calibrated coin; run "
                "calibrate_from_fingerprint first or pass theta and phi"
            )
        steps = self.n_steps if horizon is None else int(horizon)
        realized = self.horizon_returns(
            fingerprint["realized"]["log_return"], steps
        )
        if len(realized) < 20:
            raise ValueError(
                f"return-scale calibration needs at least 20 horizon returns, "
                f"got {len(realized)}"
            )

        positions, probability = self.terminal_position_law(
            float(theta), float(phi), tail_index
        )
        slope, intercept, error = self._fit_affine(positions, probability, realized)
        return ReturnScale(
            slope=slope,
            intercept=intercept,
            fit_error=error,
            horizon_minutes=steps,
            n_observations=int(len(realized)),
        )

    @staticmethod
    def _weighted_quantile(
        values: np.ndarray,
        weights: np.ndarray,
        levels: np.ndarray,
    ) -> np.ndarray:
        order = np.argsort(values)
        sorted_values = np.asarray(values)[order]
        sorted_weights = np.asarray(weights)[order]
        cumulative = np.cumsum(sorted_weights)
        cumulative /= cumulative[-1]
        # Midpoint convention keeps the mapping unbiased for a discrete support.
        midpoints = cumulative - 0.5 * sorted_weights / cumulative[-1]
        return np.interp(levels, midpoints, sorted_values)

    @staticmethod
    def empirical_risk(
        sample: np.ndarray,
        *,
        level: float = 0.05,
        n_quadrature: int = 256,
    ) -> dict[str, float]:
        """VaR and ES of an observed sample, matching :meth:`terminal_risk`.

        ES is the average of the quantile function below ``level``, not the mean
        of the observations at or below VaR. Comparing a model computed one way
        against a realization computed the other puts a bias into every gap that
        has nothing to do with the model, so both sides use this.
        """
        values = np.asarray(sample, dtype=np.float64)
        values = values[np.isfinite(values)]
        if not len(values):
            raise ValueError("empirical risk needs at least one finite observation")
        if not 0.0 < level < 1.0:
            raise ValueError("level must be strictly between 0 and 1")
        var = float(np.quantile(values, level))
        midpoints = (np.arange(n_quadrature) + 0.5) / n_quadrature * level
        es = float(np.quantile(values, midpoints).mean())
        return {"var": var, "es": min(es, var)}

    def _effective_coin(
        self,
        theta: float,
        phi: float,
        severity: float,
    ) -> tuple[float, float]:
        """Apply ``severity`` to a coin. Shared so paths and risk cannot drift."""
        if not 0.1 <= severity <= 3.0 or not np.isfinite(severity):
            raise ValueError("severity must be between 0.1 and 3.0")
        return (
            float(
                np.clip(
                    np.pi / 4.0 + (theta - np.pi / 4.0) * severity,
                    0.05,
                    np.pi / 2.0 - 0.05,
                )
            ),
            float(np.clip(phi * severity, -np.pi, np.pi)),
        )

    def terminal_risk(
        self,
        theta: float,
        phi: float,
        return_scale: ReturnScale,
        *,
        severity: float = 1.0,
        tail_index: float | None = None,
        level: float = 0.05,
        n_quadrature: int = 256,
    ) -> dict[str, float]:
        """Return VaR and ES in closed form from the terminal law.

        Sampling paths to read a percentile off them adds error for nothing: the
        Brownian bridge is pinned, so a path's final value is exactly the mapped
        terminal position, and that law is already known as a probability vector.
        Drawing ``n_paths`` samples from it and taking a percentile carried a
        standard deviation of 8% of ``|VaR|`` at 500 paths, against a 20%
        acceptance tolerance, which let the random seed move a pass to a fail.

        The quantile is interpolated across the lattice rather than snapped to a
        support point. The support spacing is ``slope / radius``, around 11% of a
        typical ``|VaR|`` here and far more when ``|VaR|`` is small, so snapping
        would quantize the answer at the scale the tolerance is testing.

        ES is the average of the quantile function below ``level`` by the
        midpoint rule, which is the coherent definition and stays consistent with
        the interpolated VaR.
        """
        if not isinstance(return_scale, ReturnScale):
            raise TypeError("return_scale must be a ReturnScale")
        if not 0.0 < level < 1.0:
            raise ValueError("level must be strictly between 0 and 1")
        if n_quadrature < 2:
            raise ValueError("n_quadrature must be at least 2")
        effective_theta, effective_phi = self._effective_coin(theta, phi, severity)
        positions, probability = self.terminal_position_law(
            effective_theta, effective_phi, tail_index
        )
        returns = return_scale.apply(positions)
        var = float(
            self._weighted_quantile(returns, probability, np.array([level]))[0]
        )
        midpoints = (np.arange(n_quadrature) + 0.5) / n_quadrature * level
        es = float(
            self._weighted_quantile(returns, probability, midpoints).mean()
        )
        return {"var": var, "es": min(es, var)}

    def simulate_crisis_paths(
        self,
        theta: float,
        phi: float,
        return_scale: ReturnScale,
        severity: float = 1.0,
        tail_index: float | None = None,
        replication: int = 0,
    ) -> np.ndarray:
        """Sample cumulative-return paths from a QRW terminal law.

        For VaR and ES use :meth:`terminal_risk` instead: these paths are for
        display, and reading a percentile off a finite sample of a known law only
        adds sampling error.

        ``severity`` moves the coin only. It changes which QRW distribution is
        drawn from, never the magnitude of a lattice step, which stays fixed by
        the calibrated ``return_scale``.
        """
        if not isinstance(return_scale, ReturnScale):
            raise TypeError("return_scale must be a ReturnScale")
        effective_theta, effective_phi = self._effective_coin(theta, phi, severity)
        positions, probability = self.terminal_position_law(
            effective_theta, effective_phi, tail_index
        )
        # replication=0 reuses one stream across scenarios on purpose. Common
        # random numbers make scenario comparisons far less noisy, which is what
        # the comparisons are for. Vary replication to get independent draws for
        # a Monte Carlo error estimate.
        rng = np.random.default_rng(
            np.random.SeedSequence([self.random_state, int(replication)])
        )
        terminal_position = rng.choice(
            positions, size=self.n_paths, p=probability
        )
        terminal_return = return_scale.apply(terminal_position)

        # Brownian bridge pinned to each sampled terminal return. Its volatility
        # is the realized per-bar volatility implied by the calibrated slope.
        bridge_sigma = abs(return_scale.slope) / np.sqrt(self.n_steps)
        innovation = rng.normal(
            0.0, bridge_sigma, size=(self.n_paths, self.n_steps)
        )
        bridge = np.cumsum(innovation, axis=1)
        progress = np.linspace(1.0 / self.n_steps, 1.0, self.n_steps)
        bridge -= bridge[:, -1, None] * progress[None, :]
        paths = bridge + terminal_return[:, None] * progress[None, :]
        return paths.astype(np.float64)

    def resolve_return_scale(
        self,
        fingerprints: dict[str, dict[str, Any]] | None,
        *,
        key: str | None = None,
    ) -> ReturnScale:
        """Return the calibrated scale for one event, or the library median.

        A preset coin has no event of its own, so its magnitude is borrowed from
        the calibrated library. Taking the median rather than a chosen constant
        keeps the number traceable, and the caller can see which events it came
        from via ``ReturnScale.n_observations``.
        """
        if not fingerprints:
            raise ValueError(
                "no calibrated fingerprints available; scenario magnitude cannot "
                "be derived. Run scripts/calibrate_crisis_library.py first."
            )
        if key is not None:
            stored = (fingerprints[key].get("calibrated_return_scale") or {})
            if not stored:
                raise ValueError(
                    f"{key} has no calibrated_return_scale; run "
                    "scripts/calibrate_crisis_library.py"
                )
            return ReturnScale.from_dict(stored)

        available = [
            ReturnScale.from_dict(entry["calibrated_return_scale"])
            for entry in fingerprints.values()
            if entry.get("calibrated_return_scale")
        ]
        if not available:
            raise ValueError(
                "no fingerprint carries a calibrated_return_scale; run "
                "scripts/calibrate_crisis_library.py"
            )
        return ReturnScale(
            slope=float(np.median([item.slope for item in available])),
            intercept=float(np.median([item.intercept for item in available])),
            fit_error=float(np.median([item.fit_error for item in available])),
            horizon_minutes=int(available[0].horizon_minutes),
            n_observations=int(sum(item.n_observations for item in available)),
            method="library_median_v1",
        )

    def run_scenario(
        self,
        scenario_name: str,
        severity: float = 1.0,
        fingerprints: dict[str, dict[str, Any]] | None = None,
        *,
        theta: float | None = None,
        phi: float | None = None,
        return_scale: ReturnScale | None = None,
        replication: int = 0,
    ) -> dict[str, Any]:
        replayed_key: str | None = None
        tail_index: float | None = None
        if theta is not None and phi is not None:
            scenario_theta = float(theta)
            scenario_phi = float(phi)
            label = "Custom coin"
        elif scenario_name in SCENARIOS:
            scenario = SCENARIOS[scenario_name]
            scenario_theta = float(scenario["theta"])
            scenario_phi = float(scenario["phi"])
            label = str(scenario["label"])
        elif fingerprints and scenario_name in fingerprints:
            fingerprint = fingerprints[scenario_name]
            replayed_key = scenario_name
            calibrated = fingerprint.get("calibrated_coin", {})
            if calibrated.get("theta") is None or calibrated.get("phi") is None:
                scenario_theta, scenario_phi, _ = self.calibrate_from_fingerprint(
                    fingerprint
                )
            else:
                scenario_theta = float(calibrated["theta"])
                scenario_phi = float(calibrated["phi"])
                if calibrated.get("tail_index") is not None:
                    tail_index = float(calibrated["tail_index"])
            label = f"Replay {fingerprint.get('name', scenario_name)}"
        else:
            raise ValueError(f"unknown scenario: {scenario_name}")

        if return_scale is None:
            return_scale = self.resolve_return_scale(
                fingerprints, key=replayed_key
            )

        paths = self.simulate_crisis_paths(
            scenario_theta,
            scenario_phi,
            return_scale,
            severity=severity,
            tail_index=tail_index,
            replication=replication,
        )
        final_returns = paths[:, -1]
        # Metrics come from the law, not from the sample drawn for display.
        risk_95 = self.terminal_risk(
            scenario_theta, scenario_phi, return_scale,
            severity=severity, tail_index=tail_index, level=0.05,
        )
        risk_99 = self.terminal_risk(
            scenario_theta, scenario_phi, return_scale,
            severity=severity, tail_index=tail_index, level=0.01,
        )
        var_95 = risk_95["var"]
        var_99 = risk_99["var"]
        es_95 = risk_95["es"]
        return {
            "scenario": scenario_name,
            "label": label,
            "severity": float(severity),
            "theta": scenario_theta,
            "phi": scenario_phi,
            "paths": paths,
            "var_95": var_95,
            "var_99": var_99,
            "es_95": es_95,
            "worst": float(final_returns.min()),
            "tail_index": tail_index,
            "replication": int(replication),
            "return_scale": return_scale.to_dict(),
        }
