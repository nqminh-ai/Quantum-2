"""Track B QRW crisis-scenario calibration and path simulation."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.stats import wasserstein_distance

from .qrw_core import QuantumRandomWalk


SCENARIOS: dict[str, dict[str, float | str]] = {
    "normal": {
        "theta": np.pi / 4.0,
        "phi": 0.0,
        "label": "Thị trường bình thường",
    },
    "mild_stress": {
        "theta": np.pi / 5.0,
        "phi": 0.12,
        "label": "Căng thẳng nhẹ",
    },
    "moderate_crash": {
        "theta": np.pi / 6.0,
        "phi": 0.30,
        "label": "Sụt giảm vừa",
    },
    "severe_crisis": {
        "theta": np.pi / 8.0,
        "phi": 0.50,
        "label": "Khủng hoảng nghiêm trọng",
    },
}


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

    def simulate_crisis_paths(
        self,
        theta: float,
        phi: float,
        severity: float = 1.0,
    ) -> np.ndarray:
        """Sample smooth cumulative-return paths from a QRW terminal law."""
        if not 0.1 <= severity <= 3.0 or not np.isfinite(severity):
            raise ValueError("severity must be between 0.1 and 3.0")
        effective_theta = float(
            np.clip(
                np.pi / 4.0 + (theta - np.pi / 4.0) * severity,
                0.05,
                np.pi / 2.0 - 0.05,
            )
        )
        effective_phi = float(np.clip(phi * severity, -np.pi, np.pi))
        probability = self._run_qrw_deterministic(
            self.crisis_coin(effective_theta, effective_phi)
        )
        latent_positions = np.arange(self.n_positions) - self.n_positions // 2
        rng = np.random.default_rng(self.random_state)
        terminal_position = rng.choice(
            latent_positions, size=self.n_paths, p=probability
        )
        radius = self.n_positions // 2
        stress = max(0.0, (np.pi / 4.0 - effective_theta) / (np.pi / 4.0))
        stress += abs(effective_phi) / np.pi
        scale = 0.015 + 0.035 * stress * severity
        downside_drift = 0.025 * stress * severity
        terminal_return = terminal_position / max(radius, 1) * scale - downside_drift

        innovation = rng.normal(
            0.0,
            scale / np.sqrt(self.n_steps),
            size=(self.n_paths, self.n_steps),
        )
        bridge = np.cumsum(innovation, axis=1)
        progress = np.linspace(1.0 / self.n_steps, 1.0, self.n_steps)
        bridge -= bridge[:, -1, None] * progress[None, :]
        paths = bridge + terminal_return[:, None] * progress[None, :]
        return paths.astype(np.float64)

    def run_scenario(
        self,
        scenario_name: str,
        severity: float = 1.0,
        fingerprints: dict[str, dict[str, Any]] | None = None,
        *,
        theta: float | None = None,
        phi: float | None = None,
    ) -> dict[str, Any]:
        if theta is not None and phi is not None:
            scenario_theta = float(theta)
            scenario_phi = float(phi)
            label = "Kịch bản tùy chỉnh"
        elif scenario_name in SCENARIOS:
            scenario = SCENARIOS[scenario_name]
            scenario_theta = float(scenario["theta"])
            scenario_phi = float(scenario["phi"])
            label = str(scenario["label"])
        elif fingerprints and scenario_name in fingerprints:
            fingerprint = fingerprints[scenario_name]
            calibrated = fingerprint.get("calibrated_coin", {})
            if calibrated.get("theta") is None or calibrated.get("phi") is None:
                scenario_theta, scenario_phi, _ = self.calibrate_from_fingerprint(
                    fingerprint
                )
            else:
                scenario_theta = float(calibrated["theta"])
                scenario_phi = float(calibrated["phi"])
            label = f"Tái hiện {fingerprint.get('name', scenario_name)}"
        else:
            raise ValueError(f"unknown scenario: {scenario_name}")

        paths = self.simulate_crisis_paths(
            scenario_theta, scenario_phi, severity=severity
        )
        final_returns = paths[:, -1]
        var_95 = float(np.percentile(final_returns, 5.0))
        var_99 = float(np.percentile(final_returns, 1.0))
        tail = final_returns[final_returns <= var_95]
        es_95 = float(tail.mean()) if len(tail) else var_95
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
        }
