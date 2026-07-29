"""Put the standard risk models on the identical task as the quantum walk.

The README claimed classical baselines were kept "so every quantum result has
something to be measured against". They were not: GARCHBaseline, GBMBaseline and
ClassicalRandomWalk existed with unit tests and were never put on the same
forecasting problem, so the project could not answer the first question anyone
asks -- why a quantum walk rather than GARCH.

Same events, same splits, same 180-minute pre-onset window, same strictly
post-onset target, same VaR95/ES95 estimator and the same 20 percent tolerance
the quantum arms are graded on. Four classical arms:

``historical``    Empirical VaR of the pre-onset window's own 30-minute returns.
                  No model at all; historical simulation is what most desks run.
``ewma_normal``   RiskMetrics: EWMA variance at lambda=0.94, scaled by sqrt(30),
                  Gaussian quantile. The industry default for two decades.
``garch``         GARCH(1,1) fitted on the pre-onset minute returns, simulated
                  30 steps ahead. The standard academic answer to volatility
                  clustering, and the model a jury will name first.
``gbm``           Geometric Brownian motion. The naive parametric floor: if it
                  is competitive, the horizon is too short for dynamics to
                  matter and nothing fancier is justified.
``climatology``   The median realized VaR95 and ES95 across the TRAINING crises.
                  A lookup table, no model and no walk.

``climatology`` is the control that makes the rest of the table mean anything.
The four arms above see only the target's own pre-onset window; the quantum
arms additionally learned from 125 historical crises, so they carry a prior on
how large a crisis is. Beating GARCH could just mean "having that prior beats
not having it". ``climatology`` has exactly the same prior and no walk, so the
gap between it and the quantum arms is what the walk is actually worth.

Fitting on 180 minutes is thin for GARCH. It is also exactly what the quantum
arms see, which is the point: the comparison holds the information set fixed and
varies only the model.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.governance.claim_policy import claim_fields  # noqa: E402
from src.models.crisis_simulator import QRWCrisisSimulator  # noqa: E402
from src.models.garch_model import GARCHBaseline  # noqa: E402
from src.models.gbm_model import GBMBaseline  # noqa: E402

ARMS = ("historical", "ewma_normal", "garch", "gbm", "climatology")
EWMA_DECAY = 0.94  # RiskMetrics
LEVEL = 0.05


def display_path(path: Path) -> Path:
    """Relative when inside the repo, absolute otherwise."""
    try:
        return path.relative_to(ROOT)
    except ValueError:
        return path


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def empirical_risk(sample: np.ndarray) -> tuple[float, float]:
    """VaR and ES under the project's convention, so every arm is commensurable."""
    return tuple(QRWCrisisSimulator.empirical_risk(sample, level=LEVEL).values())


def historical(returns: np.ndarray, horizon: int) -> tuple[float, float]:
    """Overlapping 30-minute returns from the observable window, no model."""
    cumulative = np.concatenate([[0.0], np.cumsum(returns)])
    return empirical_risk(cumulative[horizon:] - cumulative[:-horizon])


def ewma_normal(returns: np.ndarray, horizon: int) -> tuple[float, float]:
    """RiskMetrics: EWMA variance, square-root-of-time scaling, Gaussian tail."""
    variance = float(np.var(returns))
    for value in returns:
        variance = EWMA_DECAY * variance + (1.0 - EWMA_DECAY) * float(value) ** 2
    sigma = np.sqrt(max(variance, 1e-24) * horizon)
    drift = float(np.mean(returns)) * horizon
    quantile = norm.ppf(LEVEL)
    var = drift + sigma * quantile
    # Closed-form Gaussian expected shortfall.
    return var, drift - sigma * norm.pdf(quantile) / LEVEL


def _terminal_from_paths(paths: np.ndarray) -> np.ndarray:
    """Cumulative log return over the simulated horizon."""
    return np.log(paths[:, -1] / paths[:, 0])


def garch(returns: np.ndarray, horizon: int, seed: int) -> tuple[float, float]:
    model = GARCHBaseline(initial_price=100.0, random_state=seed)
    model.fit(returns)
    return empirical_risk(
        _terminal_from_paths(model.simulate(n_steps=horizon, n_paths=4000))
    )


def gbm(returns: np.ndarray, horizon: int, seed: int) -> tuple[float, float]:
    model = GBMBaseline(initial_price=100.0, random_state=seed)
    model.fit(returns)
    return empirical_risk(
        _terminal_from_paths(model.simulate(n_steps=horizon, n_paths=4000))
    )


def climatology(train_targets: np.ndarray) -> tuple[float, float]:
    """Median realized VaR and ES across training crises. A lookup table.

    Reads nothing about the target event, exactly like the ``unconditional``
    quantum rung, but reaches the number by taking a median of history instead
    of by fitting a walk. If the walk cannot beat this, the walk is decoration.
    """
    risks = np.array([empirical_risk(row.astype(np.float64)) for row in train_targets])
    return float(np.median(risks[:, 0])), float(np.median(risks[:, 1]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="data/track_b/ml/crisis_windows.npz")
    parser.add_argument("--config", default="config/track_b_data.yaml")
    parser.add_argument("--split", default="validation", choices=["validation", "test"])
    parser.add_argument("--horizon", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="reports/track_b/classical_baselines.json")
    args = parser.parse_args()

    config = yaml.safe_load(project_path(args.config).read_text(encoding="utf-8"))
    tolerance = float(
        config.get("scenario_calibration", {}).get("risk_metric_tolerance", 0.20)
    )
    data = np.load(project_path(args.dataset), allow_pickle=True)
    split = data["split"].astype(str)
    chosen = np.flatnonzero(split == args.split)
    inputs, targets = data["inputs"], data["targets"]
    symbols, dates = data["symbol"].astype(str), data["date"].astype(str)
    print(
        f"{args.split}: {len(chosen)} events, "
        f"{len(set(dates[chosen]))} distinct dates, horizon {args.horizon}m\n"
    )

    # Fitted on training events only, exactly as the quantum arms' constants are.
    train_targets = targets[np.flatnonzero(split == "train")]
    climatology_var, climatology_es = climatology(train_targets)
    print(
        f"climatology from {len(train_targets)} training crises: "
        f"VaR95 {climatology_var:+.4f}  ES95 {climatology_es:+.4f}\n"
    )

    rows: list[dict[str, Any]] = []
    for index in chosen:
        # Feature 0 is the per-bar log return of the pre-onset window.
        observable = inputs[index][:, 0].astype(np.float64)
        realized_var, realized_es = empirical_risk(targets[index].astype(np.float64))
        record: dict[str, Any] = {
            "symbol": symbols[index],
            "date": dates[index],
            "realized_var_95": realized_var,
            "realized_es_95": realized_es,
        }
        for arm in ARMS:
            if arm == "historical":
                var, es = historical(observable, args.horizon)
            elif arm == "ewma_normal":
                var, es = ewma_normal(observable, args.horizon)
            elif arm == "garch":
                var, es = garch(observable, args.horizon, args.seed)
            elif arm == "gbm":
                var, es = gbm(observable, args.horizon, args.seed)
            else:
                var, es = climatology_var, climatology_es
            var_gap = abs(var - realized_var) / max(abs(realized_var), 1e-12)
            es_gap = abs(es - realized_es) / max(abs(realized_es), 1e-12)
            record[arm] = {
                "var_95": var,
                "es_95": es,
                "var_95_relative_gap": var_gap,
                "es_95_relative_gap": es_gap,
                "within_tolerance": bool(var_gap <= tolerance and es_gap <= tolerance),
            }
        rows.append(record)

    summary = {
        arm: {
            "events": len(rows),
            "within_tolerance": sum(1 for row in rows if row[arm]["within_tolerance"]),
            "median_var_gap": float(
                np.median([row[arm]["var_95_relative_gap"] for row in rows])
            ),
            "median_es_gap": float(
                np.median([row[arm]["es_95_relative_gap"] for row in rows])
            ),
        }
        for arm in ARMS
    }

    print(f"{'arm':<14}{'median VaR gap':>16}{'median ES gap':>15}{'within 20%':>13}")
    for arm, stats in summary.items():
        print(
            f"{arm:<14}{stats['median_var_gap']:>16.1%}{stats['median_es_gap']:>15.1%}"
            f"{stats['within_tolerance']:>9}/{stats['events']:<4}"
        )

    # The quantum arms were scored on the same events, split, estimator and
    # tolerance, so they belong in the same table rather than a separate one.
    quantum_path = project_path("reports/track_b/dsqw_ablation.json")
    quantum: dict[str, Any] = {}
    if quantum_path.exists() and args.split == "validation":
        ladder = json.loads(quantum_path.read_text(encoding="utf-8"))
        for rung in ladder["rungs"]:
            cell = ladder["validation_results"].get(f"crps/{rung}")
            if cell:
                quantum[rung] = {
                    "median_var_gap": cell["median_var_gap"]["mean"],
                    "median_es_gap": cell["median_es_gap"]["mean"],
                    "within_tolerance_rate": cell["within_tolerance"]["mean"],
                }
        print(f"\n{'quantum arm':<14}{'median VaR gap':>16}{'median ES gap':>15}{'within 20%':>13}")
        for rung, stats in quantum.items():
            print(
                f"{rung:<14}{stats['median_var_gap']:>16.1%}"
                f"{stats['median_es_gap']:>15.1%}"
                f"{stats['within_tolerance_rate'] * len(rows):>9.0f}/{len(rows):<4}"
            )

    checkpoint = {
        **claim_fields(True, validation_scope=f"classical_vs_quantum_{args.split}"),
        "arms": list(ARMS),
        "split": args.split,
        "horizon_minutes": args.horizon,
        "risk_metric_tolerance": tolerance,
        "ewma_decay": EWMA_DECAY,
        "climatology": {"var_95": climatology_var, "es_95": climatology_es,
                        "training_events": int(len(train_targets))},
        "summary": summary,
        "quantum_arms_same_task": quantum,
        "results": rows,
    }
    destination = project_path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(checkpoint, indent=2), encoding="utf-8")
    print(f"\nwritten to {destination.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
