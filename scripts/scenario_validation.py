"""Forecast a crisis scenario for an unseen event and score it against reality.

Protocol, using only what is observable before the target event's onset:

1. Summarize the target's precursor window, which ends strictly before onset.
2. Match it against the frozen training library to find the closest known crisis.
3. Borrow that analog's crisis shape (theta, phi, tail_index). The shape says
   what kind of crisis this looks like; it comes from history, not the target.
4. Size the scenario from the target's own pre-onset returns, which are
   observable at forecast time. Two variants, selected on validation:
     raw               fit the return scale directly on the precursor window
     amplified         scale that fit by the matched analog's own
                       crisis-to-precursor amplification
     amplified_median  scale it by the median amplification across the whole
                       training library, which does not depend on which single
                       analog happened to match
5. Simulate, then compare VaR95 and ES95 against what the target actually did.

Nothing here reads the target's post-onset data except in step 5, to score.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.governance.claim_policy import claim_fields  # noqa: E402
from src.models.crisis_fingerprinter import CrisisFingerprinter  # noqa: E402
from src.models.crisis_simulator import (  # noqa: E402
    QRWCrisisSimulator,
    ReturnScale,
)
from src.models.event_split import load_frozen_split  # noqa: E402

VARIANTS = ("raw", "amplified", "amplified_median")


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def precursor_returns(fingerprint: dict[str, Any]) -> np.ndarray:
    """Return the log returns observable strictly before onset."""
    rows = int(fingerprint["metadata"]["precursor_rows"])
    values = np.asarray(fingerprint["realized"]["log_return"], dtype=np.float64)
    return values[:rows]


def realized_risk(
    simulator: QRWCrisisSimulator,
    returns: np.ndarray,
    horizon: int,
) -> tuple[float, float]:
    sample = simulator.horizon_returns(returns, horizon)
    var_95 = float(np.percentile(sample, 5.0))
    tail = sample[sample <= var_95]
    return var_95, float(tail.mean()) if len(tail) else var_95


def amplification(
    simulator: QRWCrisisSimulator,
    fingerprint: dict[str, Any],
    horizon: int,
) -> float:
    """Return an analog's crisis-to-precursor return-scale ratio."""
    coin = fingerprint["calibrated_coin"]
    crisis = simulator.calibrate_return_scale(
        fingerprint,
        theta=coin["theta"],
        phi=coin["phi"],
        tail_index=coin.get("tail_index"),
        horizon=horizon,
    )
    precursor_only = {
        **fingerprint,
        "realized": {"log_return": precursor_returns(fingerprint).tolist()},
    }
    precursor = simulator.calibrate_return_scale(
        precursor_only,
        theta=coin["theta"],
        phi=coin["phi"],
        tail_index=coin.get("tail_index"),
        horizon=horizon,
    )
    if abs(precursor.slope) < 1e-12:
        return 1.0
    return float(crisis.slope / precursor.slope)


def forecast(
    simulator: QRWCrisisSimulator,
    target: dict[str, Any],
    analog: dict[str, Any],
    *,
    variant: str,
    horizon: int,
    library_amplification: float | None = None,
) -> dict[str, Any]:
    coin = analog["calibrated_coin"]
    observable = {
        **target,
        "realized": {"log_return": precursor_returns(target).tolist()},
    }
    scale = simulator.calibrate_return_scale(
        observable,
        theta=coin["theta"],
        phi=coin["phi"],
        tail_index=coin.get("tail_index"),
        horizon=horizon,
    )
    factor = 1.0
    if variant == "amplified":
        factor = amplification(simulator, analog, horizon)
    elif variant == "amplified_median":
        if library_amplification is None:
            raise ValueError("amplified_median needs the library amplification")
        factor = library_amplification
    if factor != 1.0:
        scale = ReturnScale(
            slope=scale.slope * factor,
            intercept=scale.intercept * factor,
            fit_error=scale.fit_error,
            horizon_minutes=scale.horizon_minutes,
            n_observations=scale.n_observations,
            method=f"precursor_fit_{variant}_v1",
        )
    paths = simulator.simulate_crisis_paths(
        coin["theta"],
        coin["phi"],
        scale,
        tail_index=coin.get("tail_index"),
    )
    final = paths[:, -1]
    var_95 = float(np.percentile(final, 5.0))
    tail = final[final <= var_95]
    return {
        "var_95": var_95,
        "es_95": float(tail.mean()) if len(tail) else var_95,
        "amplification_factor": factor,
        "return_scale": scale.to_dict(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/track_b_data.yaml")
    parser.add_argument(
        "--target-split",
        default="development_validation",
        choices=["development_validation", "final_test"],
        help="final_test must be scored once, after the variant is chosen.",
    )
    parser.add_argument("--variant", choices=[*VARIANTS, "both"], default="both")
    parser.add_argument("--output")
    args = parser.parse_args()

    config = yaml.safe_load(project_path(args.config).read_text(encoding="utf-8"))
    settings = config.get("scenario_calibration", {})
    horizon = int(settings.get("n_steps", 30))
    tolerance = float(settings.get("risk_metric_tolerance", 0.20))

    frozen = load_frozen_split(project_path("data/track_b/splits/split_manifest.json"))
    builder = CrisisFingerprinter()
    library = builder.load_all_fingerprints(
        project_path(config["paths"]["fingerprints"])
    )
    train = {name: library[name] for name in frozen["development_train"]}
    uncalibrated = [
        name for name, value in train.items() if not value.get("calibrated_coin", {}).get("tail_index")
    ]
    if uncalibrated:
        raise ValueError(
            f"training analogs are not calibrated: {uncalibrated}. "
            "Run scripts/calibrate_crisis_library.py"
        )
    builder.fingerprints = train

    simulator = QRWCrisisSimulator(n_steps=horizon, n_paths=int(settings.get("n_paths", 500)))
    variants = VARIANTS if args.variant == "both" else (args.variant,)

    # One number for the whole library, computed from training events only.
    library_factors = {
        name: amplification(simulator, value, horizon) for name, value in train.items()
    }
    library_amplification = float(np.median(list(library_factors.values())))
    print(
        f"training amplification: median {library_amplification:.2f}, "
        f"range {min(library_factors.values()):.2f}-{max(library_factors.values()):.2f}"
    )
    rows: list[dict[str, Any]] = []

    for name in frozen[args.target_split]:
        target = library[name]
        features = np.asarray(
            target["precursor_signature"]["feature_mean"], dtype=np.float64
        )
        ranked = builder.get_top_similar_crisis(features, n=1, which="precursor")
        analog_key = ranked[0]["key"]
        realized_var, realized_es = realized_risk(
            simulator,
            np.asarray(target["realized"]["log_return"], dtype=np.float64),
            horizon,
        )
        for variant in variants:
            result = forecast(
                simulator,
                target,
                train[analog_key],
                variant=variant,
                horizon=horizon,
                library_amplification=library_amplification,
            )
            var_gap = abs(result["var_95"] - realized_var) / max(abs(realized_var), 1e-12)
            es_gap = abs(result["es_95"] - realized_es) / max(abs(realized_es), 1e-12)
            rows.append({
                "event": name,
                "split": args.target_split,
                "variant": variant,
                "analog": analog_key,
                "analog_similarity": ranked[0]["similarity"],
                "amplification_factor": result["amplification_factor"],
                "forecast_var_95": result["var_95"],
                "realized_var_95": realized_var,
                "var_95_relative_gap": var_gap,
                "forecast_es_95": result["es_95"],
                "realized_es_95": realized_es,
                "es_95_relative_gap": es_gap,
                "within_tolerance": bool(var_gap <= tolerance and es_gap <= tolerance),
            })
            print(
                f"{name:<22}{variant:<11}analog={analog_key:<22}"
                f"amp={result['amplification_factor']:5.2f}  "
                f"VaR {result['var_95']:+.4f} vs {realized_var:+.4f} gap {var_gap:6.1%}  "
                f"ES gap {es_gap:6.1%}  {'PASS' if var_gap <= tolerance and es_gap <= tolerance else 'FAIL'}"
            )

    summary = {
        variant: {
            "events": sum(1 for row in rows if row["variant"] == variant),
            "within_tolerance": sum(
                1 for row in rows if row["variant"] == variant and row["within_tolerance"]
            ),
            "median_var_gap": float(np.median(
                [row["var_95_relative_gap"] for row in rows if row["variant"] == variant]
            )),
            "median_es_gap": float(np.median(
                [row["es_95_relative_gap"] for row in rows if row["variant"] == variant]
            )),
        }
        for variant in variants
    }
    checkpoint = {
        **claim_fields(
            True,
            validation_scope=f"out_of_sample_scenario_forecast_{args.target_split}",
        ),
        "protocol": "analog_shape_from_train_plus_observable_precursor_scale",
        "target_split": args.target_split,
        "analog_library": sorted(train),
        "training_amplification": library_factors,
        "library_median_amplification": library_amplification,
        "risk_metric_tolerance": tolerance,
        "horizon_minutes": horizon,
        "summary": summary,
        "results": rows,
    }
    destination = project_path(
        args.output or f"reports/track_b/scenario_validation_{args.target_split}.json"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(checkpoint, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print()
    for variant, stats in summary.items():
        print(
            f"{variant:<11}{stats['within_tolerance']}/{stats['events']} within "
            f"{tolerance:.0%}   median VaR gap {stats['median_var_gap']:.1%}   "
            f"median ES gap {stats['median_es_gap']:.1%}"
        )
    print(f"\nwritten to {destination.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
