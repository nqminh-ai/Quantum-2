"""Forecast a crisis scenario for an unseen event and score it against reality.

Four variants, all using only what is observable before the target's onset. The
first three match the target's precursor window against the frozen training
library and borrow the closest analog's crisis shape (theta, phi, tail_index),
then size the scenario from the target's own pre-onset returns:

    raw               fit the return scale directly on the precursor window
    amplified         scale that fit by the matched analog's own
                      crisis-to-precursor amplification
    amplified_median  scale it by the median amplification across the training
                      library, independent of which analog happened to match
    unconditional     ignore the target entirely: the median training coin and
                      the median training return scale

``unconditional`` is the selected protocol, and it is selected against this
project's own hypothesis. Leave-one-out over the 13 training events
(scripts/analog_selection_audit.py) found that borrowing a matched analog's coin
scores 0/13 within tolerance while the unmatched median scores 5/13, and that
the matched analog loses event-by-event with Wilcoxon p = 0.009. The cause is
visible in the metric: precursor similarity spans only 0.945-0.990, so every
crisis looks alike to it and the argmax is close to a random draw, which always
loses to a median because the median is a shrinkage estimator.

That is a negative result about this pipeline, not a tuning choice. Out of
sample it has no demonstrated event-specific skill: it predicts the same
distribution for every crisis. The audit also shows the information is there --
an oracle that picks the best analog scores 9/13 -- but no available pre-onset
feature finds it.

Nothing here reads the target's post-onset data except to score.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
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

VARIANTS = ("raw", "amplified", "amplified_median", "unconditional")
SELECTED_VARIANT = "unconditional"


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
    *,
    level: float = 0.05,
    n_quadrature: int = 256,
) -> tuple[float, float]:
    """Return the realized VaR and ES, using the forecast's own convention."""
    risk = simulator.empirical_risk(
        simulator.horizon_returns(returns, horizon),
        level=level,
        n_quadrature=n_quadrature,
    )
    return risk["var"], risk["es"]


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


def check_holdout_is_unspent(destination: Path, *, rescore: bool) -> None:
    """Refuse to score ``final_test`` twice without an explicit override.

    A holdout answers one question once. Scoring it repeatedly while anything
    upstream changes turns it into a second validation set, and the number stops
    meaning what the report says it means. The prior result is the evidence that
    the question was already asked, so it is what blocks the rerun.
    """
    if rescore or not destination.exists():
        return
    previous = json.loads(destination.read_text(encoding="utf-8"))
    scored_at = previous.get("generated_at", "an earlier run")
    raise SystemExit(
        f"final_test has already been scored ({scored_at}); its result is in "
        f"{destination}. A holdout is single-use: rerunning it after seeing the "
        "first answer is how a holdout becomes a validation set. Pass "
        "--rescore-spent-holdout if the rerun is genuinely intended, and say so "
        "in the report."
    )


def crisis_scale(
    simulator: QRWCrisisSimulator,
    fingerprint: dict[str, Any],
    horizon: int,
) -> ReturnScale:
    """Return an event's own crisis-window return scale under its own coin."""
    coin = fingerprint["calibrated_coin"]
    return simulator.calibrate_return_scale(
        fingerprint,
        theta=coin["theta"],
        phi=coin["phi"],
        tail_index=coin.get("tail_index"),
        horizon=horizon,
    )


def library_constants(
    simulator: QRWCrisisSimulator,
    train: dict[str, dict[str, Any]],
    horizon: int,
) -> tuple[ReturnScale, dict[str, float]]:
    """Return the median training return scale and the median training coin.

    Both are medians rather than means because the training spread is wide and
    one-sided in places (tail_index runs 0.01 to 3.86), where a mean would track
    the extremes.
    """
    if not train:
        raise ValueError("library constants need at least one training event")
    scales = [crisis_scale(simulator, value, horizon) for value in train.values()]
    coins = [value["calibrated_coin"] for value in train.values()]
    scale = ReturnScale(
        slope=float(np.median([item.slope for item in scales])),
        intercept=float(np.median([item.intercept for item in scales])),
        fit_error=float(np.median([item.fit_error for item in scales])),
        horizon_minutes=horizon,
        n_observations=len(scales),
        method="library_median_crisis_scale_v1",
    )
    coin = {
        "theta": float(np.median([item["theta"] for item in coins])),
        "phi": float(np.median([item["phi"] for item in coins])),
        "tail_index": float(np.median([item["tail_index"] for item in coins])),
    }
    return scale, coin


def forecast(
    simulator: QRWCrisisSimulator,
    target: dict[str, Any],
    analog: dict[str, Any] | None,
    *,
    variant: str,
    horizon: int,
    library_amplification: float | None = None,
    library_scale: ReturnScale | None = None,
    library_coin: dict[str, float] | None = None,
) -> dict[str, Any]:
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
    if variant == "unconditional":
        # Reads nothing from the target at all, not even its precursor window.
        # That is the finding, not an oversight: see the module docstring.
        if library_scale is None or library_coin is None:
            raise ValueError("unconditional needs the library scale and coin")
        risk = simulator.terminal_risk(
            library_coin["theta"],
            library_coin["phi"],
            library_scale,
            tail_index=library_coin.get("tail_index"),
        )
        return {
            "var_95": risk["var"],
            "es_95": risk["es"],
            "amplification_factor": 1.0,
            "return_scale": library_scale.to_dict(),
        }

    if analog is None:
        raise ValueError(f"{variant} needs a matched analog")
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
    risk = simulator.terminal_risk(
        coin["theta"],
        coin["phi"],
        scale,
        tail_index=coin.get("tail_index"),
    )
    return {
        "var_95": risk["var"],
        "es_95": risk["es"],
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
    parser.add_argument(
        "--rescore-spent-holdout",
        action="store_true",
        help=(
            "Score final_test again after it has already been scored. Every "
            "rerun weakens the result; the first one is the honest one."
        ),
    )
    args = parser.parse_args()

    config = yaml.safe_load(project_path(args.config).read_text(encoding="utf-8"))
    settings = config.get("scenario_calibration", {})
    horizon = int(settings.get("n_steps", 30))
    tolerance = float(settings.get("risk_metric_tolerance", 0.20))

    destination = project_path(
        args.output or f"reports/track_b/scenario_validation_{args.target_split}.json"
    )
    if args.target_split == "final_test":
        check_holdout_is_unspent(destination, rescore=args.rescore_spent_holdout)
        # Scoring the holdout with a variant other than the one training data
        # chose would make it a selection set. The audit is the record of that
        # choice, so it has to exist and it has to agree.
        audit_path = project_path("reports/track_b/analog_selection_audit.json")
        if not audit_path.exists():
            raise FileNotFoundError(
                f"{audit_path.relative_to(ROOT)} is missing; run "
                "scripts/analog_selection_audit.py before spending the holdout"
            )
        audited = json.loads(audit_path.read_text(encoding="utf-8"))
        if audited.get("selected_variant") != SELECTED_VARIANT:
            raise ValueError(
                f"the audit selected {audited.get('selected_variant')!r} but this "
                f"script reports {SELECTED_VARIANT!r}. Reconcile them before "
                "scoring the holdout."
            )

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
    library_scale, library_coin = library_constants(simulator, train, horizon)
    print(
        f"training amplification: median {library_amplification:.2f}, "
        f"range {min(library_factors.values()):.2f}-{max(library_factors.values()):.2f}"
    )
    print(
        f"training constants: slope {library_scale.slope:.5f} "
        f"intercept {library_scale.intercept:+.5f}  coin "
        f"theta {library_coin['theta']:.4f} phi {library_coin['phi']:+.4f} "
        f"tail {library_coin['tail_index']:.4f}"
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
                library_scale=library_scale,
                library_coin=library_coin,
            )
            var_gap = abs(result["var_95"] - realized_var) / max(abs(realized_var), 1e-12)
            es_gap = abs(result["es_95"] - realized_es) / max(abs(realized_es), 1e-12)
            uses_analog = variant != "unconditional"
            rows.append({
                "event": name,
                "split": args.target_split,
                "variant": variant,
                # Recorded as null rather than as the unused match, so the
                # checkpoint cannot be read as if matching had contributed.
                "analog": analog_key if uses_analog else None,
                "analog_similarity": ranked[0]["similarity"] if uses_analog else None,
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
                f"{name:<22}{variant:<17}"
                f"analog={analog_key if uses_analog else '(none)':<22}"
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
        "protocol": "unconditional_library_median_scenario",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "selected_variant": SELECTED_VARIANT,
        "selection_basis": (
            "leave-one-out over the 13 training events, not this split; see "
            "reports/track_b/analog_selection_audit.json"
        ),
        "target_split": args.target_split,
        "analog_library": sorted(train),
        "training_amplification": library_factors,
        "library_median_amplification": library_amplification,
        "library_scale": library_scale.to_dict(),
        "library_coin": library_coin,
        "risk_metric_tolerance": tolerance,
        "horizon_minutes": horizon,
        "summary": summary,
        "results": rows,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(checkpoint, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print()
    for variant, stats in summary.items():
        print(
            f"{variant:<17}{stats['within_tolerance']}/{stats['events']} within "
            f"{tolerance:.0%}   median VaR gap {stats['median_var_gap']:.1%}   "
            f"median ES gap {stats['median_es_gap']:.1%}"
            f"{'   <- selected on train' if variant == SELECTED_VARIANT else ''}"
        )
    print(f"\nwritten to {destination.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
