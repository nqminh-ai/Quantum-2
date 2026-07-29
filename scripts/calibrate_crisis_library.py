"""Calibrate a constant unitary crisis coin for every Track B fingerprint."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.crisis_fingerprinter import CrisisFingerprinter  # noqa: E402
from src.models.crisis_simulator import QRWCrisisSimulator  # noqa: E402
from src.governance.claim_policy import (  # noqa: E402
    claim_fields,
    is_engineering_pass,
)
from src.models.event_split import load_frozen_split  # noqa: E402


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def relative_gap(simulated: float, realized: float) -> float:
    """Return |simulated - realized| / |realized|, guarding a zero denominator."""
    return abs(simulated - realized) / max(abs(realized), 1e-12)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/track_b_data.yaml")
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["development_train", "development_validation"],
        help=(
            "Which frozen splits to calibrate. final_test is excluded by default "
            "so no model parameter is ever fitted to the holdout."
        ),
    )
    args = parser.parse_args()
    config_path = project_path(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    settings = config.get("scenario_calibration", {})
    coin_target = float(settings.get("coin_error_target", 0.1))
    risk_tolerance = float(settings.get("risk_metric_tolerance", 0.20))
    n_steps = int(settings.get("n_steps", 30))
    n_paths = int(settings.get("n_paths", 500))

    directory = project_path(config["paths"]["fingerprints"])
    builder = CrisisFingerprinter()
    fingerprints = builder.load_all_fingerprints(directory)
    if not fingerprints:
        raise FileNotFoundError(
            f"no fingerprints in {directory}; run build_crisis_library.py first"
        )
    frozen = load_frozen_split(project_path("data/track_b/splits/split_manifest.json"))
    allowed = {name for split in args.splits for name in frozen[split]}
    excluded = sorted(set(fingerprints).difference(allowed))
    fingerprints = {
        name: value for name, value in fingerprints.items() if name in allowed
    }
    if not fingerprints:
        raise ValueError(f"no fingerprints in splits {args.splits}")
    print(f"calibrating {len(fingerprints)} events from {args.splits}")
    if excluded:
        print(f"withheld: {', '.join(excluded)}")
    simulator = QRWCrisisSimulator(n_steps=n_steps, n_paths=n_paths)
    results = {}
    for name, fingerprint in fingerprints.items():
        # Shape diagnostic against the QRW feature distribution, kept for
        # comparison with the constant-duration model.
        shape_theta, shape_phi, shape_error = simulator.calibrate_from_fingerprint(
            fingerprint
        )
        # Scenario fit against the realized return law, which is what the risk
        # metrics are read from.
        fitted = simulator.calibrate_scenario(fingerprint, horizon=n_steps)
        theta, phi = fitted["theta"], fitted["phi"]
        error = fitted["fit_error"]
        fingerprint["calibrated_coin"] = {
            "theta": theta,
            "phi": phi,
            "tail_index": fitted["tail_index"],
            "calibration_error": error,
            "amplitude_shape_theta": shape_theta,
            "amplitude_shape_phi": shape_phi,
            "amplitude_shape_error": shape_error,
        }
        scale = fitted["return_scale"]
        fingerprint["calibrated_return_scale"] = scale.to_dict()

        # In-sample reproduction check: does the fitted scenario reproduce the
        # risk metrics of the event it was fitted on? Necessary, not sufficient;
        # the out-of-sample version is W6.
        scenario = simulator.run_scenario(
            name, 1.0, fingerprints, return_scale=scale
        )
        realized = simulator.horizon_returns(
            fingerprint["realized"]["log_return"], n_steps
        )
        realized_var_95 = float(np.percentile(realized, 5.0))
        realized_tail = realized[realized <= realized_var_95]
        realized_es_95 = (
            float(realized_tail.mean()) if len(realized_tail) else realized_var_95
        )
        var_gap = relative_gap(scenario["var_95"], realized_var_95)
        es_gap = relative_gap(scenario["es_95"], realized_es_95)

        builder.save_fingerprint(name, fingerprint, directory)
        results[name] = {
            "theta": theta,
            "phi": phi,
            "tail_index": fitted["tail_index"],
            "error": error,
            "amplitude_shape_error": shape_error,
            "return_scale": scale.to_dict(),
            "simulated_var_95": scenario["var_95"],
            "realized_var_95": realized_var_95,
            "var_95_relative_gap": var_gap,
            "simulated_es_95": scenario["es_95"],
            "realized_es_95": realized_es_95,
            "es_95_relative_gap": es_gap,
            "risk_metrics_within_tolerance": bool(
                var_gap <= risk_tolerance and es_gap <= risk_tolerance
            ),
        }
        print(
            f"{name:22s} theta={theta:.4f} phi={phi:+.4f} "
            f"tail={fitted['tail_index']:.3f} W1={error:.4f} "
            f"| VaR95 sim={scenario['var_95']:+.4f} real={realized_var_95:+.4f} "
            f"gap={var_gap:6.1%} | ES95 gap={es_gap:6.1%}"
        )

    # coin_target was set for the position-space Wasserstein of the amplitude
    # shape fit. The scenario fit reports a return-space distance normalized by
    # the realized IQR; the two are not on the same scale and must not share a
    # threshold.
    coin_passed = bool(results) and all(
        item["amplitude_shape_error"] < coin_target for item in results.values()
    )
    risk_passed = bool(results) and all(
        item["risk_metrics_within_tolerance"] for item in results.values()
    )
    checkpoint = {
        # The engineering gate covers coin calibration only. Risk-metric
        # reproduction is reported whether it passes or fails; a failure is a
        # finding about the model, not a broken pipeline.
        **claim_fields(
            coin_passed,
            validation_scope="in_sample_scenario_coin_and_return_scale_calibration",
        ),
        "amplitude_shape_error_target": coin_target,
        "risk_metric_tolerance": risk_tolerance,
        "coin_calibration_passed": coin_passed,
        "risk_metrics_within_tolerance": risk_passed,
        "scenario_model": "subordinated_qrw_v1",
        "error_metrics": {
            "amplitude_shape_error": "position-space Wasserstein / lattice radius",
            "error": "return-space Wasserstein / realized IQR (not comparable to the above)",
        },
        "horizon_minutes": n_steps,
        "calibrated_splits": list(args.splits),
        "withheld_events": excluded,
        "results": results,
    }
    checkpoint_path = project_path(config["paths"]["phase5_checkpoint"])
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path.write_text(
        json.dumps(checkpoint, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if not is_engineering_pass(checkpoint):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
