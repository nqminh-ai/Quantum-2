"""Calibrate a constant unitary crisis coin for every Track B fingerprint."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from archive.crisis.models.crisis_fingerprinter import CrisisFingerprinter  # noqa: E402
from archive.crisis.models.crisis_simulator import QRWCrisisSimulator  # noqa: E402
from src.governance.claim_policy import (  # noqa: E402
    claim_fields,
    is_engineering_pass,
)


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/track_b_data.yaml")
    args = parser.parse_args()
    config_path = project_path(args.config)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    directory = project_path(config["paths"]["fingerprints"])
    builder = CrisisFingerprinter()
    fingerprints = builder.load_all_fingerprints(directory)
    if not fingerprints:
        raise FileNotFoundError(
            f"no fingerprints in {directory}; run build_crisis_library.py first"
        )
    simulator = QRWCrisisSimulator(n_steps=30, n_paths=500)
    results = {}
    for name, fingerprint in fingerprints.items():
        theta, phi, error = simulator.calibrate_from_fingerprint(fingerprint)
        fingerprint["calibrated_coin"] = {
            "theta": theta,
            "phi": phi,
            "calibration_error": error,
            "calibration_date": date.today().isoformat(),
        }
        builder.save_fingerprint(name, fingerprint, directory)
        results[name] = {"theta": theta, "phi": phi, "error": error}
        print(f"{name:22s} theta={theta:.5f} phi={phi:.5f} error={error:.6f}")

    calibration_passed = bool(results) and all(
        item["error"] < 0.1 for item in results.values()
    )
    checkpoint = {
        **claim_fields(
            calibration_passed,
            validation_scope="in_sample_scenario_coin_calibration",
        ),
        "target_error": 0.1,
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
