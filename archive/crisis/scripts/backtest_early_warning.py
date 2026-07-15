"""Backtest Track B early-warning lead time on all imported crisis events."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from archive.crisis.models.crisis_fingerprinter import CrisisFingerprinter  # noqa: E402
from archive.crisis.models.early_warning import QRWEarlyWarningSystem  # noqa: E402
from archive.crisis.models.regime_classifier import QRWRegimeClassifier  # noqa: E402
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
    parser.add_argument("--output", help="override result JSON path")
    parser.add_argument("--threshold", type=float, default=70.0)
    parser.add_argument("--lookback-minutes", type=int, default=180)
    parser.add_argument("--persistence", type=int, default=3)
    args = parser.parse_args()
    config = yaml.safe_load(project_path(args.config).read_text(encoding="utf-8"))
    paths = config["paths"]
    classifier = QRWRegimeClassifier.load(project_path(paths["model"]))
    fingerprinter = CrisisFingerprinter()
    fingerprints = fingerprinter.load_all_fingerprints(
        project_path(paths["fingerprints"])
    )
    if not fingerprints:
        raise FileNotFoundError("fingerprint library is empty")
    labels = pd.read_parquet(project_path(paths["labels"]))
    crisis_events = [
        {
            "name": name,
            "crisis_timestamp": fingerprint["metadata"]["crisis_timestamp"],
        }
        for name, fingerprint in fingerprints.items()
        if not fingerprint["metadata"].get("synthetic", False)
    ]
    system = QRWEarlyWarningSystem(
        classifier,
        fingerprinter,
        alert_threshold=args.threshold,
        alert_persistence=args.persistence,
    )
    controls = (
        labels[labels["event_kind"] == "control"].copy()
        if "event_kind" in labels
        else labels.iloc[0:0].copy()
    )
    calibration_parts = []
    evaluation_parts = []
    for _, group in controls.groupby("event", sort=False):
        ordered = group.sort_values("timestamp", kind="stable")
        block_index = pd.Series(range(len(ordered)), index=ordered.index) // 30
        calibration_parts.append(ordered.loc[(block_index % 2) == 0])
        evaluation_parts.append(ordered.loc[(block_index % 2) == 1])
    calibration_controls = (
        pd.concat(calibration_parts, ignore_index=True)
        if calibration_parts
        else controls
    )
    evaluation_controls = (
        pd.concat(evaluation_parts, ignore_index=True)
        if evaluation_parts
        else controls
    )
    system.fit_control_calibration(calibration_controls)
    result = system.backtest_features(
        labels,
        crisis_events,
        lookback_minutes=args.lookback_minutes,
    )
    control_result = system.control_false_positive_rate(evaluation_controls)
    control_result["calibration_rows"] = len(calibration_controls)
    control_result["evaluation_rows"] = len(evaluation_controls)
    result["control_windows"] = control_result
    result["alert_persistence_minutes"] = args.persistence
    result["methodology"] = (
        "Exploratory in-sample historical replay with causal forward-filter "
        "regimes; onset is the start of each event's worst forward 30-minute "
        "drawdown."
    )
    output = project_path(args.output or paths["backtest"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    exploratory_target_met = (
        result["n_events"] > 0
        and result["recall_rate"] >= 0.75
        and (result["avg_lead_minutes"] or 0.0) > 15.0
        and control_result["rows"] > 0
        and control_result["false_positive_rate"] < 0.10
    )
    engineering_passed = (
        result["n_events"] > 0
        and control_result["rows"] > 0
        and result.get("inference_mode") == "causal_forward_filter"
        and control_result.get("inference_mode") == "causal_forward_filter"
    )
    checkpoint = {
        **claim_fields(
            engineering_passed,
            validation_scope="exploratory_in_sample_historical_replay",
        ),
        "exploratory_target": (
            "recall >= 75%, average lead > 15 minutes, and control "
            "false-positive rate < 10% with 3-minute persistence"
        ),
        "exploratory_target_met": exploratory_target_met,
        **result,
    }
    checkpoint_path = project_path(paths["phase7_checkpoint"])
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path.write_text(
        json.dumps(checkpoint, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(checkpoint, indent=2, ensure_ascii=False))
    if not is_engineering_pass(checkpoint):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
