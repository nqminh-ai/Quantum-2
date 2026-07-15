"""Audit R1 causal features, online filtering, cache identity, and EWS schema."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from archive.crisis.scripts.track_b_phase1 import feature_provenance_identity  # noqa: E402
from src.data.artifact_provenance import feature_cache_is_valid  # noqa: E402
from src.governance.claim_policy import claim_fields  # noqa: E402
from archive.crisis.models.crisis_fingerprinter import CrisisFingerprinter  # noqa: E402
from archive.crisis.models.early_warning import (  # noqa: E402
    CAUSAL_INFERENCE_MODE,
    QRWEarlyWarningSystem,
)
from archive.crisis.models.regime_classifier import QRWRegimeClassifier  # noqa: E402


DEFAULT_OUTPUT = ROOT / "reports" / "vn" / "r1_causal_engine.json"


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def run_tests() -> dict[str, Any]:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "--basetemp=.test-tmp-r1-audit",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    output = (result.stdout + result.stderr).strip()
    match = re.search(r"(\d+) passed", output)
    return {
        "pass": result.returncode == 0,
        "count": int(match.group(1)) if match else 0,
        "return_code": result.returncode,
        "output_tail": output.splitlines()[-1] if output else "",
    }


def feature_prefix_audit(
    classifier: QRWRegimeClassifier,
    market: pd.DataFrame,
    *,
    qrw_window: int,
    coin_sensitivity: float,
) -> dict[str, Any]:
    events = []
    maximum_delta = 0.0
    checked_rows = 0
    for name, group in market.groupby("event", sort=False):
        ordered = group.sort_values("timestamp", kind="stable").iloc[:480].copy()
        if len(ordered) < max(120, qrw_window * 3):
            continue
        cut = min(300, len(ordered) - qrw_window)
        full = classifier.extract_market_features(
            ordered,
            qrw_window=qrw_window,
            coin_sensitivity=coin_sensitivity,
        )
        prefix = classifier.extract_market_features(
            ordered.iloc[:cut],
            qrw_window=qrw_window,
            coin_sensitivity=coin_sensitivity,
        )
        comparable = full[full["timestamp"].isin(prefix["timestamp"])].reset_index(
            drop=True
        )
        columns = list(classifier.FEATURE_NAMES) + ["realized_volatility"]
        delta = np.abs(
            prefix[columns].to_numpy(dtype=np.float64)
            - comparable[columns].to_numpy(dtype=np.float64)
        )
        event_max = float(delta.max()) if delta.size else 0.0
        maximum_delta = max(maximum_delta, event_max)
        checked_rows += len(prefix)
        events.append(
            {
                "event": str(name),
                "rows": len(prefix),
                "max_abs_delta": event_max,
                "pass": bool(np.allclose(delta, 0.0, rtol=1e-12, atol=1e-12)),
            }
        )
    return {
        "events": events,
        "checked_rows": checked_rows,
        "max_abs_delta": maximum_delta,
        "pass": bool(events) and all(item["pass"] for item in events),
    }


def filter_prefix_audit(
    classifier: QRWRegimeClassifier,
    observations: pd.DataFrame,
) -> dict[str, Any]:
    events = []
    maximum_delta = 0.0
    checkpoints = 0
    for name, group in observations.groupby("event", sort=False):
        features = group[list(classifier.FEATURE_NAMES)].to_numpy(dtype=np.float64)[:600]
        if len(features) < 30:
            continue
        full = classifier.filter_proba_features(features)
        event_max = 0.0
        for end in range(30, len(features) + 1, 30):
            prefix = classifier.filter_proba_features(features[:end])
            delta = float(np.max(np.abs(prefix[-1] - full[end - 1])))
            event_max = max(event_max, delta)
            checkpoints += 1
        maximum_delta = max(maximum_delta, event_max)
        events.append(
            {
                "event": str(name),
                "rows": len(features),
                "max_abs_delta": event_max,
                "pass": event_max <= 1e-12,
            }
        )
    return {
        "events": events,
        "checkpoints": checkpoints,
        "max_abs_delta": maximum_delta,
        "pass": bool(events) and all(item["pass"] for item in events),
    }


def sequence_reset_audit(
    classifier: QRWRegimeClassifier,
    observations: pd.DataFrame,
) -> dict[str, Any]:
    parts = [
        group[list(classifier.FEATURE_NAMES)].to_numpy(dtype=np.float64)[:120]
        for _, group in observations.groupby("event", sort=False)
        if len(group) >= 120
    ][:3]
    combined = classifier.filter_proba_features(
        np.vstack(parts), lengths=[len(part) for part in parts]
    )
    separate = np.vstack(
        [classifier.filter_proba_features(part) for part in parts]
    )
    maximum_delta = float(np.max(np.abs(combined - separate)))
    return {
        "sequences": len(parts),
        "max_abs_delta": maximum_delta,
        "pass": bool(parts) and maximum_delta <= 1e-12,
    }


def offline_rejection_audit(
    classifier: QRWRegimeClassifier,
    labels: pd.DataFrame,
    fingerprint_path: Path,
) -> dict[str, Any]:
    fingerprinter = CrisisFingerprinter()
    fingerprinter.load_all_fingerprints(fingerprint_path)
    system = QRWEarlyWarningSystem(classifier, fingerprinter)
    sample = labels.iloc[:40].copy()
    sample["inference_mode"] = "forward_backward_offline"
    try:
        system.backtest_features(
            sample,
            [
                {
                    "name": str(sample.iloc[0]["event"]),
                    "crisis_timestamp": pd.Timestamp(sample.iloc[-1]["timestamp"]).isoformat(),
                }
            ],
        )
    except ValueError as exc:
        return {"pass": "rejects offline" in str(exc), "error": str(exc)}
    return {"pass": False, "error": "offline schema was accepted"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/track_b_data.yaml")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--skip-tests", action="store_true")
    args = parser.parse_args()

    config = yaml.safe_load(project_path(args.config).read_text(encoding="utf-8"))
    paths = config["paths"]
    settings = config["phase1"]
    market = pd.read_parquet(project_path(paths["processed"]))
    observations = pd.read_parquet(project_path(paths["features"]))
    labels = pd.read_parquet(project_path(paths["labels"]))
    classifier = QRWRegimeClassifier.load(project_path(paths["model"]))

    feature_prefix = feature_prefix_audit(
        classifier,
        market,
        qrw_window=int(settings["qrw_window_minutes"]),
        coin_sensitivity=float(settings["coin_sensitivity"]),
    )
    filter_prefix = filter_prefix_audit(classifier, observations)
    sequence_reset = sequence_reset_audit(classifier, observations)
    scaler_before = classifier.scaler.mean_.copy()
    classifier.filter_proba_features(
        observations[list(classifier.FEATURE_NAMES)].to_numpy(dtype=np.float64)[:100]
    )
    scaler_frozen = bool(np.array_equal(scaler_before, classifier.scaler.mean_))
    provenance_path, expected_provenance = feature_provenance_identity(config)
    cache_valid = feature_cache_is_valid(
        project_path(paths["features"]),
        provenance_path,
        expected_provenance,
    )
    schema_modes = sorted(labels["inference_mode"].dropna().astype(str).unique())
    causal_schema = schema_modes == [CAUSAL_INFERENCE_MODE]
    offline_rejection = offline_rejection_audit(
        classifier,
        labels,
        project_path(paths["fingerprints"]),
    )
    tests = (
        {"pass": False, "count": 0, "return_code": None, "output_tail": "skipped"}
        if args.skip_tests
        else run_tests()
    )
    checks = {
        "feature_prefix_invariance": feature_prefix["pass"],
        "online_filter_prefix_invariance": filter_prefix["pass"],
        "sequence_boundary_reset": sequence_reset["pass"],
        "train_scaler_frozen": scaler_frozen,
        "offline_smoothing_rejected": offline_rejection["pass"],
        "causal_output_schema": causal_schema,
        "feature_cache_provenance": cache_valid,
        "full_tests_pass": bool(tests["pass"]),
    }
    report = {
        "schema_version": 1,
        "phase": "R1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        **claim_fields(
            all(checks.values()),
            validation_scope="causal_engine_mechanics_not_predictive_validation",
        ),
        "r1_status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "feature_prefix_audit": feature_prefix,
        "online_filter_prefix_audit": filter_prefix,
        "sequence_reset_audit": sequence_reset,
        "offline_rejection_audit": offline_rejection,
        "label_inference_modes": schema_modes,
        "feature_cache_key": expected_provenance["cache_key"],
        "tests": tests,
        "limitations": [
            "BTC artifacts remain exploratory and in-sample",
            "Event-level train/validation/test isolation begins in R4",
            "Causal replay performance is not prospective accuracy",
        ],
    }
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "r1_status": report["r1_status"],
                "checks": checks,
                "tests": tests,
                "feature_prefix_max_delta": feature_prefix["max_abs_delta"],
                "filter_prefix_max_delta": filter_prefix["max_abs_delta"],
                "output": str(output.relative_to(ROOT)),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    if report["r1_status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
