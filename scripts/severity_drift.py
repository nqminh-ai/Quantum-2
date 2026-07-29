"""Test whether crisis severity is stationary across the event history.

The unconditional forecaster is a constant fitted on the training era. That is
only defensible if crisis magnitude is stationary. It is not: BTCUSDT crises
have become milder as the market matured, so a chronological split places the
constant in the wrong era by construction, and the holdout result cannot be read
without this.

Read-only. Does not touch the spent holdout result.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from scipy.stats import mannwhitneyu, spearmanr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.governance.claim_policy import claim_fields  # noqa: E402
from src.models.crisis_fingerprinter import CrisisFingerprinter  # noqa: E402
from src.models.crisis_simulator import QRWCrisisSimulator  # noqa: E402
from src.models.event_split import load_frozen_split  # noqa: E402


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/track_b_data.yaml")
    parser.add_argument("--output", default="reports/track_b/severity_drift.json")
    args = parser.parse_args()

    config = yaml.safe_load(project_path(args.config).read_text(encoding="utf-8"))
    settings = config.get("scenario_calibration", {})
    horizon = int(settings.get("n_steps", 30))

    frozen = load_frozen_split(project_path("data/track_b/splits/split_manifest.json"))
    library = CrisisFingerprinter().load_all_fingerprints(
        project_path(config["paths"]["fingerprints"])
    )
    simulator = QRWCrisisSimulator(
        n_steps=horizon, n_paths=int(settings.get("n_paths", 500))
    )
    split_of = {
        name: split
        for split, names in frozen.items()
        if isinstance(names, list)
        for name in names
    }

    rows: list[dict[str, Any]] = []
    for name, fingerprint in library.items():
        risk = simulator.empirical_risk(
            simulator.horizon_returns(fingerprint["realized"]["log_return"], horizon)
        )
        rows.append({
            "event": name,
            "split": split_of.get(name, "unassigned"),
            "onset": pd.Timestamp(fingerprint["metadata"]["crisis_timestamp"]),
            "var_95": risk["var"],
            "es_95": risk["es"],
            "peak_drawdown_pct": float(fingerprint["metadata"]["peak_drawdown_pct"]),
        })
    frame = pd.DataFrame(rows).sort_values("onset").reset_index(drop=True)

    print(f"{'event':<22}{'split':<24}{'VaR95':>9}{'ES95':>9}{'drawdown':>10}")
    for _, row in frame.iterrows():
        print(
            f"{row['event']:<22}{row['split']:<24}{row['var_95']:>9.4f}"
            f"{row['es_95']:>9.4f}{row['peak_drawdown_pct']:>10.2f}"
        )

    # Spearman rather than Pearson: the question is whether severity is trending,
    # and one 2020-03 outlier would carry a Pearson on 23 points.
    ordinal = frame["onset"].astype("int64").to_numpy(dtype=np.float64)
    trend = {}
    print()
    for column in ("var_95", "es_95", "peak_drawdown_pct"):
        rho, p = spearmanr(ordinal, frame[column])
        trend[column] = {"spearman_rho": float(rho), "p_value": float(p)}
        # VaR and ES are negative, so a positive rho means milder over time.
        print(
            f"{column:<18} rho vs time {rho:+.3f}  p {p:.4f}  "
            f"({'milder' if rho > 0 else 'more severe'} over time)"
        )

    # Could this have been known before the holdout was spent? The answer decides
    # whether the drift is a usable finding or only an explanation. It is only an
    # explanation: without the holdout events the trend is not there at all.
    detectability = {}
    print()
    for label, subset in (
        ("all events", frame),
        ("excluding final_test", frame[frame["split"] != "final_test"]),
        ("development_train only", frame[frame["split"] == "development_train"]),
    ):
        rho, p = spearmanr(
            subset["onset"].astype("int64").to_numpy(dtype=np.float64),
            subset["var_95"],
        )
        detectability[label] = {
            "events": int(len(subset)),
            "spearman_rho": float(rho),
            "p_value": float(p),
        }
        print(f"detectable in {label:<24} n={len(subset):2d}  rho {rho:+.3f}  p {p:.4f}")

    train = frame.loc[frame["split"] == "development_train", "var_95"]
    holdout = frame.loc[frame["split"] == "final_test", "var_95"]
    era = {}
    if len(train) and len(holdout):
        _, p_value = mannwhitneyu(train, holdout)
        era = {
            "train_median_var_95": float(train.median()),
            "train_range": [float(train.min()), float(train.max())],
            "final_test_median_var_95": float(holdout.median()),
            "final_test_range": [float(holdout.min()), float(holdout.max())],
            "mann_whitney_p": float(p_value),
            "constant_mismatch_fraction": float(
                abs(train.median() - holdout.median()) / abs(holdout.median())
            ),
        }
        print(
            f"\ntrain      n={len(train):2d} median VaR95 {train.median():+.4f} "
            f"range [{train.min():+.4f},{train.max():+.4f}]"
        )
        print(
            f"final_test n={len(holdout):2d} median VaR95 {holdout.median():+.4f} "
            f"range [{holdout.min():+.4f},{holdout.max():+.4f}]"
        )
        print(f"Mann-Whitney train vs final_test: p = {p_value:.4f}")
        print(
            f"\nA constant fitted on train misses the holdout era's own median by "
            f"{era['constant_mismatch_fraction']:.0%}, which alone exceeds the "
            f"{float(settings.get('risk_metric_tolerance', 0.20)):.0%} tolerance."
        )

    checkpoint = {
        **claim_fields(True, validation_scope="stationarity_diagnostic_all_events"),
        "purpose": "explain the holdout result; not a forecast and not a fix",
        "horizon_minutes": horizon,
        "trend_vs_time": trend,
        "detectability_without_the_holdout": detectability,
        "era_comparison": era,
        "events": [
            {**row, "onset": row["onset"].isoformat()}
            for row in frame.to_dict(orient="records")
        ],
    }
    destination = project_path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(checkpoint, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nwritten to {destination.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
