"""Does the headline result survive moving the measurement point?

The claim that carries this project -- the fixed subordinated walk gives a
closer VaR than GARCH -- was measured at one place: the 95th percentile of a
30-minute return. A result that holds only there is a result about that choice,
and the first question anyone should ask is whether the point was picked
because it works.

This sweeps the tail level while holding everything else fixed. The walk's
parameters do not depend on the level -- it is fitted to a whole distribution by
CRPS -- so nothing is refitted and nothing is re-tuned; only the quantile read
off each arm's predictive law changes. Any movement in the answer is therefore
about the models, not about retraining.

It also sweeps the scoring rule, which was not the original plan. The first run
of this script reversed at VaR99, and the signed ratios showed why: GARCH won
there while understating the loss by a factor of 3.4, because the relative gap
saturates at 1.0 for an arm that understates and grows without bound for one
that overstates. That asymmetry is provable without looking at any result, so it
is reported rather than argued around -- both metrics appear side by side, and
the pinball loss has not been taken to the holdout.

Run on validation, not on the holdout. The holdout was spent once at VaR95 and
that result stands as it was scored; robustness is a supplementary question and
does not get to re-open it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.governance.claim_policy import claim_fields  # noqa: E402
from src.models.crisis_simulator import QRWCrisisSimulator  # noqa: E402
from scripts.calibrated_intervals import holm  # noqa: E402
from scripts.classical_baselines import (  # noqa: E402
    _terminal_from_paths,
    display_path,
    project_path,
)
from src.models.garch_model import GARCHBaseline  # noqa: E402
from scripts.train_dsqw import load_dataset, train_once  # noqa: E402
from src.models.dsqw import forecast_risk  # noqa: E402

LEVELS = (0.01, 0.05, 0.10)
# The two claims the holdout confirmed. Robustness is only interesting for
# results that exist; the marginal one did not replicate and is not swept.
CLAIMS = (
    ("unconditional", "garch"),
    ("unconditional", "climatology"),
)


def risk_at(sample: np.ndarray, level: float) -> float:
    return QRWCrisisSimulator.empirical_risk(sample, level=level)["var"]


def pinball_loss(forecast: np.ndarray, realized: np.ndarray, level: float) -> np.ndarray:
    """Per-event check loss of a VaR forecast against the realized returns.

    This is the scoring rule the quantile is defined by, and it fixes two things
    the relative gap gets wrong.

    It never estimates a realized quantile. A 180-minute window of overlapping
    30-minute returns carries about five independent observations, so the
    "realized VaR" the relative gap compares against is the minimum of roughly
    five draws -- a block split-half puts its disagreement with itself near 140
    percent at every level swept. The pinball loss scores against all the
    returns instead, so that label never has to be formed.

    It is also symmetric. ``|f - r| / |r|`` cannot exceed 1.0 when a model
    understates the loss and has no upper bound when it overstates, so it
    structurally rewards understating risk -- which for a risk model is the
    failure that matters.
    """
    difference = realized - forecast[:, None]
    return np.where(
        difference < 0, (level - 1.0) * difference, level * difference
    ).mean(axis=1)


def garch_sample(window: np.ndarray, horizon: int) -> np.ndarray:
    """Simulated horizon returns from a GARCH(1,1) fitted on the pre-onset window.

    Returned as a sample rather than a VaR so every level is read off the *same*
    simulation. Refitting per level would let the fit and the draw move too, and
    the whole point of this sweep is that nothing moves except the quantile.
    """
    model = GARCHBaseline(initial_price=100.0, random_state=0)
    model.fit(window[:, 0].astype(np.float64))
    return _terminal_from_paths(model.simulate(n_steps=horizon, n_paths=4000))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="data/track_b/ml/crisis_windows.npz")
    parser.add_argument("--config", default="config/track_b_data.yaml")
    parser.add_argument("--horizon", type=int, default=30)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--patience", type=int, default=60)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--output", default="reports/track_b/robustness_sweep.json")
    args = parser.parse_args()

    config = yaml.safe_load(project_path(args.config).read_text(encoding="utf-8"))
    tolerance = float(
        config.get("scenario_calibration", {}).get("risk_metric_tolerance", 0.20)
    )
    data = load_dataset(project_path(args.dataset))
    raw = np.load(project_path(args.dataset), allow_pickle=True)
    inputs, dates, split = raw["inputs"], raw["date"].astype(str), data["split"]
    by_index = np.flatnonzero(split == "validation")
    chronological = np.argsort(dates[by_index], kind="stable")
    validation = by_index[chronological]
    mask = np.zeros(len(split), dtype=bool)
    mask[by_index] = True
    train_targets = data["targets"][split == "train"].numpy()
    # Fitted once, outside the level loop, for the same reason.
    garch_samples = [garch_sample(inputs[index], args.horizon) for index in validation]
    print(f"validation: {len(validation)} events, horizon {args.horizon}m")
    print(f"sweeping tail levels {LEVELS}, nothing refitted between them\n")

    # The walk is fitted once. Its law is level-independent, so refitting per
    # level would only add seed noise to a comparison that is about the level.
    models = []
    for seed in range(args.seeds):
        model, record = train_once(
            "unconditional", data,
            seed=seed, epochs=args.epochs, learning_rate=args.learning_rate,
            patience=args.patience, tolerance=tolerance, weighting="crps",
        )
        models.append((model, record))

    targets = np.array([
        data["targets"][index].numpy().astype(np.float64) for index in validation
    ])

    measured: list[dict[str, Any]] = []
    coverage_by_level: dict[float, dict[str, float]] = {}
    for level in LEVELS:
        realized = np.array([
            risk_at(data["targets"][index].numpy().astype(np.float64), level)
            for index in validation
        ])
        climatology_var = float(np.median([
            risk_at(row.astype(np.float64), level) for row in train_targets
        ]))
        forecasts: dict[str, np.ndarray] = {
            "garch": np.array([
                risk_at(sample, level) for sample in garch_samples
            ]),
            "climatology": np.full(len(validation), climatology_var),
        }
        stacked = []
        for model, record in models:
            model.eval()
            with torch.no_grad():
                var, _ = forecast_risk(
                    model(record["standardizer"](data["inputs"][mask])), level=level
                )
            stacked.append(var.numpy())
        forecasts["unconditional"] = np.mean(stacked, axis=0)[chronological]

        scores = {
            "relative_gap": {
                arm: np.abs(values - realized) / np.abs(realized)
                for arm, values in forecasts.items()
            },
            "pinball": {
                arm: pinball_loss(values, targets, level)
                for arm, values in forecasts.items()
            },
        }
        coverage = {
            arm: float(np.mean(targets < values[:, None]))
            for arm, values in forecasts.items()
        }
        coverage_by_level[level] = coverage
        for metric, gaps in scores.items():
            for left, right in CLAIMS:
                measured.append({
                    "metric": metric,
                    "level": level,
                    "var_label": f"VaR{int((1 - level) * 100)}",
                    "left": left, "right": right,
                    "left_closer_on": int((gaps[left] < gaps[right]).sum()),
                    "events": int(len(realized)),
                    "wilcoxon_p": float(wilcoxon(gaps[left], gaps[right]).pvalue),
                    "median_score_left": float(np.median(gaps[left])),
                    "median_score_right": float(np.median(gaps[right])),
                    # Signed, because a relative gap above 1.0 can only come from
                    # overstating the loss, and which direction an arm misses in is
                    # the difference between a conservative model and a broken one.
                    "median_ratio_left": float(np.median(forecasts[left] / realized)),
                    "median_ratio_right": float(np.median(forecasts[right] / realized)),
                    "coverage_left": coverage[left],
                    "coverage_right": coverage[right],
                })

    # Holm across the whole family this run performs, not within each level.
    # The earlier version corrected within a level, which understates the number
    # of chances taken once the sweep also varies the scoring rule.
    adjusted = holm([row["wilcoxon_p"] for row in measured])
    rows: list[dict[str, Any]] = []
    for row, p_adjusted in zip(measured, adjusted):
        winner = row["left"] if row["left_closer_on"] * 2 > row["events"] else row["right"]
        rows.append({
            **row,
            "holm_p": float(p_adjusted),
            "family_size": len(measured),
            "winner": winner if p_adjusted < 0.05 else None,
        })

    for metric in ("relative_gap", "pinball"):
        print(f"\n--- scored by {metric} ---")
        print(
            f"{'level':<8}{'comparison':<32}{'wins':>8}{'Holm p':>10}"
            f"{'x/real L':>10}{'x/real R':>10}  verdict"
        )
        for row in rows:
            if row["metric"] != metric:
                continue
            verdict = f"{row['winner']} wins" if row["winner"] else "no difference"
            print(
                f"{row['var_label']:<8}{row['left'] + ' vs ' + row['right']:<32}"
                f"{row['left_closer_on']}/{row['events']:<5}{row['holm_p']:>10.4f}"
                f"{row['median_ratio_left']:>10.2f}{row['median_ratio_right']:>10.2f}  {verdict}"
            )

    # Exceedances are drawn from overlapping windows, so this is an unbiased
    # coverage estimate with a badly inflated standard error. It is reported as
    # a diagnostic, not run through a Kupiec test that would assume independence.
    print("\nempirical coverage (target = the level itself):")
    for level, coverage in coverage_by_level.items():
        line = "   ".join(f"{arm} {value:.3f}" for arm, value in coverage.items())
        print(f"  target {level:.2f}: {line}")

    holds = {
        f"{left} vs {right} [{metric}]": all(
            row["winner"] == left for row in rows
            if row["left"] == left and row["right"] == right and row["metric"] == metric
        )
        for metric in ("relative_gap", "pinball")
        for left, right in CLAIMS
    }
    print()
    for claim, survived in holds.items():
        print(
            f"{claim}: {'holds at every level swept' if survived else 'DOES NOT hold at every level'}"
        )

    checkpoint = {
        **claim_fields(True, validation_scope="tail_level_robustness_validation"),
        "levels": list(LEVELS),
        "horizon_minutes": args.horizon,
        "seeds": args.seeds,
        "note": "validation only; the holdout was spent once at VaR95 and is not re-opened",
        "metric_note": (
            "pinball is the proper scoring rule for a quantile and was added after "
            "the relative-gap sweep reversed at VaR99; it is reported beside the "
            "original metric, not in place of it, and has not been taken to holdout"
        ),
        "claim_holds_at_every_level": holds,
        "coverage_by_level": {str(k): v for k, v in coverage_by_level.items()},
        "results": rows,
    }
    destination = project_path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(checkpoint, indent=2), encoding="utf-8")
    print(f"\nwritten to {display_path(destination)}")


if __name__ == "__main__":
    main()
