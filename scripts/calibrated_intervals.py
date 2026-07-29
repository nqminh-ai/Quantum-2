"""What this project can actually deliver: an interval that holds its coverage.

Every arm fails the point-forecast test. Graded on "is VaR95 within 20 percent",
the best is 11 of 51. That is the right question to have asked and the wrong
question to stop on, because a risk desk does not need a point estimate it can
trust to a fifth -- it needs a range, and it needs to know the range holds.

So the deliverable is restated. For each method, calibrate a distribution-free
interval and then measure whether it covers. Two calibrations, because the data
violates what the simpler one assumes:

``split``     Calibrate once on the earlier half of validation, measure coverage
              on the later half. This is the deployment situation: calibration
              always comes from the past. It is also where a drifting market
              breaks the exchangeability guarantee, and the measured shortfall
              is the point rather than an embarrassment.
``adaptive``  Adaptive conformal inference, which moves the working level after
              every event so long-run coverage converges without assuming
              exchangeability. Individual intervals lose their guarantee; the
              stream keeps it.

The comparison a risk desk cares about is not which arm has the smallest error.
It is which arm gives the **narrowest interval that still covers**. An arm that
covers by being enormous is useless, and one that is narrow and under-covers is
worse than useless.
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
from src.models.conformal import (  # noqa: E402
    adaptive_intervals,
    coverage_report,
    exchangeability_diagnostic,
    fit_interval,
    nonconformity,
)
from scripts.classical_baselines import (  # noqa: E402
    climatology,
    empirical_risk,
    ewma_normal,
    garch,
    gbm,
    historical,
    display_path,
    project_path,
)
from scripts.train_dsqw import load_dataset, predict, train_once  # noqa: E402

# Pre-specified before any pairwise number was computed. Twenty-one pairs are
# available among seven arms; testing all of them and reporting the winners
# would be the multiplicity failure this project keeps auditing for. These four
# are the questions the design was built to answer, and Holm corrects across
# exactly these four.
COMPARISONS = (
    ("dsqw", "climatology", "does the walk plus a learned encoder beat a lookup table"),
    ("unconditional", "climatology", "does the walk alone beat a lookup table"),
    ("dsqw", "unconditional", "does conditioning on the event help at all"),
    ("unconditional", "garch", "does the walk beat the standard risk model"),
)

CLASSICAL = ("historical", "ewma_normal", "garch", "gbm", "climatology")
LEARNED = ("unconditional", "dsqw")


def holm(pvalues: list[float]) -> list[float]:
    """Holm step-down adjustment, controlling the family-wise error rate.

    Uniformly more powerful than Bonferroni at the same guarantee, which matters
    with only four tests and 51 events. Kept at module level so the tests
    exercise this function rather than a copy that could drift from it.
    """
    order = np.argsort(pvalues)
    adjusted = np.empty(len(pvalues))
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(pvalues) - rank) * float(pvalues[index]))
        adjusted[index] = min(1.0, running)
    return adjusted.tolist()


def classical_forecasts(
    inputs: np.ndarray,
    chosen: np.ndarray,
    horizon: int,
    seed: int,
    constant: tuple[float, float],
) -> dict[str, np.ndarray]:
    """Per-event VaR95 from each classical arm, in the given event order."""
    out: dict[str, list[float]] = {arm: [] for arm in CLASSICAL}
    for index in chosen:
        observable = inputs[index][:, 0].astype(np.float64)
        out["historical"].append(historical(observable, horizon)[0])
        out["ewma_normal"].append(ewma_normal(observable, horizon)[0])
        out["garch"].append(garch(observable, horizon, seed)[0])
        out["gbm"].append(gbm(observable, horizon, seed)[0])
        out["climatology"].append(constant[0])
    return {arm: np.asarray(values, dtype=np.float64) for arm, values in out.items()}


def learned_forecasts(
    data: dict[str, Any],
    chosen_mask: np.ndarray,
    *,
    seeds: int,
    epochs: int,
    patience: int,
    learning_rate: float,
    tolerance: float,
) -> dict[str, np.ndarray]:
    """Per-event VaR95 from the learned arms, averaged over seeds.

    Averaging across seeds rather than reporting one is deliberate: the powered
    comparison showed a single seed of ``direct`` can land anywhere between a
    21 and a 59 percent median gap, so a single-seed interval would describe
    that seed rather than the method.
    """
    out: dict[str, np.ndarray] = {}
    for rung in LEARNED:
        stacked = []
        for seed in range(seeds):
            model, record = train_once(
                rung, data,
                seed=seed, epochs=epochs, learning_rate=learning_rate,
                patience=patience, tolerance=tolerance, weighting="crps",
            )
            forecast, _ = predict(
                model,
                record["standardizer"](data["inputs"][chosen_mask]),
                data["targets"][chosen_mask],
            )
            stacked.append(forecast)
        out[rung] = np.mean(stacked, axis=0)
    return out


def assess(
    forecast: np.ndarray,
    realized: np.ndarray,
    *,
    alpha: float,
    warmup: int,
    step: float,
) -> dict[str, Any]:
    half = len(forecast) // 2
    result: dict[str, Any] = {}
    try:
        interval = fit_interval(forecast[:half], realized[:half], alpha=alpha)
        result["split"] = coverage_report(interval, forecast[half:], realized[half:])
        result["split"]["calibration_events"] = half
    except ValueError as error:
        result["split"] = {"unavailable": str(error)}
    result["adaptive"] = {
        key: value
        for key, value in adaptive_intervals(
            forecast, realized, alpha=alpha, warmup=warmup, step=step
        ).items()
        if key not in ("covered", "factors", "working_levels")
    }
    residuals = nonconformity(forecast, realized)
    result["exchangeability"] = exchangeability_diagnostic(
        residuals, np.arange(len(residuals), dtype=float)
    )
    result["median_relative_gap"] = float(
        np.median(np.abs(forecast - realized) / np.abs(realized))
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="data/track_b/ml/crisis_windows.npz")
    parser.add_argument("--config", default="config/track_b_data.yaml")
    parser.add_argument(
        "--split",
        default="validation",
        choices=["validation", "test"],
        help="test is single-use and scored once, after everything is frozen.",
    )
    parser.add_argument(
        "--rescore-spent-holdout",
        action="store_true",
        help="Score the test split again after it has already been scored.",
    )
    parser.add_argument("--alpha", type=float, default=0.2, help="target miss rate")
    parser.add_argument("--warmup", type=int, default=12)
    parser.add_argument("--step", type=float, default=0.05)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--patience", type=int, default=60)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--horizon", type=int, default=30)
    parser.add_argument("--output")
    args = parser.parse_args()
    output = args.output or (
        f"reports/track_b/calibrated_intervals_{args.split}.json"
        if args.split == "test"
        else "reports/track_b/calibrated_intervals.json"
    )

    destination = project_path(output)
    if args.split == "test" and destination.exists() and not args.rescore_spent_holdout:
        previous = json.loads(destination.read_text(encoding="utf-8"))
        raise SystemExit(
            f"the test split was already scored here "
            f"({previous.get('date_range', 'earlier')}); result in {destination}. "
            "A holdout answers one question once. Pass --rescore-spent-holdout "
            "only if the rerun is genuinely intended, and say so in the report."
        )

    config = yaml.safe_load(project_path(args.config).read_text(encoding="utf-8"))
    tolerance = float(
        config.get("scenario_calibration", {}).get("risk_metric_tolerance", 0.20)
    )
    data = load_dataset(project_path(args.dataset))
    raw = np.load(project_path(args.dataset), allow_pickle=True)
    inputs = raw["inputs"]
    dates = raw["date"].astype(str)
    split = data["split"]

    # Chronological order matters: adaptive conformal is a stream, and the split
    # calibration must come from before the events it covers. Boolean masking
    # returns events in ascending index order, so `chronological` is the one
    # permutation that takes model output into date order.
    by_index = np.flatnonzero(split == args.split)
    chronological = np.argsort(dates[by_index], kind="stable")
    validation = by_index[chronological]
    mask = np.zeros(len(split), dtype=bool)
    mask[by_index] = True

    realized = np.array([
        empirical_risk(data["targets"][index].numpy().astype(np.float64))[0]
        for index in validation
    ])
    constant = climatology(data["targets"][split == "train"].numpy())
    print(
        f"{args.split}: {len(validation)} events in date order, "
        f"{dates[validation][0]} to {dates[validation][-1]}"
    )
    print(f"target coverage {1 - args.alpha:.0%}, tolerance for reference {tolerance:.0%}\n")

    forecasts = classical_forecasts(
        inputs, validation, args.horizon, 0, constant
    )
    learned = learned_forecasts(
        data, mask,
        seeds=args.seeds, epochs=args.epochs, patience=args.patience,
        learning_rate=args.learning_rate, tolerance=tolerance,
    )
    for rung, values in learned.items():
        forecasts[rung] = values[chronological]

    results = {
        arm: assess(
            values, realized,
            alpha=args.alpha, warmup=args.warmup, step=args.step,
        )
        for arm, values in forecasts.items()
    }

    print(f"{'arm':<15}{'median gap':>11}{'split cover':>13}{'split width':>13}"
          f"{'adapt cover':>13}{'adapt width':>13}")
    for arm in (*CLASSICAL, *LEARNED):
        stats = results[arm]
        split_stats = stats["split"]
        if "unavailable" in split_stats:
            split_text = ("n/a", "n/a")
        else:
            split_text = (
                f"{split_stats['empirical_coverage']:.0%}",
                f"±{split_stats['relative_width']:.0%}",
            )
        adaptive = stats["adaptive"]
        print(
            f"{arm:<15}{stats['median_relative_gap']:>11.1%}"
            f"{split_text[0]:>13}{split_text[1]:>13}"
            f"{adaptive['empirical_coverage']:>12.0%}"
            f"{'±' + format(adaptive['median_relative_width'], '.0%'):>13}"
        )

    print(f"\nnominal coverage is {1 - args.alpha:.0%}; an arm that covers by being")
    print("enormous is not useful, and one that is narrow and under-covers is worse.")

    # --- pre-specified paired comparisons ------------------------------------
    # Paired on the event: all seven arms forecast the same 51 crises, so an
    # unpaired test would throw away the fact that some crises are simply harder
    # and compare the arms through that noise instead of through each other.
    gaps = {
        arm: np.abs(values - realized) / np.abs(realized)
        for arm, values in forecasts.items()
    }
    raw_p: list[float] = []
    measured: list[tuple[str, str, str, int, float]] = []
    for left, right, question in COMPARISONS:
        if np.allclose(gaps[left], gaps[right]):
            raw_p.append(1.0)
            measured.append((left, right, question, 0, 1.0))
            continue
        p_value = float(wilcoxon(gaps[left], gaps[right]).pvalue)
        raw_p.append(p_value)
        measured.append((
            left, right, question,
            int((gaps[left] < gaps[right]).sum()),
            p_value,
        ))
    adjusted = holm(raw_p)

    print(
        f"\npaired on the event, {len(realized)} events, Holm across "
        f"{len(COMPARISONS)} pre-specified tests"
    )
    comparisons: list[dict[str, Any]] = []
    for (left, right, question, wins, p_value), p_adjusted in zip(measured, adjusted):
        # The Wilcoxon test is two-sided, so a small p-value says the arms differ,
        # not which one won. Printing "SIGNIFICANT" beside the first-named arm
        # while the win count favours the second is how a reader ends up with the
        # conclusion reversed, so the winner is named explicitly.
        winner = left if wins * 2 > len(realized) else right
        verdict = (
            f"{winner} wins" if p_adjusted < 0.05 else "no difference detected"
        )
        print(
            f"  {left} vs {right}: {left} closer on {wins}/{len(realized)}, "
            f"p={p_value:.4f}, Holm p={p_adjusted:.4f}  ->  {verdict}"
        )
        print(f"      {question}")
        comparisons.append({
            "left": left,
            "right": right,
            "question": question,
            "left_closer_on": wins,
            "winner": winner if p_adjusted < 0.05 else None,
            "events": int(len(realized)),
            "wilcoxon_p": p_value,
            "holm_p": float(p_adjusted),
            "significant_at_5pct": bool(p_adjusted < 0.05),
            "median_gap_left": float(np.median(gaps[left])),
            "median_gap_right": float(np.median(gaps[right])),
        })

    checkpoint = {
        **claim_fields(
            True,
            validation_scope=f"calibrated_interval_coverage_{args.split}",
        ),
        "split": args.split,
        "target_coverage": 1.0 - args.alpha,
        "adaptive_step": args.step,
        "warmup": args.warmup,
        "seeds": args.seeds,
        "events": len(validation),
        "date_range": [dates[validation][0], dates[validation][-1]],
        "climatology_var_95": constant[0],
        "risk_metric_tolerance": tolerance,
        "results": results,
        "prespecified_comparisons": comparisons,
        "per_event": {
            "date": [str(value) for value in dates[validation]],
            "realized_var_95": realized.tolist(),
            **{arm: values.tolist() for arm, values in forecasts.items()},
        },
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(checkpoint, indent=2), encoding="utf-8")
    print(f"\nwritten to {display_path(destination)}")


if __name__ == "__main__":
    main()
