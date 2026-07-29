"""Train the ablation ladder and report which ingredient, if any, is doing work.

Every rung gets the same optimizer, learning rate, epoch budget, early-stopping
rule and seeds. If they did not, a difference between rungs would be a
difference in tuning effort, which is the usual way an architecture is shown to
win.

Small samples make seed variance large enough to invent a winner, so each rung
is trained under several seeds and reported as a spread, not a point. Model
selection reads validation only. The test split is scored once, at the end, and
only for the rung validation already chose.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.governance.claim_policy import claim_fields  # noqa: E402
from src.models.conformal import (  # noqa: E402
    coverage_report,
    exchangeability_diagnostic,
    fit_interval,
    nonconformity,
)
from src.models.dsqw import (  # noqa: E402
    RUNGS,
    ScenarioForecaster,
    Standardizer,
    forecast_risk,
    scenario_loss,
    scenario_score,
)

WEIGHTINGS = ("crps", "tail")
# Declared before any result is seen: the project grades VaR95 and ES95 at a
# 20% tolerance, both of which live in the lowest five percent of the
# distribution, so the tail-weighted score is the one that matches the
# application. Plain CRPS is reported alongside it because the two can disagree,
# and that disagreement is a result rather than a nuisance.
SELECTION_SCORE = "tail"


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def load_dataset(path: Path) -> dict[str, Any]:
    data = np.load(path, allow_pickle=True)
    split = data["split"].astype(str)
    return {
        "inputs": torch.tensor(data["inputs"], dtype=torch.float64),
        "targets": torch.tensor(data["targets"], dtype=torch.float64),
        "split": split,
        "symbol": data["symbol"].astype(str),
        "date": data["date"].astype(str),
    }


def realized_risk(targets: torch.Tensor, level: float = 0.05, n_quadrature: int = 64):
    """Realized VaR and ES per event, matching the numpy estimator's convention."""
    var = torch.quantile(targets, level, dim=-1)
    midpoints = (torch.arange(n_quadrature, dtype=targets.dtype) + 0.5) / n_quadrature
    tail = torch.stack(
        [torch.quantile(targets, float(item * level), dim=-1) for item in midpoints],
        dim=-1,
    )
    return var, torch.minimum(tail.mean(dim=-1), var)


def evaluate(
    model: ScenarioForecaster,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    tolerance: float,
) -> dict[str, float]:
    model.eval()
    with torch.no_grad():
        output = model(inputs)
        var, es = forecast_risk(output)
        realized_var, realized_es = realized_risk(targets)
        var_gap = (var - realized_var).abs() / realized_var.abs().clamp(min=1e-12)
        es_gap = (es - realized_es).abs() / realized_es.abs().clamp(min=1e-12)
        within = ((var_gap <= tolerance) & (es_gap <= tolerance)).double().mean()
        scores = {
            name: float(scenario_score(output, targets, weighting=name).mean())
            for name in WEIGHTINGS
        }
    return {
        **scores,
        "median_var_gap": float(var_gap.median()),
        "median_es_gap": float(es_gap.median()),
        "within_tolerance": float(within),
        "events": int(len(targets)),
    }


def predict(
    model: ScenarioForecaster,
    inputs: torch.Tensor,
    targets: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-event forecast and realized VaR, which conformal calibrates on."""
    model.eval()
    with torch.no_grad():
        var, _ = forecast_risk(model(inputs))
        realized_var, _ = realized_risk(targets)
    return var.numpy(), realized_var.numpy()


def train_once(
    rung: str,
    data: dict[str, Any],
    *,
    seed: int,
    epochs: int,
    learning_rate: float,
    patience: int,
    tolerance: float,
    weighting: str,
) -> tuple[ScenarioForecaster, dict[str, Any]]:
    torch.manual_seed(seed)
    is_train = data["split"] == "train"
    is_validation = data["split"] == "validation"

    # Fitted on training events only: a standardizer that saw validation would
    # leak the scale of the very quantity being predicted.
    standardizer = Standardizer.fit(data["inputs"][is_train])
    train_inputs = standardizer(data["inputs"][is_train])
    validation_inputs = standardizer(data["inputs"][is_validation])
    train_targets = data["targets"][is_train]
    validation_targets = data["targets"][is_validation]

    model = ScenarioForecaster(rung)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    best_score, best_state, best_epoch, waited = float("inf"), None, 0, 0

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        loss = scenario_loss(model(train_inputs), train_targets, weighting=weighting)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        # Only the early-stopping score, not the full report: evaluate()
        # also computes the other weighting and the risk metrics, which are
        # wanted once at the end rather than on every one of 600 epochs.
        model.eval()
        with torch.no_grad():
            score = float(
                scenario_score(
                    model(validation_inputs), validation_targets,
                    weighting=weighting,
                ).mean()
            )
        if score < best_score - 1e-9:
            best_score, best_epoch, waited = score, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, {
        "seed": seed,
        "weighting": weighting,
        "best_epoch": best_epoch,
        "standardizer": standardizer,
        "train": evaluate(model, train_inputs, train_targets, tolerance),
        "validation": evaluate(
            model, validation_inputs, validation_targets, tolerance
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="data/track_b/ml/crisis_windows.npz")
    parser.add_argument("--config", default="config/track_b_data.yaml")
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--patience", type=int, default=80)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument(
        "--rungs",
        nargs="+",
        choices=list(RUNGS),
        help=(
            "Restrict the ladder, for a follow-up run that must use identical "
            "settings. Selection is only meaningful over the full ladder."
        ),
    )
    parser.add_argument(
        "--weightings",
        nargs="+",
        choices=list(WEIGHTINGS),
        help=(
            "Restrict which training objectives are run. A follow-up powered "
            "comparison needs many seeds of one cell, not one seed of many."
        ),
    )
    parser.add_argument("--output", default="reports/track_b/dsqw_ablation.json")
    parser.add_argument(
        "--score-test",
        action="store_true",
        help="Score the test split for the rung validation chose. Once.",
    )
    parser.add_argument(
        "--rescore-spent-holdout",
        action="store_true",
        help="Score the test split again after it has already been scored.",
    )
    args = parser.parse_args()

    config = yaml.safe_load(project_path(args.config).read_text(encoding="utf-8"))
    tolerance = float(
        config.get("scenario_calibration", {}).get("risk_metric_tolerance", 0.20)
    )
    data = load_dataset(project_path(args.dataset))
    counts = {
        split: int((data["split"] == split).sum())
        for split in ("train", "validation", "test")
    }
    print(f"events {counts}   assets {sorted(set(data['symbol'].tolist()))}")
    print(
        f"tolerance {tolerance:.0%}, {args.seeds} seeds per cell, "
        f"selection on validation {SELECTION_SCORE}-score\n"
    )

    ladder = tuple(args.rungs) if args.rungs else RUNGS
    objectives = tuple(args.weightings) if args.weightings else WEIGHTINGS
    if ladder != RUNGS:
        print(f"restricted ladder: {ladder}; selection is not meaningful here\n")
    results: dict[str, Any] = {}
    trained: dict[tuple[str, str], list] = {}
    metrics = (*WEIGHTINGS, "median_var_gap", "median_es_gap", "within_tolerance")

    header = f"{'trained on':<12}{'rung':<15}{'params':>7}"
    for name in WEIGHTINGS:
        header += f"{'val ' + name:>13}"
    header += f"{'VaR gap':>10}{'ES gap':>9}{'within':>9}"
    print(header)

    for weighting in objectives:
        for rung in ladder:
            runs = [
                train_once(
                    rung, data,
                    seed=seed, epochs=args.epochs,
                    learning_rate=args.learning_rate, patience=args.patience,
                    tolerance=tolerance, weighting=weighting,
                )
                for seed in range(args.seeds)
            ]
            trained[(weighting, rung)] = runs
            validation = [record["validation"] for _, record in runs]
            cell = {
                metric: {
                    "mean": float(np.mean([item[metric] for item in validation])),
                    "std": float(np.std([item[metric] for item in validation])),
                    "values": [float(item[metric]) for item in validation],
                }
                for metric in metrics
            }
            cell["train_score"] = float(
                np.mean([record["train"][weighting] for _, record in runs])
            )
            cell["best_epoch"] = [int(record["best_epoch"]) for _, record in runs]
            cell["parameters"] = int(
                sum(parameter.numel() for parameter in runs[0][0].parameters())
            )
            results[f"{weighting}/{rung}"] = cell
            line = f"{weighting:<12}{rung:<15}{cell['parameters']:>7}"
            for name in WEIGHTINGS:
                # Both scores and their seed spread in full: truncating this
                # printed "+-0" for every cell and hid that the tail score
                # cannot tell the rungs apart.
                line += (
                    f"  {cell[name]['mean']:.5f}+-{cell[name]['std']:.5f}"
                )
            line += (
                f"{cell['median_var_gap']['mean']:>10.1%}"
                f"{cell['median_es_gap']['mean']:>9.1%}"
                f"{cell['within_tolerance']['mean']:>9.1%}"
            )
            print(line)
        print()

    # Selection: the rung, among those trained on the declared objective, with
    # the best validation score on that same objective.
    if SELECTION_SCORE not in objectives:
        print(
            f"{SELECTION_SCORE!r} was not trained in this run, so no rung is "
            "selected and no conformal interval is fitted"
        )
        destination = project_path(args.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(
                {
                    **claim_fields(
                        True,
                        validation_scope="restricted_ablation_no_selection",
                    ),
                    "rungs": list(ladder),
                    "weightings": list(objectives),
                    "seeds": args.seeds,
                    "split_counts": counts,
                    "validation_results": results,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"written to {destination}")
        return
    candidates = {
        rung: results[f"{SELECTION_SCORE}/{rung}"][SELECTION_SCORE]["mean"]
        for rung in ladder
    }
    selected = min(candidates, key=candidates.get)
    disagreement = min(
        ladder, key=lambda rung: results[f"crps/{rung}"]["crps"]["mean"]
    )
    print(f"selected on validation {SELECTION_SCORE}-score: {selected}")
    if disagreement != selected:
        print(
            f"plain CRPS would have selected {disagreement} instead; the two "
            "scores disagree, which is reported rather than resolved by picking "
            "the more convenient one"
        )

    checkpoint = {
        **claim_fields(
            True, validation_scope="multi_asset_conditional_scenario_ablation"
        ),
        "rungs": list(ladder),
        "weightings": list(objectives),
        "selection_score": SELECTION_SCORE,
        "selected_rung": selected,
        "crps_would_select": disagreement,
        "seeds": args.seeds,
        "risk_metric_tolerance": tolerance,
        "split_counts": counts,
        "assets": sorted(set(data["symbol"].tolist())),
        "validation_results": results,
    }

    # --- distribution-free interval for the selected rung --------------------
    # Calibrated on validation, which the rung was selected on but never fitted
    # to, so the interval answers "how wrong can this forecast be" without
    # assuming anything about the error distribution.
    is_validation = data["split"] == "validation"
    forecasts, realized = [], None
    for model, record in trained[(SELECTION_SCORE, selected)]:
        validation_inputs = record["standardizer"](data["inputs"][is_validation])
        forecast, realized = predict(
            model, validation_inputs, data["targets"][is_validation]
        )
        forecasts.append(forecast)
    averaged = np.mean(forecasts, axis=0)
    residuals = nonconformity(averaged, realized)
    order = np.argsort(data["date"][is_validation])
    conformal: dict[str, Any] = {
        "calibrated_on": "validation",
        "exchangeability": exchangeability_diagnostic(
            residuals[order], np.arange(len(order), dtype=float)
        ),
        "levels": {},
    }
    print()
    for alpha in (0.2, 0.1):
        try:
            interval = fit_interval(averaged, realized, alpha=alpha)
        except ValueError as error:
            conformal["levels"][f"{1 - alpha:.0%}"] = {"unavailable": str(error)}
            continue
        report = coverage_report(interval, averaged, realized)
        conformal["levels"][f"{1 - alpha:.0%}"] = report
        print(
            f"conformal {1 - alpha:.0%} interval: forecast x/÷ "
            f"{interval.factor:.2f}, i.e. +-{interval.relative_width:.0%} "
            f"against a {tolerance:.0%} tolerance"
        )
    drift = conformal["exchangeability"]
    print(
        f"residual drift over validation: rho {drift['spearman_rho']:+.3f} "
        f"(p {drift['p_value']:.3f}); conformal assumes this is absent"
    )
    checkpoint["conformal"] = conformal

    if args.score_test:
        # Same discipline as the scenario holdout: a test split answers one
        # question once, and a rerun after seeing the answer turns it into a
        # second validation set.
        marker = project_path("reports/track_b/dsqw_test_scored.json")
        if marker.exists() and not args.rescore_spent_holdout:
            previous = json.loads(marker.read_text(encoding="utf-8"))
            raise SystemExit(
                f"the DSQW test split was already scored "
                f"({previous.get('generated_at', 'earlier')}), result in "
                f"{marker}. Pass --rescore-spent-holdout if that is intended."
            )
        is_test = data["split"] == "test"
        scores = []
        for model, record in trained[(SELECTION_SCORE, selected)]:
            test_inputs = record["standardizer"](data["inputs"][is_test])
            scores.append(
                evaluate(model, test_inputs, data["targets"][is_test], tolerance)
            )
        checkpoint["test_result"] = {
            "rung": selected,
            "events": int(is_test.sum()),
            **{
                metric: {
                    "mean": float(np.mean([item[metric] for item in scores])),
                    "std": float(np.std([item[metric] for item in scores])),
                }
                for metric in metrics
            },
        }
        summary = checkpoint["test_result"]
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(
            json.dumps(
                {
                    "generated_at": datetime.now(timezone.utc).isoformat(),
                    "rung": selected,
                    "events": summary["events"],
                    "median_var_gap": summary["median_var_gap"]["mean"],
                    "within_tolerance": summary["within_tolerance"]["mean"],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(
            f"\ntest ({summary['events']} events, {selected}): "
            f"VaR gap {summary['median_var_gap']['mean']:.1%}  "
            f"ES gap {summary['median_es_gap']['mean']:.1%}  "
            f"within {summary['within_tolerance']['mean']:.1%}"
        )

    destination = project_path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(checkpoint, indent=2), encoding="utf-8")
    print(f"\nwritten to {destination.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
