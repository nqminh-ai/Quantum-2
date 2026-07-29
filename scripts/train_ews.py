"""Does a sequence model beat classical signals at calling a crash early?

The scenario forecaster is capped by the number of crisis events. This task is
not: the label exists at every minute, so there are hundreds of thousands of
supervised points and a deep model can be judged rather than merely fitted.

Four models on identical samples, splits and metrics:

``prevalence``   Predict the base rate. The floor any claim must clear.
``volatility``   Realized volatility over the last 30 minutes -- the signal a
                 practitioner would reach for first, and the one a deep model
                 has to beat to be worth its complexity.
``logistic``     Regularized logistic regression on the same hand-crafted
                 summary statistics the scenario ladder's ``linear`` rung uses.
``temporal_cnn`` The dilated causal encoder from the scenario model, with a
                 binary head.

Average precision is the headline, not accuracy or ROC-AUC: positives are about
1.5 percent of minutes, where accuracy is meaningless and ROC-AUC is flattered
by the enormous negative class. Recall at a fixed alert budget is reported
alongside, because that is how such a system would actually be run.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.governance.claim_policy import claim_fields  # noqa: E402
from src.models.dsqw import TemporalEncoder, summary_statistics  # noqa: E402

MODELS = ("prevalence", "volatility", "logistic", "temporal_cnn")


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


class MinuteWindows:
    """Ragged per-event series, sliced into windows on demand.

    Materializing every window would cost ``samples * lookback * features``
    floats -- about 1.6 GB here -- for data that is 99 percent overlap. Slicing
    on demand keeps it at the size of the raw series.
    """

    def __init__(self, path: Path) -> None:
        data = np.load(path, allow_pickle=True)
        self.flat = data["flat"]
        self.offsets = data["offsets"]
        self.onset = data["onset"]
        self.split = data["split"].astype(str)
        self.symbol = data["symbol"].astype(str)
        self.date = data["date"].astype(str)
        self.lookback = int(data["lookback"])
        self.horizon = int(data["horizon"])

    def index(self, split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (event, end-bar, label) for every usable minute in a split."""
        events, ends, labels = [], [], []
        for event in np.flatnonzero(self.split == split):
            length = int(self.offsets[event + 1] - self.offsets[event])
            onset = int(self.onset[event])
            # A window ends at t and uses bars (t - lookback, t]. The label asks
            # whether onset lands in (t, t + horizon]; onset is at `length` since
            # the series was truncated there.
            last = length - 1
            first = self.lookback - 1
            if last < first:
                continue
            positions = np.arange(first, last + 1)
            events.append(np.full(len(positions), event))
            ends.append(positions)
            labels.append((onset - positions <= self.horizon).astype(np.int64))
        return (
            np.concatenate(events), np.concatenate(ends), np.concatenate(labels)
        )

    def windows(self, events: np.ndarray, ends: np.ndarray) -> np.ndarray:
        out = np.empty((len(events), self.lookback, self.flat.shape[1]), np.float32)
        for row, (event, end) in enumerate(zip(events, ends)):
            start = int(self.offsets[event]) + int(end) - self.lookback + 1
            out[row] = self.flat[start : start + self.lookback]
        return out


def scores(
    labels: np.ndarray,
    prediction: np.ndarray,
    budget: float,
    *,
    seed: int = 0,
) -> dict[str, float]:
    """Average precision, ROC-AUC, and recall at a fixed alert budget.

    The budget is enforced by taking the top ``budget * n`` scores, not by
    thresholding at a quantile. A constant predictor has every score equal to
    the quantile, so a threshold rule flags all of it and reports 100 percent
    recall on a 1 percent budget -- which is how a model with no signal looks
    like a perfect one. Ties are broken at random so the budget is exact.
    """
    if labels.max() == labels.min():
        return {"average_precision": float("nan"), "roc_auc": float("nan"),
                "recall_at_budget": float("nan"), "positives": int(labels.sum())}
    budgeted = max(1, int(round(budget * len(prediction))))
    jitter = np.random.default_rng(seed).random(len(prediction))
    order = np.lexsort((jitter, -prediction))[:budgeted]
    flagged = np.zeros(len(prediction), dtype=bool)
    flagged[order] = True
    recall = float(flagged[labels == 1].mean()) if labels.sum() else float("nan")
    return {
        "average_precision": float(average_precision_score(labels, prediction)),
        "roc_auc": float(roc_auc_score(labels, prediction)),
        "recall_at_budget": recall,
        "alert_rate": float(flagged.mean()),
        "positives": int(labels.sum()),
        "samples": int(len(labels)),
    }


class CrashHead(nn.Module):
    def __init__(self, n_features: int = 5, latent: int = 32) -> None:
        super().__init__()
        self.encoder = TemporalEncoder(n_features=n_features, latent=latent)
        self.head = nn.Sequential(nn.Linear(latent, latent), nn.GELU(), nn.Linear(latent, 1))

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(sequence)).squeeze(-1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="data/track_b/ml/ews_series.npz")
    parser.add_argument("--negatives-per-positive", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--alert-budget", type=float, default=0.01)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--output", default="reports/track_b/ews_deep.json")
    args = parser.parse_args()

    data = MinuteWindows(project_path(args.dataset))
    splits = {name: data.index(name) for name in ("train", "validation", "test")}
    for name, (_, _, labels) in splits.items():
        print(
            f"{name:<11}{len(labels):>9,} samples  "
            f"{int(labels.sum()):>6,} positives ({labels.mean():.2%})"
        )

    generator = np.random.default_rng(0)

    def subsample(split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Keep every positive and a bounded number of negatives, for training only.

        Evaluation always uses the full split: a metric computed on a balanced
        sample would report a precision the deployed system never sees.
        """
        events, ends, labels = splits[split]
        positive = np.flatnonzero(labels == 1)
        negative = np.flatnonzero(labels == 0)
        keep = generator.choice(
            negative,
            size=min(len(negative), args.negatives_per_positive * len(positive)),
            replace=False,
        )
        chosen = np.sort(np.concatenate([positive, keep]))
        return events[chosen], ends[chosen], labels[chosen]

    train_events, train_ends, train_labels = subsample("train")
    print(
        f"\ntraining on {len(train_labels):,} sampled minutes "
        f"({train_labels.mean():.1%} positive); evaluation uses the full splits\n"
    )
    train_windows = data.windows(train_events, train_ends)
    mean = train_windows.reshape(-1, train_windows.shape[-1]).mean(axis=0)
    std = train_windows.reshape(-1, train_windows.shape[-1]).std(axis=0)
    std[std < 1e-12] = 1.0

    def prepare(split: str) -> tuple[np.ndarray, np.ndarray]:
        events, ends, labels = splits[split]
        return (data.windows(events, ends) - mean) / std, labels

    validation_windows, validation_labels = prepare("validation")
    results: dict[str, Any] = {}

    # --- classical arms ------------------------------------------------------
    normalized_train = (train_windows - mean) / std
    volatility_train = normalized_train[:, -30:, 0].std(axis=1)
    volatility_validation = validation_windows[:, -30:, 0].std(axis=1)
    results["prevalence"] = scores(
        validation_labels, np.full(len(validation_labels), 0.5), args.alert_budget
    )
    results["volatility"] = scores(
        validation_labels, volatility_validation, args.alert_budget
    )

    features_train = summary_statistics(
        torch.tensor(normalized_train, dtype=torch.float64)
    ).numpy()
    features_validation = summary_statistics(
        torch.tensor(validation_windows, dtype=torch.float64)
    ).numpy()
    logistic = LogisticRegression(max_iter=2000, C=1.0).fit(
        features_train, train_labels
    )
    results["logistic"] = scores(
        validation_labels,
        logistic.predict_proba(features_validation)[:, 1],
        args.alert_budget,
    )

    # --- deep arm ------------------------------------------------------------
    inputs = torch.tensor(normalized_train, dtype=torch.float32)
    targets = torch.tensor(train_labels, dtype=torch.float32)
    validation_inputs = torch.tensor(validation_windows, dtype=torch.float32)
    deep_runs = []
    for seed in range(args.seeds):
        torch.manual_seed(seed)
        model = CrashHead(n_features=inputs.shape[-1]).to(torch.float32)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
        # Positives are rare even after subsampling, so the loss is reweighted
        # rather than the data rebalanced further.
        weight = torch.tensor(
            (targets == 0).sum().item() / max((targets == 1).sum().item(), 1),
            dtype=torch.float32,
        )
        criterion = nn.BCEWithLogitsLoss(pos_weight=weight)
        best, best_state, trajectory = -np.inf, None, []
        for _ in range(args.epochs):
            model.train()
            order = torch.randperm(len(inputs))
            for start in range(0, len(order), args.batch_size):
                batch = order[start : start + args.batch_size]
                optimizer.zero_grad()
                criterion(model(inputs[batch]), targets[batch]).backward()
                optimizer.step()
            model.eval()
            with torch.no_grad():
                prediction = torch.cat([
                    model(validation_inputs[i : i + 4096])
                    for i in range(0, len(validation_inputs), 4096)
                ]).numpy()
            score = average_precision_score(validation_labels, prediction)
            trajectory.append(float(score))
            if score > best:
                best = score
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            prediction = torch.cat([
                model(validation_inputs[i : i + 4096])
                for i in range(0, len(validation_inputs), 4096)
            ]).numpy()
        run = scores(validation_labels, prediction, args.alert_budget)
        # Whether the budget was the binding constraint is answerable, not a
        # matter of opinion: if the best epoch is the last one, it was.
        run["trajectory"] = trajectory
        run["best_epoch"] = int(np.argmax(trajectory))
        deep_runs.append(run)
    results["temporal_cnn"] = {
        metric: float(np.mean([run[metric] for run in deep_runs]))
        for metric in ("average_precision", "roc_auc", "recall_at_budget", "alert_rate")
    }
    results["temporal_cnn"]["average_precision_std"] = float(
        np.std([run["average_precision"] for run in deep_runs])
    )
    results["temporal_cnn"]["trajectories"] = [run["trajectory"] for run in deep_runs]
    results["temporal_cnn"]["best_epoch"] = [run["best_epoch"] for run in deep_runs]
    still_improving = [
        run["best_epoch"] >= args.epochs - 2 for run in deep_runs
    ]
    results["temporal_cnn"]["budget_was_binding"] = bool(any(still_improving))
    print(
        f"\ndeep model best epoch per seed: "
        f"{[run['best_epoch'] for run in deep_runs]} of {args.epochs}"
    )
    if any(still_improving):
        print("  at least one seed peaked at the last epoch: the budget bound it")
    else:
        print("  every seed peaked before the end: more epochs would not help")
    results["temporal_cnn"]["positives"] = deep_runs[0]["positives"]
    results["temporal_cnn"]["samples"] = deep_runs[0]["samples"]

    base_rate = float(validation_labels.mean())
    print(f"{'model':<15}{'avg precision':>15}{'lift':>7}{'ROC-AUC':>9}"
          f"{'recall@' + f'{args.alert_budget:.0%}':>12}")
    for name in MODELS:
        stats = results[name]
        lift = stats["average_precision"] / base_rate if base_rate else float("nan")
        print(
            f"{name:<15}{stats['average_precision']:>15.4f}{lift:>7.2f}"
            f"{stats['roc_auc']:>9.4f}{stats['recall_at_budget']:>12.1%}"
        )
    print(f"\nbase rate {base_rate:.4f}; average precision equals it for a "
          f"model with no signal")

    checkpoint = {
        **claim_fields(True, validation_scope="multi_asset_early_warning_validation"),
        "models": list(MODELS),
        "alert_budget": args.alert_budget,
        "base_rate": base_rate,
        "negatives_per_positive": args.negatives_per_positive,
        "seeds": args.seeds,
        "split_sizes": {
            name: {"samples": int(len(labels)), "positives": int(labels.sum())}
            for name, (_, _, labels) in splits.items()
        },
        "validation_results": results,
    }
    destination = project_path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(checkpoint, indent=2), encoding="utf-8")
    print(f"\nwritten to {destination.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
