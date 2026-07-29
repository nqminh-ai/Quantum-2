"""Decide, on training data alone, whether analog matching earns its place.

The scenario forecaster borrowed a matched analog's crisis coin. This audits
that choice by leave-one-out over the training events, where there are 13
comparisons rather than the validation set's 4, so the answer is not decided by
one event moving.

Two sections.

**Coin isolation.** Every arm is given the target's true crisis return scale, so
the only thing that varies is the coin. This is a diagnostic, not a forecast:
the true scale is not observable before onset. It answers "if magnitude were
solved perfectly, would the matched shape be right?"

    own       the event's own calibrated coin, an in-sample ceiling
    matched   the coin of its nearest neighbour among the other events
    median    the median coin of the other events, using no matching at all
    oracle    the coin, among the other events, that actually scores best
    worst     the one that scores worst

`oracle` and `worst` are unreachable; they bound what any similarity metric
could ever deliver. If `oracle` is far better than `median`, the library holds
the answer and the lookup key is at fault. If it is not, matching cannot work
however it is implemented.

**Feasible forecasters.** End-to-end arms that read nothing after the target's
onset, so their scores are honest out-of-sample numbers at n=13.

Writes reports/track_b/analog_selection_audit.json. Read-only with respect to
the fingerprint library and the frozen split.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.governance.claim_policy import claim_fields  # noqa: E402
from src.models.crisis_fingerprinter import CrisisFingerprinter  # noqa: E402
from src.models.crisis_simulator import QRWCrisisSimulator, ReturnScale  # noqa: E402
from src.models.event_split import load_frozen_split  # noqa: E402
from scripts.scenario_validation import (  # noqa: E402
    crisis_scale,
    forecast,
    library_constants,
    precursor_returns,
    realized_risk,
)

DIAGNOSTIC_ARMS = ("own", "matched", "median", "oracle", "worst")
FEASIBLE_ARMS = ("raw", "amplified_median", "unconditional")


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def risk_of(
    simulator: QRWCrisisSimulator,
    coin: dict[str, float],
    scale: ReturnScale,
) -> tuple[float, float]:
    """Closed-form VaR and ES, so the ranking is not decided by sampling noise.

    At 500 sampled paths the standard deviation of VaR95 was 8% of |VaR| against
    a 20% tolerance, which is the same order as the differences being ranked.
    """
    risk = simulator.terminal_risk(
        coin["theta"], coin["phi"], scale, tail_index=coin.get("tail_index")
    )
    return risk["var"], risk["es"]


def gaps(
    forecast_var: float,
    forecast_es: float,
    realized_var: float,
    realized_es: float,
) -> tuple[float, float]:
    return (
        abs(forecast_var - realized_var) / max(abs(realized_var), 1e-12),
        abs(forecast_es - realized_es) / max(abs(realized_es), 1e-12),
    )


def median_coin(fingerprints: list[dict[str, Any]]) -> dict[str, float]:
    coins = [item["calibrated_coin"] for item in fingerprints]
    return {
        "theta": float(np.median([item["theta"] for item in coins])),
        "phi": float(np.median([item["phi"] for item in coins])),
        "tail_index": float(np.median([item["tail_index"] for item in coins])),
    }


def summarize(pairs: list[tuple[float, float]], tolerance: float) -> dict[str, Any]:
    var_gaps = np.array([pair[0] for pair in pairs], dtype=np.float64)
    es_gaps = np.array([pair[1] for pair in pairs], dtype=np.float64)
    return {
        "events": len(pairs),
        "within_tolerance": int(
            np.sum((var_gaps <= tolerance) & (es_gaps <= tolerance))
        ),
        "median_var_gap": float(np.median(var_gaps)),
        "median_es_gap": float(np.median(es_gaps)),
        "mean_var_gap": float(np.mean(var_gaps)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/track_b_data.yaml")
    parser.add_argument("--output", default="reports/track_b/analog_selection_audit.json")
    args = parser.parse_args()

    config = yaml.safe_load(project_path(args.config).read_text(encoding="utf-8"))
    settings = config.get("scenario_calibration", {})
    horizon = int(settings.get("n_steps", 30))
    tolerance = float(settings.get("risk_metric_tolerance", 0.20))

    frozen = load_frozen_split(project_path("data/track_b/splits/split_manifest.json"))
    builder = CrisisFingerprinter()
    library = builder.load_all_fingerprints(project_path(config["paths"]["fingerprints"]))
    names = list(frozen["development_train"])
    train = {name: library[name] for name in names}
    if len(train) < 4:
        raise ValueError(
            f"leave-one-out needs at least 4 training events, got {len(train)}"
        )
    simulator = QRWCrisisSimulator(
        n_steps=horizon, n_paths=int(settings.get("n_paths", 500))
    )

    scales = {name: crisis_scale(simulator, train[name], horizon) for name in names}
    truth = {
        name: realized_risk(
            simulator,
            np.asarray(train[name]["realized"]["log_return"], dtype=np.float64),
            horizon,
        )
        for name in names
    }

    # Gap of every (target, donor coin) pair at the target's true scale. Computed
    # once so `oracle` and `worst` cost nothing extra.
    pair_gap = np.zeros((len(names), len(names), 2), dtype=np.float64)
    for i, target in enumerate(names):
        for j, donor in enumerate(names):
            var_95, es_95 = risk_of(
                simulator, train[donor]["calibrated_coin"], scales[target]
            )
            pair_gap[i, j] = gaps(var_95, es_95, *truth[target])

    diagnostic: dict[str, list[tuple[float, float]]] = {}
    feasible: dict[str, list[tuple[float, float]]] = {}
    similarities: list[float] = []
    picks: dict[str, list[str]] = {"matched": [], "oracle": []}
    rows: list[dict[str, Any]] = []

    for i, name in enumerate(names):
        held_out = [j for j in range(len(names)) if j != i]
        others = {names[j]: train[names[j]] for j in held_out}
        target = train[name]

        builder.fingerprints = others
        features = np.asarray(
            target["precursor_signature"]["feature_mean"], dtype=np.float64
        )
        ranked = builder.get_top_similar_crisis(features, n=1, which="precursor")
        matched_key = ranked[0]["key"]
        similarities.append(float(ranked[0]["similarity"]))

        oracle_j = min(held_out, key=lambda j: pair_gap[i, j].sum())
        worst_j = max(held_out, key=lambda j: pair_gap[i, j].sum())
        picks["matched"].append(matched_key)
        picks["oracle"].append(names[oracle_j])

        loo_coin = median_coin(list(others.values()))
        loo_scale, _ = library_constants(simulator, others, horizon)

        arm_gaps = {
            "own": tuple(pair_gap[i, i]),
            "matched": tuple(pair_gap[i, names.index(matched_key)]),
            "median": gaps(
                *risk_of(simulator, loo_coin, scales[name]), *truth[name]
            ),
            "oracle": tuple(pair_gap[i, oracle_j]),
            "worst": tuple(pair_gap[i, worst_j]),
        }
        for arm, value in arm_gaps.items():
            diagnostic.setdefault(arm, []).append(value)

        library_amplification = float(np.median([
            crisis_scale(simulator, value, horizon).slope
            / max(
                abs(
                    simulator.calibrate_return_scale(
                        {
                            **value,
                            "realized": {
                                "log_return": precursor_returns(value).tolist()
                            },
                        },
                        theta=value["calibrated_coin"]["theta"],
                        phi=value["calibrated_coin"]["phi"],
                        tail_index=value["calibrated_coin"].get("tail_index"),
                        horizon=horizon,
                    ).slope
                ),
                1e-12,
            )
            for value in others.values()
        ]))

        feasible_gaps = {}
        for arm in FEASIBLE_ARMS:
            result = forecast(
                simulator,
                target,
                others[matched_key],
                variant=arm,
                horizon=horizon,
                library_amplification=library_amplification,
                library_scale=loo_scale,
                library_coin=loo_coin,
            )
            value = gaps(result["var_95"], result["es_95"], *truth[name])
            feasible.setdefault(arm, []).append(value)
            feasible_gaps[arm] = value

        rows.append({
            "event": name,
            "matched_analog": matched_key,
            "matched_similarity": float(ranked[0]["similarity"]),
            "oracle_analog": names[oracle_j],
            "matched_is_oracle": matched_key == names[oracle_j],
            "true_scale_slope": scales[name].slope,
            "diagnostic_var_gap": {arm: value[0] for arm, value in arm_gaps.items()},
            "diagnostic_es_gap": {arm: value[1] for arm, value in arm_gaps.items()},
            "feasible_var_gap": {arm: value[0] for arm, value in feasible_gaps.items()},
            "feasible_es_gap": {arm: value[1] for arm, value in feasible_gaps.items()},
        })
        print(
            f"{name:<22}matched={matched_key:<22}sim={ranked[0]['similarity']:.3f}  "
            f"oracle={names[oracle_j]:<22}{'HIT' if matched_key == names[oracle_j] else ''}"
        )

    matched_var = np.array([pair[0] for pair in diagnostic["matched"]])
    median_var = np.array([pair[0] for pair in diagnostic["median"]])
    matched_es = np.array([pair[1] for pair in diagnostic["matched"]])
    median_es = np.array([pair[1] for pair in diagnostic["median"]])
    paired = {
        "var": {
            "matched_better_on": int(np.sum(matched_var < median_var)),
            "events": len(matched_var),
            "wilcoxon_p": float(wilcoxon(matched_var, median_var).pvalue),
        },
        "es": {
            "matched_better_on": int(np.sum(matched_es < median_es)),
            "events": len(matched_es),
            "wilcoxon_p": float(wilcoxon(matched_es, median_es).pvalue),
        },
    }
    oracle_hits = sum(1 for row in rows if row["matched_is_oracle"])

    print(f"\nmatched analog similarity: median {np.median(similarities):.4f}  "
          f"range {min(similarities):.4f}..{max(similarities):.4f}")
    print(f"matched analog is the oracle analog on {oracle_hits}/{len(names)} events\n")

    print("coin isolation, target's true scale held fixed (diagnostic, not a forecast)")
    print(f"  {'arm':<10}{'median VaR':>11}{'median ES':>11}{'within 20%':>12}")
    diagnostic_summary = {}
    for arm in DIAGNOSTIC_ARMS:
        stats = summarize(diagnostic[arm], tolerance)
        diagnostic_summary[arm] = stats
        print(
            f"  {arm:<10}{stats['median_var_gap']:>10.1%}{stats['median_es_gap']:>11.1%}"
            f"{stats['within_tolerance']:>8}/{stats['events']}"
        )

    print("\nfeasible forecasters, nothing read after onset")
    print(f"  {'arm':<18}{'median VaR':>11}{'median ES':>11}{'within 20%':>12}")
    feasible_summary = {}
    for arm in FEASIBLE_ARMS:
        stats = summarize(feasible[arm], tolerance)
        feasible_summary[arm] = stats
        print(
            f"  {arm:<18}{stats['median_var_gap']:>10.1%}{stats['median_es_gap']:>11.1%}"
            f"{stats['within_tolerance']:>8}/{stats['events']}"
        )

    selected = max(
        FEASIBLE_ARMS,
        key=lambda arm: (
            feasible_summary[arm]["within_tolerance"],
            -feasible_summary[arm]["median_var_gap"] - feasible_summary[arm]["median_es_gap"],
        ),
    )
    print(
        f"\npaired matched vs median coin: matched better on "
        f"{paired['var']['matched_better_on']}/{paired['var']['events']} events for VaR "
        f"(p={paired['var']['wilcoxon_p']:.3f}), "
        f"{paired['es']['matched_better_on']}/{paired['es']['events']} for ES "
        f"(p={paired['es']['wilcoxon_p']:.3f})"
    )
    print(f"selected on training data: {selected}")

    checkpoint = {
        **claim_fields(
            True,
            validation_scope="leave_one_out_protocol_selection_on_training_events",
        ),
        "purpose": "select the scenario forecast protocol without touching validation",
        "train_events": names,
        "horizon_minutes": horizon,
        "risk_metric_tolerance": tolerance,
        "matched_similarity": {
            "median": float(np.median(similarities)),
            "min": float(min(similarities)),
            "max": float(max(similarities)),
        },
        "matched_is_oracle_count": oracle_hits,
        "diagnostic_summary": diagnostic_summary,
        "feasible_summary": feasible_summary,
        "paired_matched_vs_median": paired,
        "selected_variant": selected,
        "results": rows,
    }
    destination = project_path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(checkpoint, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"written to {destination.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
