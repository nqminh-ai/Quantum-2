"""Assemble the per-minute early-warning dataset across every scanned asset.

The scenario forecaster is limited by the number of crisis events, a couple of
hundred. Early warning is not: the label is defined at every minute, so the same
archives yield on the order of a million supervised points, which is enough for a
sequence model to be judged on rather than merely fitted.

The label at minute ``t`` is one if onset falls in ``(t, t + horizon]``, using
only bars up to and including ``t``. Two exclusions matter:

* Minutes at or after onset are dropped. The market is already in crisis there,
  and labelling them "no onset coming" teaches the model to call the crash it is
  standing in a calm period.
* The first ``lookback`` minutes of each window are dropped, since their feature
  window would reach outside the archive.

Splits reuse the same by-date chronological assignment as the scenario dataset,
so an event cannot sit in train for one asset and test for another.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.crisis_fingerprinter import CrisisFingerprinter  # noqa: E402
from scripts.build_ml_dataset import (  # noqa: E402
    FEATURE_NAMES,
    assign_splits,
    features,
    project_path,
    read_window,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lookback", type=int, default=180)
    parser.add_argument("--horizon", type=int, default=30)
    parser.add_argument("--train-fraction", type=float, default=0.6)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--output", default="data/track_b/ml/ews_series.npz")
    args = parser.parse_args()

    cache = project_path("data/track_b/discovery_cache")
    discoveries = {}
    for path in sorted(project_path("reports/track_b").glob("event_discovery*.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        discoveries[report["symbol"]] = report
    if not discoveries:
        raise FileNotFoundError("no event_discovery*.json found")
    print(f"assets: {', '.join(sorted(discoveries))}")

    series: list[np.ndarray] = []
    onsets: list[int] = []
    records: list[dict[str, Any]] = []
    for symbol, report in sorted(discoveries.items()):
        for item in report["accepted"]:
            frame = read_window(
                cache, symbol,
                date.fromisoformat(item["start_date"]),
                date.fromisoformat(item["end_date"]),
            )
            onset = CrisisFingerprinter.detect_crisis_onset(frame)
            # Both sides UTC-aware: numpy's datetime64 is naive, and comparing
            # it against a tz-aware column raises rather than silently shifting.
            onset_index = int((frame["timestamp"] < onset).sum())
            if onset_index <= args.lookback + args.horizon:
                records.append({
                    "symbol": symbol, "date": item["centre"], "kept": False,
                    "reason": f"onset at bar {onset_index}, needs more than "
                              f"{args.lookback + args.horizon} bars before it",
                })
                continue
            window = features(frame)
            window[0, 0] = window[1, 0]
            series.append(window[:onset_index].astype(np.float32))
            onsets.append(onset_index)
            records.append({
                "symbol": symbol, "date": item["centre"], "kept": True,
                "onset_index": onset_index, "bars": int(onset_index),
            })

    kept = [row for row in records if row["kept"]]
    assignment = assign_splits(
        [row["date"] for row in kept],
        (args.train_fraction, args.validation_fraction,
         1.0 - args.train_fraction - args.validation_fraction),
    )
    for row in kept:
        row["split"] = assignment[row["date"]]

    # Ragged series are stored flat with offsets rather than padded: padding
    # 233 windows to the longest would triple the file for nothing.
    lengths = np.array([len(item) for item in series], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    flat = np.concatenate(series, axis=0)

    usable = int((lengths - args.lookback - args.horizon).clip(min=0).sum())
    positives = int(sum(min(args.horizon, length) for length in lengths))
    print(f"events kept {len(kept)}, dropped {len(records) - len(kept)}")
    print(
        f"pre-onset minutes {int(lengths.sum()):,}  usable samples {usable:,}  "
        f"positives about {positives:,} ({positives / max(usable, 1):.2%})"
    )
    for split in ("train", "validation", "test"):
        subset = [row for row in kept if row["split"] == split]
        days = sorted({row["date"] for row in subset})
        print(
            f"  {split:<11}{len(subset):>4} events  {len(days):>3} dates  "
            f"{days[0] if days else '-'} to {days[-1] if days else '-'}"
        )

    destination = project_path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        destination,
        flat=flat,
        offsets=offsets,
        onset=np.array(onsets, dtype=np.int64),
        split=np.array([row["split"] for row in kept]),
        symbol=np.array([row["symbol"] for row in kept]),
        date=np.array([row["date"] for row in kept]),
        lookback=np.array(args.lookback),
        horizon=np.array(args.horizon),
        feature_names=np.array(list(FEATURE_NAMES)),
    )
    print(f"\nflat {flat.shape}  written to {destination.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
