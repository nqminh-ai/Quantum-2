"""Assemble the multi-asset supervised dataset for the conditional forecaster.

Two decisions here are the difference between a forecasting problem and a
reconstruction problem, and both differ from the fingerprint pipeline.

**The target is strictly after onset.** ``build_crisis_library`` measures its
crisis window from onset minus three hours to onset plus one, so three quarters
of what it calls the crisis is data a forecaster would already have seen.
Reproducing that distribution is largely reproducing the run-up. Here the input
is the window before onset and the target is the window after it, with no shared
bar, so a model cannot score by copying.

**Splits are by calendar date, never by (asset, event).** Crises are largely
market-wide: on the 18 dates BTCUSDT and ETHUSDT share, the worst forward-30m
moves correlate at r = 0.78. Assigning BTCUSDT 2020-03-12 to train and ETHUSDT
2020-03-12 to test would leak most of the answer across the split while looking
like two independent events. Every asset's copy of a date lands on the same side.

Writes a compressed npz plus a manifest recording the split and its hash.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import zipfile
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.crisis_fingerprinter import CrisisFingerprinter  # noqa: E402

# Binance kline columns actually needed. The archives already hold every column;
# the discovery scan only parsed three, so this needs no new download.
COLUMNS = {
    0: "open_time", 1: "open", 2: "high", 3: "low", 4: "close",
    5: "volume", 8: "trades", 9: "taker_buy_base",
}
FEATURE_NAMES = ("log_return", "obi", "log_volume", "range_pct", "log_trades")


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def read_window(cache: Path, symbol: str, first: date, last: date) -> pd.DataFrame:
    frames = []
    day = first
    while day <= last:
        archive_path = cache / symbol / "minute" / f"{day.isoformat()}.zip"
        if not archive_path.exists():
            raise FileNotFoundError(f"{archive_path} is missing")
        with zipfile.ZipFile(io.BytesIO(archive_path.read_bytes())) as archive:
            name = [item for item in archive.namelist() if item.endswith(".csv")][0]
            with archive.open(name) as source:
                frames.append(
                    pd.read_csv(
                        source, header=None,
                        usecols=list(COLUMNS), names=list(COLUMNS.values()),
                    )
                )
        day += timedelta(days=1)
    frame = pd.concat(frames, ignore_index=True)
    unit = "us" if frame["open_time"].median() > 1e14 else "ms"
    frame["timestamp"] = pd.to_datetime(frame["open_time"], unit=unit, utc=True)
    return frame.sort_values("timestamp").reset_index(drop=True)


def features(frame: pd.DataFrame) -> np.ndarray:
    """Per-bar features, all computable from the bar itself or earlier bars."""
    close = frame["close"].to_numpy(dtype=np.float64)
    volume = frame["volume"].to_numpy(dtype=np.float64)
    taker = frame["taker_buy_base"].to_numpy(dtype=np.float64)
    trades = frame["trades"].to_numpy(dtype=np.float64)
    high = frame["high"].to_numpy(dtype=np.float64)
    low = frame["low"].to_numpy(dtype=np.float64)

    log_return = np.zeros_like(close)
    log_return[1:] = np.diff(np.log(close))
    with np.errstate(divide="ignore", invalid="ignore"):
        # Order-book imbalance from taker flow: +1 all buying, -1 all selling.
        obi = np.where(volume > 0.0, (2.0 * taker - volume) / volume, 0.0)
    return np.column_stack([
        log_return,
        np.clip(obi, -1.0, 1.0),
        np.log1p(volume),
        np.where(low > 0.0, (high - low) / low, 0.0),
        np.log1p(trades),
    ]).astype(np.float64)


def build(
    cache: Path,
    discoveries: dict[str, Path],
    *,
    input_minutes: int,
    target_minutes: int,
    horizon: int,
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
    records: list[dict[str, Any]] = []
    inputs: list[np.ndarray] = []
    targets: list[np.ndarray] = []

    for symbol, path in sorted(discoveries.items()):
        report = json.loads(path.read_text(encoding="utf-8"))
        for item in report["accepted"]:
            frame = read_window(
                cache, symbol,
                date.fromisoformat(item["start_date"]),
                date.fromisoformat(item["end_date"]),
            )
            onset = CrisisFingerprinter.detect_crisis_onset(frame)
            stamp = frame["timestamp"]
            before = frame.loc[stamp < onset]
            after = frame.loc[stamp >= onset]
            if len(before) < input_minutes or len(after) < target_minutes:
                records.append({
                    "symbol": symbol, "date": item["centre"], "kept": False,
                    "reason": f"need {input_minutes} before and {target_minutes} "
                              f"after onset, have {len(before)} and {len(after)}",
                })
                continue

            window = features(before.tail(input_minutes).reset_index(drop=True))
            # The first log return of a slice is fabricated from no predecessor.
            window[0, 0] = window[1, 0] if len(window) > 1 else 0.0
            target_close = after.head(target_minutes)["close"].to_numpy(np.float64)
            target_return = np.diff(np.log(target_close))
            cumulative = np.concatenate([[0.0], np.cumsum(target_return)])
            overlapping = cumulative[horizon:] - cumulative[:-horizon]

            inputs.append(window)
            targets.append(overlapping)
            records.append({
                "symbol": symbol,
                "date": item["centre"],
                "onset": onset.isoformat(),
                "kept": True,
                "worst_forward_30m_pct": item["worst_forward_30m_pct"],
                "target_var_95": float(np.quantile(overlapping, 0.05)),
                "index": len(inputs) - 1,
            })
    return records, np.asarray(inputs), np.asarray(targets)


def assign_splits(
    dates: list[str], fractions: tuple[float, float, float]
) -> dict[str, str]:
    """Chronological split over unique dates, so no date straddles a boundary."""
    unique = sorted(set(dates))
    n_train = int(round(len(unique) * fractions[0]))
    n_validation = int(round(len(unique) * fractions[1]))
    assignment = {}
    for index, day in enumerate(unique):
        if index < n_train:
            assignment[day] = "train"
        elif index < n_train + n_validation:
            assignment[day] = "validation"
        else:
            assignment[day] = "test"
    return assignment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-minutes", type=int, default=180)
    parser.add_argument("--target-minutes", type=int, default=180)
    parser.add_argument("--horizon", type=int, default=30)
    parser.add_argument("--train-fraction", type=float, default=0.6)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--output", default="data/track_b/ml/crisis_windows.npz")
    parser.add_argument("--manifest", default="data/track_b/ml/dataset_manifest.json")
    args = parser.parse_args()

    cache = project_path("data/track_b/discovery_cache")
    discoveries = {}
    for path in sorted(project_path("reports/track_b").glob("event_discovery*.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        discoveries[report["symbol"]] = path
    if not discoveries:
        raise FileNotFoundError("no event_discovery*.json found; run the scans first")
    print(f"assets: {', '.join(sorted(discoveries))}")

    records, inputs, targets = build(
        cache, discoveries,
        input_minutes=args.input_minutes,
        target_minutes=args.target_minutes,
        horizon=args.horizon,
    )
    kept = [row for row in records if row["kept"]]
    dropped = [row for row in records if not row["kept"]]
    print(f"events kept {len(kept)}, dropped {len(dropped)}")

    assignment = assign_splits(
        [row["date"] for row in kept],
        (args.train_fraction, args.validation_fraction,
         1.0 - args.train_fraction - args.validation_fraction),
    )
    for row in kept:
        row["split"] = assignment[row["date"]]
    split_of = np.array([row["split"] for row in kept])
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
        inputs=inputs,
        targets=targets,
        split=split_of,
        symbol=np.array([row["symbol"] for row in kept]),
        date=np.array([row["date"] for row in kept]),
    )

    payload = {
        "input_minutes": args.input_minutes,
        "target_minutes": args.target_minutes,
        "horizon_minutes": args.horizon,
        "feature_names": list(FEATURE_NAMES),
        "assets": sorted(discoveries),
        "events_kept": len(kept),
        "events_dropped": len(dropped),
        "unique_dates": len(set(row["date"] for row in kept)),
        "split_counts": {
            split: int((split_of == split).sum())
            for split in ("train", "validation", "test")
        },
        "split_is_by_date": True,
        "records": records,
    }
    payload["hash"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()
    project_path(args.manifest).write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print(f"\ninputs {inputs.shape}  targets {targets.shape}")
    print(f"written to {destination.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
