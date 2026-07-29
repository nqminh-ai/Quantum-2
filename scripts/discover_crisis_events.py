"""Discover crisis windows by scanning price history, not by recalling dates.

Choosing events from memory biases the set towards famous crises and towards
whatever the author happens to remember. This scans every day BTCUSDT has
traded, screens cheaply on daily bars, then measures the surviving candidates on
one-minute bars using the same statistic detect_crisis_onset uses.

Two stages so the download stays small: daily bars for the whole history are a
few hundred kilobytes, one-minute bars are fetched only for candidates.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import zipfile
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DAILY_URL = "https://data.binance.vision/data/spot/monthly/klines/{symbol}/1d/{symbol}-1d-{month}.zip"
MINUTE_URL = "https://data.binance.vision/data/spot/daily/klines/{symbol}/1m/{symbol}-1m-{day}.zip"
ONSET_HORIZON_MINUTES = 30


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def months(start: date, end: date) -> list[str]:
    result, cursor = [], date(start.year, start.month, 1)
    while cursor <= end:
        result.append(f"{cursor.year:04d}-{cursor.month:02d}")
        cursor = date(cursor.year + (cursor.month == 12), cursor.month % 12 + 1, 1)
    return result


def read_archive(content: bytes, columns: dict[int, str]) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        name = [item for item in archive.namelist() if item.endswith(".csv")][0]
        with archive.open(name) as source:
            return pd.read_csv(
                source,
                header=None,
                usecols=list(columns),
                names=list(columns.values()),
            )


def fetch(session: requests.Session, url: str, cache: Path) -> bytes | None:
    """Read from ``cache`` or download.

    The caller must put every parameter that changes the bytes into the cache
    path. It previously did not include the symbol, so scanning a second asset
    silently replayed the first one's archives and reported an identical event
    list -- a fabricated result that looked like a finding about market-wide
    crises.
    """
    if cache.exists():
        return cache.read_bytes()
    response = session.get(url, timeout=60)
    if response.status_code != 200:
        return None
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(response.content)
    return response.content


def daily_history(
    session: requests.Session, symbol: str, cache: Path, start: date, end: date
) -> pd.DataFrame:
    frames = []
    for month in months(start, end):
        content = fetch(
            session,
            DAILY_URL.format(symbol=symbol, month=month),
            cache / symbol / "daily" / f"{month}.zip",
        )
        if content is None:
            continue
        frame = read_archive(content, {0: "open_time", 1: "open", 3: "low", 4: "close"})
        # Per archive, never across them. Binance switched kline timestamps from
        # milliseconds to microseconds partway through the history, so a single
        # magnitude test over the concatenated frame mislabels one era or the
        # other and produces dates in the year 56971.
        unit = "us" if frame["open_time"].median() > 1e14 else "ms"
        frame["day"] = pd.to_datetime(frame["open_time"], unit=unit, utc=True).dt.date
        frames.append(frame)
    if not frames:
        raise RuntimeError("no daily history downloaded")
    history = pd.concat(frames, ignore_index=True)
    return history.drop_duplicates("day").sort_values("day").reset_index(drop=True)


def screen_daily(history: pd.DataFrame, *, screen_pct: float) -> list[date]:
    """Return days whose intraday low fell far below the prior close."""
    previous_close = history["close"].shift(1)
    drop = (history["low"] / previous_close - 1.0) * 100.0
    flagged = history.loc[drop <= screen_pct].copy()
    flagged["drop_pct"] = drop.loc[flagged.index]
    return flagged.sort_values("drop_pct")["day"].tolist()


def cluster(days: list[date], *, minimum_gap_days: int) -> list[tuple[date, date]]:
    """Group flagged days into non-overlapping spans.

    Ranking flagged days by their daily drop and keeping the worst one per
    cluster picks the wrong representative: the largest daily move and the
    largest 30-minute move are often on different days of the same episode.
    Measuring the whole span instead lets the minute-level rule decide, which is
    the statistic the acceptance threshold is defined on.

    Clusters are separated by gap alone. Chopping a long cluster at a maximum
    span produced adjacent spans that overlapped once padded, which the
    chronological split rejects. Over-long episodes are dropped later instead,
    on the same reasoning that excludes gradual selloffs.
    """
    if not days:
        return []
    ordered = sorted(days)
    spans: list[tuple[date, date]] = []
    start = previous = ordered[0]
    for day in ordered[1:]:
        if (day - previous).days >= minimum_gap_days:
            spans.append((start, previous))
            start = day
        previous = day
    spans.append((start, previous))
    return spans


def measure_window(
    session: requests.Session,
    symbol: str,
    cache: Path,
    span: tuple[date, date],
    *,
    pad_days: int,
) -> dict[str, Any] | None:
    first = span[0] - timedelta(days=pad_days)
    last = span[1] + timedelta(days=pad_days)
    days = [first + timedelta(days=n) for n in range((last - first).days + 1)]
    frames = []
    for day in days:
        content = fetch(
            session,
            MINUTE_URL.format(symbol=symbol, day=day.isoformat()),
            cache / symbol / "minute" / f"{day.isoformat()}.zip",
        )
        if content is None:
            return None
        frames.append(read_archive(content, {0: "open_time", 4: "close", 5: "volume"}))
    frame = pd.concat(frames, ignore_index=True)
    close = frame["close"].to_numpy(dtype=np.float64)
    forward = np.full(len(close), np.nan)
    forward[:-ONSET_HORIZON_MINUTES] = (
        close[ONSET_HORIZON_MINUTES:] / close[:-ONSET_HORIZON_MINUTES] - 1.0
    )
    worst_index = int(np.nanargmin(forward))
    unit = "us" if frame["open_time"].median() > 1e14 else "ms"
    worst_at = pd.to_datetime(
        frame["open_time"].iloc[worst_index], unit=unit, utc=True
    )
    return {
        "start_date": days[0].isoformat(),
        "end_date": days[-1].isoformat(),
        "onset_day": worst_at.date().isoformat(),
        "worst_forward_30m_pct": float(np.nanmin(forward) * 100.0),
        "window_drawdown_pct": float(
            (close / np.maximum.accumulate(close) - 1.0).min() * 100.0
        ),
        "rows": int(len(frame)),
        "completeness": float(len(frame) / (1440 * len(days))),
        "zero_volume_bars": int((frame["volume"].to_numpy(dtype=np.float64) <= 0).sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", default="BTCUSDT")
    parser.add_argument("--start", default="2017-08-01")
    parser.add_argument("--end", default=date.today().isoformat())
    parser.add_argument(
        "--screen-pct",
        type=float,
        default=-6.0,
        help="Daily screen; deliberately loose so the minute-level rule decides.",
    )
    parser.add_argument(
        "--accept-pct",
        type=float,
        default=-7.76,
        help="Acceptance on worst forward-30m, the same statistic as onset.",
    )
    parser.add_argument("--pad-days", type=int, default=1)
    parser.add_argument("--minimum-gap-days", type=int, default=7)
    parser.add_argument(
        "--maximum-window-days",
        type=int,
        default=16,
        help="Longer episodes are gradual selloffs, a regime this onset rule does not model.",
    )
    parser.add_argument("--min-completeness", type=float, default=0.999)
    parser.add_argument("--output", default="reports/track_b/event_discovery.json")
    args = parser.parse_args()

    cache = project_path("data/track_b/discovery_cache")
    session = requests.Session()
    session.headers["User-Agent"] = "qrw-crisis-intelligence/discovery"

    history = daily_history(
        session,
        args.symbol,
        cache,
        date.fromisoformat(args.start),
        date.fromisoformat(args.end),
    )
    print(f"daily history: {len(history)} days, {history['day'].min()} to {history['day'].max()}")

    flagged = screen_daily(history, screen_pct=args.screen_pct)
    # Every flagged day is measured. Truncating the candidate list by daily drop
    # was silently dropping real events whose daily move was moderate but whose
    # 30-minute move was severe.
    candidates = cluster(flagged, minimum_gap_days=args.minimum_gap_days)
    print(
        f"daily screen at {args.screen_pct}%: {len(flagged)} days "
        f"-> {len(candidates)} clusters, none dropped"
    )

    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    seen_windows: set[str] = set()
    for span in candidates:
        # First pass over the whole cluster locates the worst 30-minute move.
        # Long episodes contain many flagged days but one crash; spanning the
        # cluster would give windows of wildly different length and would have
        # thrown away the two most severe events in the dataset.
        located = measure_window(session, args.symbol, cache, span, pad_days=0)
        if located is None:
            print(f"  {span[0]}..{span[1]}  minute data unavailable")
            continue
        onset_day = date.fromisoformat(located["onset_day"])
        # Second pass measures a window of fixed length centred on that crash,
        # so every event is described on the same footing.
        measured = measure_window(
            session, args.symbol, cache, (onset_day, onset_day), pad_days=args.pad_days
        )
        if measured is None:
            print(f"  {onset_day}  minute data unavailable")
            continue
        if measured["start_date"] in seen_windows:
            continue
        seen_windows.add(measured["start_date"])
        measured["centre"] = onset_day.isoformat()
        measured["cluster"] = f"{span[0].isoformat()}..{span[1].isoformat()}"
        measured["flagged_days"] = sum(1 for day in flagged if span[0] <= day <= span[1])
        incomplete = measured["completeness"] < args.min_completeness
        window_days = (
            date.fromisoformat(measured["end_date"])
            - date.fromisoformat(measured["start_date"])
        ).days + 1
        measured["window_days"] = window_days
        too_long = window_days > args.maximum_window_days
        if (
            measured["worst_forward_30m_pct"] <= args.accept_pct
            and not incomplete
            and not too_long
        ):
            accepted.append(measured)
            verdict = "ACCEPT"
        else:
            rejected.append(measured)
            verdict = (
                "incomplete" if incomplete
                else "too long" if too_long
                else "below bar"
            )
        print(
            f"  {measured['start_date']}..{measured['end_date']}  "
            f"fwd30m {measured['worst_forward_30m_pct']:7.2f}%  "
            f"drawdown {measured['window_drawdown_pct']:7.2f}%  "
            f"complete {measured['completeness']:.3f}  {verdict}"
        )

    accepted.sort(key=lambda item: item["centre"])
    report = {
        "symbol": args.symbol,
        "history_days": len(history),
        "daily_screen_pct": args.screen_pct,
        "acceptance_pct": args.accept_pct,
        "minimum_gap_days": args.minimum_gap_days,
        "maximum_window_days": args.maximum_window_days,
        "candidates_screened": len(candidates),
        "accepted": accepted,
        "rejected": rejected,
    }
    destination = project_path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\naccepted {len(accepted)} of {len(candidates)} candidates")
    print(yaml.safe_dump(
        [
            {
                "name": f"crisis_{item['centre'].replace('-', '')}",
                "kind": "crisis",
                "start_date": item["start_date"],
                "end_date": item["end_date"],
            }
            for item in accepted
        ],
        sort_keys=False,
    ))
    print(f"written to {destination.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
