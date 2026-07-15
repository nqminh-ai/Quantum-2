"""Import fresh one-minute crisis windows for Track B from Binance Vision."""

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
import requests
import yaml


ROOT = Path(__file__).resolve().parents[1]
KLINE_COLUMNS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "trade_count",
    "taker_buy_base_volume",
    "taker_buy_quote_volume",
    "unused",
]


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    with config_path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("configuration root must be a mapping")
    return config


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def event_dates(start: str, end: str) -> list[date]:
    first = date.fromisoformat(start)
    last = date.fromisoformat(end)
    if last < first:
        raise ValueError("event end_date must not precede start_date")
    return [
        first + timedelta(days=offset)
        for offset in range((last - first).days + 1)
    ]


def parse_kline_archive(content: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        csv_names = [name for name in archive.namelist() if name.endswith(".csv")]
        if len(csv_names) != 1:
            raise ValueError(
                f"expected one kline CSV in archive, found {len(csv_names)}"
            )
        with archive.open(csv_names[0]) as source:
            frame = pd.read_csv(source, header=None, names=KLINE_COLUMNS)
    numeric_columns = [
        "open_time",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "quote_volume",
        "trade_count",
        "taker_buy_base_volume",
    ]
    frame[numeric_columns] = frame[numeric_columns].apply(
        pd.to_numeric, errors="raise"
    )
    timestamp_unit = "us" if frame["open_time"].median() > 1e14 else "ms"
    frame["timestamp"] = pd.to_datetime(
        frame["open_time"], unit=timestamp_unit, utc=True
    )
    denominator = frame["volume"].to_numpy(dtype=np.float64)
    numerator = (
        2.0 * frame["taker_buy_base_volume"].to_numpy(dtype=np.float64)
        - denominator
    )
    frame["obi"] = np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator),
        where=denominator > 0.0,
    ).clip(-1.0, 1.0)
    return frame[
        [
            "timestamp",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "quote_volume",
            "trade_count",
            "taker_buy_base_volume",
            "obi",
        ]
    ]


def derive_disjoint_controls(
    combined: pd.DataFrame,
    *,
    days_per_event: int = 1,
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    """Retag low-volatility, non-onset days as disjoint real controls."""
    if days_per_event < 1:
        raise ValueError("days_per_event must be positive")
    result = combined.copy()
    derived: list[dict[str, object]] = []
    next_order = int(result["event_order"].max()) + 1
    for event_name in result.loc[
        result["event_kind"] == "crisis", "event"
    ].drop_duplicates():
        event_mask = result["event"] == event_name
        event = result.loc[event_mask].sort_values("timestamp", kind="stable").copy()
        prices = event["close"].to_numpy(dtype=np.float64)
        if len(prices) <= 30:
            continue
        forward_return = np.full(len(event), np.nan)
        forward_return[:-30] = prices[30:] / prices[:-30] - 1.0
        onset_row = int(np.nanargmin(forward_return))
        onset_day = pd.Timestamp(event.iloc[onset_row]["timestamp"]).date()
        event["calendar_day"] = pd.to_datetime(event["timestamp"], utc=True).dt.date
        event["minute_return"] = np.log(event["close"].astype(float)).diff()
        event["rolling_volatility"] = event["minute_return"].rolling(
            30, min_periods=15
        ).std(ddof=0)
        daily_volatility = (
            event[event["calendar_day"] != onset_day]
            .groupby("calendar_day")["rolling_volatility"]
            .median()
            .dropna()
            .sort_values()
        )
        for day in daily_volatility.head(days_per_event).index:
            day_mask = event_mask & (
                pd.to_datetime(result["timestamp"], utc=True).dt.date == day
            )
            control_name = f"control_{event_name}_{day.isoformat()}"
            result.loc[day_mask, "event"] = control_name
            result.loc[day_mask, "event_kind"] = "control"
            result.loc[day_mask, "event_order"] = next_order
            derived.append(
                {
                    "name": control_name,
                    "source_event": event_name,
                    "date": day.isoformat(),
                    "rows": int(day_mask.sum()),
                    "selection": "lowest median trailing-30m volatility excluding onset day",
                }
            )
            next_order += 1
    result = result.sort_values(
        ["event_order", "timestamp"], kind="stable"
    ).reset_index(drop=True)
    return result, derived


def import_data(config: dict[str, Any], *, refresh: bool = False) -> pd.DataFrame:
    symbol = str(config["symbol"]).upper()
    interval = str(config["interval"])
    base_url = str(config["base_url"]).rstrip("/")
    raw_root = project_path(config["paths"]["raw"])
    session = requests.Session()
    session.headers["User-Agent"] = "qrw-crisis-intelligence/track-b"
    frames: list[pd.DataFrame] = []
    artifacts: list[dict[str, object]] = []

    for event_index, event in enumerate(config["events"]):
        event_name = str(event["name"])
        event_kind = str(event.get("kind", "crisis"))
        event_root = raw_root / event_name
        event_root.mkdir(parents=True, exist_ok=True)
        for day in event_dates(event["start_date"], event["end_date"]):
            filename = f"{symbol}-{interval}-{day.isoformat()}.zip"
            destination = event_root / filename
            url = f"{base_url}/{symbol}/{interval}/{filename}"
            if refresh or not destination.exists():
                response = session.get(url, timeout=60)
                response.raise_for_status()
                content = response.content
                destination.write_bytes(content)
                status = "downloaded"
            else:
                content = destination.read_bytes()
                status = "cached"
            frame = parse_kline_archive(content)
            frame.insert(0, "event_order", event_index)
            frame.insert(1, "event", event_name)
            frame.insert(2, "event_kind", event_kind)
            frame["source_file"] = filename
            frames.append(frame)
            artifacts.append(
                {
                    "event": event_name,
                    "event_kind": event_kind,
                    "date": day.isoformat(),
                    "url": url,
                    "status": status,
                    "rows": len(frame),
                    "sha256": hashlib.sha256(content).hexdigest(),
                }
            )
            print(f"{status:10s} {event_name:22s} {day} ({len(frame):,} rows)")

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values(
        ["event_order", "timestamp"], kind="stable"
    ).reset_index(drop=True)
    if combined.duplicated(["event", "timestamp"]).any():
        raise ValueError("duplicate event/timestamp rows in imported data")
    control_settings = config.get("derived_controls", {})
    derived_controls: list[dict[str, object]] = []
    if control_settings.get("enabled", False):
        combined, derived_controls = derive_disjoint_controls(
            combined,
            days_per_event=int(control_settings.get("days_per_event", 1)),
        )
    combined["log_return"] = combined.groupby("event", sort=False)["close"].transform(
        lambda values: np.log(values).diff().fillna(0.0)
    )
    numeric = combined.select_dtypes(include=[np.number]).to_numpy()
    if not np.isfinite(numeric).all():
        raise ValueError("imported dataset contains non-finite numeric values")

    output = project_path(config["paths"]["processed"])
    output.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(output, index=False)
    manifest_path = project_path(config["paths"]["manifest"])
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "dataset": "Track B crisis-window minute bars",
        "source": config["source"],
        "symbol": symbol,
        "interval": interval,
        "source_events": len(config["events"]),
        "output_sequences": int(combined["event"].nunique()),
        "derived_controls": derived_controls,
        "rows": len(combined),
        "timestamp_min": combined["timestamp"].min().isoformat(),
        "timestamp_max": combined["timestamp"].max().isoformat(),
        "obi_definition": "(2 * taker_buy_base_volume - volume) / volume",
        "artifacts": artifacts,
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Saved {len(combined):,} fresh rows to {output}")
    print(f"Saved provenance manifest to {manifest_path}")
    return combined


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/track_b_data.yaml")
    parser.add_argument(
        "--refresh", action="store_true", help="redownload existing raw archives"
    )
    return parser


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args()
    import_data(load_config(args.config), refresh=args.refresh)


if __name__ == "__main__":
    main()
