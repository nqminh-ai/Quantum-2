"""Collect a full licensed FiinQuant VN30F1M/VN30 route in yearly chunks."""

from __future__ import annotations

import argparse
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import sys

import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from archive.vn.data.fiinquant_adapter import FiinQuantAdapterError, FiinQuantHistoricalClient  # noqa: E402
from archive.vn.data.fiinquant_credentials import FiinQuantCredentialError, load_fiinquant_credentials  # noqa: E402


def _year_chunks(start: date, end: date) -> list[tuple[date, date]]:
    chunks = []
    for year in range(start.year, end.year + 1):
        chunks.append((max(start, date(year, 1, 1)), min(end, date(year, 12, 31))))
    return chunks


def _sample_entries(
    frame: pd.DataFrame,
    *,
    output_root: Path,
    dataset: str,
    instrument_column: str,
    configured_days: list[dict],
) -> list[dict]:
    entries: list[dict] = []
    for item in configured_days:
        day = pd.to_datetime(item["date"], dayfirst=True).date()
        sample = frame[frame["timestamp"].dt.date == day]
        if sample.empty:
            continue
        original_label = str(item["label"])
        label = (
            "expiry" if "expiry" in original_label
            else "stress" if "stress" in original_label
            else "normal"
        )
        keep = ["timestamp", instrument_column, "open", "high", "low", "close"]
        if "volume" in sample:
            keep.append("volume")
        path = output_root / f"{dataset}-{original_label}-{day.isoformat()}.csv"
        sample[keep].to_csv(path, index=False)
        entries.append({
            "label": label,
            "path": path.name,
            "sha256": sha256(path.read_bytes()).hexdigest(),
        })
    return entries


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat, default=date(2018, 1, 1))
    parser.add_argument("--end", type=date.fromisoformat, default=date.today())
    parser.add_argument("--futures-ticker", default="VN30F1M")
    parser.add_argument("--index-ticker", default="VN30")
    parser.add_argument("--timestamp-semantics", choices=("bar_start", "bar_end"), required=True)
    parser.add_argument("--rights-reference", default="")
    parser.add_argument("--roll-methodology-reference", default="")
    parser.add_argument("--confirm-rights", action="store_true")
    parser.add_argument("--confirm-causal-roll", action="store_true")
    args = parser.parse_args(argv)
    if args.start >= args.end:
        raise ValueError("start must precede end")
    try:
        client = FiinQuantHistoricalClient(load_fiinquant_credentials())
    except (FiinQuantCredentialError, FiinQuantAdapterError) as exc:
        print(json.dumps({"status": "blocked", "reason": str(exc), "credentials": "<redacted>"}))
        return 2

    frames: dict[str, list[pd.DataFrame]] = {"futures_1m": [], "index_1m": []}
    try:
        for start, end in _year_chunks(args.start, args.end):
            for dataset, ticker, kind in (
                ("futures_1m", args.futures_ticker, "futures"),
                ("index_1m", args.index_ticker, "index"),
            ):
                frames[dataset].append(client.fetch(
                    ticker=ticker,
                    from_date=start.isoformat(),
                    to_date=end.isoformat(),
                    instrument_kind=kind,
                ))
    except FiinQuantAdapterError as exc:
        print(json.dumps({"status": "blocked", "reason": str(exc), "credentials": "<redacted>"}))
        return 2

    futures = pd.concat(frames["futures_1m"], ignore_index=True).sort_values("timestamp")
    index = pd.concat(frames["index_1m"], ignore_index=True).sort_values("timestamp")
    for name, frame, key in (
        ("futures", futures, "contract"), ("index", index, "symbol")
    ):
        if frame.duplicated([key, "timestamp"]).any():
            raise ValueError(f"duplicate {name} rows across collection chunks")

    output_root = ROOT / "data/vn/vendor/fiinquant"
    output_root.mkdir(parents=True, exist_ok=True)
    futures_path = output_root / "vn30f1m_1m.parquet"
    index_path = output_root / "vn30_1m.parquet"
    futures.to_parquet(futures_path, index=False)
    index.to_parquet(index_path, index=False)
    config = yaml.safe_load((ROOT / "config/vn_market.yaml").read_text(encoding="utf-8"))
    futures_samples = _sample_entries(
        futures, output_root=output_root, dataset="futures_1m", instrument_column="contract",
        configured_days=config["sample_days"],
    )
    index_samples = _sample_entries(
        index, output_root=output_root, dataset="index_1m", instrument_column="symbol",
        configured_days=config["sample_days"],
    )
    futures_dates = set(futures["timestamp"].dt.date)
    index_dates = set(index["timestamp"].dt.date)
    sessions = sorted(futures_dates.intersection(index_dates))
    rights_ok = args.confirm_rights and bool(args.rights_reference.strip())
    roll_ok = args.confirm_causal_roll and bool(args.roll_methodology_reference.strip())
    manifest = {
        "schema_version": "vn_history_route_offer_v1",
        "core_profile": "VENDOR_CONTINUOUS_1M",
        "provider": "FiinQuant",
        "dataset_id": "fiinquant-vn30f1m-vn30-1m",
        "coverage_start": sessions[0].isoformat() if sessions else "missing",
        "coverage_end": sessions[-1].isoformat() if sessions else "missing",
        "estimated_sessions": len(sessions),
        "granularity": "1m",
        "rights": {
            "evidence_reference": args.rights_reference,
            "storage_allowed": rights_ok,
            "internal_research_allowed": rights_ok,
            "derived_output_allowed": rights_ok,
            "retention_allowed": rights_ok,
        },
        "continuous_methodology": {
            "vendor_managed": True,
            "causal_roll_confirmed": roll_ok,
            "evidence_reference": args.roll_methodology_reference,
        },
        "datasets": {
            "futures_1m": {
                "fields": ["timestamp", "contract", "open", "high", "low", "close", "volume"],
                "timestamp_semantics": args.timestamp_semantics,
                "samples": futures_samples,
                "full_artifact": futures_path.name,
                "sha256": sha256(futures_path.read_bytes()).hexdigest(),
            },
            "index_1m": {
                "fields": ["timestamp", "symbol", "open", "high", "low", "close"],
                "timestamp_semantics": args.timestamp_semantics,
                "samples": index_samples,
                "full_artifact": index_path.name,
                "sha256": sha256(index_path.read_bytes()).hexdigest(),
            },
        },
    }
    manifest_path = output_root / "route_manifest.yaml"
    manifest_path.write_text(
        yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    print(json.dumps({
        "status": "collected",
        "sessions": len(sessions),
        "futures_rows": len(futures),
        "index_rows": len(index),
        "route_manifest": str(manifest_path.relative_to(ROOT)).replace("\\", "/"),
        "rights_confirmed": rights_ok,
        "roll_methodology_confirmed": roll_ok,
        "credentials": "<redacted>",
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
