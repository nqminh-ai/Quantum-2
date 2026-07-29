"""Build the Track B crisis fingerprint library from fresh minute bars."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.crisis_fingerprinter import CrisisFingerprinter  # noqa: E402
from src.governance.claim_policy import claim_fields  # noqa: E402


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    with config_path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def build_synthetic_data(name: str, *, n: int = 720) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    baseline = rng.normal(-0.05, 0.12, n)
    ramp = np.linspace(0.0, -0.75, n)
    obi = np.clip(baseline + ramp, -1.0, 1.0)
    returns = rng.normal(0.0, 0.0008, n) + np.minimum(obi, 0.0) * 0.0015
    close = 100.0 * np.exp(np.cumsum(returns))
    return pd.DataFrame(
        {
            "event": name,
            "timestamp": pd.date_range("2022-04-01", periods=n, freq="min", tz="UTC"),
            "close": close,
            "volume": rng.lognormal(8.0, 0.7, n),
            "obi": obi,
            "log_return": returns,
        }
    )


def event_window(frame: pd.DataFrame, onset: pd.Timestamp) -> pd.DataFrame:
    timestamp = pd.to_datetime(frame["timestamp"], utc=True)
    mask = (timestamp >= onset - pd.Timedelta(hours=3)) & (
        timestamp <= onset + pd.Timedelta(hours=1)
    )
    selected = frame.loc[mask].copy()
    return selected if len(selected) >= 60 else frame.copy()


def build_library(
    config: dict[str, Any],
    *,
    source: str | None = None,
    synthetic: bool = False,
    output: str | Path | None = None,
) -> dict[str, dict[str, Any]]:
    paths = config["paths"]
    classifier_settings = config["phase1"]
    destination = project_path(paths["fingerprints"])
    builder = CrisisFingerprinter()

    if synthetic:
        name = source or "synthetic_crash"
        datasets = [(name, build_synthetic_data(name), True)]
    else:
        processed = project_path(paths["processed"])
        if not processed.exists():
            raise FileNotFoundError(
                f"missing {processed}; run scripts/track_b_import_data.py first"
            )
        market = pd.read_parquet(processed)
        if "event_kind" in market:
            market = market[market["event_kind"] == "crisis"].copy()
        event_names = [source] if source else market["event"].drop_duplicates().tolist()
        datasets = []
        for name in event_names:
            event_frame = market[market["event"] == name].copy()
            if event_frame.empty:
                raise ValueError(f"event not found in imported data: {name}")
            datasets.append((name, event_frame, False))

    fingerprints: dict[str, dict[str, Any]] = {}
    for name, frame, is_synthetic in datasets:
        onset = builder.detect_crisis_onset(frame)
        selected = event_window(frame, onset)
        metadata = {
            "crisis_timestamp": onset.isoformat(),
            "source": "deterministic synthetic generator"
            if is_synthetic
            else config["source"],
            "synthetic": is_synthetic,
            "crisis_type": "synthetic_selloff" if is_synthetic else "historical_selloff",
        }
        fingerprint = builder.extract_fingerprint(
            selected,
            name,
            metadata,
            qrw_window=int(classifier_settings["qrw_window_minutes"]),
            coin_sensitivity=float(classifier_settings["coin_sensitivity"]),
            max_points=180,
        )
        if output and len(datasets) == 1:
            path = project_path(output)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(fingerprint, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            builder.fingerprints[name] = fingerprint
        else:
            path = builder.save_fingerprint(name, fingerprint, destination)
        fingerprints[name] = fingerprint
        print(
            f"Saved {name}: {path} "
            f"(crisis {len(fingerprint['crisis_signature']['variance_series'])} pts, "
            f"precursor {len(fingerprint['precursor_signature']['variance_series'])} pts)"
        )

    # Fingerprints are named after their event, so renaming or dropping an event
    # in the config leaves an orphan behind. A stale orphan is worse than a
    # missing one: it silently rejoins the analog library and the split filter
    # cannot classify it.
    if not source:
        orphans = [
            path
            for path in destination.glob("*.json")
            if path.stem not in fingerprints
        ]
        for path in orphans:
            path.unlink()
        if orphans:
            print(
                f"removed {len(orphans)} fingerprint(s) with no event in config: "
                + ", ".join(sorted(path.stem for path in orphans))
            )

    checkpoint_path = project_path(paths["phase3_checkpoint"])
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        **claim_fields(
            bool(fingerprints),
            validation_scope="in_sample_historical_fingerprint_build",
        ),
        "fingerprint_count": len(fingerprints),
        "fingerprints": {
            name: {
                "synthetic": fingerprint["metadata"]["synthetic"],
                "crisis_timestamp": fingerprint["metadata"]["crisis_timestamp"],
                "amplitude_points": len(
                    fingerprint["crisis_signature"]["amplitude_mean"]
                ),
                "series_points": len(
                    fingerprint["crisis_signature"]["variance_series"]
                ),
                "precursor_series_points": len(
                    fingerprint["precursor_signature"]["variance_series"]
                ),
                "precursor_rows": fingerprint["metadata"]["precursor_rows"],
            }
            for name, fingerprint in fingerprints.items()
        },
    }
    checkpoint_path.write_text(
        json.dumps(checkpoint, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return fingerprints


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/track_b_data.yaml")
    parser.add_argument("--source", help="single event key")
    parser.add_argument("--output", help="explicit JSON output for a single event")
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()
    build_library(
        load_config(args.config),
        source=args.source,
        synthetic=args.synthetic,
        output=args.output,
    )


if __name__ == "__main__":
    main()
