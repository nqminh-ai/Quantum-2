"""Apply the BTC-trained forecast, unchanged, to crisis events on another asset.

The BTCUSDT holdout is spent, and the failure it revealed was diagnosed with the
holdout's own data, so nothing derived from that diagnosis can be tested on
BTCUSDT again. A second asset supplies events this analysis has never seen.

The selected protocol is `unconditional`: a fixed coin and a fixed return scale,
both medians of the BTCUSDT training events. It reads nothing about the event it
forecasts, so applying it to another asset needs no recalibration and no
fingerprints -- only the target's realized returns, to score against.

Two populations, reported separately:

  ETH-only    dates with no BTCUSDT event. Never seen in any split, any
              calibration, or the spent holdout. This is the primary result.
  shared      dates that are also BTCUSDT events. Correlated with data already
              used (r = 0.78 on worst forward-30m), so these are secondary and
              are not evidence of generalization on their own.

Like the holdout, this answers one question once. Rerunning it after seeing the
answer makes it a tuning set.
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
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.governance.claim_policy import claim_fields  # noqa: E402
from src.models.crisis_fingerprinter import CrisisFingerprinter  # noqa: E402
from src.models.crisis_simulator import QRWCrisisSimulator  # noqa: E402
from src.models.event_split import load_frozen_split  # noqa: E402
from scripts.build_crisis_library import event_window  # noqa: E402
from scripts.scenario_validation import library_constants  # noqa: E402


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def read_minute_bars(cache: Path, symbol: str, first: date, last: date) -> pd.DataFrame:
    """Load cached one-minute closes for an inclusive date range."""
    frames = []
    day = first
    while day <= last:
        archive_path = cache / symbol / "minute" / f"{day.isoformat()}.zip"
        if not archive_path.exists():
            raise FileNotFoundError(
                f"{archive_path} is missing; run scripts/discover_crisis_events.py "
                f"--symbol {symbol} first"
            )
        with zipfile.ZipFile(io.BytesIO(archive_path.read_bytes())) as archive:
            name = [item for item in archive.namelist() if item.endswith(".csv")][0]
            with archive.open(name) as source:
                frames.append(
                    pd.read_csv(
                        source, header=None, usecols=[0, 4],
                        names=["open_time", "close"],
                    )
                )
        day += timedelta(days=1)
    frame = pd.concat(frames, ignore_index=True)
    # Per archive would be safer, but a window spans three days inside one era.
    unit = "us" if frame["open_time"].median() > 1e14 else "ms"
    frame["timestamp"] = pd.to_datetime(frame["open_time"], unit=unit, utc=True)
    return frame.sort_values("timestamp").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/track_b_data.yaml")
    parser.add_argument("--symbol", default="ETHUSDT")
    parser.add_argument("--discovery", default="reports/track_b/event_discovery_ethusdt.json")
    parser.add_argument("--reference-discovery", default="reports/track_b/event_discovery.json")
    parser.add_argument("--output", default="reports/track_b/cross_asset_test.json")
    parser.add_argument(
        "--rescore",
        action="store_true",
        help="Score again after the first answer. Every rerun weakens the result.",
    )
    args = parser.parse_args()

    destination = project_path(args.output)
    if destination.exists() and not args.rescore:
        previous = json.loads(destination.read_text(encoding="utf-8"))
        raise SystemExit(
            f"{args.symbol} has already been scored "
            f"({previous.get('generated_at', 'earlier')}); its result is in "
            f"{destination}. Pass --rescore only if the rerun is intended, and "
            "say so in the report."
        )

    config = yaml.safe_load(project_path(args.config).read_text(encoding="utf-8"))
    settings = config.get("scenario_calibration", {})
    horizon = int(settings.get("n_steps", 30))
    tolerance = float(settings.get("risk_metric_tolerance", 0.20))

    # The forecast: BTCUSDT training events only, exactly as validate uses it.
    frozen = load_frozen_split(project_path("data/track_b/splits/split_manifest.json"))
    library = CrisisFingerprinter().load_all_fingerprints(
        project_path(config["paths"]["fingerprints"])
    )
    train = {name: library[name] for name in frozen["development_train"]}
    simulator = QRWCrisisSimulator(
        n_steps=horizon, n_paths=int(settings.get("n_paths", 500))
    )
    scale, coin = library_constants(simulator, train, horizon)
    forecast = simulator.terminal_risk(
        coin["theta"], coin["phi"], scale, tail_index=coin.get("tail_index")
    )
    print(
        f"forecast from {len(train)} BTCUSDT training events, unchanged: "
        f"VaR95 {forecast['var']:+.4f}  ES95 {forecast['es']:+.4f}"
    )

    discovered = json.loads(project_path(args.discovery).read_text(encoding="utf-8"))
    reference = json.loads(
        project_path(args.reference_discovery).read_text(encoding="utf-8")
    )
    reference_dates = {item["centre"] for item in reference["accepted"]}
    cache = project_path("data/track_b/discovery_cache")

    rows: list[dict[str, Any]] = []
    for item in discovered["accepted"]:
        frame = read_minute_bars(
            cache,
            args.symbol,
            date.fromisoformat(item["start_date"]),
            date.fromisoformat(item["end_date"]),
        )
        # The BTCUSDT side measures realized risk on the four hours around onset
        # that build_crisis_library trims to, not on the whole three-day archive.
        # Scoring a three-day window against a four-hour forecast compares two
        # different statistics: over three days the 30-minute return law is
        # dominated by calm periods, which made every gap look catastrophic and
        # inverted the known fact that ETHUSDT is more volatile than BTCUSDT.
        onset = CrisisFingerprinter.detect_crisis_onset(frame)
        window = event_window(frame, onset)
        log_return = np.diff(np.log(window["close"].to_numpy(dtype=np.float64)))
        realized = simulator.empirical_risk(
            simulator.horizon_returns(log_return, horizon)
        )
        var_gap = abs(forecast["var"] - realized["var"]) / max(abs(realized["var"]), 1e-12)
        es_gap = abs(forecast["es"] - realized["es"]) / max(abs(realized["es"]), 1e-12)
        rows.append({
            "date": item["centre"],
            "onset": onset.isoformat(),
            "population": "shared" if item["centre"] in reference_dates else "asset_only",
            "realized_var_95": realized["var"],
            "realized_es_95": realized["es"],
            "var_95_relative_gap": var_gap,
            "es_95_relative_gap": es_gap,
            "within_tolerance": bool(var_gap <= tolerance and es_gap <= tolerance),
        })

    rows.sort(key=lambda row: row["date"])
    summary = {}
    for population in ("asset_only", "shared", "all"):
        subset = [
            row for row in rows
            if population == "all" or row["population"] == population
        ]
        if not subset:
            continue
        summary[population] = {
            "events": len(subset),
            "within_tolerance": sum(1 for row in subset if row["within_tolerance"]),
            "median_var_gap": float(np.median([r["var_95_relative_gap"] for r in subset])),
            "median_es_gap": float(np.median([r["es_95_relative_gap"] for r in subset])),
            "median_realized_var_95": float(np.median([r["realized_var_95"] for r in subset])),
        }

    print(f"\n{'date':<12}{'population':<12}{'realized VaR':>13}{'VaR gap':>9}{'ES gap':>9}")
    for row in rows:
        print(
            f"{row['date']:<12}{row['population']:<12}{row['realized_var_95']:>13.4f}"
            f"{row['var_95_relative_gap']:>9.1%}{row['es_95_relative_gap']:>9.1%}"
            f"  {'PASS' if row['within_tolerance'] else ''}"
        )

    print(f"\n{'population':<12}{'n':>4}{'within 20%':>12}{'median VaR gap':>16}{'median ES gap':>15}")
    for population, stats in summary.items():
        print(
            f"{population:<12}{stats['events']:>4}"
            f"{stats['within_tolerance']:>8}/{stats['events']:<3}"
            f"{stats['median_var_gap']:>15.1%}{stats['median_es_gap']:>15.1%}"
        )

    checkpoint = {
        **claim_fields(
            True,
            validation_scope=f"cross_asset_out_of_sample_{args.symbol}",
        ),
        "generated_at": pd.Timestamp.now("UTC").isoformat(),
        "symbol": args.symbol,
        "protocol": "unconditional_library_median_scenario",
        "forecast_source": "BTCUSDT development_train events only",
        "forecast_var_95": forecast["var"],
        "forecast_es_95": forecast["es"],
        "horizon_minutes": horizon,
        "risk_metric_tolerance": tolerance,
        "primary_population": "asset_only",
        "summary": summary,
        "results": rows,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(checkpoint, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nwritten to {destination.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
