"""Fetch redacted FiinQuant sample evidence for the alternative VN route."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import yaml


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from archive.vn.data.fiinquant_adapter import (  # noqa: E402
    FiinQuantAdapterError,
    FiinQuantHistoricalClient,
)
from archive.vn.data.fiinquant_credentials import (  # noqa: E402
    FiinQuantCredentialError,
    load_fiinquant_credentials,
)


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--futures-ticker", default="VN30F1M")
    parser.add_argument("--index-ticker", default="VN30")
    args = parser.parse_args(argv)
    output = ROOT / "reports/vn/phase0_fiinquant_probe.json"
    try:
        credentials = load_fiinquant_credentials()
        client = FiinQuantHistoricalClient(credentials)
    except (FiinQuantCredentialError, FiinQuantAdapterError) as exc:
        report = {
            "schema_version": "vn_fiinquant_probe_v1",
            "result": "blocked",
            "reason": str(exc),
            "credentials": "<redacted>",
        }
        _atomic_json(output, report)
        print(json.dumps(report))
        return 2

    config = yaml.safe_load((ROOT / "config/vn_market.yaml").read_text(encoding="utf-8"))
    sample_root = ROOT / "data/vn/vendor_samples/fiinquant"
    sample_root.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    manifest_samples: dict[str, list[dict]] = {"futures_1m": [], "index_1m": []}
    for item in config["sample_days"]:
        iso_date = "-".join(reversed(str(item["date"]).split("/")))
        label = str(item["label"])
        route_label = (
            "expiry" if "expiry" in label else "stress" if "stress" in label else "normal"
        )
        for dataset, ticker, kind in (
            ("futures_1m", args.futures_ticker, "futures"),
            ("index_1m", args.index_ticker, "index"),
        ):
            try:
                frame = client.fetch(
                    ticker=ticker,
                    from_date=iso_date,
                    to_date=iso_date,
                    instrument_kind=kind,
                )
            except FiinQuantAdapterError as exc:
                results.append({
                    "dataset": dataset,
                    "label": label,
                    "date": iso_date,
                    "result": "fail",
                    "error_class": type(exc).__name__,
                })
                continue
            path = sample_root / f"{dataset}-{label}-{iso_date}.csv"
            frame.to_csv(path, index=False)
            digest = sha256(path.read_bytes()).hexdigest()
            manifest_samples[dataset].append({
                "label": route_label,
                "path": path.name,
                "sha256": digest,
            })
            results.append({
                "dataset": dataset,
                "label": label,
                "date": iso_date,
                "result": "pass",
                "rows": len(frame),
                "fields": sorted(frame.columns),
                "sha256": digest,
            })

    candidate = yaml.safe_load(
        (ROOT / "config/vn_history_route.fiinquant.example.yaml").read_text(encoding="utf-8")
    )
    candidate["datasets"]["futures_1m"]["samples"] = manifest_samples["futures_1m"]
    candidate["datasets"]["index_1m"]["samples"] = manifest_samples["index_1m"]
    candidate_path = sample_root / "route_candidate.yaml"
    candidate_path.write_text(
        yaml.safe_dump(candidate, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    passed = sum(item["result"] == "pass" for item in results)
    report = {
        "schema_version": "vn_fiinquant_probe_v1",
        "result": "pass" if passed == len(results) else "partial",
        "sample_checks_passed": passed,
        "sample_checks_total": len(results),
        "route_candidate": str(candidate_path.relative_to(ROOT)).replace("\\", "/"),
        "credentials": "<redacted>",
        "samples": results,
        "next_gate": "Fill verified coverage, rights and continuous-methodology evidence, then promote the route.",
    }
    _atomic_json(output, report)
    print(json.dumps({
        "result": report["result"],
        "sample_checks_passed": passed,
        "sample_checks_total": len(results),
        "credentials": "<redacted>",
    }))
    return 0 if report["result"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
