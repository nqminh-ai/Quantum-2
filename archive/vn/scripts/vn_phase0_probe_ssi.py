"""Run the R2 SSI feasibility probe with a process-level hard timeout."""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from archive.vn.data.ssi_feasibility import (  # noqa: E402
    evaluate_feasibility,
    load_probe_config,
    run_probe,
    utc_now_iso,
)


def _worker(config_path: str, output: Any) -> None:
    try:
        result = run_probe(load_probe_config(config_path))
    except BaseException as exc:  # child boundary: return class only, never secret text
        output.send({"worker_error": type(exc).__name__})
    else:
        output.send(result)
    finally:
        output.close()


def _timeout_result(config: dict[str, Any], error_class: str) -> dict[str, Any]:
    auth = {
        "result": "network_error",
        "credentials": "<redacted>",
        "error_class": error_class,
    }
    feasibility = evaluate_feasibility(config, auth, {}, [])
    return {
        "entitlements": {
            "schema_version": "ssi_entitlements_v1",
            "generated_at_utc": utc_now_iso(),
            "credentials": "<redacted>",
            "authentication": auth,
            "authentication_attempts": [],
            "http_endpoints": {},
            "streaming_channels": {},
        },
        "history_rows": [],
        "feasibility": feasibility,
    }


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def _atomic_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    fields = [
        "probe_kind", "label", "date", "symbol", "method", "result",
        "http_status", "service_status", "record_count", "total_record",
        "latency_ms", "error_class", "reason", "fields",
        "rate_limit_retries_used",
    ]
    with temp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/vn_market.yaml")
    args = parser.parse_args(argv)
    config_path = (ROOT / args.config).resolve()
    config = load_probe_config(config_path)
    hard_timeout = float(config["ssi"]["hard_timeout_seconds"])

    context = mp.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_worker, args=(str(config_path), sender), daemon=True)
    process.start()
    sender.close()
    process.join(hard_timeout)
    if process.is_alive():
        process.terminate()
        process.join(5)
        result = _timeout_result(config, "HardTimeout")
    else:
        if receiver.poll(2):
            result = receiver.recv()
        else:
            result = _timeout_result(config, "WorkerNoResult")
        if "worker_error" in result:
            result = _timeout_result(config, str(result["worker_error"]))
    receiver.close()
    process.close()

    outputs = config["outputs"]
    _atomic_json(ROOT / outputs["entitlements"], result["entitlements"])
    _atomic_csv(ROOT / outputs["history_probe"], result["history_rows"])
    _atomic_json(ROOT / outputs["feasibility"], result["feasibility"])
    print(json.dumps({
        "decision": result["feasibility"]["decision"],
        "r3_allowed": result["feasibility"]["r3_allowed"],
        "blocking_gaps": result["feasibility"]["blocking_gaps"],
        "credentials": "<redacted>",
    }, ensure_ascii=False))
    return 0 if result["feasibility"]["decision"] == "GO" else 2


if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(main())
