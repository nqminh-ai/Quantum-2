"""Build pilot-scoped VN engineering artifacts after the budget downgrade."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import yaml


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from archive.vn.data.vn_budget_pilot import (  # noqa: E402
    atomic_csv,
    atomic_json,
    build_budget_pilot_run,
    file_sha256,
    read_csv_rows,
    read_json,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/vn_market.yaml")
    args = parser.parse_args(argv)

    config_path = ROOT / args.config
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    outputs = config["outputs"]
    feasibility_path = ROOT / outputs["feasibility"]
    budget_checkpoint_path = ROOT / outputs["budget_pilot"]
    fiinquant_probe_path = ROOT / outputs.get("fiinquant_probe", "reports/vn/phase0_fiinquant_probe.json")
    history_probe_path = ROOT / outputs["history_probe"]
    data_summary_output = outputs.get(
        "budget_pilot_data_summary",
        "data/vn/pilot/ssi_history_probe_summary.csv",
    )
    run_report_output = outputs.get(
        "budget_pilot_run",
        "reports/vn/pilot/pilot_run.json",
    )

    manifest, history_summary = build_budget_pilot_run(
        config=config,
        feasibility=read_json(feasibility_path),
        budget_checkpoint=read_json(budget_checkpoint_path),
        fiinquant_probe=read_json(fiinquant_probe_path),
        history_rows=read_csv_rows(history_probe_path),
        data_summary_output=data_summary_output,
        run_report_output=run_report_output,
    )

    data_summary_path = ROOT / manifest["outputs"]["ssi_history_probe_summary"]
    atomic_csv(data_summary_path, history_summary)
    manifest["outputs"]["ssi_history_probe_summary_sha256"] = file_sha256(data_summary_path)
    atomic_json(ROOT / manifest["outputs"]["run_report"], manifest)
    print(json.dumps({
        "status": manifest["status"],
        "mode": manifest["mode"],
        "claim_level": manifest["claim_level"],
        "r2_decision": manifest["r2_decision"],
        "r3_allowed": manifest["r3_allowed"],
        "data_summary": manifest["outputs"]["ssi_history_probe_summary"],
        "run_report": manifest["outputs"]["run_report"],
        "credentials": "<redacted>",
    }, ensure_ascii=False))
    return 0 if manifest["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())

