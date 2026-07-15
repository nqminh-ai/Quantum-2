"""Capture bounded SSI X and MI sessions without persisting raw payloads or tokens."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from archive.vn.data.ssi_credentials import load_ssi_credentials  # noqa: E402
from archive.vn.data.ssi_feasibility import SSIProbeClient, load_probe_config  # noqa: E402
from archive.vn.data.ssi_live_audit import LiveAuditAccumulator, capture_channel  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/vn_market.yaml")
    parser.add_argument("--duration-per-channel", type=float, default=30.0)
    args = parser.parse_args(argv)
    config = load_probe_config(ROOT / args.config)
    credentials = load_ssi_credentials()
    timeout = float(config["ssi"]["request_timeout_seconds"])
    client = SSIProbeClient(
        config["ssi"]["base_url_candidates"][0], credentials, timeout=timeout
    )
    auth = client.authenticate(config["ssi"]["auth_path"])
    accumulator = LiveAuditAccumulator()
    errors: list[str] = []
    opened = 0
    if auth.get("result") == "pass" and client.token:
        subscriptions = (
            f"X:{config['streaming']['audit_symbol']}",
            f"MI:{config['streaming']['audit_index']}",
        )
        for subscription in subscriptions:
            did_open, error = capture_channel(
                signalr_url=config["ssi"]["legacy_stream_signalr_url"],
                bearer_token=client.token,
                subscription=subscription,
                duration_seconds=args.duration_per_channel,
                timeout_seconds=timeout,
                accumulator=accumulator,
            )
            opened += int(did_open)
            if error:
                errors.append(error)
    else:
        errors.append(str(auth.get("error_class", "AuthenticationUnavailable")))

    report = accumulator.safe_summary(connections_opened=opened, errors=errors)
    report.update({
        "schema_version": "ssi_live_audit_v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "subscriptions": ["X:<redacted-symbol>", "MI:<redacted-index>"],
        "auth_result": auth.get("result"),
    })
    output = ROOT / config["streaming"]["live_audit_output"]
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(json.dumps({
        "result": report["result"],
        "required_channels_seen": report["required_channels_seen"],
        "reconnect_tested": report["reconnect_tested"],
        "credentials": "<redacted>",
    }, ensure_ascii=False))
    return 0 if report["result"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
