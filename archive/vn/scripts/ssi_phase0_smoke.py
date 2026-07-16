"""Redacted offline or authentication smoke check for SSI FastConnect Data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from queue import Empty, Queue
import sys
from threading import Thread

import requests


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from archive.vn.data.ssi_credentials import SSICredentialError, build_ssi_client_config


AUTH_PATH = "api/v2/Market/AccessToken"


def _safe_service_status(value: object) -> str | int | None:
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        normalized = value.strip()
        if normalized in {"200", "Success", "SUCCESS", "Failed", "FAILED"}:
            return normalized
    return None


def _auth_request(config: object, timeout: float, output: Queue[dict[str, object]]) -> None:
    """Perform the request in a daemon thread so DNS cannot hang the CLI forever."""
    try:
        response = requests.post(
            config.url + AUTH_PATH,
            json={
                "consumerID": config.consumerID,
                "consumerSecret": config.consumerSecret,
            },
            headers={"Accept": "application/json", "Content-Type": "application/json"},
            timeout=(min(5.0, timeout), timeout),
        )
        body = response.json() if response.content else {}
        service_status = (
            _safe_service_status(body.get("status"))
            if isinstance(body, dict)
            else None
        )
        output.put(
            {
                "http_status": response.status_code,
                "service_status": service_status,
                "auth_test": (
                    "passed"
                    if response.ok
                    and service_status in (200, "200", "Success", "SUCCESS")
                    else "failed"
                ),
            }
        )
    except (requests.RequestException, ValueError):
        output.put(
            {
                "auth_test": "failed",
                "error": "SSI request failed; response details omitted",
            }
        )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--auth",
        action="store_true",
        help="make one network request; without this flag the check is offline",
    )
    parser.add_argument("--timeout", type=float, default=15.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        config = build_ssi_client_config()
    except SSICredentialError as exc:
        print(json.dumps({"configured": False, "error": str(exc)}), file=sys.stderr)
        return 1

    result: dict[str, object] = {
        "configured": True,
        "credential_source": config.credentials.source,
        "credentials": "<redacted>",
        "auth_test": "not_requested",
    }
    if not args.auth:
        print(json.dumps(result, ensure_ascii=False))
        return 0

    auth_output: Queue[dict[str, object]] = Queue(maxsize=1)
    auth_thread = Thread(
        target=_auth_request,
        args=(config, args.timeout, auth_output),
        daemon=True,
    )
    auth_thread.start()
    auth_thread.join(timeout=args.timeout + 1.0)
    if auth_thread.is_alive():
        result["auth_test"] = "failed"
        result["error"] = "SSI request exceeded the hard timeout; details omitted"
    else:
        try:
            result.update(auth_output.get_nowait())
        except Empty:
            result["auth_test"] = "failed"
            result["error"] = "SSI request returned no result; details omitted"

    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["auth_test"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
