"""Configure SSI FastConnect credentials without echoing their values."""

from __future__ import annotations

import argparse
from getpass import getpass
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from archive.vn.data.ssi_credentials import (
    DEFAULT_SECRET_FILE,
    DEFAULT_V3_SECRET_FILE,
    LEGACY_DASHBOARD_FILE,
    SSICredentialError,
    SSICredentials,
    SSIV3Credentials,
    load_ssi_credentials,
    load_ssi_v3_credentials,
    parse_ssi_credentials_text,
    write_ssi_credentials,
    write_ssi_v3_credentials,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("status", help="show redacted configuration status")

    configure = subparsers.add_parser(
        "configure", help="enter consumer ID and secret through hidden prompts"
    )
    configure.add_argument("--output", type=Path, default=DEFAULT_SECRET_FILE)
    configure.add_argument("--force", action="store_true")

    configure_v3 = subparsers.add_parser(
        "configure-v3", help="enter current SSI v3 client/API credentials through hidden prompts"
    )
    configure_v3.add_argument("--output", type=Path, default=DEFAULT_V3_SECRET_FILE)
    configure_v3.add_argument("--force", action="store_true")

    migrate = subparsers.add_parser(
        "migrate", help="copy the ignored legacy dashboard values to the local secret file"
    )
    migrate.add_argument("--source", type=Path, default=LEGACY_DASHBOARD_FILE)
    migrate.add_argument("--output", type=Path, default=DEFAULT_SECRET_FILE)
    migrate.add_argument("--force", action="store_true")
    return parser


def _save(credentials: SSICredentials, output: Path, *, force: bool) -> int:
    target = write_ssi_credentials(credentials, output, overwrite=force)
    print(
        json.dumps(
            {"configured": True, "secret_file": str(target), "values": "<redacted>"},
            ensure_ascii=False,
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "status":
            result = {}
            try:
                result["legacy_v2"] = load_ssi_credentials().safe_summary()
            except SSICredentialError:
                result["legacy_v2"] = {"configured": False, "profile": "legacy_v2"}
            try:
                result["current_v3"] = load_ssi_v3_credentials().safe_summary()
            except SSICredentialError:
                result["current_v3"] = {"configured": False, "profile": "current_v3"}
            print(json.dumps(result, ensure_ascii=False))
            return 0 if any(item["configured"] for item in result.values()) else 1

        if args.command == "configure":
            credentials = SSICredentials(
                consumer_id=getpass("SSI ConsumerID: ").strip(),
                consumer_secret=getpass("SSI ConsumerSecret: ").strip(),
                source="hidden_prompt",
            )
            return _save(credentials, args.output, force=args.force)

        if args.command == "configure-v3":
            credentials_v3 = SSIV3Credentials(
                client_id=getpass("SSI v3 Client ID: ").strip(),
                api_key=getpass("SSI v3 API Key: ").strip(),
                api_secret=getpass("SSI v3 API Secret: ").strip(),
                source="hidden_prompt",
            )
            target = write_ssi_v3_credentials(
                credentials_v3, args.output, overwrite=args.force
            )
            print(json.dumps({
                "configured": True,
                "profile": "current_v3",
                "secret_file": str(target),
                "values": "<redacted>",
            }, ensure_ascii=False))
            return 0

        source_text = args.source.read_text(encoding="utf-8-sig")
        credentials = parse_ssi_credentials_text(source_text, source="migration")
        return _save(credentials, args.output, force=args.force)
    except (OSError, SSICredentialError) as exc:
        print(
            json.dumps(
                {"configured": False, "error": str(exc), "values": "<redacted>"},
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
