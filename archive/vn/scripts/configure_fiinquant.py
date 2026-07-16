"""Configure the optional FiinQuant route through hidden prompts."""

from __future__ import annotations

import argparse
from getpass import getpass
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from archive.vn.data.fiinquant_credentials import (  # noqa: E402
    FiinQuantCredentialError,
    FiinQuantCredentials,
    load_fiinquant_credentials,
    write_fiinquant_credentials,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("status", "configure"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "status":
        try:
            summary = load_fiinquant_credentials().safe_summary()
        except FiinQuantCredentialError:
            summary = {"configured": False, "profile": "fiinquant"}
        print(json.dumps(summary))
        return 0 if summary["configured"] else 2
    try:
        credentials = FiinQuantCredentials(
            username=getpass("FiinQuant username: ").strip(),
            password=getpass("FiinQuant password: ").strip(),
            source="hidden_prompt",
        )
        write_fiinquant_credentials(credentials, overwrite=args.force)
    except FiinQuantCredentialError as exc:
        print(json.dumps({"configured": False, "error": str(exc)}))
        return 2
    print(json.dumps(credentials.safe_summary()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
