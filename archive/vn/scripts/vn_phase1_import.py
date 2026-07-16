"""Gate-locked immutable import of an SSI VN historical response file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from archive.vn.data.vn_importer import (  # noqa: E402
    ImmutableRawStore,
    R2GateClosedError,
    parse_ssi_intraday_ohlcv,
    require_r2_go,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--source-key", required=True)
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--date", required=True)
    args = parser.parse_args(argv)
    try:
        require_r2_go(ROOT / "reports/vn/phase0_data_feasibility.json")
    except R2GateClosedError as exc:
        print(json.dumps({"status": "blocked", "reason": str(exc)}))
        return 2

    payload = args.input.read_bytes()
    frame = parse_ssi_intraday_ohlcv(payload)
    store = ImmutableRawStore(ROOT / "data/vn/raw")
    manifest = store.ingest(
        payload,
        source="ssi_fastconnect",
        dataset="intraday_ohlcv",
        source_key=args.source_key,
        request_parameters={"symbol": args.symbol, "date": args.date, "resolution": 1},
    )
    staged = ROOT / "data/vn/staged" / f"{manifest['sha256']}.parquet"
    staged.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(staged, index=False)
    print(json.dumps({
        "status": "pass",
        "rows": len(frame),
        "raw_sha256": manifest["sha256"],
        "credentials": "<redacted>",
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
