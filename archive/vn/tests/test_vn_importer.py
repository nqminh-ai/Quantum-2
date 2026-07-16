from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from archive.vn.data.vn_importer import (
    ImmutableArtifactError,
    ImmutableRawStore,
    R2GateClosedError,
    parse_ssi_intraday_ohlcv,
    require_r2_go,
)


ROOT = Path(__file__).resolve().parents[3]


def test_real_import_refuses_current_r2_no_go() -> None:
    with pytest.raises(R2GateClosedError, match="NO_GO"):
        require_r2_go(ROOT / "reports/vn/phase0_data_feasibility.json")


def test_raw_checksum_rebuild_is_deterministic(tmp_path: Path) -> None:
    payload = b'{"status":200,"data":[]}'
    kwargs = {
        "source": "ssi",
        "dataset": "intraday",
        "source_key": "VN30F2607:2026-06-29",
        "request_parameters": {"symbol": "VN30F2607", "date": "29/06/2026"},
    }
    first = ImmutableRawStore(tmp_path / "one").ingest(payload, **kwargs)
    second = ImmutableRawStore(tmp_path / "two").ingest(payload, **kwargs)
    assert first["sha256"] == second["sha256"]
    assert first["raw_path"] == second["raw_path"]
    repeated = ImmutableRawStore(tmp_path / "one").ingest(payload, **kwargs)
    assert repeated["sha256"] == first["sha256"]


def test_same_source_key_cannot_silently_change_bytes(tmp_path: Path) -> None:
    store = ImmutableRawStore(tmp_path)
    kwargs = {
        "source": "ssi", "dataset": "intraday", "source_key": "logical-key",
        "request_parameters": {"symbol": "F"},
    }
    store.ingest(b"one", **kwargs)
    with pytest.raises(ImmutableArtifactError, match="changed checksum"):
        store.ingest(b"two", **kwargs)


def test_manifest_rejects_secret_parameters(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="sensitive"):
        ImmutableRawStore(tmp_path).ingest(
            b"payload", source="ssi", dataset="intraday", source_key="key",
            request_parameters={"accessToken": "must-not-be-stored"},
        )


def test_parse_legacy_ssi_intraday_shape() -> None:
    payload = json.dumps({
        "status": 200,
        "data": [{
            "symbol": "VN30F2607", "tradingDate": "29/06/2026", "time": "09:00:00",
            "open": "1500", "high": "1502", "low": "1499", "close": "1501",
            "volume": "100", "value": "150100",
        }],
    }).encode()
    frame = parse_ssi_intraday_ohlcv(payload)
    assert len(frame) == 1
    assert frame.loc[0, "contract"] == "VN30F2607"
    assert frame.loc[0, "available_at"] == frame.loc[0, "timestamp"] + pd.Timedelta(minutes=1)
