from __future__ import annotations

import json

from archive.vn.data.ssi_live_audit import LiveAuditAccumulator, extract_signalr_payloads


def _message(data_type: str, content: dict) -> str:
    envelope = {"DataType": data_type, "Content": json.dumps(content)}
    return json.dumps({"M": [{
        "H": "FcMarketDataV2Hub", "M": "Broadcast", "A": [json.dumps(envelope)]
    }]})


def test_extracts_x_and_mi_signalr_payloads() -> None:
    payloads = extract_signalr_payloads(_message("X", {"Rtype": "X", "Symbol": "F"}))
    assert payloads == [("X", {"Rtype": "X", "Symbol": "F"})]


def test_live_audit_detects_top10_duplicates_and_reconnect() -> None:
    audit = LiveAuditAccumulator()
    x = {"Rtype": "X", "Time": "09:00:00", "BidPrice10": 1, "BidVol10": 2,
         "AskPrice10": 3, "AskVol10": 4, "Sequence": 10}
    mi = {"Rtype": "MI", "Time": "09:00:01", "IndexValue": 100, "Sequence": 12}
    audit.ingest_raw(_message("X", x))
    audit.ingest_raw(_message("X", x))
    audit.ingest_raw(_message("MI", mi))
    summary = audit.safe_summary(connections_opened=2, errors=[])
    assert summary["result"] == "pass"
    assert summary["duplicate_count"] == 1
    assert summary["top10_message_count"] == 2
    assert summary["raw_messages_persisted"] is False


def test_live_audit_fails_without_both_channels() -> None:
    audit = LiveAuditAccumulator()
    audit.ingest_raw(_message("X", {"Rtype": "X", "Time": "09:00:00"}))
    assert audit.safe_summary(connections_opened=2, errors=[])["result"] == "fail"
