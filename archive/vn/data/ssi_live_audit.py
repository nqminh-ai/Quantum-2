"""Secret-safe SSI legacy SignalR capture and live-feed audit primitives."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from hashlib import sha256
import json
from threading import Event, Thread
from time import monotonic, sleep
from typing import Any
from urllib.parse import urlencode

import requests
import websocket


HUB_NAME = "FcMarketDataV2Hub"
HUB_METHOD = "Broadcast"


def _json_object(value: Any) -> dict[str, Any] | None:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (json.JSONDecodeError, TypeError):
            return None
        return parsed if isinstance(parsed, dict) else None
    return None


def extract_signalr_payloads(raw_message: str) -> list[tuple[str, dict[str, Any]]]:
    """Extract (channel, content) without retaining the raw websocket message."""
    try:
        wrapper = json.loads(raw_message)
    except (json.JSONDecodeError, TypeError):
        return []
    if not isinstance(wrapper, dict):
        return []
    payloads: list[tuple[str, dict[str, Any]]] = []
    for message in wrapper.get("M", []):
        if not isinstance(message, dict) or message.get("M") != HUB_METHOD:
            continue
        for argument in message.get("A", []):
            envelope = _json_object(argument)
            if not envelope:
                continue
            content = _json_object(envelope.get("Content")) or envelope
            raw_type = content.get("RType") or content.get("Rtype") or envelope.get("DataType")
            if not isinstance(raw_type, str):
                continue
            normalized = raw_type.strip().upper()
            channel = "X" if normalized.startswith("X") else normalized
            payloads.append((channel, content))
    return payloads


@dataclass
class LiveAuditAccumulator:
    message_counts: Counter[str] = field(default_factory=Counter)
    duplicate_count: int = 0
    sequence_gap_count: int = 0
    timestamp_count: int = 0
    top10_count: int = 0
    field_names: dict[str, set[str]] = field(default_factory=dict)
    _seen: set[str] = field(default_factory=set, repr=False)
    _last_sequence: dict[str, int] = field(default_factory=dict, repr=False)

    def ingest_raw(self, raw_message: str) -> None:
        for channel, content in extract_signalr_payloads(raw_message):
            self.message_counts[channel] += 1
            fields = self.field_names.setdefault(channel, set())
            fields.update(str(key) for key in content)
            canonical = json.dumps(content, sort_keys=True, separators=(",", ":"), default=str)
            digest = sha256(f"{channel}:{canonical}".encode("utf-8")).hexdigest()
            if digest in self._seen:
                self.duplicate_count += 1
            self._seen.add(digest)

            if any(key in content for key in ("Time", "TradingDate", "timestamp")):
                self.timestamp_count += 1
            if all(key in content for key in ("BidPrice10", "BidVol10", "AskPrice10", "AskVol10")):
                self.top10_count += 1
            sequence = next(
                (content.get(key) for key in ("Sequence", "sequence", "Seq", "seq") if key in content),
                None,
            )
            if isinstance(sequence, int):
                previous = self._last_sequence.get(channel)
                if previous is not None and sequence > previous + 1:
                    self.sequence_gap_count += sequence - previous - 1
                self._last_sequence[channel] = sequence

    def safe_summary(self, *, connections_opened: int, errors: list[str]) -> dict[str, Any]:
        required_seen = self.message_counts.get("X", 0) > 0 and self.message_counts.get("MI", 0) > 0
        reconnect_tested = connections_opened >= 2
        result = "pass" if required_seen and reconnect_tested and self.timestamp_count > 0 else "fail"
        return {
            "result": result,
            "channels": {key: int(value) for key, value in sorted(self.message_counts.items())},
            "required_channels_seen": required_seen,
            "connections_opened": connections_opened,
            "reconnect_tested": reconnect_tested,
            "duplicate_count": self.duplicate_count,
            "sequence_gap_count": self.sequence_gap_count,
            "sequence_field_observed": bool(self._last_sequence),
            "timestamp_message_count": self.timestamp_count,
            "top10_message_count": self.top10_count,
            "fields": {key: sorted(value) for key, value in sorted(self.field_names.items())},
            "error_classes": sorted(set(errors)),
            "raw_messages_persisted": False,
            "credentials": "<redacted>",
        }


def _signalr_urls(base_url: str, connection_token: str, protocol: str) -> tuple[str, str]:
    connection_data = json.dumps([{"name": HUB_NAME}], separators=(",", ":"))
    common = {
        "connectionData": connection_data,
        "clientProtocol": protocol,
    }
    negotiate = f"{base_url.rstrip('/')}/negotiate?{urlencode(common)}"
    connect = {
        "transport": "webSockets",
        "connectionToken": connection_token,
        **common,
    }
    ws_base = base_url.replace("https://", "wss://").replace("http://", "ws://")
    websocket_url = f"{ws_base.rstrip('/')}/connect?{urlencode(connect)}"
    return negotiate, websocket_url


def capture_channel(
    *,
    signalr_url: str,
    bearer_token: str,
    subscription: str,
    duration_seconds: float,
    timeout_seconds: float,
    accumulator: LiveAuditAccumulator,
) -> tuple[bool, str | None]:
    """Open one bounded connection. Only an exception class may leave this function."""
    connection_data = json.dumps([{"name": HUB_NAME}], separators=(",", ":"))
    negotiate_url = f"{signalr_url.rstrip('/')}/negotiate?{urlencode({'connectionData': connection_data, 'clientProtocol': '1.5'})}"
    headers = {"Authorization": f"Bearer {bearer_token}"}
    try:
        response = requests.post(
            negotiate_url,
            headers=headers,
            timeout=(min(5.0, timeout_seconds), timeout_seconds),
        )
        response.raise_for_status()
        negotiation = response.json()
        connection_token = negotiation.get("ConnectionToken")
        protocol = str(negotiation.get("ProtocolVersion", "1.5"))
        if not isinstance(connection_token, str) or not connection_token:
            return False, "MissingConnectionToken"
        _, ws_url = _signalr_urls(signalr_url, connection_token, protocol)
    except (requests.RequestException, ValueError, json.JSONDecodeError) as exc:
        return False, type(exc).__name__

    opened = Event()
    invoke_id = 0

    def on_open(ws: websocket.WebSocketApp) -> None:
        nonlocal invoke_id
        ws.send(json.dumps({"H": HUB_NAME, "M": "SwitchChannels", "A": [subscription], "I": invoke_id}))
        invoke_id += 1
        opened.set()

    def on_message(_: websocket.WebSocketApp, message: str) -> None:
        accumulator.ingest_raw(message)

    error_classes: list[str] = []

    def on_error(_: websocket.WebSocketApp, error: Any) -> None:
        error_classes.append(type(error).__name__)

    ws = websocket.WebSocketApp(
        ws_url,
        header=[f"Authorization: Bearer {bearer_token}"],
        on_open=on_open,
        on_message=on_message,
        on_error=on_error,
    )
    thread = Thread(target=ws.run_forever, daemon=True)
    thread.start()
    deadline = monotonic() + duration_seconds
    while monotonic() < deadline:
        sleep(min(0.25, max(0.0, deadline - monotonic())))
    ws.close()
    thread.join(timeout=2)
    return opened.is_set(), error_classes[0] if error_classes else None
