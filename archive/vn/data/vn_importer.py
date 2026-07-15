"""Fail-closed immutable VN raw import and SSI OHLCV parsing."""

from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Any, Mapping

import pandas as pd

from archive.vn.data.vn_schema import VNDataValidationError, canonicalize_minute_bars


SENSITIVE_PARAMETER_MARKERS = (
    "secret", "token", "authorization", "signature", "private", "consumerid", "apikey"
)


class R2GateClosedError(RuntimeError):
    """Raised whenever a real VN import is attempted before R2 GO."""


class ImmutableArtifactError(RuntimeError):
    """Raised when an existing source identity changes bytes or becomes corrupt."""


def require_r2_go(report_path: str | Path) -> dict[str, Any]:
    path = Path(report_path)
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise R2GateClosedError("R2 feasibility evidence is missing or invalid") from exc
    if report.get("decision") != "GO" or report.get("r3_allowed") is not True:
        raise R2GateClosedError(
            f"R3 import is closed by R2 decision={report.get('decision', 'missing')}"
        )
    return report


def _safe_identifier(value: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    if not normalized or normalized in {".", ".."}:
        raise ValueError("source/dataset identifier is invalid")
    return normalized


def _assert_redacted_params(value: Any, path: str = "request") -> None:
    if isinstance(value, Mapping):
        for key, item in value.items():
            normalized = re.sub(r"[^a-z0-9]", "", str(key).lower())
            if any(marker in normalized for marker in SENSITIVE_PARAMETER_MARKERS):
                raise ValueError(f"sensitive request parameter forbidden in manifest: {path}.{key}")
            _assert_redacted_params(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _assert_redacted_params(item, f"{path}[{index}]")


class ImmutableRawStore:
    """Content-addressed bytes plus an immutable logical source-key index."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.index_path = self.root / "manifest_index.json"

    def _load_index(self) -> dict[str, Any]:
        if not self.index_path.is_file():
            return {"schema_version": "vn_raw_index_v1", "artifacts": {}}
        try:
            index = json.loads(self.index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ImmutableArtifactError("raw manifest index is unreadable") from exc
        if not isinstance(index.get("artifacts"), dict):
            raise ImmutableArtifactError("raw manifest index has invalid schema")
        return index

    @staticmethod
    def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)

    def ingest(
        self,
        payload: bytes,
        *,
        source: str,
        dataset: str,
        source_key: str,
        request_parameters: Mapping[str, Any],
        extension: str = "json",
        schema_version: str = "source_native_v1",
    ) -> dict[str, Any]:
        if not payload:
            raise ValueError("raw payload must not be empty")
        _assert_redacted_params(request_parameters)
        source_name, dataset_name = _safe_identifier(source), _safe_identifier(dataset)
        suffix = re.sub(r"[^A-Za-z0-9]", "", extension.lower())
        if not suffix:
            raise ValueError("file extension is invalid")
        digest = sha256(payload).hexdigest()
        source_key_hash = sha256(source_key.encode("utf-8")).hexdigest()
        index = self._load_index()
        existing = index["artifacts"].get(source_key_hash)
        if existing:
            if existing.get("sha256") != digest:
                raise ImmutableArtifactError("source key changed checksum")
            existing_path = self.root / existing["raw_path"]
            if not existing_path.is_file() or sha256(existing_path.read_bytes()).hexdigest() != digest:
                raise ImmutableArtifactError("existing raw artifact is missing or corrupt")
            return existing

        raw_relative = Path(source_name) / dataset_name / f"{digest}.{suffix}"
        manifest_relative = Path("manifests") / f"{source_key_hash}.json"
        raw_path = self.root / raw_relative
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        if raw_path.exists() and sha256(raw_path.read_bytes()).hexdigest() != digest:
            raise ImmutableArtifactError("content-addressed destination is corrupt")
        if not raw_path.exists():
            temporary = raw_path.with_suffix(raw_path.suffix + ".tmp")
            temporary.write_bytes(payload)
            temporary.replace(raw_path)

        manifest = {
            "schema_version": "vn_raw_manifest_v1",
            "source_schema_version": schema_version,
            "source": source_name,
            "dataset": dataset_name,
            "source_key_hash": source_key_hash,
            "sha256": digest,
            "byte_size": len(payload),
            "raw_path": raw_relative.as_posix(),
            "request_parameters": dict(request_parameters),
            "ingested_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "credentials": "<redacted>",
        }
        self._atomic_json(self.root / manifest_relative, manifest)
        index["artifacts"][source_key_hash] = manifest
        self._atomic_json(self.index_path, index)
        return manifest


def _extract_market_rows(body: Any) -> list[dict[str, Any]]:
    candidates: list[Any] = [body]
    if isinstance(body, dict):
        candidates.extend(body.get(key) for key in ("data", "dataList", "items", "records"))
        data = body.get("data")
        if isinstance(data, dict):
            candidates.extend(data.get(key) for key in ("data", "dataList", "items", "records"))
    for candidate in candidates:
        if isinstance(candidate, list):
            return [row for row in candidate if isinstance(row, dict)]
    return []


def _pick(row: Mapping[str, Any], *names: str) -> Any:
    lookup = {re.sub(r"[^a-z0-9]", "", str(key).lower()): value for key, value in row.items()}
    for name in names:
        normalized = re.sub(r"[^a-z0-9]", "", name.lower())
        if normalized in lookup:
            return lookup[normalized]
    return None


def parse_ssi_intraday_ohlcv(payload: bytes | str | Mapping[str, Any]) -> pd.DataFrame:
    """Parse both legacy-v2 and current-v3 public OHLC field naming."""
    if isinstance(payload, bytes):
        body = json.loads(payload.decode("utf-8-sig"))
    elif isinstance(payload, str):
        body = json.loads(payload)
    else:
        body = payload
    rows = _extract_market_rows(body)
    if not rows:
        raise VNDataValidationError("SSI payload contains no market rows")

    normalized: list[dict[str, Any]] = []
    for row in rows:
        trading_date = _pick(row, "tradingDate", "date")
        clock_time = _pick(row, "time")
        if trading_date is None:
            raise VNDataValidationError("SSI row lacks trading date")
        timestamp_text = str(trading_date).strip()
        if clock_time not in (None, "") and ":" not in timestamp_text.split()[-1]:
            timestamp_text = f"{timestamp_text} {str(clock_time).strip()}"
        parsed_timestamp = pd.to_datetime(timestamp_text, dayfirst=True, errors="coerce")
        if pd.isna(parsed_timestamp):
            raise VNDataValidationError("SSI row timestamp is unparseable")
        normalized.append({
            "timestamp": parsed_timestamp,
            "contract": _pick(row, "symbol", "contract"),
            "open": _pick(row, "open", "openPrice"),
            "high": _pick(row, "high", "highPrice"),
            "low": _pick(row, "low", "lowPrice"),
            "close": _pick(row, "close", "closePrice"),
            "volume": _pick(row, "volume", "totalVolume", "totalVol"),
            "value": _pick(row, "value", "totalValue", "totalVal"),
            "source_sequence": _pick(row, "sequence", "seq"),
        })
    frame = canonicalize_minute_bars(
        pd.DataFrame(normalized), instrument_column="contract", timestamp_semantics="bar_start"
    )
    frame["source"] = "ssi_fastconnect"
    return frame
