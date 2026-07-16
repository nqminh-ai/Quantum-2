"""Optional SSI FastConnect v3 SDK probe with secret-safe summaries."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict, is_dataclass
from datetime import datetime
import importlib
import importlib.util
from io import StringIO
from typing import Any, Mapping

from archive.vn.data.ssi_credentials import SSIV3Credentials


def _public_mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        mapped = to_dict()
        return mapped if isinstance(mapped, dict) else {}
    try:
        return {key: item for key, item in vars(value).items() if not key.startswith("_")}
    except TypeError:
        return {}


def summarize_sdk_value(value: Any) -> dict[str, Any]:
    rows = value if isinstance(value, (list, tuple)) else [value]
    mappings = [_public_mapping(row) for row in rows if row is not None]
    mappings = [row for row in mappings if row]
    fields: set[str] = set()
    for row in mappings[:3]:
        fields.update(str(key) for key in row)
    return {
        "result": "pass",
        "record_count": len(mappings),
        "total_record": len(mappings),
        "fields": sorted(fields),
        "transport": "ssi_sdk_v3",
    }


def _safe_call(method: Any, *args: Any) -> dict[str, Any]:
    try:
        return summarize_sdk_value(method(*args))
    except BaseException as exc:
        return {
            "result": "fail",
            "record_count": 0,
            "total_record": 0,
            "fields": [],
            "transport": "ssi_sdk_v3",
            "error_class": type(exc).__name__,
        }


def _v3_date(value: str) -> str:
    return datetime.strptime(value, "%d/%m/%Y").strftime("%Y/%m/%d")


def _build_sdk_config(ssi_sdk: Any, credentials: SSIV3Credentials, timeout: float) -> Any:
    try:
        return ssi_sdk.Config(
            client_id=credentials.client_id,
            api_key=credentials.api_key,
            api_secret=credentials.api_secret,
            timeout=max(1, int(timeout)),
            max_retries=0,
            log_level="CRITICAL",
        )
    except TypeError:
        config = ssi_sdk.Config(
            client_id=credentials.client_id,
            api_key=credentials.api_key,
            api_secret=credentials.api_secret,
        )
        for name, value in (
            ("timeout", max(1, int(timeout))),
            ("max_retries", 0),
            ("log_level", "CRITICAL"),
        ):
            if hasattr(config, name):
                setattr(config, name, value)
        return config


def _derivatives_board() -> Any:
    try:
        enums = importlib.import_module("ssi_sdk.enums")
        board = enums.Board
        for name in ("DER", "DERIVATIVE", "DERIVATIVES"):
            if hasattr(board, name):
                return getattr(board, name)
    except (ImportError, AttributeError):
        pass
    return "DER"


def run_v3_sdk_probe(
    config: Mapping[str, Any],
    credentials: SSIV3Credentials,
) -> dict[str, Any]:
    """Probe documented read-only SDK methods; never return token or row values."""
    if importlib.util.find_spec("ssi_sdk") is None:
        return {
            "auth": {"result": "not_run", "reason": "ssi_sdk_not_installed"},
            "http_endpoints": {},
            "history_rows": [],
        }

    sink = StringIO()
    try:
        with redirect_stdout(sink), redirect_stderr(sink):
            ssi_sdk = importlib.import_module("ssi_sdk")
            sdk_config = _build_sdk_config(
                ssi_sdk, credentials, float(config["ssi"]["request_timeout_seconds"])
            )
            with ssi_sdk.Auth(sdk_config) as auth:
                auth.authenticate()
                auth_summary = {
                    "result": "pass",
                    "credential_source": credentials.source,
                    "credentials": "<redacted>",
                    "token": "<redacted>",
                    "transport": "ssi_sdk_v3",
                }
                with ssi_sdk.Data(auth) as data:
                    market = data.market_data
                    first = config["history_anchors"][0]
                    first_date = _v3_date(first["date"])
                    constituent = config["instruments"]["representative_constituent"]
                    size = int(config["ssi"]["page_size"])
                    endpoints = {
                        "securities_details_der": _safe_call(
                            market.get_securities_info_by_board, _derivatives_board()
                        ),
                        "index_components_vn30": _safe_call(
                            market.get_securities_info_by_index, "VN30"
                        ),
                        "daily_ohlc_futures": _safe_call(
                            market.get_ohlc_1day_historical,
                            first["symbol"], first_date, first_date, 1, size,
                        ),
                        "intraday_ohlc_futures": _safe_call(
                            market.get_ohlc_1minute_historical,
                            first["symbol"], first_date, first_date, 1, size,
                        ),
                        "daily_index_vn30": _safe_call(
                            market.get_index_summary_historical, "VN30", first_date
                        ),
                        "daily_stock_price_constituent": _safe_call(
                            market.get_ohlc_1day_historical,
                            constituent, first_date, first_date, 1, size,
                        ),
                    }
                    history_rows: list[dict[str, Any]] = []
                    for probe_kind, items in (
                        ("anchor", config["history_anchors"]),
                        ("sample_day", config["sample_days"]),
                    ):
                        for item in items:
                            day = _v3_date(item["date"])
                            summary = _safe_call(
                                market.get_ohlc_1minute_historical,
                                item["symbol"], day, day, 1, size,
                            )
                            history_rows.append({
                                "probe_kind": probe_kind,
                                "label": item["label"],
                                "date": item["date"],
                                "symbol": item["symbol"],
                                "method": "ssi_sdk_v3",
                                **{key: value for key, value in summary.items() if key != "fields"},
                                "fields": "|".join(summary.get("fields", [])),
                            })
    except BaseException as exc:
        return {
            "auth": {
                "result": "fail",
                "credential_source": credentials.source,
                "credentials": "<redacted>",
                "token": "not_issued",
                "transport": "ssi_sdk_v3",
                "error_class": type(exc).__name__,
            },
            "http_endpoints": {},
            "history_rows": [],
        }
    return {
        "auth": auth_summary,
        "http_endpoints": endpoints,
        "history_rows": history_rows,
    }
