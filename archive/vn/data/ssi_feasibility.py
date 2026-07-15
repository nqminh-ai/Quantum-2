"""Secret-safe SSI FastConnect entitlement and historical coverage probes."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
from time import perf_counter
from time import sleep
from typing import Any, Mapping
from urllib.parse import urljoin

import requests
import yaml

from archive.vn.data.ssi_credentials import (
    SSICredentialError,
    SSICredentials,
    SSIV3Credentials,
    load_ssi_credentials,
    load_ssi_v3_credentials,
)
from archive.vn.data.ssi_v3_probe import run_v3_sdk_probe


SAFE_SERVICE_STATUSES = {"200", "success", "failed", "error", "unauthorized"}
PROJECT_ROOT = Path(__file__).resolve().parents[3]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def load_probe_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise ValueError("VN market config must be a mapping")
    return value


def _safe_status(value: Any) -> str | int | None:
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in SAFE_SERVICE_STATUSES:
            return value.strip()
    return None


def _service_ok(value: Any) -> bool:
    if isinstance(value, int):
        return value == 200
    return isinstance(value, str) and value.strip().lower() in {"200", "success"}


def _data_container(body: Any) -> Any:
    return body.get("data") if isinstance(body, dict) else None


def extract_records(body: Any) -> list[dict[str, Any]]:
    """Extract public market records without assuming one SSI response version."""
    data = _data_container(body)
    candidates = [data]
    if isinstance(data, dict):
        candidates.extend(data.get(key) for key in ("data", "items", "records"))
    if isinstance(body, dict):
        candidates.extend(body.get(key) for key in ("items", "records"))
    for candidate in candidates:
        if isinstance(candidate, list):
            return [row for row in candidate if isinstance(row, dict)]
    return []


def _total_record(body: Any, records: list[dict[str, Any]]) -> int:
    candidates: list[Any] = []
    if isinstance(body, dict):
        candidates.extend(body.get(key) for key in ("totalRecord", "totalRecords", "total"))
        data = body.get("data")
        if isinstance(data, dict):
            candidates.extend(
                data.get(key) for key in ("totalRecord", "totalRecords", "total")
            )
    for value in candidates:
        if isinstance(value, int) and value >= 0:
            return value
        if isinstance(value, str) and value.isdigit():
            return int(value)
    return len(records)


def _field_names(records: list[dict[str, Any]]) -> list[str]:
    fields: set[str] = set()
    for row in records[:3]:
        fields.update(str(key) for key in row)
    return sorted(fields)


def safe_response_summary(
    response: requests.Response,
    *,
    latency_ms: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], Any]:
    """Build a report-safe summary while retaining the body only in memory."""
    try:
        body: Any = response.json() if response.content else {}
    except (requests.JSONDecodeError, ValueError):
        body = {}
    records = extract_records(body)
    has_service_status = isinstance(body, dict) and "status" in body
    service_status = _safe_status(body.get("status")) if has_service_status else None
    service_ok = _service_ok(body.get("status")) if has_service_status else True
    safe_keys = []
    if isinstance(body, dict):
        safe_keys = sorted(
            str(key) for key in body
            if not any(marker in str(key).lower() for marker in ("token", "secret", "key"))
        )
    rate_headers = {}
    for name in ("X-RATELIMIT-LIMIT", "X-RATELIMIT-REMAINING", "X-RATELIMIT-RESET", "Retry-After"):
        value = response.headers.get(name)
        if value is not None and str(value).strip():
            rate_headers[name.lower()] = str(value).strip()
    summary = {
        "result": "pass" if response.ok and service_ok else "fail",
        "http_status": int(response.status_code),
        "service_status": service_status,
        "record_count": len(records),
        "total_record": _total_record(body, records),
        "fields": _field_names(records),
        "latency_ms": latency_ms,
        "body_type": type(body).__name__,
        "body_keys": safe_keys,
        "body_bytes": len(response.content or b""),
        "rate_limit_headers": rate_headers,
    }
    return summary, records, body


def network_error_summary(exc: BaseException) -> dict[str, Any]:
    """Expose only the exception class, never URLs, request bodies or headers."""
    return {
        "result": "network_error",
        "http_status": None,
        "service_status": None,
        "record_count": 0,
        "total_record": 0,
        "fields": [],
        "latency_ms": None,
        "error_class": type(exc).__name__,
    }


def classify_auth_evidence(auth: Mapping[str, Any]) -> dict[str, str]:
    """Separate connectivity failures from actual credential rejection."""
    result = auth.get("result")
    http_status = auth.get("http_status")
    error_class = str(auth.get("error_class", "")).lower()
    if result == "pass":
        return {"failure_class": "none", "credential_validity": "verified"}
    if result == "network_error":
        return {
            "failure_class": "infrastructure_unreachable",
            "credential_validity": "untested",
        }
    if any(token in error_class for token in ("connect", "timeout", "network", "dns")):
        return {
            "failure_class": "infrastructure_unreachable",
            "credential_validity": "untested",
        }
    if "authentication" in error_class or "unauthorized" in error_class:
        return {
            "failure_class": "credential_or_entitlement_rejected",
            "credential_validity": "rejected_or_not_entitled",
        }
    if http_status in {401, 403}:
        return {
            "failure_class": "credential_or_entitlement_rejected",
            "credential_validity": "rejected_or_not_entitled",
        }
    if result == "not_run":
        return {"failure_class": "not_run", "credential_validity": "untested"}
    return {"failure_class": "service_response_failed", "credential_validity": "unknown"}


@dataclass
class ProbeResponse:
    summary: dict[str, Any]
    records: list[dict[str, Any]]
    body: Any


class SSIProbeClient:
    """Small timeout-aware HTTP client used only by the R2 read-only probe."""

    def __init__(
        self,
        base_url: str,
        credentials: SSICredentials,
        *,
        timeout: float,
        session: requests.Session | None = None,
        minimum_interval_seconds: float = 0.0,
        rate_limit_retries: int = 0,
        rate_limit_retry_seconds: float = 1.0,
    ) -> None:
        self.base_url = base_url.rstrip("/") + "/"
        self.credentials = credentials
        self.timeout = timeout
        self.session = session or requests.Session()
        self.token: str | None = None
        self.minimum_interval_seconds = max(0.0, minimum_interval_seconds)
        self.rate_limit_retries = max(0, rate_limit_retries)
        self.rate_limit_retry_seconds = max(0.1, rate_limit_retry_seconds)
        self._last_request_at: dict[str, float] = {}

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        payload: Mapping[str, Any] | None = None,
        authorized: bool = True,
    ) -> ProbeResponse:
        headers = {"Accept": "application/json", "Content-Type": "application/json"}
        if authorized and self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        for attempt in range(self.rate_limit_retries + 1):
            elapsed_since = perf_counter() - self._last_request_at.get(path, 0.0)
            if elapsed_since < self.minimum_interval_seconds:
                sleep(self.minimum_interval_seconds - elapsed_since)
            started = perf_counter()
            try:
                response = self.session.request(
                    method,
                    urljoin(self.base_url, path),
                    params=dict(params or {}) if method.upper() == "GET" else None,
                    json=dict(payload or {}) if method.upper() != "GET" else None,
                    headers=headers,
                    timeout=(min(5.0, self.timeout), self.timeout),
                )
                self._last_request_at[path] = perf_counter()
                elapsed = int((self._last_request_at[path] - started) * 1000)
                summary, records, body = safe_response_summary(response, latency_ms=elapsed)
                limited = response.status_code == 429 or summary.get("service_status") == 429
                if limited and attempt < self.rate_limit_retries:
                    retry_after = summary.get("rate_limit_headers", {}).get("retry-after")
                    delay = (
                        float(retry_after)
                        if isinstance(retry_after, str) and retry_after.replace(".", "", 1).isdigit()
                        else self.rate_limit_retry_seconds * (2 ** attempt)
                    )
                    sleep(min(delay, 30.0))
                    continue
                summary["rate_limit_retries_used"] = attempt
                return ProbeResponse(summary, records, body)
            except requests.RequestException as exc:
                self._last_request_at[path] = perf_counter()
                return ProbeResponse(network_error_summary(exc), [], {})
        raise AssertionError("unreachable rate-limit retry state")

    def authenticate(self, path: str) -> dict[str, Any]:
        response = self._request(
            "POST",
            path,
            payload={
                "consumerID": self.credentials.consumer_id,
                "consumerSecret": self.credentials.consumer_secret,
            },
            authorized=False,
        )
        data = _data_container(response.body)
        token = data.get("accessToken") if isinstance(data, dict) else None
        if isinstance(token, str) and token:
            self.token = token
        elif response.summary["result"] == "pass":
            response.summary["result"] = "fail"
        response.summary["credential_source"] = self.credentials.source
        response.summary["credentials"] = "<redacted>"
        response.summary["token"] = "<redacted>" if self.token else "not_issued"
        return response.summary

    def get(self, path: str, params: Mapping[str, Any]) -> ProbeResponse:
        return self._request("GET", path, params=params)

    def post(self, path: str, payload: Mapping[str, Any]) -> ProbeResponse:
        return self._request("POST", path, payload=payload)


class SSIV3ProbeClient(SSIProbeClient):
    """Authentication-only v3 adapter until current credentials are provisioned."""

    credentials: SSIV3Credentials

    def authenticate(self, path: str) -> dict[str, Any]:
        response = self._request(
            "POST",
            path,
            payload={
                "apiKey": self.credentials.api_key,
                "apiSecret": self.credentials.api_secret,
            },
            authorized=False,
        )
        data = _data_container(response.body)
        nested_token = data.get("accessToken") if isinstance(data, dict) else None
        top_token = response.body.get("accessToken") if isinstance(response.body, dict) else None
        token = top_token or nested_token
        if isinstance(token, str) and token:
            self.token = token
        elif response.summary["result"] == "pass":
            response.summary["result"] = "fail"
        response.summary["credential_source"] = self.credentials.source
        response.summary["credentials"] = "<redacted>"
        response.summary["token"] = "<redacted>" if self.token else "not_issued"
        return response.summary


def _endpoint_check(
    client: SSIProbeClient,
    path: str,
    params: Mapping[str, Any],
    *,
    methods: tuple[str, ...] = ("GET",),
) -> ProbeResponse:
    if not client.token:
        return ProbeResponse(
            {
                "result": "not_run",
                "http_status": None,
                "service_status": None,
                "record_count": 0,
                "total_record": 0,
                "fields": [],
                "latency_ms": None,
                "reason": "authentication_not_available",
            },
            [],
            {},
        )
    best_response: ProbeResponse | None = None
    best_score = -1
    for method in methods:
        response = (
            client.get(path, params)
            if method == "GET"
            else client.post(path, params)
        )
        response.summary["method"] = method
        score = (
            3 if response.summary["result"] == "pass"
            else 2 if response.summary.get("http_status") == 200
            else 1 if response.summary["result"] != "network_error"
            else 0
        )
        if score > best_score:
            best_response, best_score = response, score
        if response.summary["result"] == "pass":
            return response
    assert best_response is not None
    return best_response


def evaluate_feasibility(
    config: Mapping[str, Any],
    auth: Mapping[str, Any],
    entitlements: Mapping[str, Mapping[str, Any]],
    history_rows: list[Mapping[str, Any]],
    route_evidence: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    required_endpoints = config["feasibility"]["required_endpoint_checks"]
    endpoint_pass = all(
        entitlements.get(name, {}).get("result") == "pass"
        and int(entitlements.get(name, {}).get("record_count", 0)) > 0
        for name in required_endpoints
    )
    required_anchors = set(config["feasibility"]["required_anchor_labels"])
    passed_anchors = {
        str(row["label"])
        for row in history_rows
        if row.get("probe_kind") == "anchor"
        and row.get("result") == "pass"
        and int(row.get("record_count", 0)) > 0
    }
    passed_history_dates = sorted({
        str(row.get("date"))
        for row in history_rows
        if row.get("result") == "pass" and int(row.get("record_count", 0)) > 0
    })
    legacy_history_status = (
        "verified_required_anchors"
        if required_anchors.issubset(passed_anchors)
        else "verified_partial_samples"
        if passed_history_dates
        else config.get("historical_routes", {}).get("legacy_v2", {}).get("status", "unverified")
    )
    archive_route_ready = bool(route_evidence and route_evidence.get("route_ready"))
    history_route = required_anchors.issubset(passed_anchors) or archive_route_ready
    samples = [row for row in history_rows if row.get("probe_kind") == "sample_day"]
    ssi_sample_parse = bool(samples) and all(
        row.get("result") == "pass" and int(row.get("record_count", 0)) > 0
        for row in samples
    )
    sample_parse = ssi_sample_parse or archive_route_ready
    # A validated archive already proves its own storage/research/derived-output
    # rights. SSI auth and streaming are therefore capabilities, not mandatory
    # dependencies, when another licensed source supplies the historical core.
    license_ok = bool(config["license_and_retention"].get("confirmed")) or archive_route_ready
    live_ok = config["streaming"].get("live_capture_status") == "pass"
    live_required = bool(
        config.get("feasibility", {}).get("live_shadow_required_for_r3", False)
    )
    auth_ok = auth.get("result") == "pass"
    auth_evidence = classify_auth_evidence(auth)

    core_source_access = auth_ok or archive_route_ready
    core_datasets = endpoint_pass or archive_route_ready
    checks = {
        "source_access": core_source_access,
        "required_core_datasets": core_datasets,
        "historical_route_5y_1000_sessions": history_route,
        "five_day_sample_parse": sample_parse,
        "license_and_retention_confirmed": license_ok,
        "live_shadow_requirement": live_ok or not live_required,
    }
    blockers = [name for name, passed in checks.items() if not passed]
    if not core_source_access or not history_route:
        decision = "NO_GO"
    elif all(checks.values()):
        decision = "GO"
    else:
        decision = "CONDITIONAL_GO"
    return {
        "schema_version": "vn_data_feasibility_v1",
        "generated_at_utc": utc_now_iso(),
        "decision": decision,
        "claim_level": "ENGINEERING_EVIDENCE",
        "checks": checks,
        "blocking_gaps": blockers,
        "r3_allowed": decision == "GO",
        **auth_evidence,
        "selected_core_route": (
            "licensed_archive" if archive_route_ready else "ssi_fastconnect"
        ),
        "capabilities": {
            "ssi_auth_verified": auth_ok,
            "ssi_required_endpoints_verified": endpoint_pass,
            "live_x_mi_audit_passed": live_ok,
            "live_shadow_required_for_r3": live_required,
        },
        "minimum_historical_years": config["feasibility"]["minimum_historical_years"],
        "minimum_sessions": config["feasibility"]["minimum_sessions"],
        "source_constraints": {
            "current_v3_intraday_years": config.get("historical_routes", {})
            .get("current_v3", {})
            .get("documented_limit_years"),
            "current_v3_alone_satisfies_core": config.get("historical_routes", {})
            .get("current_v3", {})
            .get("can_satisfy_core", False),
            "legacy_v2_history": legacy_history_status,
            "legacy_v2_passed_dates": passed_history_dates,
            "hnx_archive": config.get("historical_routes", {})
            .get("hnx_licensed_archive", {})
            .get("status", "unverified"),
            "validated_archive_route": archive_route_ready,
        },
        "notes": [
            "A successful stream alone does not satisfy historical feasibility.",
            "A validated licensed archive may supply the historical core without SSI auth or live shadow.",
            "Live X+MI remains an R8 capability gate unless explicitly required for R3.",
            "No credential, bearer token, raw response body, or SSI error text is persisted.",
        ],
    }


def run_probe(config: Mapping[str, Any]) -> dict[str, Any]:
    """Run the full read-only HTTP probe and return only report-safe objects."""
    credentials = load_ssi_credentials()
    ssi = config["ssi"]
    client_options = {
        "minimum_interval_seconds": float(ssi.get("request_spacing_seconds", 0.0)),
        "rate_limit_retries": int(ssi.get("rate_limit_retries", 0)),
        "rate_limit_retry_seconds": float(ssi.get("rate_limit_retry_seconds", 1.0)),
    }
    profiles = ssi["credential_profiles"]
    try:
        credentials_v3 = load_ssi_v3_credentials()
    except SSICredentialError:
        v3_summary: dict[str, Any] = {
            "configured": False,
            "profile": "current_v3",
            "auth": {"result": "not_run", "reason": "credentials_not_configured"},
        }
    else:
        sdk_installed = importlib.util.find_spec("ssi_sdk") is not None
        if sdk_installed:
            v3_probe = run_v3_sdk_probe(config, credentials_v3)
            v3_auth = v3_probe["auth"]
        else:
            v3_client = SSIV3ProbeClient(
                profiles["current_v3"]["api_url"],
                credentials_v3,
                timeout=float(ssi["request_timeout_seconds"]),
                **client_options,
            )
            v3_auth = v3_client.authenticate(profiles["current_v3"]["auth_path"])
            v3_probe = {"auth": v3_auth, "http_endpoints": {}, "history_rows": []}
        v3_summary = {
            **credentials_v3.safe_summary(),
            "auth": v3_auth,
            "sdk_probe": v3_probe,
        }
    v3_summary["sdk_installed"] = importlib.util.find_spec("ssi_sdk") is not None
    v3_summary["sdk_requirement"] = profiles["current_v3"]["sdk_version"]
    endpoints = ssi["endpoints"]
    timeout = float(ssi["request_timeout_seconds"])
    auth_attempts: list[dict[str, Any]] = []
    selected_client: SSIProbeClient | None = None
    selected_host: str | None = None
    auth_summary: dict[str, Any] = {"result": "not_run"}
    for host in ssi["base_url_candidates"]:
        client = SSIProbeClient(host, credentials, timeout=timeout, **client_options)
        auth_summary = client.authenticate(ssi["auth_path"])
        attempt = dict(auth_summary)
        attempt["base_url"] = host
        auth_attempts.append(attempt)
        if auth_summary["result"] == "pass":
            selected_client, selected_host = client, host
            break

    if selected_client is None:
        selected_client = SSIProbeClient(
            ssi["base_url_candidates"][0], credentials, timeout=timeout, **client_options
        )

    page_size = int(ssi["page_size"])
    first_anchor = config["history_anchors"][0]
    checks: dict[str, tuple[str, dict[str, Any]]] = {
        "securities_details_der": (
            "securities_details",
            {"market": "DER", "symbol": "", "pageIndex": 1, "pageSize": page_size},
        ),
        "index_components_vn30": (
            "index_components",
            {"indexCode": "VN30", "pageIndex": 1, "pageSize": page_size},
        ),
        "daily_ohlc_futures": (
            "daily_ohlc",
            {
                "symbol": first_anchor["symbol"],
                "fromDate": first_anchor["date"],
                "toDate": first_anchor["date"],
                "pageIndex": 1,
                "pageSize": page_size,
                "ascending": True,
            },
        ),
        "intraday_ohlc_futures": (
            "intraday_ohlc",
            {
                "symbol": first_anchor["symbol"],
                "fromDate": first_anchor["date"],
                "toDate": first_anchor["date"],
                "pageIndex": 1,
                "pageSize": page_size,
                "ascending": True,
                "resolution": 1,
            },
        ),
        "daily_index_vn30": (
            "daily_index",
            {
                "requestId": "r2-probe",
                "indexId": "VN30",
                "fromDate": first_anchor["date"],
                "toDate": first_anchor["date"],
                "pageIndex": 1,
                "pageSize": page_size,
                "orderBy": "TradingDate",
                "order": "asc",
            },
        ),
        "daily_stock_price_constituent": (
            "daily_stock_price",
            {
                "symbol": config["instruments"]["representative_constituent"],
                "fromDate": first_anchor["date"],
                "toDate": first_anchor["date"],
                "pageIndex": 1,
                "pageSize": page_size,
                "market": "HOSE",
            },
        ),
    }
    entitlements: dict[str, dict[str, Any]] = {}
    for name, (endpoint_name, params) in checks.items():
        methods = ("GET", "POST") if endpoint_name == "intraday_ohlc" else ("GET",)
        response = _endpoint_check(
            selected_client, endpoints[endpoint_name], params, methods=methods
        )
        entitlements[name] = response.summary

    history_rows: list[dict[str, Any]] = []
    for probe_kind, items in (
        ("anchor", config["history_anchors"]),
        ("sample_day", config["sample_days"]),
    ):
        for item in items:
            response = _endpoint_check(
                selected_client,
                endpoints["intraday_ohlc"],
                {
                    "symbol": item["symbol"],
                    "fromDate": item["date"],
                    "toDate": item["date"],
                    "pageIndex": 1,
                    "pageSize": page_size,
                    "ascending": True,
                    "resolution": 1,
                },
                methods=("GET", "POST"),
            )
            history_rows.append(
                {
                    "probe_kind": probe_kind,
                    "label": item["label"],
                    "date": item["date"],
                    "symbol": item["symbol"],
                    "method": response.summary.get("method"),
                    **{key: value for key, value in response.summary.items() if key != "fields"},
                    "fields": "|".join(response.summary.get("fields", [])),
                }
            )

    if (
        v3_summary.get("configured")
        and isinstance(v3_summary.get("sdk_probe"), dict)
        and v3_summary["sdk_probe"].get("auth", {}).get("result") == "pass"
    ):
        auth_summary = v3_summary["sdk_probe"]["auth"]
        entitlements = v3_summary["sdk_probe"]["http_endpoints"]
        history_rows = v3_summary["sdk_probe"]["history_rows"]
        selected_host = profiles["current_v3"]["api_url"]

    live_audit: dict[str, Any] = {}
    live_audit_path = PROJECT_ROOT / config["streaming"]["live_audit_output"]
    if live_audit_path.is_file():
        try:
            candidate = json.loads(live_audit_path.read_text(encoding="utf-8"))
            if isinstance(candidate, dict):
                live_audit = candidate
        except (OSError, json.JSONDecodeError):
            pass
    effective_config = deepcopy(config)
    if live_audit.get("result") == "pass":
        effective_config["streaming"]["live_capture_status"] = "pass"
    observed_channels = live_audit.get("channels", {})
    stream = {
        channel: {
            "result": "pass" if int(observed_channels.get(channel, 0)) > 0 else "not_run",
            "message_count": int(observed_channels.get(channel, 0)),
            "reason": None if int(observed_channels.get(channel, 0)) > 0 else config["streaming"]["live_capture_reason"],
        }
        for channel in config["streaming"]["required_channels"]
    }
    entitlement_report = {
        "schema_version": "ssi_entitlements_v1",
        "generated_at_utc": utc_now_iso(),
        "credential_source": credentials.source,
        "credentials": "<redacted>",
        "credential_profiles": {
            "preferred": profiles["preferred"],
            "current_v3": v3_summary,
            "legacy_v2": {
                "configured": True,
                "profile": "legacy_v2",
                "source": credentials.source,
                "status": profiles["legacy_v2"]["status"],
            },
        },
        "selected_base_url": selected_host,
        "authentication": auth_summary,
        "authentication_evidence": classify_auth_evidence(auth_summary),
        "authentication_attempts": auth_attempts,
        "http_endpoints": entitlements,
        "streaming_channels": stream,
        "pagination": {"requested_page_size": page_size, "verified": False},
        "rate_limit": {"observed": False, "documented_limit": None},
        "timezone": config["timezone"],
    }
    route_evidence: dict[str, Any] = {}
    route_path = PROJECT_ROOT / config["outputs"]["historical_route"]
    if route_path.is_file():
        try:
            candidate = json.loads(route_path.read_text(encoding="utf-8"))
            if isinstance(candidate, dict):
                route_evidence = candidate
        except (OSError, json.JSONDecodeError):
            pass
    feasibility = evaluate_feasibility(
        effective_config,
        auth_summary,
        entitlements,
        history_rows,
        route_evidence=route_evidence,
    )
    feasibility["selected_base_url"] = selected_host
    feasibility["license_evidence"] = config["license_and_retention"]["evidence"]
    feasibility["streaming_status"] = effective_config["streaming"]["live_capture_status"]
    feasibility["live_audit_evidence"] = (
        str(config["streaming"]["live_audit_output"]) if live_audit else None
    )
    feasibility["historical_route_evidence"] = (
        str(config["outputs"]["historical_route"]) if route_evidence else None
    )
    return {
        "entitlements": entitlement_report,
        "history_rows": history_rows,
        "feasibility": feasibility,
    }
