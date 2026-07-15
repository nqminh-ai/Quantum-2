from __future__ import annotations

from hashlib import sha256
from pathlib import Path

from archive.vn.data.vn_history_route import validate_history_route


def _sample(path: Path, columns: list[str]) -> dict[str, str]:
    path.write_text(",".join(columns) + "\n" + ",".join("1" for _ in columns) + "\n", encoding="utf-8")
    return {"path": path.name, "sha256": sha256(path.read_bytes()).hexdigest()}


def _valid_manifest(tmp_path: Path) -> dict:
    futures = []
    for index, label in enumerate(("normal", "stress", "expiry", "normal", "stress")):
        entry = _sample(
            tmp_path / f"futures-{index}.csv",
            ["timestamp", "contract", "open", "high", "low", "close", "volume"],
        )
        entry["label"] = label
        futures.append(entry)
    index_sample = _sample(
        tmp_path / "index.csv", ["timestamp", "symbol", "open", "high", "low", "close"]
    )
    contract = _sample(tmp_path / "contracts.csv", ["contract", "expiry_date"])
    membership = _sample(
        tmp_path / "membership.csv", ["symbol", "effective_from", "effective_to"]
    )
    return {
        "provider": "licensed-test-provider",
        "dataset_id": "test-route",
        "coverage_start": "2018-01-01",
        "coverage_end": "2026-06-29",
        "estimated_sessions": 2000,
        "granularity": "1m",
        "rights": {
            "evidence_reference": "contract-1",
            "storage_allowed": True,
            "internal_research_allowed": True,
            "derived_output_allowed": True,
            "retention_allowed": True,
        },
        "datasets": {
            "futures_1m": {"fields": ["timestamp", "contract", "open", "high", "low", "close", "volume"], "samples": futures},
            "index_1m": {"fields": ["timestamp", "symbol", "open", "high", "low", "close"], "samples": [index_sample]},
            "contract_metadata": {"fields": ["contract", "expiry_date"], "samples": [contract]},
            "vn30_membership": {"fields": ["symbol", "effective_from", "effective_to"], "samples": [membership]},
        },
    }


def test_valid_history_route_passes(tmp_path: Path) -> None:
    report = validate_history_route(_valid_manifest(tmp_path), base_dir=tmp_path)
    assert report["route_ready"] is True
    assert report["sample_values_persisted"] is False


def test_route_fails_when_rights_or_five_year_coverage_missing(tmp_path: Path) -> None:
    manifest = _valid_manifest(tmp_path)
    manifest["coverage_start"] = "2025-01-01"
    manifest["rights"]["retention_allowed"] = False
    report = validate_history_route(manifest, base_dir=tmp_path)
    assert report["route_ready"] is False
    assert {"coverage_years", "rights"}.issubset(report["failed_checks"])


def test_route_rejects_sample_path_escape(tmp_path: Path) -> None:
    manifest = _valid_manifest(tmp_path)
    manifest["datasets"]["index_1m"]["samples"][0]["path"] = "../outside.csv"
    report = validate_history_route(manifest, base_dir=tmp_path)
    assert report["checks"]["index_1m_sample_parse"] is False


def test_vendor_continuous_profile_does_not_fake_roll_or_breadth(tmp_path: Path) -> None:
    manifest = _valid_manifest(tmp_path)
    manifest["core_profile"] = "VENDOR_CONTINUOUS_1M"
    manifest["continuous_methodology"] = {
        "vendor_managed": True,
        "causal_roll_confirmed": True,
        "evidence_reference": "provider-methodology-1",
    }
    manifest["datasets"]["futures_1m"]["timestamp_semantics"] = "bar_start"
    manifest["datasets"]["index_1m"]["timestamp_semantics"] = "bar_end"
    del manifest["datasets"]["contract_metadata"]
    del manifest["datasets"]["vn30_membership"]
    report = validate_history_route(manifest, base_dir=tmp_path)
    assert report["route_ready"] is True
    assert "point_in_time_breadth_disabled" in report["claim_limitations"]


def test_index_only_profile_requires_five_index_samples(tmp_path: Path) -> None:
    manifest = _valid_manifest(tmp_path)
    manifest["core_profile"] = "VN30_INDEX_1M"
    index_samples = []
    for number, label in enumerate(("normal", "stress", "expiry", "normal", "stress")):
        entry = _sample(
            tmp_path / f"index-{number}.csv",
            ["timestamp", "symbol", "open", "high", "low", "close"],
        )
        entry["label"] = label
        index_samples.append(entry)
    manifest["datasets"] = {
        "index_1m": {
            "fields": ["timestamp", "symbol", "open", "high", "low", "close"],
            "samples": index_samples,
        }
    }
    report = validate_history_route(manifest, base_dir=tmp_path)
    assert report["route_ready"] is True
    assert report["checks"]["five_index_sample_days"] is True
