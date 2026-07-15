"""Tests for content-addressed Track B feature caching."""

from __future__ import annotations

from pathlib import Path

from src.data.artifact_provenance import (
    build_feature_provenance,
    feature_cache_is_valid,
    write_feature_provenance,
)


def _inputs(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    manifest = tmp_path / "manifest.json"
    code = tmp_path / "feature.py"
    artifact = tmp_path / "features.parquet"
    provenance = tmp_path / "features.provenance.json"
    manifest.write_text('{"source":"test"}', encoding="utf-8")
    code.write_text("FEATURE_VERSION = 1\n", encoding="utf-8")
    artifact.write_bytes(b"feature-artifact-v1")
    return manifest, code, artifact, provenance


def _expected(manifest: Path, code: Path, window: int = 30) -> dict:
    return build_feature_provenance(
        source_manifest=manifest,
        feature_config={"window": window},
        feature_code_paths=[code],
        source_schema_version="test_v1",
    )


def test_feature_cache_invalidates_on_config_change(tmp_path: Path) -> None:
    manifest, code, artifact, provenance = _inputs(tmp_path)
    expected = _expected(manifest, code, window=30)
    write_feature_provenance(provenance, expected, artifact_path=artifact)
    assert feature_cache_is_valid(artifact, provenance, expected)
    assert not feature_cache_is_valid(
        artifact,
        provenance,
        _expected(manifest, code, window=60),
    )


def test_feature_cache_invalidates_on_code_change(tmp_path: Path) -> None:
    manifest, code, artifact, provenance = _inputs(tmp_path)
    expected = _expected(manifest, code)
    write_feature_provenance(provenance, expected, artifact_path=artifact)
    code.write_text("FEATURE_VERSION = 2\n", encoding="utf-8")
    assert not feature_cache_is_valid(
        artifact,
        provenance,
        _expected(manifest, code),
    )


def test_feature_cache_detects_artifact_tampering(tmp_path: Path) -> None:
    manifest, code, artifact, provenance = _inputs(tmp_path)
    expected = _expected(manifest, code)
    write_feature_provenance(provenance, expected, artifact_path=artifact)
    artifact.write_bytes(b"tampered")
    assert not feature_cache_is_valid(artifact, provenance, expected)
