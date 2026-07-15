"""Content-addressed provenance for generated feature artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping


FEATURE_PROVENANCE_SCHEMA_VERSION = 1


def sha256_file(path: str | Path) -> str:
    """Hash a file without loading it fully into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(payload: Mapping[str, Any]) -> str:
    """Hash a mapping through a deterministic JSON representation."""
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def feature_code_sha256(paths: Iterable[str | Path]) -> str:
    """Hash ordered feature implementation paths and their contents."""
    digest = hashlib.sha256()
    resolved = sorted(Path(path).resolve() for path in paths)
    for path in resolved:
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def build_feature_provenance(
    *,
    source_manifest: str | Path,
    feature_config: Mapping[str, Any],
    feature_code_paths: Iterable[str | Path],
    source_schema_version: str,
) -> dict[str, Any]:
    """Build the expected identity of a feature artifact before generation."""
    manifest_path = Path(source_manifest)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"source manifest is missing: {manifest_path}")
    code_paths = list(feature_code_paths)
    if not code_paths:
        raise ValueError("feature_code_paths must not be empty")
    identity: dict[str, Any] = {
        "provenance_schema_version": FEATURE_PROVENANCE_SCHEMA_VERSION,
        "source_manifest_sha256": sha256_file(manifest_path),
        "feature_config_sha256": sha256_json(dict(feature_config)),
        "feature_code_sha256": feature_code_sha256(code_paths),
        "source_schema_version": str(source_schema_version),
    }
    identity["cache_key"] = sha256_json(identity)
    return identity


def write_feature_provenance(
    path: str | Path,
    expected: Mapping[str, Any],
    *,
    artifact_path: str | Path,
) -> Path:
    """Write provenance plus the generated artifact integrity checksum."""
    artifact = Path(artifact_path)
    if not artifact.is_file():
        raise FileNotFoundError(f"feature artifact is missing: {artifact}")
    payload = dict(expected)
    payload["artifact_sha256"] = sha256_file(artifact)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return destination


def feature_cache_is_valid(
    artifact_path: str | Path,
    provenance_path: str | Path,
    expected: Mapping[str, Any],
) -> bool:
    """Return true only when identity and artifact content both match."""
    artifact = Path(artifact_path)
    provenance = Path(provenance_path)
    if not artifact.is_file() or not provenance.is_file():
        return False
    try:
        stored = json.loads(provenance.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if any(stored.get(key) != value for key, value in expected.items()):
        return False
    artifact_hash = stored.get("artifact_sha256")
    return isinstance(artifact_hash, str) and artifact_hash == sha256_file(artifact)
