from __future__ import annotations

import json
from pathlib import Path

import pytest

from archive.vn.data.fiinquant_credentials import (
    FiinQuantCredentialError,
    FiinQuantCredentials,
    load_fiinquant_credentials,
    write_fiinquant_credentials,
)


def test_fiinquant_credentials_roundtrip_is_redacted(tmp_path: Path) -> None:
    path = tmp_path / "fiinquant.env"
    credentials = FiinQuantCredentials("research-user", "not-a-real-password")
    write_fiinquant_credentials(credentials, path)
    loaded = load_fiinquant_credentials(secret_file=path, environ={})
    assert loaded.username == credentials.username
    assert "not-a-real-password" not in repr(loaded)
    assert "not-a-real-password" not in json.dumps(loaded.safe_summary())


def test_fiinquant_credentials_require_both_environment_fields() -> None:
    with pytest.raises(FiinQuantCredentialError, match="requires"):
        load_fiinquant_credentials(environ={"FIINQUANT_USERNAME": "only-user"})
