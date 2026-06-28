"""Tests for secret-safe SSI FastConnect credential handling."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.data.ssi_credentials import (
    SSICredentialError,
    SSICredentials,
    build_ssi_client_config,
    load_ssi_credentials,
    parse_ssi_credentials_text,
    write_ssi_credentials,
)


FAKE_ID = "test-consumer-id-12345678"
FAKE_SECRET = "test-consumer-secret-87654321"


def test_parse_dashboard_format_ignores_trading_keys() -> None:
    credentials = parse_ssi_credentials_text(
        "\n".join(
            [
                "Key API SSI Dashboard:",
                f"ConsumerID: {FAKE_ID}",
                f"ConsumerSecret: {FAKE_SECRET}",
                "Public Key: public-value-not-used",
                "Private key: private-value-not-used",
            ]
        )
    )
    assert credentials.consumer_id == FAKE_ID
    assert credentials.consumer_secret == FAKE_SECRET


def test_environment_has_priority_over_file(tmp_path: Path) -> None:
    path = tmp_path / "ssi.env"
    path.write_text(
        "SSI_CONSUMER_ID=file-consumer-id\n"
        "SSI_CONSUMER_SECRET=file-consumer-secret\n",
        encoding="utf-8",
    )
    credentials = load_ssi_credentials(
        secret_file=path,
        environ={
            "SSI_CONSUMER_ID": FAKE_ID,
            "SSI_CONSUMER_SECRET": FAKE_SECRET,
        },
        allow_legacy_file=False,
    )
    assert credentials.source == "environment"
    assert credentials.consumer_id == FAKE_ID


def test_partial_environment_fails_closed() -> None:
    with pytest.raises(SSICredentialError, match="requires both"):
        load_ssi_credentials(
            environ={"SSI_CONSUMER_ID": FAKE_ID}, allow_legacy_file=False
        )


def test_repr_and_summary_are_redacted() -> None:
    credentials = SSICredentials(FAKE_ID, FAKE_SECRET, "test")
    rendered = repr(credentials) + str(credentials.safe_summary())
    assert FAKE_ID not in rendered
    assert FAKE_SECRET not in rendered
    assert rendered.count("<redacted>") >= 2


def test_write_and_reload_local_secret(tmp_path: Path) -> None:
    path = tmp_path / "ssi.env"
    original = SSICredentials(FAKE_ID, FAKE_SECRET, "test")
    write_ssi_credentials(original, path)
    loaded = load_ssi_credentials(
        secret_file=path, environ={}, allow_legacy_file=False
    )
    assert loaded.consumer_id == FAKE_ID
    assert loaded.consumer_secret == FAKE_SECRET
    with pytest.raises(SSICredentialError, match="already exists"):
        write_ssi_credentials(original, path)


def test_sdk_config_exposes_required_aliases() -> None:
    config = build_ssi_client_config(
        consumer_id=FAKE_ID,
        consumer_secret=FAKE_SECRET,
    )
    assert config.consumerID == FAKE_ID
    assert config.consumerSecret == FAKE_SECRET
    assert config.auth_type == "Bearer"
    assert "fc-data.ssi.com.vn" in config.url
    assert FAKE_ID not in repr(config)
