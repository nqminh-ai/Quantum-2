"""Secret-safe SSI FastConnect credential loading and client configuration."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
from typing import Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SECRET_FILE = PROJECT_ROOT / ".secrets" / "ssi_fastconnect.env"
DEFAULT_V3_SECRET_FILE = PROJECT_ROOT / ".secrets" / "ssi_fastconnect_v3.env"
LEGACY_DASHBOARD_FILE = (
    PROJECT_ROOT / "SSI Fast Connect API" / "Key API SSI Dashboard.txt"
)

_FIELD_ALIASES = {
    "consumerid": "consumer_id",
    "ssiconsumerid": "consumer_id",
    "consumersecret": "consumer_secret",
    "ssiconsumersecret": "consumer_secret",
}


class SSICredentialError(ValueError):
    """Raised when SSI credentials are absent or malformed."""


def _normalized_field_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.strip().lower())


def _clean_secret_value(value: str) -> str:
    cleaned = value.strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in "'\"":
        cleaned = cleaned[1:-1].strip()
    return cleaned


def _validate_pair(consumer_id: str, consumer_secret: str) -> None:
    for label, value in (
        ("consumer ID", consumer_id),
        ("consumer secret", consumer_secret),
    ):
        if not value:
            raise SSICredentialError(f"SSI {label} is missing")
        if "\n" in value or "\r" in value:
            raise SSICredentialError(f"SSI {label} must be a single line")
        if len(value) < 8:
            raise SSICredentialError(f"SSI {label} is unexpectedly short")


@dataclass(frozen=True, repr=False)
class SSICredentials:
    """The two values required by the SSI market-data API."""

    consumer_id: str
    consumer_secret: str
    source: str = "unknown"

    def __post_init__(self) -> None:
        _validate_pair(self.consumer_id, self.consumer_secret)

    def __repr__(self) -> str:
        return (
            "SSICredentials(consumer_id=<redacted>, "
            "consumer_secret=<redacted>, "
            f"source={self.source!r})"
        )

    def safe_summary(self) -> dict[str, str | bool]:
        """Return metadata that is safe to print or serialize."""
        return {
            "configured": True,
            "source": self.source,
            "consumer_id": "<redacted>",
            "consumer_secret": "<redacted>",
        }


@dataclass(frozen=True, repr=False)
class SSIV3Credentials:
    """Read-only credential subset required by SSI FastConnect v3 market data."""

    client_id: str
    api_key: str
    api_secret: str
    source: str = "unknown"

    def __post_init__(self) -> None:
        for label, value in (
            ("client ID", self.client_id),
            ("API key", self.api_key),
            ("API secret", self.api_secret),
        ):
            if not value or len(value) < 8 or "\n" in value or "\r" in value:
                raise SSICredentialError(f"SSI v3 {label} is missing or malformed")

    def __repr__(self) -> str:
        return f"SSIV3Credentials(values=<redacted>, source={self.source!r})"

    def safe_summary(self) -> dict[str, str | bool]:
        return {
            "configured": True,
            "profile": "current_v3",
            "source": self.source,
            "client_id": "<redacted>",
            "api_key": "<redacted>",
            "api_secret": "<redacted>",
        }


@dataclass(frozen=True, repr=False)
class SSIClientConfig:
    """Configuration object compatible with ``ssi_fc_data`` clients."""

    credentials: SSICredentials
    auth_type: str = "Bearer"
    url: str = "https://fc-data.ssi.com.vn/"
    stream_url: str = "https://fc-datahub.ssi.com.vn/"

    @property
    def consumerID(self) -> str:  # noqa: N802 - SSI SDK contract
        return self.credentials.consumer_id

    @property
    def consumerSecret(self) -> str:  # noqa: N802 - SSI SDK contract
        return self.credentials.consumer_secret

    def __repr__(self) -> str:
        return (
            "SSIClientConfig(credentials=<redacted>, "
            f"auth_type={self.auth_type!r}, url={self.url!r}, "
            f"stream_url={self.stream_url!r})"
        )


def parse_ssi_credentials_text(
    text: str,
    *,
    source: str = "secret_file",
) -> SSICredentials:
    """Parse SSI dashboard text or ``KEY=value`` environment-file syntax."""
    values: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        equals_at = line.find("=")
        colon_at = line.find(":")
        separators = [position for position in (equals_at, colon_at) if position >= 0]
        if not separators:
            continue

        separator_at = min(separators)
        raw_key = line[:separator_at]
        raw_value = line[separator_at + 1 :]
        canonical = _FIELD_ALIASES.get(_normalized_field_name(raw_key))
        if canonical:
            values[canonical] = _clean_secret_value(raw_value)

    if "consumer_id" not in values or "consumer_secret" not in values:
        raise SSICredentialError(
            "SSI credential source must contain both consumer ID and consumer secret"
        )
    return SSICredentials(
        consumer_id=values["consumer_id"],
        consumer_secret=values["consumer_secret"],
        source=source,
    )


def _credentials_from_file(path: Path, *, source: str) -> SSICredentials:
    if not path.is_file():
        raise SSICredentialError(f"SSI credential file does not exist: {path}")
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        text = path.read_text(encoding="cp1258")
    return parse_ssi_credentials_text(text, source=source)


def load_ssi_credentials(
    *,
    consumer_id: str | None = None,
    consumer_secret: str | None = None,
    secret_file: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
    allow_legacy_file: bool = True,
) -> SSICredentials:
    """Load credentials without ever printing or serializing their values.

    Priority: explicit values, environment values, explicit/environment file,
    ``.secrets/ssi_fastconnect.env``, then the ignored legacy dashboard file.
    """
    if consumer_id is not None or consumer_secret is not None:
        if consumer_id is None or consumer_secret is None:
            raise SSICredentialError(
                "explicit SSI credentials require both consumer ID and consumer secret"
            )
        return SSICredentials(consumer_id, consumer_secret, "explicit")

    env = os.environ if environ is None else environ
    env_id = env.get("SSI_CONSUMER_ID")
    env_secret = env.get("SSI_CONSUMER_SECRET")
    if env_id is not None or env_secret is not None:
        if not env_id or not env_secret:
            raise SSICredentialError(
                "environment requires both SSI_CONSUMER_ID and SSI_CONSUMER_SECRET"
            )
        return SSICredentials(env_id, env_secret, "environment")

    selected_file = secret_file or env.get("SSI_CREDENTIALS_FILE")
    if selected_file:
        return _credentials_from_file(Path(selected_file), source="configured_file")

    if DEFAULT_SECRET_FILE.is_file():
        return _credentials_from_file(DEFAULT_SECRET_FILE, source="local_secret_file")

    if allow_legacy_file and LEGACY_DASHBOARD_FILE.is_file():
        return _credentials_from_file(LEGACY_DASHBOARD_FILE, source="legacy_dashboard_file")

    raise SSICredentialError(
        "SSI credentials are not configured; run "
        "`python scripts/configure_ssi.py configure` or set the SSI environment variables"
    )


def build_ssi_client_config(**kwargs: object) -> SSIClientConfig:
    """Build an SSI SDK-compatible config from the supported secret sources."""
    credentials = load_ssi_credentials(**kwargs)
    return SSIClientConfig(credentials=credentials)


def load_ssi_v3_credentials(
    *,
    client_id: str | None = None,
    api_key: str | None = None,
    api_secret: str | None = None,
    secret_file: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> SSIV3Credentials:
    """Load the separate credential profile used by SSI FastConnect v3.

    Legacy ConsumerID/ConsumerSecret values are deliberately not auto-mapped to
    API key/secret because SSI documents them as different credential profiles.
    """
    if any(value is not None for value in (client_id, api_key, api_secret)):
        if not all((client_id, api_key, api_secret)):
            raise SSICredentialError("SSI v3 explicit credentials require all three fields")
        return SSIV3Credentials(str(client_id), str(api_key), str(api_secret), "explicit")

    env = os.environ if environ is None else environ
    env_values = (
        env.get("SSI_V3_CLIENT_ID"),
        env.get("SSI_V3_API_KEY"),
        env.get("SSI_V3_API_SECRET"),
    )
    if any(value is not None for value in env_values):
        if not all(env_values):
            raise SSICredentialError(
                "environment requires SSI_V3_CLIENT_ID, SSI_V3_API_KEY and SSI_V3_API_SECRET"
            )
        return SSIV3Credentials(*env_values, source="environment")  # type: ignore[arg-type]

    selected = Path(secret_file or env.get("SSI_V3_CREDENTIALS_FILE") or DEFAULT_V3_SECRET_FILE)
    if not selected.is_file():
        raise SSICredentialError(
            "SSI v3 credentials are not configured; run "
            "`python scripts/configure_ssi.py configure-v3`"
        )
    values: dict[str, str] = {}
    for raw_line in selected.read_text(encoding="utf-8-sig").splitlines():
        if "=" not in raw_line:
            continue
        key, value = raw_line.split("=", 1)
        if key.strip() in {"SSI_V3_CLIENT_ID", "SSI_V3_API_KEY", "SSI_V3_API_SECRET"}:
            values[key.strip()] = _clean_secret_value(value)
    required = ("SSI_V3_CLIENT_ID", "SSI_V3_API_KEY", "SSI_V3_API_SECRET")
    if not all(values.get(key) for key in required):
        raise SSICredentialError("SSI v3 credential file is missing required fields")
    return SSIV3Credentials(
        values[required[0]], values[required[1]], values[required[2]], "local_secret_file"
    )


def write_ssi_v3_credentials(
    credentials: SSIV3Credentials,
    path: str | Path = DEFAULT_V3_SECRET_FILE,
    *,
    overwrite: bool = False,
) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if overwrite else "x"
    payload = (
        f"SSI_V3_CLIENT_ID={credentials.client_id}\n"
        f"SSI_V3_API_KEY={credentials.api_key}\n"
        f"SSI_V3_API_SECRET={credentials.api_secret}\n"
    )
    try:
        with target.open(mode, encoding="utf-8", newline="\n") as handle:
            handle.write(payload)
    except FileExistsError as exc:
        raise SSICredentialError(
            f"credential file already exists: {target}; use --force to replace it"
        ) from exc
    try:
        target.chmod(0o600)
    except OSError:
        pass
    return target


def write_ssi_credentials(
    credentials: SSICredentials,
    path: str | Path = DEFAULT_SECRET_FILE,
    *,
    overwrite: bool = False,
) -> Path:
    """Persist a local ignored secret file for the configuration CLI."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if overwrite else "x"
    payload = (
        f"SSI_CONSUMER_ID={credentials.consumer_id}\n"
        f"SSI_CONSUMER_SECRET={credentials.consumer_secret}\n"
    )
    try:
        with target.open(mode, encoding="utf-8", newline="\n") as handle:
            handle.write(payload)
    except FileExistsError as exc:
        raise SSICredentialError(
            f"credential file already exists: {target}; use --force to replace it"
        ) from exc

    try:
        target.chmod(0o600)
    except OSError:
        # Windows ACLs remain authoritative; the file is still excluded by Git.
        pass
    return target
