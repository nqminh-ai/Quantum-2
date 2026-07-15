"""Secret-safe FiinQuant credential loading for the alternative VN route."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SECRET_FILE = PROJECT_ROOT / ".secrets" / "fiinquant.env"


class FiinQuantCredentialError(ValueError):
    """Raised when the optional FiinQuant profile is missing or malformed."""


@dataclass(frozen=True, repr=False)
class FiinQuantCredentials:
    username: str
    password: str
    source: str = "unknown"

    def __post_init__(self) -> None:
        for label, value, minimum in (
            ("username", self.username, 3),
            ("password", self.password, 6),
        ):
            if len(value.strip()) < minimum or "\n" in value or "\r" in value:
                raise FiinQuantCredentialError(f"FiinQuant {label} is missing or malformed")

    def __repr__(self) -> str:
        return f"FiinQuantCredentials(values=<redacted>, source={self.source!r})"

    def safe_summary(self) -> dict[str, str | bool]:
        return {
            "configured": True,
            "source": self.source,
            "username": "<redacted>",
            "password": "<redacted>",
        }


def _parse_file(path: Path, source: str) -> FiinQuantCredentials:
    if not path.is_file():
        raise FiinQuantCredentialError("FiinQuant credential file does not exist")
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if "=" not in line or line.lstrip().startswith("#"):
            continue
        key, value = line.split("=", 1)
        if key.strip() in {"FIINQUANT_USERNAME", "FIINQUANT_PASSWORD"}:
            values[key.strip()] = value.strip().strip("'\"")
    if not all(values.get(key) for key in ("FIINQUANT_USERNAME", "FIINQUANT_PASSWORD")):
        raise FiinQuantCredentialError("FiinQuant credential file is incomplete")
    return FiinQuantCredentials(
        values["FIINQUANT_USERNAME"], values["FIINQUANT_PASSWORD"], source
    )


def load_fiinquant_credentials(
    *,
    username: str | None = None,
    password: str | None = None,
    secret_file: str | Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> FiinQuantCredentials:
    if username is not None or password is not None:
        if not username or not password:
            raise FiinQuantCredentialError("explicit FiinQuant credentials require both fields")
        return FiinQuantCredentials(username, password, "explicit")
    env = os.environ if environ is None else environ
    env_username, env_password = env.get("FIINQUANT_USERNAME"), env.get("FIINQUANT_PASSWORD")
    if env_username is not None or env_password is not None:
        if not env_username or not env_password:
            raise FiinQuantCredentialError(
                "environment requires FIINQUANT_USERNAME and FIINQUANT_PASSWORD"
            )
        return FiinQuantCredentials(env_username, env_password, "environment")
    selected = Path(
        secret_file or env.get("FIINQUANT_CREDENTIALS_FILE") or DEFAULT_SECRET_FILE
    )
    return _parse_file(selected, "local_secret_file")


def write_fiinquant_credentials(
    credentials: FiinQuantCredentials,
    path: str | Path = DEFAULT_SECRET_FILE,
    *,
    overwrite: bool = False,
) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if overwrite else "x"
    try:
        with target.open(mode, encoding="utf-8", newline="\n") as handle:
            handle.write(f"FIINQUANT_USERNAME={credentials.username}\n")
            handle.write(f"FIINQUANT_PASSWORD={credentials.password}\n")
    except FileExistsError as exc:
        raise FiinQuantCredentialError(
            "FiinQuant credential file exists; use --force to replace it"
        ) from exc
    try:
        target.chmod(0o600)
    except OSError:
        pass
    return target
