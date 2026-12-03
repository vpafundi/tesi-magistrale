"""Databricks workspace token via AWS STS Web Identity Federation (short-lived)."""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import boto3
from databricks.sdk import oidc
from databricks.sdk.core import Config
from databricks.sdk.credentials_provider import credentials_strategy, oidc_credentials_provider

_ENV_HOST = "DATABRICKS_HOST"
_ENV_ACCOUNT_ID = "DATABRICKS_ACCOUNT_ID"
_ENV_CLIENT_ID = "DATABRICKS_CLIENT_ID"
_ENV_AUDIENCE = "DATABRICKS_TOKEN_AUDIENCE"
_ENV_STS_DURATION = "DATABRICKS_WIF_STS_DURATION"
_DEFAULT_STS_DURATION = 3000

# SDK rejects mixing PAT env with OIDC/WIF (oauth + pat).
_PAT_ENV_KEYS = ("DATABRICKS_TOKEN",)


@contextmanager
def _pat_env_cleared() -> Iterator[None]:
    """Remove PAT from env while the SDK performs OIDC exchange."""
    saved = {k: os.environ.pop(k) for k in _PAT_ENV_KEYS if k in os.environ}
    try:
        yield
    finally:
        os.environ.update(saved)


class AwsStsTokenSource(oidc.IdTokenSource):
    """STS web identity JWT for Databricks OIDC exchange."""

    def __init__(self, audience: str, aws_session: boto3.Session, *, duration_seconds: int) -> None:
        self._audience = audience
        self._aws_session = aws_session
        self._duration_seconds = duration_seconds

    def id_token(self) -> oidc.IdToken:
        response = self._aws_session.client("sts").get_web_identity_token(
            Audience=[self._audience],
            SigningAlgorithm="RS256",
            DurationSeconds=self._duration_seconds,
        )
        return oidc.IdToken(jwt=response["WebIdentityToken"])


def _env_host() -> str:
    return (os.environ.get(_ENV_HOST) or "").strip().rstrip("/")


def wif_configured() -> bool:
    """True when all WIF-related environment variables are set."""
    return all(
        (
            _env_host(),
            (os.environ.get(_ENV_ACCOUNT_ID) or "").strip(),
            (os.environ.get(_ENV_CLIENT_ID) or "").strip(),
            (os.environ.get(_ENV_AUDIENCE) or "").strip(),
        )
    )


def _sts_duration_seconds() -> int:
    raw = (os.environ.get(_ENV_STS_DURATION) or "").strip()
    if not raw:
        return _DEFAULT_STS_DURATION
    try:
        val = int(raw)
    except ValueError:
        return _DEFAULT_STS_DURATION
    return max(900, min(val, 3600))


def fetch_databricks_token_wif() -> str:
    """Return a Databricks OAuth access token (no ``Bearer `` prefix).

    Raises:
        RuntimeError: WIF env incomplete or authentication failed.
    """
    if not wif_configured():
        raise RuntimeError(
            f"WIF non configurato: servono {_ENV_HOST}, "
            f"{_ENV_ACCOUNT_ID}, {_ENV_CLIENT_ID}, {_ENV_AUDIENCE}"
        )
    host = _env_host()
    account_id = os.environ[_ENV_ACCOUNT_ID].strip()
    client_id = os.environ[_ENV_CLIENT_ID].strip()
    audience = os.environ[_ENV_AUDIENCE].strip()
    duration = _sts_duration_seconds()
    aws_session = boto3.Session()
    token_source = AwsStsTokenSource(audience, aws_session, duration_seconds=duration)

    @credentials_strategy("aws-sts-wif", [])
    def aws_sts_wif(cfg: Config) -> Any:
        provider = oidc_credentials_provider(cfg, token_source)
        if provider is None:
            raise RuntimeError("Could not create the Databricks OIDC credentials provider")
        return provider

    with _pat_env_cleared():
        config = Config(
            host=host,
            account_id=account_id,
            client_id=client_id,
            credentials_strategy=aws_sts_wif,
        )
        auth = config.authenticate()
    header = auth.get("Authorization") or ""
    return header.removeprefix("Bearer ").strip()


def refresh_databricks_env_token(logger: logging.Logger | None = None) -> None:
    """Set ``DATABRICKS_TOKEN`` (and ``DATABRICKS_HOST``) from WIF; never logs the token."""
    log = logger or logging.getLogger("slm_baseline.pipeline")
    token = fetch_databricks_token_wif()
    os.environ["DATABRICKS_TOKEN"] = token
    host = _env_host()
    if host:
        os.environ[_ENV_HOST] = host
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        os.environ["MLFLOW_TRACKING_URI"] = "databricks"
    log.info("databricks: refreshed short-lived token via WIF (not logged)")