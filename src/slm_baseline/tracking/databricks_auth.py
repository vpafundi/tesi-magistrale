"""Databricks workspace token via AWS STS Web Identity Federation (short-lived)."""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import boto3
from databricks.sdk import oidc
from databricks.sdk.core import Config
from databricks.sdk.credentials_provider import credentials_strategy, oidc_credentials_provider

_ENV_HOST = "DATABRICKS_HOST"
_ENV_ACCOUNT_ID = "DATABRICKS_ACCOUNT_ID"
_ENV_CLIENT_ID = "DATABRICKS_CLIENT_ID"
# STS audience (AWS); prefer dedicated var — DATABRICKS_TOKEN_AUDIENCE is also read by SDK for OAuth exchange.
_ENV_STS_AUDIENCE = "AWS_WEB_IDENTITY_TOKEN_AUDIENCE"
_ENV_DATABRICKS_TOKEN_AUDIENCE = "DATABRICKS_TOKEN_AUDIENCE"
_ENV_STS_DURATION = "DATABRICKS_WIF_STS_DURATION"
_DEFAULT_STS_DURATION = 3000

# SDK rejects mixing PAT env with OIDC/WIF (oauth + pat).
_PAT_ENV_KEYS = ("DATABRICKS_TOKEN",)
# MLflow SDK workspace client: only HOST + TOKEN; OAuth vars must not stay in env with the token.
_MLFLOW_OAUTH_ENV_KEYS = (
    _ENV_ACCOUNT_ID,
    _ENV_CLIENT_ID,
    _ENV_DATABRICKS_TOKEN_AUDIENCE,
    _ENV_STS_AUDIENCE,
)


@dataclass(frozen=True)
class WifSettings:
    host: str
    account_id: str
    client_id: str
    sts_audience: str
    sts_duration: int


_wif_settings: WifSettings | None = None


def _read_wif_settings_from_env() -> WifSettings | None:
    if not all(
        (
            _env_host(),
            (os.environ.get(_ENV_ACCOUNT_ID) or "").strip(),
            (os.environ.get(_ENV_CLIENT_ID) or "").strip(),
            _sts_audience(),
        )
    ):
        return None
    return WifSettings(
        host=_env_host(),
        account_id=os.environ[_ENV_ACCOUNT_ID].strip(),
        client_id=os.environ[_ENV_CLIENT_ID].strip(),
        sts_audience=_sts_audience(),
        sts_duration=_sts_duration_seconds(),
    )


def _cache_wif_settings(settings: WifSettings) -> None:
    global _wif_settings
    _wif_settings = settings


def _isolate_mlflow_databricks_env() -> None:
    """Keep WIF params in memory only; MLflow sees PAT-style HOST+TOKEN."""
    for key in _MLFLOW_OAUTH_ENV_KEYS:
        os.environ.pop(key, None)


def _sts_audience() -> str:
    return (
        (os.environ.get(_ENV_STS_AUDIENCE) or os.environ.get(_ENV_DATABRICKS_TOKEN_AUDIENCE) or "").strip()
    )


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
    """True when WIF is available (env or cached after first refresh)."""
    if _wif_settings is not None:
        return True
    return _read_wif_settings_from_env() is not None


def _sts_duration_seconds() -> int:
    raw = (os.environ.get(_ENV_STS_DURATION) or "").strip()
    if not raw:
        return _DEFAULT_STS_DURATION
    try:
        val = int(raw)
    except ValueError:
        return _DEFAULT_STS_DURATION
    return max(900, min(val, 3600))


def verify_sts_web_identity_token() -> None:
    """Raise with a clear message if ``sts:GetWebIdentityToken`` fails (IAM / audience)."""
    settings = _read_wif_settings_from_env()
    if settings is None:
        raise RuntimeError("WIF non configurato (variabili env mancanti)")
    audience = settings.sts_audience
    duration = settings.sts_duration
    aws_session = boto3.Session()
    token_source = AwsStsTokenSource(audience, aws_session, duration_seconds=duration)
    try:
        token_source.id_token()
    except Exception as e:
        raise RuntimeError(
            "AWS STS GetWebIdentityToken fallito. Sul ruolo Studio servono permessi "
            "sts:GetWebIdentityToken; verifica audience "
            f"({_ENV_STS_AUDIENCE} o {_ENV_DATABRICKS_TOKEN_AUDIENCE}). Dettaglio: {e}"
        ) from e


def fetch_databricks_token_wif() -> str:
    """Return a Databricks OAuth access token (no ``Bearer `` prefix).

    Raises:
        RuntimeError: WIF env incomplete or authentication failed.
    """
    settings = _wif_settings or _read_wif_settings_from_env()
    if settings is None:
        raise RuntimeError(
            f"WIF non configurato: servono {_ENV_HOST}, "
            f"{_ENV_ACCOUNT_ID}, {_ENV_CLIENT_ID}, "
            f"{_ENV_STS_AUDIENCE} (o {_ENV_DATABRICKS_TOKEN_AUDIENCE})"
        )
    _cache_wif_settings(settings)
    host = settings.host
    account_id = settings.account_id
    client_id = settings.client_id
    audience = settings.sts_audience
    duration = settings.sts_duration
    aws_session = boto3.Session()
    token_source = AwsStsTokenSource(audience, aws_session, duration_seconds=duration)
    try:
        token_source.id_token()
    except Exception as e:
        raise RuntimeError(
            "AWS STS GetWebIdentityToken fallito. Sul ruolo Studio servono permessi "
            "sts:GetWebIdentityToken; verifica audience "
            f"({_ENV_STS_AUDIENCE} o {_ENV_DATABRICKS_TOKEN_AUDIENCE}). Dettaglio: {e}"
        ) from e

    @credentials_strategy("aws-sts-wif", [])
    def aws_sts_wif(cfg: Config) -> Any:
        provider = oidc_credentials_provider(cfg, token_source)
        if provider is None:
            raise RuntimeError(
                "OIDC credentials provider non creato dopo STS ok — "
                "controlla client_id/account_id/host Databricks"
            )
        return provider

    @contextmanager
    def _sdk_env_for_oidc() -> Iterator[None]:
        """Avoid forcing OAuth token_audience from STS-only env when split var is set."""
        saved: dict[str, str] = {}
        if (os.environ.get(_ENV_STS_AUDIENCE) or "").strip():
            if _ENV_DATABRICKS_TOKEN_AUDIENCE in os.environ:
                saved[_ENV_DATABRICKS_TOKEN_AUDIENCE] = os.environ.pop(_ENV_DATABRICKS_TOKEN_AUDIENCE)
        try:
            yield
        finally:
            os.environ.update(saved)

    with _pat_env_cleared(), _sdk_env_for_oidc():
        config = Config(
            host=host,
            account_id=account_id,
            client_id=client_id,
            credentials_strategy=aws_sts_wif,
        )
        auth = config.authenticate()
    header = auth.get("Authorization") or ""
    return header.removeprefix("Bearer ").strip()


def databricks_token_in_env() -> bool:
    return bool((os.environ.get("DATABRICKS_TOKEN") or "").strip())


def ensure_databricks_token_for_mlflow(logger: logging.Logger | None = None) -> None:
    """Use existing ``DATABRICKS_TOKEN``; fetch via WIF only when missing and WIF is configured."""
    if databricks_token_in_env():
        return
    if wif_configured():
        refresh_databricks_env_token(logger)


def refresh_databricks_env_token(logger: logging.Logger | None = None) -> None:
    """Set ``DATABRICKS_TOKEN`` (and ``DATABRICKS_HOST``) from WIF; never logs the token."""
    log = logger or logging.getLogger("slm_baseline.pipeline")
    token = fetch_databricks_token_wif()
    host = _wif_settings.host if _wif_settings else _env_host()
    os.environ["DATABRICKS_TOKEN"] = token
    if host:
        os.environ[_ENV_HOST] = host
    _isolate_mlflow_databricks_env()
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        os.environ["MLFLOW_TRACKING_URI"] = "databricks"
    log.info("databricks: refreshed short-lived token via WIF (not logged)")