from __future__ import annotations

import logging
import os

import pytest

from slm_baseline.tracking.databricks_auth import (
    fetch_databricks_token_wif,
    refresh_databricks_env_token,
    wif_configured,
)
from slm_baseline.tracking.mlflow_bridge import is_auth_error, mlflow_with_auth_retry


def test_wif_configured_requires_all_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATABRICKS_HOST", raising=False)
    assert wif_configured() is False
    monkeypatch.setenv("DATABRICKS_HOST", "https://example.cloud.databricks.com")
    monkeypatch.setenv("DATABRICKS_ACCOUNT_ID", "acct")
    monkeypatch.setenv("DATABRICKS_CLIENT_ID", "sp")
    monkeypatch.setenv("AWS_WEB_IDENTITY_TOKEN_AUDIENCE", "aud")
    assert wif_configured() is True


def test_fetch_databricks_token_wif_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABRICKS_HOST", "https://example.cloud.databricks.com")
    monkeypatch.setenv("DATABRICKS_ACCOUNT_ID", "acct")
    monkeypatch.setenv("DATABRICKS_CLIENT_ID", "sp")
    monkeypatch.setenv("AWS_WEB_IDENTITY_TOKEN_AUDIENCE", "aud")
    monkeypatch.setenv("DATABRICKS_TOKEN", "stale-pat-should-not-break-wif")

    class FakeConfig:
        def __init__(self, **kwargs: object) -> None:
            pass

        def authenticate(self) -> dict[str, str]:
            return {"Authorization": "Bearer fake-token-xyz"}

    monkeypatch.setattr("slm_baseline.tracking.databricks_auth.Config", FakeConfig)
    from databricks.sdk import oidc as db_oidc

    monkeypatch.setattr(
        "slm_baseline.tracking.databricks_auth.AwsStsTokenSource.id_token",
        lambda self: db_oidc.IdToken(jwt="stub-jwt"),
    )

    token = fetch_databricks_token_wif()
    assert token == "fake-token-xyz"


def test_mlflow_env_isolates_oauth_vars_after_refresh(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABRICKS_HOST", "https://example.cloud.databricks.com")
    monkeypatch.setenv("DATABRICKS_ACCOUNT_ID", "acct")
    monkeypatch.setenv("DATABRICKS_CLIENT_ID", "sp")
    monkeypatch.setenv("AWS_WEB_IDENTITY_TOKEN_AUDIENCE", "aud")
    from databricks.sdk import oidc as db_oidc

    monkeypatch.setattr("slm_baseline.tracking.databricks_auth.Config", type("C", (), {
        "__init__": lambda self, **k: None,
        "authenticate": lambda self: {"Authorization": "Bearer tok"},
    }))
    monkeypatch.setattr(
        "slm_baseline.tracking.databricks_auth.AwsStsTokenSource.id_token",
        lambda self: db_oidc.IdToken(jwt="stub-jwt"),
    )
    refresh_databricks_env_token(logging.getLogger("test"))
    assert os.environ.get("DATABRICKS_CLIENT_ID") is None
    assert wif_configured() is True


def test_refresh_databricks_env_token_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABRICKS_HOST", "https://example.cloud.databricks.com")
    calls = {"n": 0}

    def fake_fetch() -> str:
        calls["n"] += 1
        return "tok-refreshed"

    monkeypatch.setattr("slm_baseline.tracking.databricks_auth.wif_configured", lambda: True)
    monkeypatch.setattr("slm_baseline.tracking.databricks_auth.fetch_databricks_token_wif", fake_fetch)
    monkeypatch.delenv("DATABRICKS_TOKEN", raising=False)
    refresh_databricks_env_token(logging.getLogger("test"))
    assert os.environ["DATABRICKS_TOKEN"] == "tok-refreshed"
    assert calls["n"] == 1


def test_is_auth_error_heuristic() -> None:
    assert is_auth_error(Exception("401 Unauthorized"))
    assert is_auth_error(Exception("Invalid access token"))
    assert not is_auth_error(Exception("connection reset"))


def test_mlflow_with_auth_retry_refreshes_on_auth_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("slm_baseline.tracking.mlflow_bridge.wif_configured", lambda: True)
    refresh_calls: list[int] = []

    def fake_refresh(logger: logging.Logger | None = None) -> None:
        refresh_calls.append(1)
        os.environ["DATABRICKS_TOKEN"] = "new"

    monkeypatch.setattr("slm_baseline.tracking.mlflow_bridge.refresh_databricks_env_token", fake_refresh)

    attempts = {"n": 0}

    def flaky() -> str:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("401 Unauthorized")
        return "ok"

    logger = logging.getLogger("test")
    result = mlflow_with_auth_retry(flaky, logger=logger, on_before_mlflow=None)
    assert result == "ok"
    assert attempts["n"] == 2
    assert len(refresh_calls) == 1


def test_ensure_databricks_token_skips_when_env_token_set(monkeypatch: pytest.MonkeyPatch) -> None:
    from slm_baseline.tracking.databricks_auth import ensure_databricks_token_for_mlflow

    monkeypatch.setenv("DATABRICKS_TOKEN", "already-there")
    calls: list[int] = []

    def _refresh(logger: logging.Logger | None = None) -> None:
        calls.append(1)

    monkeypatch.setattr(
        "slm_baseline.tracking.databricks_auth.refresh_databricks_env_token",
        _refresh,
    )
    monkeypatch.setattr("slm_baseline.tracking.databricks_auth.wif_configured", lambda: True)
    ensure_databricks_token_for_mlflow()
    assert calls == []


def test_ensure_databricks_token_fetches_when_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    from slm_baseline.tracking.databricks_auth import ensure_databricks_token_for_mlflow

    monkeypatch.delenv("DATABRICKS_TOKEN", raising=False)
    calls: list[int] = []

    def _refresh(logger: logging.Logger | None = None) -> None:
        calls.append(1)

    monkeypatch.setattr(
        "slm_baseline.tracking.databricks_auth.refresh_databricks_env_token",
        _refresh,
    )
    monkeypatch.setattr("slm_baseline.tracking.databricks_auth.wif_configured", lambda: True)
    ensure_databricks_token_for_mlflow()
    assert calls == [1]


def test_mlflow_with_auth_retry_no_retry_without_wif(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("slm_baseline.tracking.mlflow_bridge.wif_configured", lambda: False)
    monkeypatch.setattr("slm_baseline.tracking.mlflow_bridge.databricks_token_in_env", lambda: True)

    def flaky() -> str:
        raise RuntimeError("401 Unauthorized")

    with pytest.raises(RuntimeError, match="WIF non configurato"):
        mlflow_with_auth_retry(flaky, logger=logging.getLogger("test"))