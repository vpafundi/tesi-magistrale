from __future__ import annotations

from pathlib import Path

import pytest

from slm_baseline.config.env import load_project_env


def test_load_project_env_reads_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("BGE_DEVICE=cpu\n", encoding="utf-8")
    monkeypatch.delenv("BGE_DEVICE", raising=False)
    monkeypatch.setenv("ENV_FILE", str(env_file))
    path = load_project_env(force=True)
    assert path == env_file.resolve()
    import os

    assert os.environ.get("BGE_DEVICE") == "cpu"