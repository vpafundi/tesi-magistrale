from __future__ import annotations

import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from slm_baseline.config.experiment import (
    DatasetConfig,
    ExperimentConfig,
    PathsConfig,
    PromptConfig,
    RunsConfig,
    SequenceConfig,
    SplitConfig,
    SyncConfig,
    resolved_dataset_path,
)
from slm_baseline.data.dataset_source import materialize_dataset_from_s3, resolve_dataset_s3_uri


def _cfg(*, source: str = "local", path: str = "x.parquet", s3_prefix: str = "") -> ExperimentConfig:
    return ExperimentConfig(
        experiment_id="t",
        paths=PathsConfig(root="/r", output_root="/o", data_root="/d"),
        dataset=DatasetConfig(path=path, source=source, s3_prefix=s3_prefix),
        split=SplitConfig(),
        prompt=PromptConfig(),
        sequence=SequenceConfig(),
        runs=RunsConfig(),
        sync=SyncConfig(),
    )


def test_resolve_dataset_s3_uri_relative() -> None:
    cfg = _cfg(source="s3", path="curated/a.parquet", s3_prefix="s3://bkt/data")
    assert resolve_dataset_s3_uri(cfg) == "s3://bkt/data/curated/a.parquet"


def test_resolve_dataset_s3_uri_absolute() -> None:
    uri = "s3://bkt/curated/a.parquet"
    cfg = _cfg(source="s3", path=uri)
    assert resolve_dataset_s3_uri(cfg) == uri


def test_materialize_s3_cache_hit(tmp_path: Path) -> None:
    from slm_baseline.data.dataset_source import _s3_cache_paths

    s3_uri = "s3://bkt/x.parquet"
    cache = tmp_path / "cache"
    cache.mkdir(parents=True)
    local, meta = _s3_cache_paths(s3_uri, cache)
    local.write_bytes(b"pq")
    meta.write_text(f'{{"s3_uri": "{s3_uri}"}}', encoding="utf-8")
    out = materialize_dataset_from_s3(s3_uri, cache)
    assert out == local


def test_resolved_dataset_path_s3_download(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cfg = _cfg(source="s3", path="s3://bkt/f.parquet")
    cfg.paths.data_root = str(tmp_path)

    gets: list[tuple[str, str]] = []

    class FakeFS:
        def exists(self, _uri: str) -> bool:
            return True

        def get(self, remote: str, local: str) -> None:
            gets.append((remote, local))
            Path(local).write_bytes(b"data")

    fake_s3fs = types.ModuleType("s3fs")
    fake_s3fs.S3FileSystem = lambda: FakeFS()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "s3fs", fake_s3fs)

    p = resolved_dataset_path(cfg)
    assert p.is_file()
    assert len(gets) == 1
    assert gets[0][0] == "s3://bkt/f.parquet"