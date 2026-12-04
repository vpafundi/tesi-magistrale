from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from slm_baseline.pipeline.stages.compare_sync import (
    SyncPipeline,
    _sync_include_file,
    write_sync_status,
)


def test_sync_include_file_skips_cache_and_npy(tmp_path: Path) -> None:
    exp = tmp_path / "experiments" / "exp1"
    runs = exp / "runs"
    cache = exp / "cache" / "bge" / "x"
    runs.mkdir(parents=True)
    cache.mkdir(parents=True)
    ok = runs / "metrics__x.json"
    ok.write_text("{}", encoding="utf-8")
    npy = cache / "pool__embeddings.npy"
    npy.write_bytes(b"\x00")
    assert _sync_include_file(ok, exp)
    assert not _sync_include_file(npy, exp)


def test_sync_one_uploads_relative_paths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    root = tmp_path / "outputs"
    exp = root / "experiments" / "e1"
    exp.mkdir(parents=True)
    (exp / "config.resolved.yaml").write_text("experiment_id: e1\n", encoding="utf-8")
    runs = exp / "runs"
    runs.mkdir()
    metric = runs / "metrics__a.json"
    metric.write_text("{}", encoding="utf-8")
    cache_dir = exp / "cache" / "tfidf"
    cache_dir.mkdir(parents=True)
    (cache_dir / "fold.npz").write_bytes(b"x")

    puts: list[tuple[str, str]] = []

    class FakeFS:
        def put(self, local: str, remote: str) -> None:
            puts.append((local, remote))

    fake_s3fs = types.ModuleType("s3fs")
    fake_s3fs.S3FileSystem = lambda: FakeFS()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "s3fs", fake_s3fs)

    cfg_dict = {
        "experiment_id": "e1",
        "paths": {"root": "", "output_root": "", "data_root": ""},
        "dataset": {"path": "x.parquet"},
        "split": {},
        "prompt": {},
        "sequence": {},
        "runs": {"classic": []},
        "sync": {"s3_prefix": "s3://bucket/prefix"},
    }
    monkeypatch.setattr(
        "slm_baseline.pipeline.stages.compare_sync.load_merged_experiment_dict",
        lambda _p: cfg_dict,
    )

    pipe = SyncPipeline(output_root=root)
    dest = pipe.sync_one(exp)
    assert dest == "s3://bucket/prefix/experiments/e1"
    assert len(puts) >= 1
    remote_paths = [p[1] for p in puts]
    assert "s3://bucket/prefix/experiments/e1/runs/metrics__a.json" in remote_paths


def test_write_sync_status(tmp_path: Path) -> None:
    write_sync_status(tmp_path, ok=False, error="network")
    data = json.loads((tmp_path / "sync_status.json").read_text())
    assert data["status"] == "failed"