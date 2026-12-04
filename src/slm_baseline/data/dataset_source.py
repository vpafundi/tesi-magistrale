"""Materializza parquet da S3 in cache locale (``dataset.source: s3``)."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from urllib.parse import urlparse

from ..config.experiment import ExperimentConfig
from ..pipeline.exceptions import DatasetNotFoundError

logger = logging.getLogger("slm_baseline.pipeline")


def resolve_dataset_s3_uri(cfg: ExperimentConfig) -> str:
    """URI S3 completa da ``path`` assoluto ``s3://`` o ``s3_prefix`` + path relativo."""
    p = cfg.dataset.path.strip()
    if p.startswith("s3://"):
        return p
    prefix = (cfg.dataset.s3_prefix or os.environ.get("DATA_S3_PREFIX", "")).strip().rstrip("/")
    if not prefix:
        raise ValueError(
            "dataset.source=s3 richiede dataset.path con prefisso s3:// "
            "oppure dataset.s3_prefix / DATA_S3_PREFIX per path relativi"
        )
    if not prefix.startswith("s3://"):
        prefix = f"s3://{prefix}"
    return f"{prefix}/{p.lstrip('/')}"


def _s3_cache_paths(s3_uri: str, cache_dir: Path) -> tuple[Path, Path]:
    parsed = urlparse(s3_uri)
    basename = Path(parsed.path).name or "dataset.parquet"
    digest = hashlib.sha256(s3_uri.encode("utf-8")).hexdigest()[:16]
    local_path = cache_dir / f"{digest}__{basename}"
    meta_path = cache_dir / f"{digest}__{basename}.meta.json"
    return local_path, meta_path


def materialize_dataset_from_s3(s3_uri: str, cache_dir: Path) -> Path:
    """Scarica ``s3_uri`` in cache locale se assente; restituisce path locale."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    local_path, meta_path = _s3_cache_paths(s3_uri, cache_dir)

    if local_path.is_file() and meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("s3_uri") == s3_uri:
                logger.info("dataset s3 cache hit %s -> %s", s3_uri, local_path)
                return local_path
        except json.JSONDecodeError:
            pass

    try:
        import s3fs
    except ImportError as e:
        raise DatasetNotFoundError(
            "dataset.source=s3 richiede s3fs (uv sync --group sagemaker)"
        ) from e

    fs = s3fs.S3FileSystem()
    if not fs.exists(s3_uri):
        raise DatasetNotFoundError(f"Parquet S3 non trovato: {s3_uri}")
    logger.info("dataset s3 download %s -> %s", s3_uri, local_path)
    fs.get(s3_uri, str(local_path))
    meta_path.write_text(
        json.dumps({"s3_uri": s3_uri, "local_path": str(local_path)}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return local_path