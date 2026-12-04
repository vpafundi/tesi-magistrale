"""Metadati di riproducibilità per modelli classic salvati."""

from __future__ import annotations

import platform
import sys
from typing import Any

import numpy as np
import sklearn


def _optional_version(module_name: str) -> str | None:
    try:
        import importlib

        mod = importlib.import_module(module_name)
        return str(getattr(mod, "__version__", None))
    except Exception:
        return None


def runtime_versions() -> dict[str, Any]:
    out: dict[str, Any] = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
        "optuna": _optional_version("optuna"),
    }
    for key, mod in (
        ("sentence_transformers", "sentence_transformers"),
        ("transformers", "transformers"),
        ("torch", "torch"),
    ):
        v = _optional_version(mod)
        if v:
            out[key] = v
    return out


def model_s3_uri(
    *,
    s3_prefix: str,
    experiment_id: str,
    slug: str,
    filename: str = "model__{slug}.joblib",
) -> str | None:
    pre = (s3_prefix or "").strip().rstrip("/")
    if not pre:
        return None
    name = filename.format(slug=slug)
    return f"{pre}/experiments/{experiment_id}/runs/{name}"


def build_repro_meta(
    *,
    method: str,
    slug: str,
    model: Any,
    params: dict[str, Any],
    repro_context: dict[str, Any] | None,
    tuning_json: dict[str, Any] | None,
) -> dict[str, Any]:
    ctx = dict(repro_context or {})
    tuning = dict(tuning_json or {})
    best_params = dict(ctx.get("best_params") or tuning.get("best_params") or params)
    meta: dict[str, Any] = {
        "best_params": best_params,
        "tuning": tuning or None,
        "search_space": ctx.get("search_space"),
        "config_hash": ctx.get("config_hash"),
        "splits_hash": ctx.get("splits_hash"),
        "dataset_hash": ctx.get("dataset_hash"),
        "experiment_id": ctx.get("experiment_id"),
        "text_column": ctx.get("text_column"),
        "normalize_embeddings": ctx.get("normalize_embeddings"),
        "runtime": runtime_versions(),
        "platform": platform.platform(),
    }
    if ctx.get("experiment_id") and ctx.get("s3_prefix"):
        uri = model_s3_uri(
            s3_prefix=str(ctx["s3_prefix"]),
            experiment_id=str(ctx["experiment_id"]),
            slug=slug,
        )
        if uri:
            meta["model_s3_uri"] = uri
    if method == "tfidf_logreg_tuned" and hasattr(model, "vectorizer"):
        vp = model.vectorizer.get_params()

        def _jsonable(val: Any) -> Any:
            if isinstance(val, (str, int, float, bool)) or val is None:
                return val
            if isinstance(val, (list, tuple)):
                return [_jsonable(x) for x in val]
            if isinstance(val, dict):
                return {str(k): _jsonable(v) for k, v in val.items()}
            return repr(val)

        meta["vectorizer_params"] = {str(k): _jsonable(v) for k, v in vp.items()}
        meta["features_preset"] = best_params.get("features")
    if method == "bge_m3_logreg_tuned":
        meta["embedding_model"] = getattr(model, "embedding_model", None)
        meta["embedding_revision"] = getattr(model, "embedding_revision", None)
        meta["max_seq_length"] = getattr(model, "max_seq_length", None)
        meta["encode_batch_size"] = getattr(model, "encode_batch_size", None)
        meta["normalize_embeddings"] = True
    meta = {k: v for k, v in meta.items() if v is not None}
    return meta