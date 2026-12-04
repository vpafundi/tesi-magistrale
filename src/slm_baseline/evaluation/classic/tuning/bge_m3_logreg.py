"""BGE-M3 dense embeddings + LogisticRegression with Optuna (pool embeddings cached once)."""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from ..predictors import tfidf_docs, tfidf_labels
from .tfidf_logreg import finalize_trial_params

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-m3"
DEFAULT_MAX_SEQ_LENGTH = 8192
DEFAULT_ENCODE_BATCH_SIZE = 32


def _class_weight(params: dict[str, Any]) -> str | dict[str, float] | None:
    cw = params.get("class_weight")
    if cw == "__none__":
        return None
    return cw


def _pool_fingerprint(
    pool_df: pd.DataFrame,
    *,
    macro_scope: str | None,
    embedding_model: str,
    embedding_revision: str,
    max_seq_length: int,
) -> str:
    keys = "|".join(pool_df["record_key"].astype(str).tolist())
    blob = f"{embedding_model}@{embedding_revision}\n{max_seq_length}\n{macro_scope}\n{keys}"
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def resolve_hf_model_revision(model_id: str, revision: str | None) -> str:
    """Risolve revisione HF (branch/tag/sha); default main."""
    from huggingface_hub import model_info

    info = model_info(model_id, revision=revision)
    sha = getattr(info, "sha", None) or revision or "main"
    return str(sha)


@dataclass
class BgeM3LogRegModel:
    clf: LogisticRegression
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    embedding_revision: str = "main"
    max_seq_length: int = DEFAULT_MAX_SEQ_LENGTH
    encode_batch_size: int = DEFAULT_ENCODE_BATCH_SIZE


class GlobalEmbeddingCache:
    """Disk cache for precomputed embedding matrices (pool CV and optional test)."""

    def __init__(self, cache_dir: Path | None, logger: logging.Logger | None = None) -> None:
        self.cache_dir = cache_dir
        self.logger = logger or logging.getLogger("slm_baseline.pipeline")
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)

    def _pool_emb_path(self) -> Path | None:
        if self.cache_dir is None:
            return None
        return self.cache_dir / "pool__embeddings.npy"

    def _pool_meta_path(self) -> Path | None:
        if self.cache_dir is None:
            return None
        return self.cache_dir / "pool__meta.json"

    def _test_emb_path(self) -> Path | None:
        if self.cache_dir is None:
            return None
        return self.cache_dir / "test__embeddings.npy"

    def _test_meta_path(self) -> Path | None:
        if self.cache_dir is None:
            return None
        return self.cache_dir / "test__meta.json"

    def load_pool(self, fingerprint: str) -> np.ndarray | None:
        meta_path = self._pool_meta_path()
        emb_path = self._pool_emb_path()
        if meta_path is None or not meta_path.is_file() or emb_path is None or not emb_path.is_file():
            return None
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("fingerprint") != fingerprint:
            return None
        self.logger.info("bge cache hit pool fingerprint=%s shape=%s", fingerprint, meta.get("shape"))
        return np.load(emb_path)

    def save_pool(self, embeddings: np.ndarray, fingerprint: str, meta_extra: dict[str, Any]) -> None:
        emb_path = self._pool_emb_path()
        meta_path = self._pool_meta_path()
        if emb_path is None or meta_path is None:
            return
        np.save(emb_path, embeddings)
        meta = {"fingerprint": fingerprint, "shape": list(embeddings.shape), **meta_extra}
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        self.logger.info("bge cache saved pool %s", emb_path.name)

    def load_test(self, fingerprint: str) -> np.ndarray | None:
        meta_path = self._test_meta_path()
        emb_path = self._test_emb_path()
        if meta_path is None or not meta_path.is_file() or emb_path is None or not emb_path.is_file():
            return None
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("fingerprint") != fingerprint:
            return None
        self.logger.info("bge cache hit test fingerprint=%s", fingerprint)
        return np.load(emb_path)

    def save_test(self, embeddings: np.ndarray, fingerprint: str, meta_extra: dict[str, Any]) -> None:
        emb_path = self._test_emb_path()
        meta_path = self._test_meta_path()
        if emb_path is None or meta_path is None:
            return
        np.save(emb_path, embeddings)
        meta = {"fingerprint": fingerprint, "shape": list(embeddings.shape), **meta_extra}
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


class BgeM3LogRegTunable:
    name = "bge_m3_logreg_tuned"

    def __init__(
        self,
        *,
        macro_scope: str | None,
        seed: int,
        cache_dir: Path | None = None,
        logger: logging.Logger | None = None,
        embedding_model: str = DEFAULT_EMBEDDING_MODEL,
        embedding_revision: str | None = None,
        max_seq_length: int = DEFAULT_MAX_SEQ_LENGTH,
        encode_batch_size: int = DEFAULT_ENCODE_BATCH_SIZE,
        encode_fn: Callable[[list[str]], np.ndarray] | None = None,
    ) -> None:
        self.macro_scope = macro_scope
        self.seed = seed
        self.embedding_model = embedding_model
        self._embedding_revision_requested = embedding_revision
        self._embedding_revision: str | None = None
        self.max_seq_length = max_seq_length
        self.encode_batch_size = encode_batch_size
        self._cache = GlobalEmbeddingCache(cache_dir, logger=logger)
        self.logger = logger or logging.getLogger("slm_baseline.pipeline")
        self._encode_fn = encode_fn
        self._encoder: Any = None
        self._pool_embeddings: np.ndarray | None = None
        self._pool_record_keys: list[str] = []
        self._key_to_idx: dict[str, int] = {}
        self._test_embeddings: np.ndarray | None = None
        self._test_record_keys: list[str] = []
        self._artifacts_dir: Path | None = None
        self._encode_call_count = 0

    def finalize_trial_params(self, params: dict[str, Any]) -> dict[str, Any]:
        return finalize_trial_params(params)

    def suggest_params(self, trial: Any, search_space: dict[str, Any]) -> dict[str, Any]:
        cw_list = search_space.get("class_weight") or ["balanced", None]
        cw_choices: list[str] = []
        for c in cw_list:
            cw_choices.append("__none__" if c in (None, "null", "none") else str(c))
        c_cfg = search_space.get("C") or {"low": 0.1, "high": 100.0, "log": True}
        cw_raw = trial.suggest_categorical("class_weight", cw_choices)
        params: dict[str, Any] = {
            "class_weight": None if cw_raw == "__none__" else cw_raw,
        }
        if c_cfg.get("log", True):
            params["C"] = trial.suggest_float("C", float(c_cfg["low"]), float(c_cfg["high"]), log=True)
        else:
            params["C"] = trial.suggest_float("C", float(c_cfg["low"]), float(c_cfg["high"]))
        return params

    def _resolve_device(self) -> str:
        forced = os.environ.get("BGE_DEVICE", "").strip()
        if forced:
            return forced
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
            if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                return "mps"
        except ImportError:
            pass
        return "cpu"

    @property
    def embedding_revision(self) -> str:
        if self._embedding_revision is None:
            if self._encode_fn is not None:
                self._embedding_revision = "mock"
            else:
                self._embedding_revision = resolve_hf_model_revision(
                    self.embedding_model,
                    self._embedding_revision_requested,
                )
        return self._embedding_revision

    def _release_encoder(self) -> None:
        if self._encoder is None and self._encode_fn is not None:
            return
        self._encoder = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                self.logger.info("bge: released GPU encoder cache")
        except ImportError:
            pass

    def _get_encoder(self) -> Any:
        if self._encoder is not None:
            return self._encoder
        from sentence_transformers import SentenceTransformer

        device = self._resolve_device()
        rev = self.embedding_revision
        self.logger.info(
            "bge load model=%s revision=%s device=%s max_seq_length=%s",
            self.embedding_model,
            rev[:12],
            device,
            self.max_seq_length,
        )
        model = SentenceTransformer(self.embedding_model, device=device, revision=rev)
        model.max_seq_length = int(self.max_seq_length)
        self._encoder = model
        return model

    def _encode_texts(self, texts: list[str]) -> np.ndarray:
        if self._encode_fn is not None:
            self._encode_call_count += 1
            return np.asarray(self._encode_fn(texts), dtype=np.float32)
        self._encode_call_count += 1
        encoder = self._get_encoder()
        t0 = time.perf_counter()
        out = encoder.encode(
            texts,
            batch_size=self.encode_batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        self.logger.info("bge encode n=%s dim=%s done %.1fs", len(texts), out.shape[1] if len(out) else 0, time.perf_counter() - t0)
        return np.asarray(out, dtype=np.float32)

    def _write_length_audit(self, texts: list[str]) -> None:
        if self._artifacts_dir is None or self._encode_fn is not None:
            return
        audit_path = self._artifacts_dir / "bge_m3__length_audit.json"
        if audit_path.is_file():
            return
        n_over = 0
        try:
            enc = self._get_encoder()
            tok = enc.tokenizer
            for t in texts:
                ids = tok.encode(t, add_special_tokens=True, truncation=False)
                if len(ids) > self.max_seq_length:
                    n_over += 1
        except Exception as exc:  # pragma: no cover
            self.logger.warning("bge length audit skipped: %s", exc)
            return
        payload = {
            "max_seq_length": self.max_seq_length,
            "n_texts": len(texts),
            "n_token_gt_max": n_over,
            "embedding_model": self.embedding_model,
        }
        audit_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def prepare_pool(
        self,
        data: Any,
        artifacts_dir: Path,
        *,
        logger: logging.Logger | None = None,
    ) -> None:
        if logger is not None:
            self.logger = logger
        self._artifacts_dir = artifacts_dir
        pool = pd.concat([data.train_df, data.val_df], ignore_index=True)
        self._pool_record_keys = pool["record_key"].astype(str).tolist()
        self._key_to_idx = {k: i for i, k in enumerate(self._pool_record_keys)}
        fingerprint = _pool_fingerprint(
            pool,
            macro_scope=self.macro_scope,
            embedding_model=self.embedding_model,
            embedding_revision=self.embedding_revision,
            max_seq_length=self.max_seq_length,
        )
        cached = self._cache.load_pool(fingerprint)
        if cached is not None and len(cached) == len(pool):
            self._pool_embeddings = cached
        else:
            texts = tfidf_docs(pool, self.macro_scope).astype(str).tolist()
            self._write_length_audit(texts)
            embeddings = self._encode_texts(texts)
            self._pool_embeddings = embeddings
            self._cache.save_pool(
                embeddings,
                fingerprint,
                {
                    "embedding_model": self.embedding_model,
                    "embedding_revision": self.embedding_revision,
                    "max_seq_length": self.max_seq_length,
                    "macro_scope": self.macro_scope,
                    "n_rows": len(pool),
                },
            )
        self._ensure_test_embeddings(data.test_df)
        self._release_encoder()

    def _ensure_test_embeddings(self, test_df: pd.DataFrame) -> np.ndarray:
        if self._test_embeddings is not None and len(self._test_record_keys) == len(test_df):
            keys = test_df["record_key"].astype(str).tolist()
            if keys == self._test_record_keys:
                return self._test_embeddings
        self._test_record_keys = test_df["record_key"].astype(str).tolist()
        fingerprint = _pool_fingerprint(
            test_df,
            macro_scope=self.macro_scope,
            embedding_model=self.embedding_model,
            embedding_revision=self.embedding_revision,
            max_seq_length=self.max_seq_length,
        )
        cached = self._cache.load_test(fingerprint)
        if cached is not None and len(cached) == len(test_df):
            self._test_embeddings = cached
            return cached
        texts = tfidf_docs(test_df, self.macro_scope).astype(str).tolist()
        embeddings = self._encode_texts(texts)
        self._test_embeddings = embeddings
        self._cache.save_test(
            embeddings,
            fingerprint,
            {
                "embedding_model": self.embedding_model,
                "embedding_revision": self.embedding_revision,
                "max_seq_length": self.max_seq_length,
                "macro_scope": self.macro_scope,
                "n_rows": len(test_df),
            },
        )
        return embeddings

    def _indices_for_df(self, df: pd.DataFrame) -> np.ndarray:
        if self._pool_embeddings is None:
            raise RuntimeError("prepare_pool must run before fit_fold_eval")
        return np.array([self._key_to_idx[str(k)] for k in df["record_key"]], dtype=int)

    def _fit_clf(self, x_train: np.ndarray, y_train: list[str], params: dict[str, Any]) -> LogisticRegression:
        params = finalize_trial_params(params)
        clf = LogisticRegression(
            max_iter=2000,
            C=float(params["C"]),
            class_weight=_class_weight(params),
            random_state=self.seed,
        )
        clf.fit(x_train, y_train)
        return clf

    def fit(
        self,
        train_df: pd.DataFrame,
        params: dict[str, Any],
        *,
        fold_key: str,
    ) -> BgeM3LogRegModel:
        idx = self._indices_for_df(train_df)
        x_train = self._pool_embeddings[idx]  # type: ignore[index]
        y_train = tfidf_labels(train_df, self.macro_scope)
        clf = self._fit_clf(x_train, y_train, params)
        return BgeM3LogRegModel(
            clf=clf,
            embedding_model=self.embedding_model,
            embedding_revision=self.embedding_revision,
            max_seq_length=self.max_seq_length,
            encode_batch_size=self.encode_batch_size,
        )

    def fit_fold_eval(
        self,
        train_df: pd.DataFrame,
        eval_df: pd.DataFrame,
        params: dict[str, Any],
        *,
        fold_key: str,
    ) -> tuple[BgeM3LogRegModel, np.ndarray]:
        tr_idx = self._indices_for_df(train_df)
        va_idx = self._indices_for_df(eval_df)
        x_train = self._pool_embeddings[tr_idx]  # type: ignore[index]
        x_eval = self._pool_embeddings[va_idx]  # type: ignore[index]
        y_train = tfidf_labels(train_df, self.macro_scope)
        clf = self._fit_clf(x_train, y_train, params)
        model = BgeM3LogRegModel(
            clf=clf,
            embedding_model=self.embedding_model,
            embedding_revision=self.embedding_revision,
            max_seq_length=self.max_seq_length,
            encode_batch_size=self.encode_batch_size,
        )
        return model, x_eval

    def predict_proba_from_x(self, model: BgeM3LogRegModel, x_eval: np.ndarray) -> tuple[np.ndarray, list[str]]:
        proba = model.clf.predict_proba(x_eval)
        return proba, list(model.clf.classes_)

    def predict_proba(self, model: BgeM3LogRegModel, df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
        x = self._ensure_test_embeddings(df)
        return self.predict_proba_from_x(model, x)

    def refit(
        self,
        train_df: pd.DataFrame,
        params: dict[str, Any],
        *,
        fold_key: str = "refit",
    ) -> BgeM3LogRegModel:
        return self.fit(train_df, params, fold_key=fold_key)