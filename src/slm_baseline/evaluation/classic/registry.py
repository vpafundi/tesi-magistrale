"""Registry nomi YAML → funzioni previsionali classiche."""

from __future__ import annotations

import logging
import shutil
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from ...config.experiment import ClassicMethodSpec
from ...pipeline.exceptions import UnknownClassicMethodError
from .persistence import (
    classic_model_ready,
    clear_classic_model,
    load_tfidf_model,
    save_classic_model,
    save_tfidf_model,
)
from .tuning.bge_m3_logreg import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_ENCODE_BATCH_SIZE,
    DEFAULT_MAX_SEQ_LENGTH,
    BgeM3LogRegTunable,
)
from .predictors import (
    FIXED_TFIDF_LOGREG_PARAMS,
    fit_tfidf_logreg,
    predict_majority,
    predict_random,
    predict_tfidf_logreg,
    predict_tfidf_logreg_with_proba,
)
from .tuning import ClassicEvalData, tune_and_predict
from .tuning.tfidf_logreg import TfidfLogRegTunable

ClassicPredictFn = Callable[[pd.DataFrame, pd.DataFrame, int], pd.Series]


@dataclass
class ClassicResult:
    pred: pd.Series
    proba_df: pd.DataFrame | None = None
    extra_run_info: dict[str, Any] = field(default_factory=dict)


class ClassicMethodRegistry:
    """Mappa ``runs.classic`` a predictor CPU (majority, random, tfidf_logreg)."""

    def __init__(self) -> None:
        """Registra i tre metodi predefiniti; estendi ``_methods`` per nuove baseline."""
        self._methods: dict[str, ClassicPredictFn] = {
            "majority": lambda train, test, seed: predict_majority(train, test),
            "random": lambda train, test, seed: predict_random(test, seed=seed),
            "tfidf_logreg": lambda train, test, seed: predict_tfidf_logreg(train, test, seed=seed),
        }

    def predict(
        self,
        method: str,
        train: pd.DataFrame,
        test: pd.DataFrame,
        seed: int,
        *,
        macro_scope: str | None = None,
    ) -> pd.Series:
        """Esegue il predictor registrato (legacy API).

        Args:
            method: Nome come nel YAML (es. ``random``).
            train: Frame training con colonne macro/micro e ``text``.
            test: Frame test da predire (stesso schema).
            seed: Random seed per metodi stocastici.

        Returns:
            Serie ``pred`` allineata alle righe di ``test``.

        Raises:
            UnknownClassicMethodError: ``method`` assente nel registry.
        """
        fn = self._methods.get(method)
        if fn is None:
            msg = f"Metodo classic sconosciuto: {method!r}"
            logging.getLogger("slm_baseline.pipeline").error("classic registry: %s", msg)
            raise UnknownClassicMethodError(msg)
        if method == "tfidf_logreg":
            return predict_tfidf_logreg(train, test, seed, macro_scope=macro_scope)
        return fn(train, test, seed)

    def run(
        self,
        spec: ClassicMethodSpec,
        data: ClassicEvalData,
        *,
        artifacts_dir: Path,
        cache_root: Path,
        slug: str,
        logger: logging.Logger,
        rerun: bool = False,
        repro_context: dict[str, Any] | None = None,
    ) -> ClassicResult:
        """Esegue metodo classic semplice o con tuning Optuna."""
        method = spec.method
        cleanup_cache = bool(spec.params.get("cleanup_cache", True))

        def _after_tuned(cache_dir: Path) -> None:
            if cleanup_cache and cache_dir.is_dir():
                shutil.rmtree(cache_dir, ignore_errors=True)
                logger.info("classic: removed cache dir %s", cache_dir)

        if method == "tfidf_logreg_tuned":
            cache_dir = cache_root / "tfidf" / slug
            tuner = TfidfLogRegTunable(
                macro_scope=data.macro_scope,
                seed=data.seed,
                cache_dir=cache_dir,
                logger=logger,
            )
            out = tune_and_predict(
                tuner,
                data,
                spec_params=spec.params,
                artifacts_dir=artifacts_dir,
                slug=slug,
                logger=logger,
                rerun=rerun,
                repro_context=repro_context,
            )
            _after_tuned(cache_dir)
            return ClassicResult(pred=out.pred, proba_df=out.proba_df, extra_run_info=out.extra_run_info)

        if method == "bge_m3_logreg_tuned":
            method_params = {
                k: v
                for k, v in spec.params.items()
                if k not in ("tuning", "search_space", "cleanup_cache")
            }
            cache_dir = cache_root / "bge" / slug
            tuner = BgeM3LogRegTunable(
                macro_scope=data.macro_scope,
                seed=data.seed,
                cache_dir=cache_dir,
                logger=logger,
                embedding_model=str(method_params.get("embedding_model", DEFAULT_EMBEDDING_MODEL)),
                embedding_revision=method_params.get("embedding_revision"),
                max_seq_length=int(method_params.get("max_seq_length", DEFAULT_MAX_SEQ_LENGTH)),
                encode_batch_size=int(method_params.get("encode_batch_size", DEFAULT_ENCODE_BATCH_SIZE)),
            )
            out = tune_and_predict(
                tuner,
                data,
                spec_params=spec.params,
                artifacts_dir=artifacts_dir,
                slug=slug,
                logger=logger,
                rerun=rerun,
                repro_context=repro_context,
            )
            _after_tuned(cache_dir)
            return ClassicResult(pred=out.pred, proba_df=out.proba_df, extra_run_info=out.extra_run_info)

        if method not in self._methods:
            msg = f"Metodo classic sconosciuto: {method!r}"
            logger.error("classic registry: %s", msg)
            raise UnknownClassicMethodError(msg)

        if method == "tfidf_logreg":
            if rerun:
                clear_classic_model(artifacts_dir, slug)
            elif classic_model_ready(artifacts_dir, slug):
                logger.info("classic: load saved model slug=%s (skip fit)", slug)
                model, _meta = load_tfidf_model(artifacts_dir, slug)
                pred, proba_df = predict_tfidf_logreg_with_proba(
                    model,
                    data.train_df,
                    data.test_df,
                    macro_scope=data.macro_scope,
                )
                return ClassicResult(
                    pred=pred,
                    proba_df=proba_df,
                    extra_run_info={
                        "best_params": FIXED_TFIDF_LOGREG_PARAMS,
                        "classic_model": str(artifacts_dir / f"model__{slug}.joblib"),
                        "loaded_from_disk": True,
                    },
                )
            model = fit_tfidf_logreg(data.train_df, data.seed, macro_scope=data.macro_scope)
            pred, proba_df = predict_tfidf_logreg_with_proba(
                model,
                data.train_df,
                data.test_df,
                macro_scope=data.macro_scope,
            )
            joblib_path, _ = save_tfidf_model(
                artifacts_dir,
                slug,
                model,
                method="tfidf_logreg",
                macro_scope=data.macro_scope,
                seed=data.seed,
                params=FIXED_TFIDF_LOGREG_PARAMS,
            )
            logger.info("classic: saved model %s", joblib_path.name)
            return ClassicResult(
                pred=pred,
                proba_df=proba_df,
                extra_run_info={
                    "best_params": FIXED_TFIDF_LOGREG_PARAMS,
                    "classic_model": str(joblib_path),
                },
            )

        pred = self.predict(method, data.train_df, data.test_df, data.seed, macro_scope=data.macro_scope)
        return ClassicResult(pred=pred)