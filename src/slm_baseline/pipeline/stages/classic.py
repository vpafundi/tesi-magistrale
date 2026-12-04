"""Pipeline valutazione baseline classiche (CPU)."""

from __future__ import annotations

import pandas as pd

from ...artifacts.io import load_json
from ...artifacts.model_card import model_card_json_path, write_classic_model_card_from_run
from ...artifacts.reporting import load_runs, save_run
from ...tracking.mlflow_bridge import MlflowExperimentTracker
from ...data.core import apply_kfold_assignments, attach_splits, load_segments_cured
from ...evaluation.classic.registry import ClassicMethodRegistry
from ...pipeline.context import ExperimentContext
from ...pipeline.exceptions import PrepareArtifactsMissingError
from ...sequence.core import CHAT_TEMPLATE_KWARGS


def classic_slug(method: str, fold_id: int | None) -> str:
    """Nome file run per una baseline classica.

    Args:
        method: Nome in ``runs.classic`` (es. ``tfidf_logreg``).
        fold_id: Indice fold k-fold, oppure ``None`` per holdout.

    Returns:
        Slug senza prefisso ``metrics__`` (es. ``majority__fold2``).
    """
    if fold_id is None:
        return method
    return f"{method}__fold{fold_id}"


class DatasetLoader:
    """Ricarica i segmenti con le stesse regole di prepare (per valutazione)."""

    @staticmethod
    def load_segments_for_eval(ctx: ExperimentContext) -> pd.DataFrame:
        """Applica perimetro, sample e normalizzazione testo come in prepare.

        Args:
            ctx: Config esperimento (dataset, text_column, sample).

        Returns:
            DataFrame pronto per merge con ``splits.parquet``.
        """
        segments, _, _ = load_segments_cured(ctx.cfg)
        return segments


class ClassicEvaluatePipeline:
    """Esegue ogni metodo in ``runs.classic`` per holdout o per ogni fold k."""

    def __init__(self, registry: ClassicMethodRegistry | None = None) -> None:
        """Args:
            registry: Registry preveditori; default include majority/random/tfidf.
        """
        self.registry = registry or ClassicMethodRegistry()

    def run(self, ctx: ExperimentContext) -> None:
        """Scrive ``predictions__`` e ``metrics__`` sotto ``ctx.paths.runs``.

        Args:
            ctx: Richiede artefatti prepare; rispetta ``ctx.rerun`` per skip.

        Returns:
            None.

        Raises:
            PrepareArtifactsMissingError: Manca ``splits.parquet``.
            UnknownClassicMethodError: Metodo YAML non registrato.
        """
        if not ctx.paths.splits.is_file():
            ctx.logger.error("classic: missing splits at %s", ctx.paths.splits)
            raise PrepareArtifactsMissingError("Esegui prima prepare (manca splits.parquet).")
        run_cfg = load_json(ctx.paths.run_config)
        segments = DatasetLoader.load_segments_for_eval(ctx)
        splits_tbl = pd.read_parquet(ctx.paths.splits)
        eval_split = ctx.cfg.runs.eval_split
        limit = ctx.cfg.runs.limit
        seed = ctx.cfg.runs.seed
        strategy = ctx.cfg.split.strategy
        method_names = [s.method for s in ctx.cfg.runs.classic]
        ctx.logger.info(
            "classic: experiment_id=%s methods=%s strategy=%s",
            ctx.cfg.experiment_id,
            method_names,
            strategy,
        )

        def one_fold(fold_id: int | None) -> None:
            if strategy == "kfold":
                assert fold_id is not None
                df = apply_kfold_assignments(
                    segments, splits_tbl, fold_id=fold_id, val_frac=ctx.cfg.split.val_frac, seed=ctx.cfg.split.seed
                )
            else:
                df = attach_splits(segments, splits_tbl)

            train_df = df[df["split"] == "train"]
            val_df = df[df["split"] == "val"]
            test_df = df[df["split"] == eval_split].sort_values("record_key").reset_index(drop=True)
            n_test_pool = len(test_df)
            if limit is not None and len(test_df) > limit:
                test_df = test_df.sample(n=min(limit, len(test_df)), random_state=seed).reset_index(drop=True)
            ctx.logger.info(
                "classic: fold=%s train=%s test=%s (pool=%s) scope=%s",
                fold_id,
                len(train_df),
                len(test_df),
                n_test_pool,
                ctx.cfg.scope.macro_category,
            )

            manifest = load_json(ctx.paths.manifest) if ctx.paths.manifest.is_file() else ctx.manifest
            comparable = (
                manifest.get("comparable_group")
                or manifest.get("parent_splits_hash")
                or manifest.get("splits_hash")
            )
            exp_fields = {
                "experiment_id": ctx.cfg.experiment_id,
                "config_hash": manifest.get("config_hash"),
                "split_hash": manifest.get("splits_hash"),
                "scope_macro": manifest.get("scope_macro"),
                "prompt_version": run_cfg.get("prompt_version"),
                "fold": fold_id,
                "comparable_group": comparable,
            }
            macro_scope = ctx.cfg.scope.macro_category

            from ...evaluation.classic.tuning import ClassicEvalData

            eval_data = ClassicEvalData(
                train_df=train_df,
                val_df=val_df,
                test_df=test_df,
                seed=seed,
                macro_scope=macro_scope,
                train_df_for_mask=train_df,
            )

            for spec in ctx.cfg.runs.classic:
                method = spec.method
                slug = classic_slug(method, fold_id)
                metrics_path = ctx.paths.runs / f"metrics__{slug}.json"
                if metrics_path.is_file() and not ctx.rerun:
                    card_path = model_card_json_path(ctx.paths.runs, slug)
                    if not card_path.is_file():
                        _, runs_payload = load_runs(ctx.paths.runs)
                        if slug in runs_payload:
                            ri = runs_payload[slug]["run_info"]
                            mk = runs_payload[slug]["metrics"]
                            write_classic_model_card_from_run(
                                ctx.paths.runs,
                                slug,
                                experiment_id=ctx.cfg.experiment_id,
                                method=method,
                                run_info=ri,
                                metrics=mk,
                                manifest=manifest,
                                description=ctx.cfg.meta.description,
                            )
                            ctx.logger.info("classic: backfill model_card %s", slug)
                    ctx.logger.info("classic: skip %s (metrics exist)", slug)
                    continue
                repro_context = {
                    "config_hash": manifest.get("config_hash"),
                    "splits_hash": manifest.get("splits_hash"),
                    "dataset_hash": manifest.get("dataset_hash"),
                    "experiment_id": ctx.cfg.experiment_id,
                    "text_column": ctx.cfg.dataset.text_column,
                    "search_space": spec.params.get("search_space"),
                    "s3_prefix": ctx.cfg.sync.s3_prefix,
                }
                result = self.registry.run(
                    spec,
                    eval_data,
                    artifacts_dir=ctx.paths.runs,
                    cache_root=ctx.exp_dir / "cache",
                    slug=slug,
                    logger=ctx.logger,
                    rerun=ctx.rerun,
                    repro_context=repro_context,
                )
                pred_df = test_df[["record_key", "document_id", "macro_category", "sub_category"]].copy()
                pred_df["pred"] = result.pred.values
                pred_df["raw_output"] = ""
                pred_df["prompt_tokens"] = 0
                pred_df["text_tokens"] = 0
                pred_df["truncated"] = False
                if result.proba_df is not None:
                    pred_df = pred_df.join(result.proba_df, how="left")
                run_info = {
                    "model": result.extra_run_info.get("classic_model"),
                    "mode": f"classic_{method}",
                    "split": eval_split,
                    "max_seq_len": run_cfg.get("max_seq_len"),
                    "chat_template_kwargs": CHAT_TEMPLATE_KWARGS,
                    **exp_fields,
                    **result.extra_run_info,
                }
                ctx.paths.runs.mkdir(parents=True, exist_ok=True)
                metrics = save_run(ctx.paths.runs, slug, pred_df, run_info)
                card_json, _card_md = write_classic_model_card_from_run(
                    ctx.paths.runs,
                    slug,
                    experiment_id=ctx.cfg.experiment_id,
                    method=method,
                    run_info=run_info,
                    metrics=metrics,
                    manifest=manifest,
                    description=ctx.cfg.meta.description,
                )
                MlflowExperimentTracker(ctx.cfg, logger=ctx.logger).log_classic_slug(
                    exp_dir=ctx.exp_dir,
                    slug=slug,
                    method=method,
                    run_info=run_info,
                    metrics=metrics,
                )
                ctx.logger.info(
                    "classic: done %s acc=%.4f macro_f1=%.4f n=%s model_card=%s",
                    slug,
                    metrics["accuracy"],
                    metrics["macro_f1"],
                    metrics["n"],
                    card_json.name,
                )

        if strategy == "kfold":
            for fi in range(ctx.cfg.split.k):
                one_fold(fi)
        else:
            one_fold(None)
