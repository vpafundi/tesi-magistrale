"""MLflow logging for prepare and evaluation runs (Databricks-compatible)."""

from __future__ import annotations

import json
import logging
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from ..config.experiment import ExperimentConfig

_PARENT_RUN_FILE = ".mlflow_parent_run_id"


def tracking_enabled(cfg: ExperimentConfig) -> bool:
    env_force = os.environ.get("TESI_TRACKING_ENABLED", "").strip().lower()
    if env_force in ("0", "false", "no"):
        return False
    if env_force in ("1", "true", "yes"):
        active = True
    else:
        active = cfg.tracking.enabled
    if not active:
        return False
    uri = (cfg.tracking.mlflow.tracking_uri or os.environ.get("MLFLOW_TRACKING_URI") or "").strip()
    return bool(uri or os.environ.get("DATABRICKS_HOST"))


def _resolve_experiment_name(cfg: ExperimentConfig) -> str:
    tpl = (cfg.tracking.mlflow.experiment_name or "").strip()
    if not tpl:
        tpl = "/Shared/tesi/{project_key}/{task}"
    return tpl.format(
        project_key=cfg.project_key or "default",
        task=cfg.task or "unknown",
        experiment_id=cfg.experiment_id,
    )


class MlflowExperimentTracker:
    """Thin wrapper: no-op when tracking disabled or mlflow missing."""

    def __init__(self, cfg: ExperimentConfig, *, logger: logging.Logger | None = None) -> None:
        self.cfg = cfg
        self.logger = logger or logging.getLogger("slm_baseline.pipeline")
        self._mlflow: Any = None

    def _import_mlflow(self) -> Any:
        if self._mlflow is not None:
            return self._mlflow
        try:
            import mlflow
        except ImportError as e:
            raise RuntimeError(
                "tracking abilitato ma mlflow non installato: uv pip install mlflow"
            ) from e
        self._mlflow = mlflow
        return mlflow

    def _configure(self) -> None:
        mlflow = self._import_mlflow()
        uri = (self.cfg.tracking.mlflow.tracking_uri or os.environ.get("MLFLOW_TRACKING_URI") or "").strip()
        if uri:
            mlflow.set_tracking_uri(uri)
        elif os.environ.get("DATABRICKS_HOST"):
            mlflow.set_tracking_uri("databricks")

    def _base_tags(self) -> dict[str, str]:
        tr = self.cfg.tracking
        tags = {
            "axa_environment": tr.environment,
            "project_key": self.cfg.project_key or "",
            "task": self.cfg.task or "",
            "experiment_id": self.cfg.experiment_id,
            "document_type": self.cfg.scope.macro_category or "",
        }
        for k, v in tr.tags.items():
            if v is not None:
                tags[str(k)] = str(v)
        return {k: v for k, v in tags.items() if v}

    @contextmanager
    def _run(
        self,
        run_name: str,
        *,
        nested: bool = False,
        parent_run_id: str | None = None,
    ) -> Iterator[Any]:
        if not tracking_enabled(self.cfg):
            yield None
            return
        mlflow = self._import_mlflow()
        self._configure()
        exp_name = _resolve_experiment_name(self.cfg)
        mlflow.set_experiment(exp_name)
        parent = parent_run_id
        if nested and parent is None:
            parent = os.environ.get("MLFLOW_PARENT_RUN_ID")
        with mlflow.start_run(run_name=run_name, nested=nested, parent_run_id=parent) as run:
            mlflow.set_tags(self._base_tags())
            yield run

    def smoke_test(self, *, run_name: str = "connectivity-smoke") -> str:
        """Create a minimal run; returns MLflow run_id."""
        with self._run(run_name, nested=False) as run:
            if run is None:
                raise RuntimeError("tracking non abilitato in config")
            mlflow = self._import_mlflow()
            mlflow.log_param("smoke", True)
            mlflow.log_metric("ping", 1.0)
            return str(run.info.run_id)

    def log_prepare(
        self,
        *,
        exp_dir: Path,
        manifest: dict[str, Any],
        prepare_stats: dict[str, Any],
    ) -> str | None:
        if not tracking_enabled(self.cfg):
            self.logger.info("mlflow: skip prepare (tracking disabled)")
            return None
        run_name = f"prepare__{self.cfg.experiment_id}"
        try:
            with self._run(run_name, nested=False) as run:
                if run is None:
                    return None
                mlflow = self._import_mlflow()
                mlflow.set_tag("run_kind", "prepare")
                for key in (
                    "config_hash",
                    "splits_hash",
                    "comparable_group",
                    "dataset_sha256",
                    "prompt_version",
                    "scope_macro",
                    "parent_splits_hash",
                ):
                    if manifest.get(key) is not None:
                        mlflow.log_param(key, str(manifest[key]))
                for key, val in prepare_stats.items():
                    if isinstance(val, (int, float)) and not isinstance(val, bool):
                        mlflow.log_metric(f"prepare_{key}", float(val))
                manifest_path = exp_dir / "manifest.json"
                config_path = exp_dir / "config.resolved.yaml"
                run_cfg_path = exp_dir / "run_config.json"
                if self.cfg.tracking.log_artifacts:
                    if manifest_path.is_file():
                        mlflow.log_artifact(str(manifest_path))
                    if config_path.is_file():
                        mlflow.log_artifact(str(config_path))
                    if run_cfg_path.is_file():
                        mlflow.log_artifact(str(run_cfg_path))
                run_id = str(run.info.run_id)
                (exp_dir / _PARENT_RUN_FILE).write_text(run_id, encoding="utf-8")
                self.logger.info("mlflow: prepare run_id=%s experiment=%s", run_id, _resolve_experiment_name(self.cfg))
                return run_id
        except Exception as e:
            self.logger.warning("mlflow: prepare logging failed: %s", e)
            return None

    def log_classic_slug(
        self,
        *,
        exp_dir: Path,
        slug: str,
        method: str,
        run_info: dict[str, Any],
        metrics: dict[str, Any],
    ) -> None:
        if not tracking_enabled(self.cfg):
            return
        parent_id = None
        parent_file = exp_dir / _PARENT_RUN_FILE
        if parent_file.is_file():
            parent_id = parent_file.read_text(encoding="utf-8").strip()
        try:
            with self._run(f"classic__{slug}", nested=True, parent_run_id=parent_id) as run:
                if run is None:
                    return
                mlflow = self._import_mlflow()
                mlflow.set_tag("run_kind", "baseline_classic")
                mlflow.set_tag("classic_method", method)
                mlflow.log_param("slug", slug)
                if run_info.get("loaded_from_disk"):
                    mlflow.set_tag("loaded_from_disk", "true")
                for key in ("accuracy", "macro_f1", "weighted_f1", "invalid_rate"):
                    if key in metrics and metrics[key] is not None:
                        mlflow.log_metric(key, float(metrics[key]))
                if self.cfg.tracking.log_artifacts:
                    runs_dir = exp_dir / "runs"
                    for pattern in (f"metrics__{slug}.json", f"model_card__{slug}.json", f"model_card__{slug}.md"):
                        p = runs_dir / pattern
                        if p.is_file():
                            mlflow.log_artifact(str(p))
                self.logger.info("mlflow: classic slug=%s logged", slug)
        except Exception as e:
            self.logger.warning("mlflow: classic logging failed slug=%s: %s", slug, e)

    @staticmethod
    def load_parent_run_id(exp_dir: Path) -> str | None:
        p = exp_dir / _PARENT_RUN_FILE
        if p.is_file():
            return p.read_text(encoding="utf-8").strip() or None
        return None