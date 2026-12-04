"""Confronto esperimenti e sync opzionale su S3."""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path

from ...artifacts.paths import CONFIG_NAME
from ...artifacts.reporting import load_experiments
from ...config.experiment import (
    ExperimentConfig,
    experiment_output_dir,
    load_experiment_config,
    load_merged_experiment_dict,
    repo_root,
)
from ...logging.core import get_pipeline_logger
from ...pipeline.exceptions import SyncConfigError

SYNC_STATUS_NAME = "sync_status.json"
_SKIP_SYNC_SUFFIXES = {".npy", ".npz"}


def _sync_include_file(path: Path, exp_dir: Path) -> bool:
    try:
        rel = path.relative_to(exp_dir)
    except ValueError:
        return False
    if "cache" in rel.parts:
        return False
    if path.suffix.lower() in _SKIP_SYNC_SUFFIXES:
        return False
    return True


def write_sync_status(exp_dir: Path, *, ok: bool, dest_uri: str = "", error: str = "") -> None:
    payload = {
        "status": "ok" if ok else "failed",
        "dest_uri": dest_uri,
        "error": error,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    (exp_dir / SYNC_STATUS_NAME).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


class ComparePipeline:
    """Aggrega le run di tutti gli esperimenti in un unico CSV."""

    def __init__(
        self,
        output_root: Path | None = None,
        *,
        logger: logging.Logger | None = None,
    ) -> None:
        """Args:
            output_root: Directory ``outputs/``; default da ``OUTPUT_DIR``.
            logger: Logger condiviso con l'orchestrator.
        """
        self.output_root = output_root or Path(
            os.environ.get("OUTPUT_DIR", str(repo_root() / "outputs"))
        ).resolve()
        self.logger = logger or get_pipeline_logger()

    def run(self) -> Path:
        """Scansiona ``output_root/experiments`` e scrive ``comparison/summary.csv``.

        Returns:
            Percorso assoluto del file CSV creato (anche se tabella vuota).

        Raises:
            OSError: Errori di scrittura su disco.
        """
        table, _ = load_experiments(self.output_root)
        out = self.output_root / "comparison" / "summary.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        if len(table):
            table.to_csv(out, index=False)
            self.logger.info("compare table:\n%s", table.to_string(index=False))
        else:
            self.logger.info("compare: no runs found under %s", self.output_root)
        self.logger.info("compare: summary %s", out)
        return out


class SyncPipeline:
    """Copia ricorsiva delle cartelle esperimento verso S3 (s3fs)."""

    def __init__(
        self,
        output_root: Path | None = None,
        *,
        logger: logging.Logger | None = None,
    ) -> None:
        """Args:
            output_root: Radice locale degli esperimenti.
            logger: Logger condiviso con l'orchestrator.
        """
        self.output_root = output_root or Path(
            os.environ.get("OUTPUT_DIR", str(repo_root() / "outputs"))
        ).resolve()
        self.logger = logger or get_pipeline_logger()

    def sync_one(self, exp_dir: Path) -> str:
        """Carica file per file su S3, stessa struttura di ``output_root``.

        Esclude ``cache/``, ``*.npy`` e ``*.npz``.

        Returns:
            URI base ``s3_prefix/experiments/<experiment_id>``.

        Raises:
            SyncConfigError: s3fs assente o prefisso S3 vuoto.
        """
        try:
            import s3fs
        except ImportError as e:
            self.logger.error("sync: s3fs not installed")
            raise SyncConfigError("Installa s3fs: uv sync --group sagemaker") from e
        merged = load_merged_experiment_dict(exp_dir / CONFIG_NAME)
        cfg = ExperimentConfig.from_dict(merged)
        pre = (cfg.sync.s3_prefix or "").strip()
        if not pre:
            self.logger.error("sync: empty s3_prefix experiment_id=%s", cfg.experiment_id)
            raise SyncConfigError(
                f"sync.s3_prefix vuoto per {cfg.experiment_id} (imposta S3_PREFIX o YAML)."
            )
        fs = s3fs.S3FileSystem()
        dest_base = f"{pre.rstrip('/')}/experiments/{cfg.experiment_id}"
        n_files = 0
        for path in sorted(exp_dir.rglob("*")):
            if not path.is_file() or not _sync_include_file(path, exp_dir):
                continue
            rel = path.relative_to(self.output_root).as_posix()
            remote = f"{pre.rstrip('/')}/{rel}"
            fs.put(str(path), remote)
            n_files += 1
        self.logger.info("sync: %s -> %s (%s files)", exp_dir, dest_base, n_files)
        return dest_base

    def sync_from_config(self, config_path: Path) -> None:
        """Risolve la directory output dal YAML e chiama :meth:`sync_one`.

        Args:
            config_path: File YAML esperimento.

        Returns:
            None.
        """
        cfg = load_experiment_config(config_path)
        self.sync_one(experiment_output_dir(cfg))

    def sync_all(self) -> None:
        """Sincronizza ogni esperimento con ``s3_prefix`` valorizzato.

        Returns:
            None; stampa ``skip`` per esperimenti senza prefisso.

        Raises:
            SyncConfigError: ``output_root/experiments`` assente.
        """
        root = self.output_root / "experiments"
        if not root.is_dir():
            self.logger.error("sync: experiments dir missing %s", root)
            raise SyncConfigError(f"Nessuna cartella: {root}")
        for d in sorted(root.iterdir()):
            if d.is_dir() and (d / CONFIG_NAME).is_file():
                merged = load_merged_experiment_dict(d / CONFIG_NAME)
                cfg = ExperimentConfig.from_dict(merged)
                if not (cfg.sync.s3_prefix or "").strip():
                    self.logger.info("sync: skip %s (no s3_prefix)", d.name)
                    continue
                self.sync_one(d)
