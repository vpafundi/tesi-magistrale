"""Caricamento opzionale di ``.env`` dalla root del repository."""

from __future__ import annotations

import os
from pathlib import Path

from .experiment import repo_root

_ENV_LOADED = False


def load_project_env(*, force: bool = False) -> Path | None:
    """Legge variabili da ``.env`` senza sovrascrivere l'ambiente già esportato.

    Args:
        force: Ricarica anche se già eseguito in questo processo.

    Returns:
        Percorso del file caricato, oppure ``None`` se assente.
    """
    global _ENV_LOADED
    if _ENV_LOADED and not force:
        return None
    explicit = os.environ.get("ENV_FILE", "").strip()
    path = Path(explicit).resolve() if explicit else repo_root() / ".env"
    if not path.is_file():
        _ENV_LOADED = True
        return None
    try:
        from dotenv import load_dotenv
    except ImportError:
        _ENV_LOADED = True
        return None
    load_dotenv(path, override=False)
    _ENV_LOADED = True
    return path