from __future__ import annotations

import logging
from unittest.mock import MagicMock

import pandas as pd
import pytest

from slm_baseline.pipeline.exceptions import InsufficientClassSupportError
from slm_baseline.pipeline.stages.prepare import ValidateClassSupportStage


def _stage_ctx(segments: pd.DataFrame, min_per_class: int | None) -> MagicMock:
    ctx = MagicMock()
    ctx.segments = segments
    ctx.cfg.scope.macro_category = "denuncia"
    ctx.cfg.data_checks.min_per_class = min_per_class
    ctx.logger = logging.getLogger("test_class_support")
    return ctx


def test_validate_class_support_ok() -> None:
    df = pd.DataFrame({"sub_category": ["a"] * 300 + ["b"] * 400})
    ValidateClassSupportStage().run(_stage_ctx(df, 300))


def test_validate_class_support_fails() -> None:
    df = pd.DataFrame({"sub_category": ["a"] * 299 + ["b"] * 400})
    with pytest.raises(InsufficientClassSupportError) as exc:
        ValidateClassSupportStage().run(_stage_ctx(df, 300))
    assert "a=299" in str(exc.value)