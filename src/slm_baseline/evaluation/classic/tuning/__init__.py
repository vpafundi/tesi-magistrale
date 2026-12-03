"""Hyperparameter tuning for classic CPU baselines (Optuna)."""

from .engine import ClassicEvalData, ClassicTuningResult, tune_and_predict
from .bge_m3_logreg import BgeM3LogRegTunable
from .tfidf_logreg import TfidfLogRegTunable

__all__ = [
    "BgeM3LogRegTunable",
    "ClassicEvalData",
    "ClassicTuningResult",
    "TfidfLogRegTunable",
    "tune_and_predict",
]