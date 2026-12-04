from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from slm_baseline.config.experiment import ExperimentConfig, load_merged_experiment_dict
from slm_baseline.evaluation.classic.persistence import classic_model_ready, load_classic_model
from slm_baseline.evaluation.classic.tuning import ClassicEvalData, tune_and_predict
from slm_baseline.evaluation.classic.tuning.bge_m3_logreg import (
    BgeM3LogRegTunable,
    GlobalEmbeddingCache,
)

ROOT = Path(__file__).resolve().parents[1]
EMBED_DIM = 16


def _synthetic_frames(n: int = 120) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    macro = "documentazione_medica"
    subs = [
        "prescrizione_medica",
        "referto_del_pronto_soccorso",
        "certificato_avvenuta_guarigione",
        "lettera_di_dimissioni",
        "documentazione_medica_altro",
    ]
    rows = []
    for i in range(n):
        sub = subs[i % len(subs)]
        text = f"{sub} documento {i} dimissione referto Rp/"
        rows.append(
            {
                "record_key": f"rk_{i}",
                "document_id": f"doc_{i // 3}",
                "macro_category": macro,
                "sub_category": sub,
                "text": text,
            }
        )
    df = pd.DataFrame(rows)
    train = df.iloc[:80].reset_index(drop=True)
    val = df.iloc[80:100].reset_index(drop=True)
    test = df.iloc[100:].reset_index(drop=True)
    return train, val, test


def _mock_encode_factory() -> tuple:
    calls: list[int] = []

    def encode_fn(texts: list[str]) -> np.ndarray:
        calls.append(len(texts))
        rng = np.random.default_rng(len(texts))
        return rng.standard_normal((len(texts), EMBED_DIM)).astype(np.float32)

    return encode_fn, calls


def test_global_embedding_cache_pool_hit(tmp_path: Path) -> None:
    train, val, test = _synthetic_frames()
    data = ClassicEvalData(
        train_df=train,
        val_df=val,
        test_df=test,
        seed=42,
        macro_scope="documentazione_medica",
        train_df_for_mask=train,
    )
    encode_fn, calls = _mock_encode_factory()
    cache_dir = tmp_path / "bge" / "slug"
    t1 = BgeM3LogRegTunable(
        macro_scope="documentazione_medica",
        seed=42,
        cache_dir=cache_dir,
        encode_fn=encode_fn,
    )
    t1.prepare_pool(data, tmp_path)
    assert len(calls) == 2
    assert calls[0] == len(train) + len(val)
    assert calls[1] == len(test)
    assert t1._encoder is None

    encode_fn2, calls2 = _mock_encode_factory()
    t2 = BgeM3LogRegTunable(
        macro_scope="documentazione_medica",
        seed=42,
        cache_dir=cache_dir,
        encode_fn=encode_fn2,
    )
    t2.prepare_pool(data, tmp_path)
    assert calls2 == []


def test_bge_tune_and_predict_val_strategy(tmp_path: Path) -> None:
    train, val, test = _synthetic_frames()
    data = ClassicEvalData(
        train_df=train,
        val_df=val,
        test_df=test,
        seed=42,
        macro_scope="documentazione_medica",
        train_df_for_mask=train,
    )
    encode_fn, calls = _mock_encode_factory()
    method = BgeM3LogRegTunable(
        macro_scope="documentazione_medica",
        seed=42,
        cache_dir=tmp_path / "cache",
        encode_fn=encode_fn,
    )
    spec_params = {
        "tuning": {"strategy": "val", "n_trials": 2, "seed": 42, "refit_on": "train"},
        "search_space": {"C": {"low": 0.5, "high": 2.0, "log": False}, "class_weight": ["balanced"]},
    }
    logger = logging.getLogger("test_bge_m3_tuning")
    out = tune_and_predict(
        method,
        data,
        spec_params=spec_params,
        artifacts_dir=tmp_path,
        slug="bge_m3_logreg_tuned",
        logger=logger,
        rerun=True,
    )
    assert len(out.pred) == len(test)
    assert classic_model_ready(tmp_path, "bge_m3_logreg_tuned")
    assert len(calls) >= 1
    assert (tmp_path / "tuning__bge_m3_logreg_tuned.json").is_file()


def test_bge_prepare_pool_truncation_sets_max_seq_length() -> None:
    long_text = "word " * 50_000
    dim_ok = False

    def encode_fn(texts: list[str]) -> np.ndarray:
        nonlocal dim_ok
        dim_ok = all(len(t) > 0 for t in texts)
        return np.zeros((len(texts), EMBED_DIM), dtype=np.float32)

    tunable = BgeM3LogRegTunable(
        macro_scope="documentazione_medica",
        seed=1,
        max_seq_length=128,
        encode_fn=encode_fn,
    )
    df = pd.DataFrame(
        [
            {
                "record_key": "rk0",
                "document_id": "d0",
                "macro_category": "documentazione_medica",
                "sub_category": "prescrizione_medica",
                "text": long_text,
            }
        ]
    )
    data = ClassicEvalData(train_df=df, val_df=df.iloc[:0], test_df=df.iloc[:0], seed=1, macro_scope="documentazione_medica")
    tunable.prepare_pool(data, Path("/tmp"))
    assert dim_ok
    assert tunable.max_seq_length == 128


def test_bge_model_save_load_and_skip_optuna(tmp_path: Path) -> None:
    train, val, test = _synthetic_frames()
    data = ClassicEvalData(
        train_df=train,
        val_df=val,
        test_df=test,
        seed=42,
        macro_scope="documentazione_medica",
        train_df_for_mask=train,
    )
    encode_fn, _ = _mock_encode_factory()
    method = BgeM3LogRegTunable(
        macro_scope="documentazione_medica",
        seed=42,
        cache_dir=tmp_path / "cache",
        encode_fn=encode_fn,
    )
    spec_params = {
        "tuning": {"strategy": "val", "n_trials": 2, "seed": 42, "refit_on": "train"},
        "search_space": {"C": {"low": 0.5, "high": 2.0, "log": False}, "class_weight": ["balanced"]},
    }
    logger = logging.getLogger("test_bge_m3_tuning")
    out1 = tune_and_predict(
        method,
        data,
        spec_params=spec_params,
        artifacts_dir=tmp_path,
        slug="bge_m3_logreg_tuned",
        logger=logger,
        rerun=True,
    )
    encode_fn2, calls2 = _mock_encode_factory()
    method2 = BgeM3LogRegTunable(
        macro_scope="documentazione_medica",
        seed=42,
        cache_dir=tmp_path / "cache",
        encode_fn=encode_fn2,
    )
    out2 = tune_and_predict(
        method2,
        data,
        spec_params=spec_params,
        artifacts_dir=tmp_path,
        slug="bge_m3_logreg_tuned",
        logger=logger,
        rerun=False,
    )
    assert out2.extra_run_info.get("loaded_from_disk") is True
    pd.testing.assert_series_equal(out1.pred, out2.pred)

    model, meta = load_classic_model(tmp_path, "bge_m3_logreg_tuned")
    assert meta["method"] == "bge_m3_logreg_tuned"
    assert hasattr(model, "clf")


def test_bge_yaml_resolves(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REPO_ROOT", str(ROOT))
    monkeypatch.setenv("DATA_DIR", str(ROOT / "data"))
    monkeypatch.setenv("OUTPUT_DIR", str(ROOT / "outputs"))
    path = ROOT / "configs/experiments/holdout_42_minimal__documentazione_medica_tfidf_bge_tuned.yaml"
    cfg = ExperimentConfig.from_dict(load_merged_experiment_dict(path))
    assert cfg.training.enabled is False
    bge = next(s for s in cfg.runs.classic if s.method == "bge_m3_logreg_tuned")
    assert bge.params["max_seq_length"] == 8192


def test_global_embedding_cache_roundtrip(tmp_path: Path) -> None:
    cache = GlobalEmbeddingCache(tmp_path)
    emb = np.ones((3, 4), dtype=np.float32)
    cache.save_pool(emb, "abc", {"embedding_model": "mock"})
    loaded = cache.load_pool("abc")
    assert loaded is not None
    np.testing.assert_array_equal(loaded, emb)
    assert cache.load_pool("wrong") is None