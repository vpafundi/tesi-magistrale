from __future__ import annotations

import os
from pathlib import Path

import pytest

from slm_baseline.config.experiment import ExperimentConfig
from slm_baseline.experiment import canonical_config_hash, load_merged_experiment_dict

ROOT = Path(__file__).resolve().parents[1]


def test_load_extends_and_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    base = tmp_path / "base.yaml"
    base.write_text("a:\n  x: 1\n  y: ${MYVAR}\n", encoding="utf-8")
    child = tmp_path / "child.yaml"
    child.write_text('experiment_id: t\nextends: base.yaml\na:\n  z: 2\n', encoding="utf-8")

    monkeypatch.setenv("MYVAR", "hello")
    monkeypatch.setenv("REPO_ROOT", str(ROOT))
    monkeypatch.setenv("DATA_DIR", str(ROOT / "data"))
    monkeypatch.setenv("OUTPUT_DIR", str(tmp_path / "out"))

    d = load_merged_experiment_dict(child)
    assert d["experiment_id"] == "t"
    assert d["a"]["x"] == 1
    assert d["a"]["y"] == "hello"
    assert d["a"]["z"] == 2


def test_macro_scoped_yaml_merges(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REPO_ROOT", str(ROOT))
    monkeypatch.setenv("DATA_DIR", str(ROOT / "data"))
    monkeypatch.setenv("OUTPUT_DIR", str(ROOT / "outputs"))
    path = ROOT / "configs/experiments/holdout_42_minimal__denuncia_tfidf_bge_tuned.yaml"
    cfg = ExperimentConfig.from_dict(load_merged_experiment_dict(path))
    assert cfg.scope.macro_category == "denuncia"
    assert cfg.split.assignment_from == "holdout_42_minimal"
    assert cfg.training.enabled is False
    assert cfg.data_checks.min_per_class == 300


@pytest.mark.parametrize(
    ("name", "packing"),
    [
        ("archive/holdout_curated_v1__documentazione_medica", True),
        ("archive/holdout_curated_v1__documentazione_medica_nopack", False),
        ("archive/holdout_curated_v1__documentazione_medica_enriched", False),
        ("archive/holdout_s42__denuncia", False),
    ],
)
def test_unsloth_packing_from_yaml(monkeypatch: pytest.MonkeyPatch, name: str, packing: bool) -> None:
    monkeypatch.setenv("REPO_ROOT", str(ROOT))
    monkeypatch.setenv("DATA_DIR", str(ROOT / "data"))
    monkeypatch.setenv("OUTPUT_DIR", str(ROOT / "outputs"))
    path = ROOT / f"configs/experiments/{name}.yaml"
    cfg = ExperimentConfig.from_dict(load_merged_experiment_dict(path))
    assert cfg.training.unsloth.packing is packing
    assert cfg.training.unsloth.max_seq_len == (None if "holdout_s42" in name else 8192)


def test_experiment_meta_from_yaml(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REPO_ROOT", str(ROOT))
    monkeypatch.setenv("DATA_DIR", str(ROOT / "data"))
    monkeypatch.setenv("OUTPUT_DIR", str(ROOT / "outputs"))
    path = ROOT / "configs/experiments/holdout_42_minimal__documentazione_medica_tfidf_bge_tuned.yaml"
    cfg = ExperimentConfig.from_dict(load_merged_experiment_dict(path))
    assert "BGE" in cfg.meta.description or "Classic" in cfg.meta.description
    assert cfg.meta.sagemaker_instance_type == "ml.g5.4xlarge"


def test_classic_runs_spec_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REPO_ROOT", str(ROOT))
    monkeypatch.setenv("DATA_DIR", str(ROOT / "data"))
    monkeypatch.setenv("OUTPUT_DIR", str(ROOT / "outputs"))
    path = ROOT / "configs/experiments/holdout_42_minimal__documentazione_medica_tfidf_bge_tuned.yaml"
    cfg = ExperimentConfig.from_dict(load_merged_experiment_dict(path))
    assert cfg.training.enabled is False
    methods = [s.method for s in cfg.runs.classic]
    assert "tfidf_logreg_tuned" in methods
    tfidf = next(s for s in cfg.runs.classic if s.method == "tfidf_logreg_tuned")
    assert tfidf.params["tuning"]["n_trials"] == 50


def test_canonical_config_hash_stable() -> None:
    cfg1 = {"b": 2, "a": {"z": 1, "y": 2}}
    cfg2 = {"a": {"y": 2, "z": 1}, "b": 2}
    assert canonical_config_hash(cfg1) == canonical_config_hash(cfg2)
