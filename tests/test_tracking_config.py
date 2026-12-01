from __future__ import annotations

import pytest

from slm_baseline.config.experiment import canonical_config_hash, merged_dict_for_config_hash


def test_tracking_excluded_from_config_hash() -> None:
    base = {"experiment_id": "x", "split": {"seed": 1}, "runs": {"classic": []}}
    with_tr = {**base, "tracking": {"enabled": True, "mlflow": {"tracking_uri": "databricks"}}}
    assert canonical_config_hash(merged_dict_for_config_hash(base)) == canonical_config_hash(
        merged_dict_for_config_hash(with_tr)
    )


def test_experiment_config_tracking_fields() -> None:
    from slm_baseline.config.experiment import ExperimentConfig

    cfg = ExperimentConfig.from_dict(
        {
            "experiment_id": "e1",
            "project_key": "axa-doc",
            "task": "classification",
            "paths": {},
            "dataset": {"path": "data/x.parquet"},
            "split": {},
            "prompt": {},
            "sequence": {},
            "runs": {},
            "sync": {},
            "tracking": {"enabled": True, "environment": "nonprod"},
        }
    )
    assert cfg.project_key == "axa-doc"
    assert cfg.tracking.enabled is True