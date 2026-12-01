# MLflow (Databricks nonprod)

Integrazione opzionale: **non cambia** `config_hash` (la chiave `tracking` è esclusa dall’hash).

## Dipendenze e credenziali

```bash
uv pip install mlflow
# oppure
uv sync --group tracking

export DATABRICKS_HOST="https://<workspace>.cloud.databricks.com"
export DATABRICKS_TOKEN="dapi..."    # PAT nonprod — non in git
export MLFLOW_TRACKING_URI=databricks
export MLFLOW_EXPERIMENT_NAME="/path/al/tuo/experiment"   # come in UI Databricks
```

Override senza edit YAML: `export TESI_TRACKING_ENABLED=1`

## 1. Test connessione (senza dati)

```bash
export TESI_REPO_ROOT=$PWD TESI_DATA_DIR=$PWD/data TESI_OUTPUT_DIR=$PWD/outputs

uv run python -m slm_baseline.cli tracking-smoke \
  --config configs/experiments/mlflow_tracking.yaml
```

Output atteso: `mlflow run_id=...` e run visibile in Databricks.

## 2. Prepare + log configurazione su MLflow

Usa lo stesso YAML con `tracking.enabled: true` e path experiment impostato.

Per una run reale, **estendi** il tuo esperimento (non solo il template):

```yaml
# configs/experiments/holdout_curated_v1__denuncia_mlflow.yaml
extends: holdout_curated_v1__denuncia.yaml   # esempio

project_key: axa-doc-ai-segmentation
task: classification

tracking:
  enabled: true
  environment: nonprod
  mlflow:
    tracking_uri: ${MLFLOW_TRACKING_URI}
    experiment_name: ${MLFLOW_EXPERIMENT_NAME}
```

```bash
uv run python -m slm_baseline.cli prepare --config configs/experiments/<tuo>.yaml
```

MLflow crea:

- **Parent run** `prepare__<experiment_id>` con parametri manifest (`config_hash`, `splits_hash`, …) e artifact `manifest.json`, `config.resolved.yaml`, `run_config.json`
- File locale `outputs/experiments/<id>/.mlflow_parent_run_id` per run **child** classic

## 3. Classic + metriche su MLflow

```bash
uv run python -m slm_baseline.cli classic --config configs/experiments/<tuo>.yaml
```

Ogni slug (`tfidf_logreg_tuned`, …) → **nested run** con `accuracy`, `macro_f1`, model card (se `log_artifacts: true`).

## Campi YAML

| Campo | Ruolo |
|--------|--------|
| `project_key` | Progetto AXA (tag MLflow) |
| `task` | `classification`, futuro `extraction`, … |
| `tracking.enabled` | `false` in locale di default |
| `tracking.mlflow.experiment_name` | Path experiment Databricks; template default `/Shared/tesi/{project_key}/{task}` se vuoto |

## Note

- `tracking-smoke` usa un dataset campione nel template; per prepare reale usa YAML con parquet curated.
- Train / SLM: logging MLflow in roadmap; prepare + classic già coperti.